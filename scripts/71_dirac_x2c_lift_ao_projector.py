import hashlib
import json
import struct
from pathlib import Path

import numpy as np

STAGE = Path("work/dirac_stage/fock_x2c")
MOLECULES = {
    "HI": {
        "bssmat": "data/dirac_external/HI_x2cold_U_PICTRM.npy",
        "n4": 409, "n2": 121, "sites": [("H", 0, 7), ("I", 7, 121)], "suffix": "HI",
    },
    "HAt": {
        "bssmat": "data/dirac_external/HAt_x2cold_U_PICTRM.npy",
        "n4": 722, "n2": 219, "sites": [("H", 0, 7), ("At", 7, 219)], "suffix": "HA",
    },
}
COMP = ["0", "x", "y", "z"]
SLOT = {"0": 0, "z": 1, "y": 2, "x": 3}


def parse_bssmat(path, label):
    data = Path(path).read_bytes()
    off = 0
    recs = []
    while off < len(data):
        l1 = struct.unpack("<i", data[off:off + 4])[0]
        payload = data[off + 4:off + 4 + l1]
        l2 = struct.unpack("<i", data[off + 4 + l1:off + 8 + l1])[0]
        assert l1 == l2
        recs.append(payload)
        off += 8 + l1
    for i, r in enumerate(recs):
        if len(r) == 32 and r[:8] == b"********" and r[24:32] == label.encode("ascii").ljust(8):
            return np.frombuffer(recs[i + 1], dtype="<f8").copy()
    raise RuntimeError(f"label {label} not found")


def q2c(q):
    q0, q1, q2, q3 = [q[..., k] for k in range(4)]
    r, c = q0.shape
    M = np.zeros((2 * r, 2 * c), dtype=complex)
    M[:r, :c] = q0 + 1j * q1
    M[:r, c:] = q2 + 1j * q3
    M[r:, :c] = -q2 + 1j * q3
    M[r:, c:] = q0 - 1j * q1
    return M


def c2q(M):
    r = M.shape[0] // 2
    c = M.shape[1] // 2
    q0 = np.real(M[:r, :c])
    q1 = np.imag(M[:r, :c])
    q2 = np.real(M[:r, c:])
    q3 = np.imag(M[:r, c:])
    err = max(np.linalg.norm(M[r:, :c] - (-q2 + 1j * q3)),
              np.linalg.norm(M[r:, c:] - (q0 - 1j * q1)))
    return np.stack([q0, q1, q2, q3], axis=-1), float(err)


def write_fockmat(path, n4, q4, text):
    arr = np.asfortranarray(q4[:, :, :4])
    flat = arr.reshape(-1, order="F")
    label = text.ljust(74)[:74].encode("ascii")
    hdr = np.array([n4 * n4 * 4, 1], dtype=np.int32)
    with open(path, "wb") as fh:
        fh.write(np.int32(74).tobytes())
        fh.write(label)
        fh.write(np.int32(74).tobytes())
        fh.write(np.int32(hdr.nbytes).tobytes())
        fh.write(hdr.tobytes())
        fh.write(np.int32(hdr.nbytes).tobytes())
        fh.write(np.int32(flat.nbytes).tobytes())
        fh.write(flat.tobytes())
        fh.write(np.int32(flat.nbytes).tobytes())


def make_label(prefix, site_code, comp, suffix):
    if prefix == "C":
        lab = "C" + site_code + "0X" + suffix
    else:
        lab = "S" + site_code + comp.upper() + "X" + suffix
    assert len(lab) <= 8, lab
    return lab


def main():
    manifest = {"program": "DIRAC 22.0 X2COLD U_PICTRM picture-change lift to 4c basis",
                "operator": "O4 = L Sigma^{-1} R^dagger O2 R Sigma^{-1} L^dagger from SVD of U_PICTRM; exact on retained rank of U",
                "molecules": {}}
    for name, rec in MOLECULES.items():
        if not Path(rec["bssmat"]).exists():
            print("missing", rec["bssmat"])
            continue
        n4, n2 = rec["n4"], rec["n2"]
        if rec["bssmat"].endswith(".npy"):
            U = np.load(rec["bssmat"])
            assert U.shape == (n4, n2, 4), U.shape
        else:
            flat = parse_bssmat(rec["bssmat"], "U_PICTRM")
            assert flat.size == n4 * n2 * 4, (flat.size, n4 * n2 * 4)
            U = flat.reshape((n4, n2, 4), order="F")
        UC = q2c(U)
        L, s, Rh = np.linalg.svd(UC, full_matrices=False)
        rank = int(np.sum(s > max(1e-8, 1e-9 * s[0])))
        Lr = L[:, :rank]
        sr = s[:rank]
        Rr = Rh[:rank, :].conj().T
        outdir = STAGE / name
        outdir.mkdir(parents=True, exist_ok=True)
        mol = {"bssmat": rec["bssmat"], "n4": n4, "n2": n2,
               "u_rank": rank, "n2_complex": 2 * n2,
               "sigma_kept_min": float(sr[-1]), "sigma_dropped_max": float(s[rank]) if rank < len(s) else 0.0,
               "operators": {}}
        for site, a0, a1 in rec["sites"]:
            site_code = "H" if site == "H" else ("I" if site == "I" else "A")
            P = np.zeros((n2, n2))
            P[a0:a1, a0:a1] = np.eye(a1 - a0)
            for comp in COMP:
                slot = SLOT[comp]
                q2 = np.zeros((n2, n2, 4))
                q2[:, :, slot] = P
                Pc = q2c(q2)
                proj = Rr @ (Rr.conj().T @ Pc @ Rr) @ Rr.conj().T
                Y = (Rr.conj().T @ Pc @ Rr) / (sr[:, None] * sr[None, :])
                X4c = Lr @ Y @ Lr.conj().T
                q4, ierr = c2q(X4c)
                assert ierr < 1e-8, (name, site, comp, ierr)
                prefix = "C" if comp == "0" else "S"
                label = make_label(prefix, site_code, comp, rec["suffix"])
                path = outdir / label
                write_fockmat(path, n4, q4, f"{name} {site} {comp} X2C lifted AO projector")
                sym = {str(k): float(np.linalg.norm(q4[:, :, k] - q4[:, :, k].T)) for k in range(4)}
                asym = {str(k): float(np.linalg.norm(q4[:, :, k] + q4[:, :, k].T)) for k in range(4)}
                mol["operators"][f"{site}_{comp}"] = {
                    "label": label, "component": comp, "slot": slot + 1,
                    "projection_diff_norm": float(np.linalg.norm(proj - Pc)),
                    "p_norm": float(np.linalg.norm(Pc)),
                    "inverse_error": ierr,
                    "component_norms": [float(np.linalg.norm(q4[:, :, k])) for k in range(4)],
                    "diff_transpose_norms": sym, "sum_transpose_norms": asym,
                    "size_bytes": path.stat().st_size,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
        manifest["molecules"][name] = mol
        print(name, "rank", rank, "kept min", sr[-1], "dropped max", s[rank] if rank < len(s) else 0)
        for key, val in mol["operators"].items():
            print(" ", key, val["label"], "projdiff", round(val["projection_diff_norm"], 4),
                  "norms", [round(x, 4) for x in val["component_norms"]])
    Path("data/71_dirac_x2c_lift_ao_projector_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
