import hashlib
import json
import runpy
from pathlib import Path

import h5py
import numpy as np

M71 = runpy.run_path("scripts/71_dirac_x2c_lift_ao_projector.py")
STAGE = Path("work/dirac_stage/fock_x2c_orth")
MOLECULES = {
    "HI": {
        "u": "data/dirac_external/HI_x2cold_U_PICTRM.npy",
        "checkpoint": "data/dirac_external/HI_4c_local_nucpot_HI_x2c_svpall_uncontracted_nosym.h5",
        "n4": 409, "n2": 121, "sites": [("H", 0, 7), ("I", 7, 121)], "suffix": "HI",
    },
    "HAt": {
        "u": "data/dirac_external/HAt_x2cold_U_PICTRM.npy",
        "checkpoint": "data/dirac_external/HAt_4c_local_nucpot_HAt_x2c_svpall_uncontracted_nosym.h5",
        "n4": 722, "n2": 219, "sites": [("H", 0, 7), ("At", 7, 219)], "suffix": "HA",
    },
}


def load_overlap_block(checkpoint, n4, n2):
    with h5py.File(checkpoint, "r") as f:
        tri = f["result/operators/ao_matrices/OVERLAP TFFT"][...]
    S = np.zeros((n4, n4))
    k = 0
    for i in range(n4):
        S[i, :i + 1] = tri[k:k + i + 1]
        k += i + 1
    S = S + np.tril(S, -1).T
    return S[:n2, :n2]


def make_label(prefix, site_code, comp, suffix):
    lab = prefix + site_code + comp.upper() + "O" + suffix
    assert len(lab) <= 8, lab
    return lab


def main():
    manifest = {"program": "X2C picture-change lift of orthonormalized AO projector S_2c^{1/2} D_A S_2c^{1/2}",
                "molecules": {}}
    for name, rec in MOLECULES.items():
        n4, n2 = rec["n4"], rec["n2"]
        U = np.load(rec["u"])
        UC = M71["q2c"](U)
        L, s, Rh = np.linalg.svd(UC, full_matrices=False)
        rank = int(np.sum(s > max(1e-8, 1e-9 * s[0])))
        Lr = L[:, :rank]
        sr = s[:rank]
        Rr = Rh[:rank, :].conj().T
        S2 = load_overlap_block(rec["checkpoint"], n4, n2)
        w, V = np.linalg.eigh(S2)
        X = (V * np.sqrt(w)) @ V.T
        outdir = STAGE / name
        outdir.mkdir(parents=True, exist_ok=True)
        mol = {"u": rec["u"], "checkpoint": rec["checkpoint"],
               "n4": n4, "n2": n2, "u_rank": rank,
               "s2_eig_min": float(w[0]), "s2_eig_max": float(w[-1]),
               "operators": {}}
        for site, a0, a1 in rec["sites"]:
            site_code = "H" if site == "H" else ("I" if site == "I" else "A")
            D = np.zeros((n2, n2))
            D[a0:a1, a0:a1] = np.eye(a1 - a0)
            P = X @ D @ X
            for comp in M71["COMP"]:
                slot = M71["SLOT"][comp]
                q2 = np.zeros((n2, n2, 4))
                q2[:, :, slot] = P
                Pc = M71["q2c"](q2)
                proj = Rr @ (Rr.conj().T @ Pc @ Rr) @ Rr.conj().T
                Y = (Rr.conj().T @ Pc @ Rr) / (sr[:, None] * sr[None, :])
                X4c = Lr @ Y @ Lr.conj().T
                q4, ierr = M71["c2q"](X4c)
                assert ierr < 1e-8, (name, site, comp, ierr)
                prefix = "C" if comp == "0" else "S"
                label = make_label(prefix, site_code, comp, rec["suffix"])
                path = outdir / label
                M71["write_fockmat"](path, n4, q4, f"{name} {site} {comp} X2C lifted orth AO projector")
                mol["operators"][f"{site}_{comp}"] = {
                    "label": label, "component": comp, "slot": slot + 1,
                    "projection_diff_norm": float(np.linalg.norm(proj - Pc)),
                    "p_norm": float(np.linalg.norm(Pc)),
                    "inverse_error": ierr,
                    "component_norms": [float(np.linalg.norm(q4[:, :, k])) for k in range(4)],
                    "size_bytes": path.stat().st_size,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
        manifest["molecules"][name] = mol
        print(name, "rank", rank, "S2 cond", w[-1] / w[0])
        for key, v in mol["operators"].items():
            print(" ", key, v["label"], "projdiff", round(v["projection_diff_norm"], 4),
                  "P norm", round(v["p_norm"], 4), "norms", [round(x, 4) for x in v["component_norms"]])
    Path("data/73_dirac_x2c_lift_orth_ao_projector_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
