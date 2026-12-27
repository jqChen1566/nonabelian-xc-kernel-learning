import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

STAGE = Path("work/dirac_stage/fock")
MOLECULES = {
    "HI": {
        "checkpoint": "data/dirac_external/HI_4c_local_nucpot_HI_x2c_svpall_uncontracted_nosym.h5",
        "sites": [("H", 0.0), ("I", 3.0)],
        "suffix": "HI",
    },
    "HAt": {
        "checkpoint": "data/dirac_external/HAt_4c_local_nucpot_HAt_x2c_svpall_uncontracted_nosym.h5",
        "sites": [("H", 0.0), ("At", 3.2)],
        "suffix": "HA",
    },
}
SPIN_SLOT = {"0": 0, "z": 1, "y": 2, "x": 3}
COMP = ["0", "x", "y", "z"]


def read_basis_metadata(h5_path):
    with h5py.File(h5_path, "r") as f:
        n_ao_total = int(f["result/operators/ao_matrices/aobasis_dim"][0])
        nz = int(f["result/wavefunctions/scf/mobasis/nz"][0])
        groups = []
        offset = 0
        for key in ["1", "2"]:
            g = f["input/aobasis/" + key]
            nao = int(g["n_ao"][0])
            l = g["orbmom"][...].astype(int)
            ctr = g["center"][...].reshape(-1, 3)
            comp = l * (l + 1) // 2
            assert int(comp.sum()) == nao
            atom_ao = []
            for il in range(len(l)):
                atom_ao.append(ctr[il])
            ncomp = comp.tolist()
            groups.append({
                "key": key,
                "nao": nao,
                "offset": offset,
                "ncomp": ncomp,
                "centers": ctr.tolist(),
            })
            offset += nao
        assert offset == n_ao_total
        return n_ao_total, nz, groups


def weights_for_site(groups, z_site, mode="full"):
    n_total = sum(g["nao"] for g in groups)
    w = np.zeros(n_total)
    for igrp, g in enumerate(groups):
        if mode == "large_only" and igrp != 0:
            continue
        off = g["offset"]
        pos = 0
        for ic, ctr in zip(g["ncomp"], g["centers"]):
            if np.isclose(ctr[2], z_site, atol=2.0e-3):
                w[off + pos: off + pos + ic] = 1.0
            pos += ic
    return w


def write_fockmat(path, n, nz, spatial, slot, text):
    arr = np.zeros((n, n, nz), dtype=np.float64, order="F")
    full = np.zeros((n, n), dtype=np.float64)
    np.fill_diagonal(full, spatial)
    arr[:, :, slot] = full
    flat = arr.reshape(-1, order="F")
    label = (text.ljust(74))[:74].encode("ascii")
    hdr = np.array([n * n * nz, 1], dtype=np.int32)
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
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "slot": int(slot) + 1,
        "n_weight": int(spatial.sum()),
    }


def make_label(prefix, site_code, comp, suffix):
    if prefix == "C":
        base = "C" + site_code + "0" + suffix
    else:
        base = "S" + site_code + comp.upper() + suffix
    assert len(base) <= 8, base
    return base


def main():
    manifest = {"basis": "x2c-SVPAll uncontracted", "cartesian": True, "unit": "Bohr",
                "operator": "spatial AO indicator of atom A on both large and small AO shells (LL+SS), diagonal in 4c spatial AO basis",
                "fockmat_slot": {"0": 1, "z": 2, "y": 3, "x": 4}, "molecules": {}}
    for name, rec in MOLECULES.items():
        n, nz, groups = read_basis_metadata(rec["checkpoint"])
        assert nz == 4, (name, nz)
        outdir = STAGE / name
        outdir.mkdir(parents=True, exist_ok=True)
        mol = {"checkpoint": rec["checkpoint"], "aobasis_dim": n, "nz": nz,
               "groups": [{"key": g["key"], "nao": g["nao"], "offset": g["offset"]} for g in groups],
               "operators": {}, "labels": {}}
        for site, z_site in rec["sites"]:
            w_full = weights_for_site(groups, z_site, "full")
            w_large = weights_for_site(groups, z_site, "large_only")
            site_code = "H" if site == "H" else ("I" if site == "I" else "A")
            mol["labels"][site] = {"full_weight_count": int(w_full.sum()),
                                   "large_weight_count": int(w_large.sum())}
            for comp in COMP:
                prefix = "C" if comp == "0" else "S"
                label = make_label(prefix, site_code, comp, rec["suffix"])
                slot = SPIN_SLOT[comp]
                path = outdir / label
                info = write_fockmat(path, n, nz, w_full, slot, f"{name} {site} {comp} full AO indicator")
                mol["operators"][f"{site}_{comp}"] = {"label": label, "component": comp, **info}
        manifest["molecules"][name] = mol
        print(name, "N", n, "nz", nz, "labels", mol["operators"].keys())
        for site in mol["labels"]:
            print("  ", site, mol["labels"][site])
    Path("data/68_dirac_ao_projector_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
