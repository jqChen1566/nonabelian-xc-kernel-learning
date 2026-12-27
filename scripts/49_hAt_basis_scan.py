import json
import time
from pathlib import Path

import numpy as np
from pyscf import dft, gto
from pyscf.x2c import sfx2c1e

HA_TO_EV = 27.211386245988


def gaps(mol, xc, scalar):
    t0 = time.time()
    if scalar:
        mf = dft.GKS(mol, xc=xc)
        mf = sfx2c1e.sfx2c1e(mf)
    else:
        mf = dft.GKS(mol, xc=xc).x2c1e()
    mf.conv_tol = 1e-8
    mf.max_cycle = 100
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"SCF failed {xc} scalar={scalar}")
    occ = mf.mo_occ > 0
    gap = float(np.min(mf.mo_energy[~occ]) - np.max(mf.mo_energy[occ]))
    return {"energy_ha": float(mf.e_tot), "gap_eV": gap * HA_TO_EV,
            "cycles": int(mf.cycles), "time_s": time.time() - t0}


def main():
    out = {"basis": "x2c-TZVPall", "bond_bohr": 3.2, "unit": "Bohr", "xc": {}}
    atom = "H 0 0 0; At 0 0 3.2"
    for xc in ["R2SCAN", "XC_MGGA_X_R2SCAN"]:
        mol = gto.M(atom=atom, basis="x2c-TZVPall", unit="Bohr", verbose=0)
        rec = {}
        rec["scalar"] = gaps(mol, xc, True)
        print("scalar", xc, rec["scalar"], flush=True)
        rec["soc"] = gaps(mol, xc, False)
        print("soc", xc, rec["soc"], flush=True)
        rec["shift_signed_eV"] = rec["soc"]["gap_eV"] - rec["scalar"]["gap_eV"]
        rec["shift_abs_eV"] = abs(rec["shift_signed_eV"])
        out["xc"][xc] = rec
        Path("data/49_hAt_basis_scan.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("shift", xc, rec["shift_signed_eV"], flush=True)


if __name__ == "__main__":
    main()
