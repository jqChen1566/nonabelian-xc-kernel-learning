import json
import time
from pathlib import Path

import numpy as np
from pyscf import dft, gto
from pyscf.x2c import sfx2c1e

HA_TO_EV = 27.211386245988
BASIS = "x2c-svpall"


def run(bond_bohr, basis=BASIS, xc="R2SCAN"):
    atom = f"H 0 0 0; At 0 0 {bond_bohr}"
    mol = gto.M(atom=atom, basis=basis, unit="Bohr", verbose=0)
    ms = dft.GKS(mol, xc=xc)
    ms = sfx2c1e.sfx2c1e(ms)
    ms.conv_tol = 1e-8
    ms.max_cycle = 100
    t0 = time.time()
    ms.kernel()
    if not ms.converged:
        raise RuntimeError("scalar failed")
    occ = ms.mo_occ > 0
    gs = float(np.min(ms.mo_energy[~occ]) - np.max(ms.mo_energy[occ])) * HA_TO_EV
    ts = time.time() - t0
    mso = dft.GKS(mol, xc=xc).x2c1e()
    mso.conv_tol = 1e-8
    mso.max_cycle = 100
    t0 = time.time()
    mso.kernel()
    if not mso.converged:
        raise RuntimeError("soc failed")
    occ = mso.mo_occ > 0
    go = float(np.min(mso.mo_energy[~occ]) - np.max(mso.mo_energy[occ])) * HA_TO_EV
    to = time.time() - t0
    rec = {"bond_bohr": bond_bohr, "basis": basis, "xc": xc, "scalar_gap_eV": gs,
           "soc_gap_eV": go, "shift_signed_eV": go - gs, "shift_abs_eV": abs(go - gs),
           "scalar_energy_ha": float(ms.e_tot), "soc_energy_ha": float(mso.e_tot),
           "scalar_time_s": ts, "soc_time_s": to}
    print(rec, flush=True)
    return rec


def main():
    out = []
    for bond in [2.4, 2.8, 3.0, 3.2, 3.6]:
        try:
            out.append(run(bond))
        except Exception as e:
            print("failed", bond, e, flush=True)
        Path("data/48_hAt_bond_scan.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
