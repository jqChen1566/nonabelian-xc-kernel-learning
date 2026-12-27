import json
import time
from pathlib import Path

import numpy as np
from pyscf.pbc import dft as pdft, gto as pgto

A_ANG = 3.288
Z_ANG = 1.65


def make_cell():
    cell = pgto.Cell()
    cell.atom = [
        ["Mo", [0.0, 0.0, 0.0]],
        ["Se", [0.0, A_ANG * np.sqrt(3) / 3.0, Z_ANG]],
        ["Se", [0.0, A_ANG * np.sqrt(3) / 3.0, -Z_ANG]],
    ]
    cell.a = [[A_ANG, 0.0, 0.0],
              [-A_ANG / 2.0, A_ANG * np.sqrt(3) / 2.0, 0.0],
              [0.0, 0.0, 20.0]]
    cell.basis = "sto-3g"
    cell.unit = "Angstrom"
    cell.mesh = [48, 48, 48]
    cell.verbose = 0
    cell.build()
    return cell


def main():
    cell = make_cell()
    mf = pdft.KGKS(cell, kpts=cell.make_kpts([1, 1, 1]), xc="LDA,VWN").x2c1e()
    mf.conv_tol = 1e-6
    mf.max_cycle = 3
    energies = []

    def callback(env):
        energies.append(float(env["e_tot"]))

    mf.callback = callback
    t0 = time.time()
    mf.kernel()
    occ = mf.mo_occ[0] > 0
    e = mf.mo_energy[0]
    gap = float(np.min(e[~occ]) - np.max(e[occ]))
    rec = {"basis": "sto-3g", "mesh": [48, 48, 48], "nao_spatial": int(cell.nao),
           "nelectron_expected": int(cell.nelectron), "converged": bool(mf.converged),
           "cycles": int(mf.cycles), "time_s": time.time() - t0,
           "energy_sequence_ha": energies, "final_energy_ha": float(mf.e_tot),
           "final_gap_ha": gap,
           "note": "coarse uniform grid; numerical integration electron count unstable"}
    print(json.dumps(rec, ensure_ascii=False, indent=2), flush=True)
    Path("data/51_mose2_coarse_grid_probe.json").write_text(
        json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
