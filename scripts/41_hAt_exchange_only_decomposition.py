import json
import runpy
import time
from pathlib import Path

import numpy as np
from pyscf import dft, gto

ns = runpy.run_path("scripts/37_jscan_energy_potential.py", run_name="jscan_mod")
BASIS = "x2c-svpall"
UNIT = "Bohr"
HA_TO_EV = 27.211386245988
XC_EX = "XC_MGGA_X_R2SCAN"


def main():
    atom = "H 0 0 0; At 0 0 3.2"
    mol = gto.M(atom=atom, basis=BASIS, unit=UNIT, verbose=0)
    cache = ns["GridCache"](mol)
    t0 = time.time()
    mf0 = dft.GKS(mol, xc=XC_EX).x2c1e()
    mf0.conv_tol = 1e-8
    mf0.max_cycle = 100
    mf0.kernel()
    if not mf0.converged:
        raise RuntimeError("standard exchange-only R2SCAN failed")
    occ = mf0.mo_occ > 0
    gap0 = float(np.min(mf0.mo_energy[~occ]) - np.max(mf0.mo_energy[occ]))
    nocc = int(np.sum(occ))
    print("exchange-only R2SCAN", mf0.e_tot, "gap_eV", gap0 * HA_TO_EV,
          "cycles", mf0.cycles, "time", round(time.time() - t0, 2), flush=True)
    base_mf = ns["make_jscan_mf"](mol, cache, True, nocc, xc=XC_EX)
    base_mf.mo_coeff = mf0.mo_coeff.copy()
    base_mf.mo_occ = mf0.mo_occ.copy()
    t1 = time.time()
    base_mf.kernel()
    if not base_mf.converged:
        raise RuntimeError("JSCAN exchange-only SCF failed")
    occ = base_mf.mo_occ > 0
    gap1 = float(np.min(base_mf.mo_energy[~occ]) - np.max(base_mf.mo_energy[occ]))
    print("exchange-only JSCAN", base_mf.e_tot, "gap_eV", gap1 * HA_TO_EV,
          "cycles", base_mf.cycles, "time", round(time.time() - t1, 2), flush=True)
    out = {"xc": XC_EX, "unit": UNIT, "r2scan": {"energy_ha": float(mf0.e_tot), "gap_ha": gap0,
                                  "gap_eV": gap0 * HA_TO_EV, "cycles": int(mf0.cycles),
                                  "time_s": float(time.time() - t0)},
           "jscan": {"energy_ha": float(base_mf.e_tot), "gap_ha": gap1,
                     "gap_eV": gap1 * HA_TO_EV, "cycles": int(base_mf.cycles),
                     "time_s": float(time.time() - t1),
                     "diagnostics": base_mf._jscan_last},
           "gap_shift_eV": (gap1 - gap0) * HA_TO_EV,
           "energy_shift_meV": (base_mf.e_tot - mf0.e_tot) * 1000 * HA_TO_EV}
    Path("data/41_hAt_exchange_only.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")
    print("saved", out["gap_shift_eV"], out["energy_shift_meV"], flush=True)


if __name__ == "__main__":
    main()
