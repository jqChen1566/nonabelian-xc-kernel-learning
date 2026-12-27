import json
import time
from pathlib import Path

import numpy as np
from pyscf import dft, gto

data = json.loads(Path("data/37_jscan_energy_potential.json").read_text(encoding="utf-8"))
out = {}
for name, atom in [("HI", "H 0 0 0; I 0 0 3.0"), ("HAt", "H 0 0 0; At 0 0 3.2")]:
    mol = gto.M(atom=atom, basis="x2c-svpall", unit="Bohr", verbose=0)
    mf = dft.GKS(mol, xc="R2SCAN").x2c1e()
    mf.conv_tol = 1e-8
    mf.max_cycle = 80
    t0 = time.time()
    mf.kernel()
    occ = mf.mo_occ > 0
    gap = float(np.min(mf.mo_energy[~occ]) - np.max(mf.mo_energy[occ]))
    ours = data["molecules"][name]["r2scan"]
    out[name] = {
        "standard_converged": bool(mf.converged), "standard_cycles": int(mf.cycles),
        "standard_time_s": float(time.time() - t0),
        "standard_energy_ha": float(mf.e_tot), "standard_gap_ha": gap,
        "our_energy_ha": ours["energy_ha"], "our_gap_ha": ours["gap_ha"],
        "energy_diff_ha": float(abs(mf.e_tot - ours["energy_ha"])),
        "gap_diff_ha": float(abs(gap - ours["gap_ha"])),
    }
    print(name, out[name])
Path("data/37_validation_gks_r2scan.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
