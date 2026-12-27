import json
import runpy
import time
from pathlib import Path

import numpy as np
from pyscf import dft, gto
from pyscf.x2c import sfx2c1e

ns = runpy.run_path("scripts/37_jscan_energy_potential.py", run_name="jscan_mod")
BASIS = "x2c-svpall"
HA_TO_EV = 27.211386245988
MOLECULES = [("HI", "H 0 0 0; I 0 0 3.0"), ("HAt", "H 0 0 0; At 0 0 3.2")]
XC_FULL = "R2SCAN"
XC_EX = "XC_MGGA_X_R2SCAN"


def run_scalar(mol, xc):
    mf = dft.GKS(mol, xc=xc)
    mf = sfx2c1e.sfx2c1e(mf)
    mf.conv_tol = 1e-8
    mf.max_cycle = 100
    t0 = time.time()
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"scalar SCF failed {xc}")
    occ = mf.mo_occ > 0
    gap = float(np.min(mf.mo_energy[~occ]) - np.max(mf.mo_energy[occ]))
    return {"energy_ha": float(mf.e_tot), "gap_ha": gap, "gap_eV": gap * HA_TO_EV,
            "cycles": int(mf.cycles), "time_s": time.time() - t0,
            "init": "sfx2c1e"}


def run_soc_custom(mol, cache, xc, jscan, init_mf, nocc):
    mf = ns["make_jscan_mf"](mol, cache, jscan, nocc, xc=xc)
    mf.mo_coeff = init_mf.mo_coeff.copy()
    mf.mo_occ = init_mf.mo_occ.copy()
    t0 = time.time()
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"SOC custom SCF failed {xc} jscan={jscan}")
    occ = mf.mo_occ > 0
    gap = float(np.min(mf.mo_energy[~occ]) - np.max(mf.mo_energy[occ]))
    return {"energy_ha": float(mf.e_tot), "gap_ha": gap, "gap_eV": gap * HA_TO_EV,
            "cycles": int(mf.cycles), "time_s": time.time() - t0,
            "diagnostics": mf._jscan_last}


def run_standard_soc(mol, xc):
    mf = dft.GKS(mol, xc=xc).x2c1e()
    mf.conv_tol = 1e-8
    mf.max_cycle = 100
    t0 = time.time()
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"standard SOC SCF failed {xc}")
    occ = mf.mo_occ > 0
    gap = float(np.min(mf.mo_energy[~occ]) - np.max(mf.mo_energy[occ]))
    return mf, {"energy_ha": float(mf.e_tot), "gap_ha": gap, "gap_eV": gap * HA_TO_EV,
                "cycles": int(mf.cycles), "time_s": time.time() - t0}


def main():
    out = {"basis": BASIS, "unit": "Bohr", "molecules": {}}
    for name, atom in MOLECULES:
        mol = gto.M(atom=atom, basis=BASIS, unit="Bohr", verbose=0)
        cache = ns["GridCache"](mol)
        r = {"atom_bohr": atom, "nao_spatial": mol.nao, "ngrid": cache.ngrid, "methods": {}}
        # verify bond length in bohr
        coords = mol.atom_coords(unit="Bohr")
        r["bond_bohr"] = float(np.linalg.norm(coords[1] - coords[0]))
        print(name, "bond_bohr", r["bond_bohr"], "nao", mol.nao, "ngrid", cache.ngrid, flush=True)
        lsda = dft.GKS(mol, xc="LDA,VWN").x2c1e()
        lsda.conv_tol = 1e-8
        lsda.kernel()
        nocc = int(np.sum(lsda.mo_occ > 0))
        print(name, "LSDA init", lsda.e_tot, "nocc", nocc, flush=True)
        rec = {}
        rec["scalar_full_r2scan"] = run_scalar(mol, XC_FULL)
        print(name, "scalar full", rec["scalar_full_r2scan"], flush=True)
        rec["soc_full_r2scan"] = run_soc_custom(mol, cache, XC_FULL, False, lsda, nocc)
        print(name, "soc full r2scan", rec["soc_full_r2scan"], flush=True)
        rec["soc_full_jscan"] = run_soc_custom(mol, cache, XC_FULL, True, lsda, nocc)
        print(name, "soc full jscan", rec["soc_full_jscan"], flush=True)
        sf = rec["scalar_full_r2scan"]["gap_eV"]
        rf = rec["soc_full_r2scan"]["gap_eV"]
        jf = rec["soc_full_jscan"]["gap_eV"]
        rec["shift_full_r2scan_eV"] = rf - sf
        rec["shift_full_jscan_eV"] = jf - sf
        rec["shift_diff_full_eV"] = jf - rf
        if name == "HAt":
            # exchange-only: standard GKS for R2SCAN SOC, scalar sfx2c1e, custom JSCAN
            ex_mf, ex_rec = run_standard_soc(mol, XC_EX)
            rec["soc_ex_r2scan"] = ex_rec
            print(name, "soc ex r2scan", ex_rec, flush=True)
            rec["scalar_ex_r2scan"] = run_scalar(mol, XC_EX)
            print(name, "scalar ex", rec["scalar_ex_r2scan"], flush=True)
            rec["soc_ex_jscan"] = run_soc_custom(mol, cache, XC_EX, True, ex_mf, nocc)
            print(name, "soc ex jscan", rec["soc_ex_jscan"], flush=True)
            se = rec["scalar_ex_r2scan"]["gap_eV"]
            re = rec["soc_ex_r2scan"]["gap_eV"]
            je = rec["soc_ex_jscan"]["gap_eV"]
            rec["shift_ex_r2scan_eV"] = re - se
            rec["shift_ex_jscan_eV"] = je - se
            rec["shift_diff_ex_eV"] = je - re
        r["methods"] = rec
        out["molecules"][name] = r
        Path("data/47_geometry_corrected_soc.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(name, "saved; shifts", {k: round(v, 4) for k, v in rec.items() if k.startswith("shift")},
              flush=True)


if __name__ == "__main__":
    main()
