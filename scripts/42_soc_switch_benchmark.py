import json
import time
from pathlib import Path

import numpy as np
from pyscf import dft, gto
from pyscf.x2c import sfx2c1e

BASIS = "x2c-svpall"
UNIT = "Bohr"
HA_TO_EV = 27.211386245988
MOLECULES = {"HI": "H 0 0 0; I 0 0 3.0", "HAt": "H 0 0 0; At 0 0 3.2"}
XC = {"full_r2scan": "R2SCAN", "exchange_only_r2scan": "XC_MGGA_X_R2SCAN"}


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
    h = mf.get_hcore()
    nao = mol.nao
    block_diff = float(np.linalg.norm(h[:nao, :nao] - h[nao:, nao:]))
    offdiag = float(np.linalg.norm(h[:nao, nao:]))
    return {"energy_ha": float(mf.e_tot), "gap_ha": gap, "gap_eV": gap * HA_TO_EV,
            "cycles": int(mf.cycles), "time_s": float(time.time() - t0),
            "hcore_block_diff": block_diff, "hcore_soc_block_norm": offdiag}


def main():
    soc_path = Path("data/37_jscan_energy_potential.json")
    soc = json.loads(soc_path.read_text(encoding="utf-8"))
    ex_path = Path("data/41_hAt_exchange_only.json")
    ex = json.loads(ex_path.read_text(encoding="utf-8"))
    out = {"unit": UNIT, "soc_reference": {}, "molecules": {}}
    for name, atom in MOLECULES.items():
        mol = gto.M(atom=atom, basis=BASIS, unit=UNIT, verbose=0)
        rec = {}
        for key, xc in XC.items():
            rec[key] = run_scalar(mol, xc)
            print(name, key, rec[key], flush=True)
        r_full = rec["full_r2scan"]["gap_eV"]
        r_ex = rec["exchange_only_r2scan"]["gap_eV"]
        j_full = soc["molecules"][name]["jscan"]["gap_ha"] * HA_TO_EV
        ref_full = soc["molecules"][name]["r2scan"]["gap_ha"] * HA_TO_EV
        rec["soc_full_gap_r2scan_eV"] = ref_full
        rec["soc_full_gap_jscan_eV"] = j_full
        rec["soc_shift_full_r2scan_eV"] = ref_full - r_full
        rec["soc_shift_full_jscan_eV"] = j_full - r_full
        rec["soc_shift_diff_full_eV"] = rec["soc_shift_full_jscan_eV"] - rec["soc_shift_full_r2scan_eV"]
        if name == "HAt":
            j_ex = ex["jscan"]["gap_eV"]
            r_ex_soc = ex["r2scan"]["gap_eV"]
            rec["soc_exchange_only_gap_r2scan_eV"] = r_ex_soc
            rec["soc_exchange_only_gap_jscan_eV"] = j_ex
            rec["soc_shift_exchange_only_r2scan_eV"] = r_ex_soc - r_ex
            rec["soc_shift_exchange_only_jscan_eV"] = j_ex - r_ex
            rec["soc_shift_diff_exchange_only_eV"] = j_ex - r_ex_soc
        out["molecules"][name] = rec
        Path("data/42_soc_switch_benchmark.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved data/42_soc_switch_benchmark.json")


if __name__ == "__main__":
    main()
