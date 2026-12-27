import json
import runpy
from pathlib import Path

import numpy as np

M69 = runpy.run_path("scripts/69_compare_4c_2c_ao_projector.py")
COMP = ["0", "x", "y", "z"]
MOLECULES = {
    "HI": {
        "sites": ["H", "I"],
        "dirac": "data/dirac_external/HI_4c_ao_projector_orth_x2c_HI_x2c_svpall_uncontracted_nosym.out",
    },
    "HAt": {
        "sites": ["H", "At"],
        "dirac": "data/dirac_external/HAt_4c_ao_projector_orth_x2c_HAt_x2c_svpall_uncontracted_nosym.out",
    },
}


def main():
    pyscf = json.loads(Path("data/72_2c_x2c_ghf_cart_ao_projector_orth_response.json").read_text(encoding="utf-8"))
    lift = json.loads(Path("data/73_dirac_x2c_lift_orth_ao_projector_manifest.json").read_text(encoding="utf-8"))
    out = {
        "program": "DIRAC 4c Dirac-Coulomb HF vs PySCF 2c X2C-GHF orthonormalized AO projector response with X2C picture-change lift",
        "basis": "x2c-SVPAll uncontracted Cartesian",
        "unit": "a.u.",
        "operator_2c": "S_2c^{1/2} D_A S_2c^{1/2} times 2-spin Pauli matrices; equivalent to projector onto orthonormalized AOs of atom A",
        "operator_4c": "X2C picture-change lift O4 = L Sigma^{-1} R^dagger O2 R Sigma^{-1} L^dagger from SVD of U_PICTRM; ITIM=+1 for charge and -1 for spin",
        "molecules": {},
    }
    for name, rec in MOLECULES.items():
        if name not in pyscf.get("molecules", {}) or not Path(rec["dirac"]).exists():
            print("missing", name)
            continue
        labels = [f"{site}_{c}" for site in rec["sites"] for c in COMP]
        ref = np.array(pyscf["molecules"][name]["response"])
        pairs = M69["parse_pairs"](rec["dirac"])
        mat = M69["matrix_from_pairs"](pairs, labels)
        m = M69["metrics"](ref, mat)
        ms = M69["metrics"](ref, 0.5 * (mat + mat.T))
        out["molecules"][name] = {
            "labels": labels,
            "dirac_output": rec["dirac"],
            "pairs_computed": sorted([f"{a}|{b}" for a, b in pairs]),
            "pyscf_2c_matrix": ref.tolist(),
            "pyscf_2c_asymmetry_rel_self": float(
                np.linalg.norm(ref - ref.T) / max(float(np.linalg.norm(ref)), 1e-300)),
            "dirac_matrix": mat.tolist(),
            "dirac_asymmetry_rel_self": m["raw_asymmetry_rel_self"],
            "metrics_raw": m,
            "metrics_sym": ms,
            "pyscf_overlap": pyscf["molecules"][name].get("overlap"),
            "lift_manifest": lift["molecules"][name],
        }
    Path("data/74_compare_4c_2c_ao_projector_orth.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, rec in out["molecules"].items():
        m = rec["metrics_raw"]
        ms = rec["metrics_sym"]
        print(name, "raw rel", m["raw_rel_diff"], "sym rel", ms["sym_rel_diff"],
              "max abs diff", m["raw_max_abs_diff"], "asym", m["raw_asymmetry_rel_self"],
              "charge-spin max", m["charge_spin_cross_max_abs_test"])
        print("  blocks raw", {k: round(v["raw_rel_diff"], 5) for k, v in m["component_blocks_2x2"].items()})
        print("  H block", m["H_site_block_4x4"]["raw_rel_diff"],
              "heavy block", m["heavy_site_block_4x4"]["raw_rel_diff"],
              "heavy diag ratios", m["heavy_diag_charge_ratio_test_over_ref"],
              m["heavy_diag_spin_ratio_test_over_ref"])


if __name__ == "__main__":
    main()
