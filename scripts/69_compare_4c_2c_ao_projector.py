import json
import re
from pathlib import Path

import numpy as np

COMP = ["0", "x", "y", "z"]
MOLECULES = {
    "HI": {
        "sites": ["H", "I"],
        "variants": {
            "full_LL_SS": "data/dirac_external/HI_4c_ao_projector_HI_x2c_svpall_uncontracted_nosym.out",
            "large_only": "data/dirac_external/HI_4c_ao_projector_large_HI_x2c_svpall_uncontracted_nosym.out",
            "x2c_lift": "data/dirac_external/HI_4c_ao_projector_x2c_HI_x2c_svpall_uncontracted_nosym.out",
        },
    },
    "HAt": {
        "sites": ["H", "At"],
        "variants": {
            "full_LL_SS": "data/dirac_external/HAt_4c_ao_projector_HAt_x2c_svpall_uncontracted_nosym.out",
            "large_only": "data/dirac_external/HAt_4c_ao_projector_large_HAt_x2c_svpall_uncontracted_nosym.out",
            "x2c_lift": "data/dirac_external/HAt_4c_ao_projector_x2c_HAt_x2c_svpall_uncontracted_nosym.out",
        },
    },
}
PAIR_RE = re.compile(r"<<A\(\s*(\d+)\),B\(\s*(\d+)\)>> - linear response function")
VAL_RE = re.compile(r"^\s*0\.00000000 a\.u\.\s+([-+\d.EeDd]+)\s+a\.u\.")


def parse_pairs(path):
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    pairs = {}
    i = 0
    while i < len(lines):
        if not PAIR_RE.search(lines[i]):
            i += 1
            continue
        aname = bname = val = None
        j = i + 1
        while j < len(lines) and not PAIR_RE.search(lines[j]):
            line = lines[j]
            if "   A - " in line and aname is None:
                aname = line.split("   A - ", 1)[1].split()[0]
            if "   B - " in line and bname is None:
                bname = line.split("   B - ", 1)[1].split()[0]
            vm = VAL_RE.match(line)
            if vm and val is None:
                val = float(vm.group(1))
            if val is not None and aname is not None and bname is not None:
                break
            j += 1
        if val is None or aname is None or bname is None:
            raise RuntimeError(f"incomplete pair at line {i + 1} in {path}")
        pairs[(aname, bname)] = val
        i = j + 1
    return pairs


def matrix_from_pairs(pairs, labels):
    mat = np.zeros((len(labels), len(labels)))
    for i, ai in enumerate(labels):
        for j, aj in enumerate(labels):
            mat[i, j] = pairs.get((ai, aj), 0.0)
    return mat


def metrics(ref, test):
    ref_norm = max(float(np.linalg.norm(ref)), 1e-300)
    sym_test = 0.5 * (test + test.T)
    out = {
        "ref_norm": ref_norm,
        "test_norm": float(np.linalg.norm(test)),
        "raw_rel_diff": float(np.linalg.norm(test - ref) / ref_norm),
        "sym_rel_diff": float(np.linalg.norm(sym_test - ref) / ref_norm),
        "raw_max_abs_diff": float(np.max(np.abs(test - ref))),
        "sym_max_abs_diff": float(np.max(np.abs(sym_test - ref))),
        "raw_asymmetry_abs": float(np.linalg.norm(test - test.T)),
        "raw_asymmetry_rel_self": float(
            np.linalg.norm(test - test.T) / max(float(np.linalg.norm(test)), 1e-300)
        ),
    }
    blocks = {}
    for k, comp in enumerate(COMP):
        idx = [k, 4 + k]
        r = ref[np.ix_(idx, idx)]
        t = test[np.ix_(idx, idx)]
        ts = sym_test[np.ix_(idx, idx)]
        blocks[comp] = {
            "ref_matrix": r.tolist(),
            "test_matrix": t.tolist(),
            "raw_rel_diff": float(np.linalg.norm(t - r) / np.linalg.norm(r)),
            "sym_rel_diff": float(np.linalg.norm(ts - r) / np.linalg.norm(r)),
            "raw_max_abs_diff": float(np.max(np.abs(t - r))),
            "sym_max_abs_diff": float(np.max(np.abs(ts - r))),
        }
    out["component_blocks_2x2"] = blocks
    h_idx = [0, 1, 2, 3]
    r = ref[np.ix_(h_idx, h_idx)]
    t = test[np.ix_(h_idx, h_idx)]
    out["H_site_block_4x4"] = {
        "ref_matrix": r.tolist(),
        "test_matrix": t.tolist(),
        "raw_rel_diff": float(np.linalg.norm(t - r) / np.linalg.norm(r)),
        "sym_rel_diff": float(np.linalg.norm(0.5 * (t + t.T) - r) / np.linalg.norm(r)),
        "raw_max_abs_diff": float(np.max(np.abs(t - r))),
    }
    heavy_idx = [4, 5, 6, 7]
    r = ref[np.ix_(heavy_idx, heavy_idx)]
    t = test[np.ix_(heavy_idx, heavy_idx)]
    out["heavy_site_block_4x4"] = {
        "ref_matrix": r.tolist(),
        "test_matrix": t.tolist(),
        "raw_rel_diff": float(np.linalg.norm(t - r) / np.linalg.norm(r)),
        "sym_rel_diff": float(np.linalg.norm(0.5 * (t + t.T) - r) / np.linalg.norm(r)),
        "raw_max_abs_diff": float(np.max(np.abs(t - r))),
    }
    na = [1, 2, 5, 6]
    ab = [0, 3, 4, 7]
    out["na_block_norm_fraction_ref"] = float(
        np.linalg.norm(ref[np.ix_(na, na)]) / ref_norm
    )
    out["na_block_sym_rel_diff"] = float(
        np.linalg.norm(sym_test[np.ix_(na, na)] - ref[np.ix_(na, na)])
        / max(np.linalg.norm(ref[np.ix_(na, na)]), 1e-300)
    )
    out["abelian_block_norm_fraction_ref"] = float(
        np.linalg.norm(ref[np.ix_(ab, ab)]) / ref_norm
    )
    out["charge_spin_cross_max_abs_test"] = float(max(
        np.max(np.abs(test[np.ix_([0, 4], [1, 2, 3, 5, 6, 7])])),
        np.max(np.abs(test[np.ix_([1, 2, 3, 5, 6, 7], [0, 4])])),
    ))
    out["charge_spin_cross_max_abs_ref"] = float(max(
        np.max(np.abs(ref[np.ix_([0, 4], [1, 2, 3, 5, 6, 7])])),
        np.max(np.abs(ref[np.ix_([1, 2, 3, 5, 6, 7], [0, 4])])),
    ))
    heavy_charge_ratio = float(test[4, 4] / ref[4, 4])
    heavy_spin_ratio = float(np.mean([
        test[5, 5] / ref[5, 5],
        test[6, 6] / ref[6, 6],
        test[7, 7] / ref[7, 7],
    ]))
    out["heavy_diag_charge_ratio_test_over_ref"] = heavy_charge_ratio
    out["heavy_diag_spin_ratio_test_over_ref"] = heavy_spin_ratio
    return out


def main():
    pyscf = json.loads(Path("data/67_2c_x2c_ghf_cart_ao_projector_response.json").read_text(encoding="utf-8"))
    out = {
        "program": "DIRAC 4c Dirac-Coulomb HF vs PySCF 2c X2C-GHF AO projector P_A response",
        "basis": "x2c-SVPAll uncontracted Cartesian",
        "unit": "a.u.",
        "dirac_symmetry": "C1 with explicit no-symmetry molecule card",
        "operator_4c_full": "P_A=diag(w_A) on both large and small spatial AO shells centered at atom A; quaternion slots 1,2,3,4 for 0,z,y,x with time-reversal labels T+,T-,T-,T-",
        "operator_4c_large_only": "P_A=diag(w_A) on large spatial AO shells only",
        "operator_4c_x2c_lift": "X2C picture-change lift via SVD of U_PICTRM from DIRAC X2COLD BSSMAT, exact on retained U range",
        "molecules": {},
    }
    for name, rec in MOLECULES.items():
        labels = [f"{site}_{c}" for site in rec["sites"] for c in COMP]
        ref = np.array(pyscf["molecules"][name]["response"])
        mol = {"labels": labels,
               "pyscf_2c_matrix": ref.tolist(),
               "pyscf_2c_asymmetry_rel_self": float(
                   np.linalg.norm(ref - ref.T) / max(float(np.linalg.norm(ref)), 1e-300)),
               "variants": {}}
        for variant, path in rec["variants"].items():
            if not Path(path).exists():
                print("missing", name, variant, path)
                continue
            pairs = parse_pairs(path)
            mat = matrix_from_pairs(pairs, labels)
            mol["variants"][variant] = {
                "dirac_output": path,
                "pairs_computed": sorted([f"{a}|{b}" for a, b in pairs]),
                "dirac_matrix": mat.tolist(),
                "metrics_raw_test": metrics(ref, mat),
                "metrics_sym_test": metrics(ref, 0.5 * (mat + mat.T)),
            }
        out["molecules"][name] = mol
    Path("data/69_compare_4c_2c_ao_projector.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for name, mol in out["molecules"].items():
        for variant, v in mol["variants"].items():
            m = v["metrics_raw_test"]
            ms = v["metrics_sym_test"]
            print(name, variant, "raw rel", round(m["raw_rel_diff"], 6), "sym rel", round(ms["sym_rel_diff"], 6),
                  "asym", f"{m['raw_asymmetry_rel_self']:.2e}",
                  "charge-spin", m["charge_spin_cross_max_abs_test"])
            print("  blocks raw", {k: round(x["raw_rel_diff"], 5) for k, x in m["component_blocks_2x2"].items()})
            print("  H block", round(m["H_site_block_4x4"]["raw_rel_diff"], 6),
                  "heavy block", round(m["heavy_site_block_4x4"]["raw_rel_diff"], 6),
                  "heavy diag ratio charge/spin",
                  round(m["heavy_diag_charge_ratio_test_over_ref"], 5),
                  round(m["heavy_diag_spin_ratio_test_over_ref"], 5))


if __name__ == "__main__":
    main()
