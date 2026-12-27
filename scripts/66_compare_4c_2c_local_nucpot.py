import json
import re
from pathlib import Path

import numpy as np

COMP = ["0", "x", "y", "z"]
MOLECULES = {
    "HI": {
        "sites": ["H", "I"],
        "dirac": "data/dirac_external/HI_4c_local_nucpot_HI_x2c_svpall_uncontracted_nosym.out",
    },
    "HAt": {
        "sites": ["H", "At"],
        "dirac": "data/dirac_external/HAt_4c_local_nucpot_HAt_x2c_svpall_uncontracted_nosym.out",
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
        asym_denom = max(abs(t[0, 1]), abs(t[1, 0]), 1e-300)
        blocks[comp] = {
            "ref_matrix": r.tolist(),
            "test_matrix": t.tolist(),
            "test_cross_asymmetry_rel": float(abs(t[0, 1] - t[1, 0]) / asym_denom),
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
    return out


def main():
    pyscf = json.loads(Path("data/65_2c_x2c_ghf_local_nucpot_response.json").read_text(encoding="utf-8"))
    out = {
        "program": "DIRAC 4c Dirac-Coulomb HF vs PySCF 2c X2C-GHF local 1/r response",
        "basis": "x2c-SVPAll uncontracted",
        "unit": "a.u.",
        "dirac_symmetry": "C1 with explicit no-symmetry molecule card",
        "molecules": {},
    }
    for name, rec in MOLECULES.items():
        if not Path(rec["dirac"]).exists():
            print("missing", rec["dirac"])
            continue
        labels = [f"{site}_{c}" for site in rec["sites"] for c in COMP]
        ref = np.array(pyscf["molecules"][name]["response"])
        pairs = parse_pairs(rec["dirac"])
        mat = matrix_from_pairs(pairs, labels)
        out["molecules"][name] = {
            "labels": labels,
            "dirac_output": rec["dirac"],
            "pairs_computed": sorted([f"{a}|{b}" for a, b in pairs]),
            "dirac_matrix": mat.tolist(),
            "pyscf_2c_matrix": ref.tolist(),
            "pyscf_2c_asymmetry_rel_self": float(
                np.linalg.norm(ref - ref.T) / max(float(np.linalg.norm(ref)), 1e-300)
            ),
            "metrics_raw_test": metrics(ref, mat),
            "metrics_sym_test": metrics(ref, 0.5 * (mat + mat.T)),
        }
    Path("data/66_compare_4c_2c_local_nucpot.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for name, rec in out["molecules"].items():
        m = rec["metrics_raw_test"]
        ms = rec["metrics_sym_test"]
        print(name, "raw rel", m["raw_rel_diff"], "sym rel", ms["sym_rel_diff"],
              "asym rel", m["raw_asymmetry_rel_self"])
        print(name, "blocks raw", {k: round(v["raw_rel_diff"], 5) for k, v in m["component_blocks_2x2"].items()},
              "sym", {k: round(v["sym_rel_diff"], 5) for k, v in ms["component_blocks_2x2"].items()})
        print(name, "H block rel", m["H_site_block_4x4"]["raw_rel_diff"])


if __name__ == "__main__":
    main()
