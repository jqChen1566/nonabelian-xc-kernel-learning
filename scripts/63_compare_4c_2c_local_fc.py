import json
import re
from pathlib import Path

import numpy as np

COMP = ["0", "x", "y", "z"]
MOLECULES = {
    "HI": {"sites": ["H", "I"],
           "raw": "data/dirac_external/HI_4c_local_fc_HI_x2c_svpall_uncontracted.out",
           "skiep": "data/dirac_external/HI_4c_local_fc_skiep_HI_x2c_svpall_uncontracted.out"},
    "HAt": {"sites": ["H", "At"],
            "raw": "data/dirac_external/HAt_4c_local_fc_HAt_x2c_svpall_uncontracted.out"},
}
PAIR_RE = re.compile(r"<<A\(\s*(\d+)\),B\(\s*(\d+)\)>> - linear response function")
VAL_RE = re.compile(r"^\s*0\.00000000 a\.u\.\s+([-+\d.EeDd]+)\s+a\.u\.")


def parse_pairs(path):
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    pairs = {}
    i = 0
    while i < len(lines):
        m = PAIR_RE.search(lines[i])
        if not m:
            i += 1
            continue
        aname = bname = None
        val = None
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


def base_labels(sites):
    return [f"{site}_{c}" for site in sites for c in COMP]


def matrix_from_pairs(pairs, labels):
    n = len(labels)
    mat = np.zeros((n, n))
    for i, ai in enumerate(labels):
        for j, aj in enumerate(labels):
            mat[i, j] = pairs.get((ai, aj), 0.0)
    return mat


def project_ll(pairs, labels):
    n = len(labels)
    mat = np.zeros((n, n))
    for i, ai in enumerate(labels):
        for j, aj in enumerate(labels):
            vals = [
                pairs.get((ai + "_p", aj + "_p"), 0.0),
                pairs.get((ai + "_p", aj + "_m"), 0.0),
                pairs.get((ai + "_m", aj + "_p"), 0.0),
                pairs.get((ai + "_m", aj + "_m"), 0.0),
            ]
            mat[i, j] = 0.25 * sum(vals)
    return mat


def metrics(ref, test):
    ref_norm = float(np.linalg.norm(ref))
    diff = test - ref
    out = {
        "rel_frobenius_diff": float(np.linalg.norm(diff) / max(ref_norm, 1e-300)),
        "max_abs_diff": float(np.max(np.abs(diff))),
        "ref_norm": ref_norm,
        "test_norm": float(np.linalg.norm(test)),
        "ref_asymmetry": float(np.linalg.norm(ref - ref.T) / max(ref_norm, 1e-300)),
        "test_asymmetry": float(np.linalg.norm(test - test.T) / max(ref_norm, 1e-300)),
        "test_asymmetry_abs": float(np.linalg.norm(test - test.T)),
        "test_asymmetry_rel_self": float(np.linalg.norm(test - test.T) / max(np.linalg.norm(test), 1e-300)),
    }
    blocks = {}
    for k, comp in enumerate(COMP):
        idx = [k, 4 + k]
        r = ref[np.ix_(idx, idx)]
        t = test[np.ix_(idx, idx)]
        denom = max(np.linalg.norm(r), 1e-300)
        asym_denom = max(abs(t[0, 1]), abs(t[1, 0]), 1e-300)
        blocks[comp] = {
            "ref_norm": float(np.linalg.norm(r)),
            "rel_diff": float(np.linalg.norm(t - r) / denom),
            "max_abs_diff": float(np.max(np.abs(t - r))),
            "test_cross_asymmetry_rel": float(abs(t[0, 1] - t[1, 0]) / asym_denom),
        }
    out["component_blocks_2x2"] = blocks
    na = [1, 2, 5, 6]
    ab = [0, 3, 4, 7]
    out["na_block_norm_fraction_ref"] = float(np.linalg.norm(ref[np.ix_(na, na)]) / max(ref_norm, 1e-300))
    out["na_block_rel_diff"] = float(
        np.linalg.norm(test[np.ix_(na, na)] - ref[np.ix_(na, na)])
        / max(np.linalg.norm(ref[np.ix_(na, na)]), 1e-300)
    )
    out["na_block_norm_fraction_test"] = float(np.linalg.norm(test[np.ix_(na, na)]) / max(np.linalg.norm(test), 1e-300))
    out["abelian_block_norm_fraction_ref"] = float(np.linalg.norm(ref[np.ix_(ab, ab)]) / max(ref_norm, 1e-300))
    return out


def main():
    pyscf = json.loads(Path("data/61_2c_x2c_ghf_local_fc_response.json").read_text(encoding="utf-8"))
    out = {"program": "DIRAC 4c Dirac-Coulomb HF vs PySCF 2c X2C-GHF local FC response",
           "basis": "x2c-SVPall uncontracted", "unit": "a.u.", "fc_factor": float(4 * np.pi * 2 / 3),
           "molecules": {}}
    for name, rec in MOLECULES.items():
        sites = rec["sites"]
        labels = base_labels(sites)
        ref = np.array(pyscf["molecules"][name]["response_fc_scaled"])
        raw_pairs = parse_pairs(rec["raw"])
        raw_mat = matrix_from_pairs(raw_pairs, labels)
        entry = {
            "labels": labels,
            "dirac_raw_output": rec["raw"],
            "pairs_computed_raw": sorted([f"{a}|{b}" for a, b in raw_pairs]),
            "dirac_raw_matrix": raw_mat.tolist(),
            "pyscf_2c_fc_scaled": ref.tolist(),
            "raw_4c_vs_2c": metrics(ref, raw_mat),
        }
        if "skiep" in rec:
            sk_pairs = parse_pairs(rec["skiep"])
            sk_mat = matrix_from_pairs(sk_pairs, labels)
            entry["dirac_skiep_matrix"] = sk_mat.tolist()
            entry["skiep_4c_vs_2c"] = metrics(ref, sk_mat)
        ll_path = Path(f"data/dirac_external/{name}_4c_local_llproj_{name}_x2c_svpall_uncontracted.out")
        if ll_path.exists():
            ll_pairs = parse_pairs(ll_path)
            ll_mat = project_ll(ll_pairs, labels)
            entry["llproj_output"] = str(ll_path)
            entry["dirac_llproj_pairs"] = sorted([f"{a}|{b}" for a, b in ll_pairs])
            entry["dirac_llproj_matrix"] = ll_mat.tolist()
            entry["llproj_4c_vs_2c"] = metrics(ref, ll_mat)
        out["molecules"][name] = entry
    Path("data/63_compare_4c_2c_local_fc.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for name, entry in out["molecules"].items():
        print(name, "raw", entry["raw_4c_vs_2c"]["rel_frobenius_diff"],
              "raw asym", entry["raw_4c_vs_2c"]["test_asymmetry"])
        if "skiep_4c_vs_2c" in entry:
            print(name, "skiep", entry["skiep_4c_vs_2c"]["rel_frobenius_diff"],
                  "skiep asym", entry["skiep_4c_vs_2c"]["test_asymmetry"])
        if "llproj_4c_vs_2c" in entry:
            m = entry["llproj_4c_vs_2c"]
            print(name, "llproj", m["rel_frobenius_diff"], "asym", m["test_asymmetry"],
                  "blocks", {k: round(v["rel_diff"], 5) for k, v in m["component_blocks_2x2"].items()})


if __name__ == "__main__":
    main()
