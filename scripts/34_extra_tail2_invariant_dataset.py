import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frame_core import (canonicalize_full, invariant_target_and_orient,
                        orientation_channels, scalar_block_features, site_blocks)
from ring4_core import I2, build_ring


def scalar_onsite(vals):
    return [float(v) * I2 for v in vals]


def evaluate_record(lam, U, vals, name, cid):
    onsite = None if all(v == 0.0 for v in vals) else scalar_onsite(vals)
    d = build_ring(lam=lam, U=U, onsite=onsite)
    chi, F, labels_i, pp_i, pairs_can = canonicalize_full(d)
    H, K = orientation_channels(site_blocks(pairs_can), d["h0"])
    orient, Yfin, gap1 = invariant_target_and_orient(H, K, chi, labels_i, pp_i)
    Xrows, occ = scalar_block_features(pairs_can, d["h0"], lam, U, vals)
    rec = {"id": cid, "name": name, "lam": float(lam), "U": float(U),
           "onsite_vals": [float(v) for v in vals], "occupancies": occ,
           "pair_gap": float(abs(occ[0] - occ[1])), "f_xc_norm": float(np.linalg.norm(F))}
    return Xrows, orient, Yfin, rec, gap1


def main():
    rng = np.random.default_rng(20261233)
    specs = []
    for k in range(12):
        lam = float(rng.uniform(0.13, 0.22))
        U = float(rng.uniform(2.0, 2.70))
        amp = float(rng.uniform(0.25, 0.42))
        vals = [amp, -amp, amp, -amp] if k % 2 == 0 else [-amp, amp, -amp, amp]
        specs.append((f"y_alt{k:02d}", lam, U, vals))
    for k in range(6):
        lam = float(rng.uniform(0.16, 0.24))
        U = float(rng.uniform(1.30, 1.60))
        vals = [0.0, 0.0, 0.0, 0.0] if k % 2 == 0 else rng.uniform(-0.08, 0.08, 4).tolist()
        specs.append((f"y_nd{k:02d}", lam, U, vals))
    for k in range(6):
        lam = float(rng.uniform(0.13, 0.20))
        U = float(rng.uniform(2.40, 2.85))
        amp = float(rng.uniform(0.65, 0.85))
        vals = [0.0, 0.0, amp, 0.0] if k % 2 == 0 else [amp, 0.0, 0.0, 0.0]
        specs.append((f"y_strong{k:02d}", lam, U, vals))
    X_list, or_list, Y_list, recs, gaps = [], [], [], [], []
    for i, (name, lam, U, vals) in enumerate(specs):
        cid = 270 + i
        Xr, orient, Yfin, rec, gap1 = evaluate_record(lam, U, vals, name, cid)
        X_list.append(Xr); or_list.append(orient); Y_list.append(Yfin)
        recs.append(rec); gaps.append(gap1)
        if i % 8 == 0:
            print("new", i, cid, name, "pair_gap", round(rec["pair_gap"], 5), "gap1", round(gap1, 4))
    X = np.array(X_list); orient = np.array(or_list); Y = np.array(Y_list)
    pair_gaps = [r["pair_gap"] for r in recs]
    print("saved", X.shape, orient.shape, Y.shape, "gap1 min", min(gaps),
          "pair gap", min(pair_gaps), max(pair_gaps),
          "count<0.002", int(sum(g < 0.002 for g in pair_gaps)))
    np.savez("data/34_extra_tail2_dataset.npz", X=X, orient=orient,
             Y_final=Y.reshape(len(recs), 36, 32))
    Path("data/34_extra_tail2_dataset.json").write_text(
        json.dumps({"configs": recs, "gap1_min": min(gaps),
                    "pair_gap_min": min(pair_gaps), "pair_gap_max": max(pair_gaps)},
                   ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
