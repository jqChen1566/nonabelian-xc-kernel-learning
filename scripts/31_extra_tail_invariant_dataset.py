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
    z18 = np.load("data/18_tail_extra_dataset.npz", allow_pickle=True)
    z26 = np.load("data/26_gauge_invariant_frame_dataset.npz")
    meta18 = json.loads(Path("data/18_tail_extra_dataset.json").read_text(encoding="utf-8"))
    # 复现既有配置检查
    for cid in [0, 191]:
        c = meta18["configs"][cid]
        Xr, orient, Yfin, rec, gap1 = evaluate_record(c["lam"], c["U"], c["onsite_vals"], c["name"], cid)
        Xold = z18["X"][cid * 36:(cid + 1) * 36]
        Yold = z26["Y_final"].reshape(210, 6, 6, 32)[cid]
        print("reproduce cid", cid, "X diff", np.linalg.norm(Xr - Xold),
              "orient diff", np.linalg.norm(orient - z26["features"][cid:cid + 1, :, :, [0, 1, 6, 7]].reshape(288)),
              "Y diff", np.linalg.norm(Yfin - Yold), "gap1", gap1)
    rng = np.random.default_rng(20261232)
    specs = []
    for k in range(30):
        lam = float(rng.uniform(0.15, 0.23))
        U = float(rng.uniform(1.30, 1.70))
        mode = k % 3
        if mode == 0:
            vals = [0.0, 0.0, 0.0, 0.0]
        elif mode == 1:
            vals = rng.uniform(-0.10, 0.10, 4).tolist()
        else:
            amp = float(rng.uniform(0.15, 0.35))
            vals = [0.0, 0.0, amp, 0.0] if k % 2 == 0 else [0.0, amp, 0.0, 0.0]
        specs.append((f"x_nd{k:02d}", lam, U, vals))
    for k in range(15):
        lam = float(rng.uniform(0.14, 0.23))
        U = float(rng.uniform(2.15, 2.95))
        if k % 3 == 0:
            amp = float(rng.uniform(0.55, 0.85))
            vals = [amp, 0.0, 0.0, 0.0]
        elif k % 3 == 1:
            amp = float(rng.uniform(0.55, 0.85))
            vals = [0.0, 0.0, 0.0, amp]
        else:
            vals = rng.uniform(-0.45, 0.45, 4).tolist()
        specs.append((f"x_strong{k:02d}", lam, U, vals))
    for k in range(15):
        lam = float(rng.uniform(0.14, 0.42))
        U = float(rng.uniform(1.45, 2.85))
        if k % 2 == 0:
            vals = rng.uniform(-0.40, 0.40, 4).tolist()
        else:
            amp = float(rng.uniform(0.45, 0.75))
            vals = [amp if i == k % 4 else 0.0 for i in range(4)]
        specs.append((f"x_mix{k:02d}", lam, U, vals))
    X_list, or_list, Y_list, recs, gaps = [], [], [], [], []
    for i, (name, lam, U, vals) in enumerate(specs):
        cid = 210 + i
        Xr, orient, Yfin, rec, gap1 = evaluate_record(lam, U, vals, name, cid)
        X_list.append(Xr)
        or_list.append(orient)
        Y_list.append(Yfin)
        recs.append(rec)
        gaps.append(gap1)
        if i % 10 == 0:
            print("new", i, cid, name, "lam/U", round(lam, 3), round(U, 3),
                  "pair_gap", round(rec["pair_gap"], 5), "gap1", round(gap1, 4))
    X = np.array(X_list)
    orient = np.array(or_list)
    Y = np.array(Y_list)
    pair_gaps = [r["pair_gap"] for r in recs]
    print("saved new", X.shape, orient.shape, Y.shape, "gap1 min", min(gaps),
          "pair gap min/max", min(pair_gaps), max(pair_gaps),
          "count pair_gap<0.002", int(sum(g < 0.002 for g in pair_gaps)))
    np.savez("data/31_extra_tail_dataset.npz", X=X, orient=orient,
             Y_final=Y.reshape(len(recs), 36, 32), configs=np.array(recs, dtype=object))
    Path("data/31_extra_tail_dataset.json").write_text(
        json.dumps({"configs": recs, "gap1_min": min(gaps),
                    "pair_gap_min": min(pair_gaps), "pair_gap_max": max(pair_gaps)},
                   ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
