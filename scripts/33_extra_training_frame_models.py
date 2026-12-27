import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

UNORDERED = [(a, b) for a in range(6) for b in range(a, 6)]
PAIR_ENDPOINTS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
OFF_IDX = np.array([0, 2, 5, 7, 8, 10, 13, 15, 16, 17, 20, 21, 26, 27, 30, 31])


def crit_features(c):
    on = np.array(c["onsite_vals"])
    occ = np.array(c["occupancies"])
    return np.concatenate([[c["lam"], c["U"]], on, [on.mean(), on.std(), on.min(), on.max()],
                           occ, [abs(occ[0] - occ[1]), abs(occ[1] - occ[2]), abs(occ[2] - occ[3])]])


def load_all():
    z18 = np.load("data/18_tail_extra_dataset.npz", allow_pickle=True)
    z26 = np.load("data/26_gauge_invariant_frame_dataset.npz")
    z31 = np.load("data/31_extra_tail_dataset.npz", allow_pickle=True)
    z34 = np.load("data/34_extra_tail2_dataset.npz", allow_pickle=True)
    meta18 = json.loads(Path("data/18_tail_extra_dataset.json").read_text(encoding="utf-8"))
    meta31 = json.loads(Path("data/31_extra_tail_dataset.json").read_text(encoding="utf-8"))
    meta34 = json.loads(Path("data/34_extra_tail2_dataset.json").read_text(encoding="utf-8"))
    n18 = len(meta18["configs"])
    n31 = len(meta31["configs"])
    n34 = len(meta34["configs"])
    n = n18 + n31 + n34
    configs = list(meta18["configs"]) + list(meta31["configs"]) + list(meta34["configs"])
    X103 = np.vstack([z18["X"], z31["X"].reshape(n31 * 36, 103), z34["X"].reshape(n34 * 36, 103)])
    orient = np.vstack([z26["features"][:, :, :, [0, 1, 6, 7]].reshape(n18, 288),
                        z31["orient"].reshape(n31, 288), z34["orient"].reshape(n34, 288)])
    Y = np.vstack([z26["Y_final"].reshape(n18, 6, 6, 32),
                   z31["Y_final"].reshape(n31, 6, 6, 32),
                   z34["Y_final"].reshape(n34, 6, 6, 32)])
    crit = np.array([crit_features(c) for c in configs])
    off_rows, off_y, off_cid = [], [], []
    diag_rows, diag_y, diag_cid = [], [], []
    rel_cache = {}
    for a, b in UNORDERED:
        pa, pb = set(PAIR_ENDPOINTS[a]), set(PAIR_ENDPOINTS[b])
        rel_cache[(a, b)] = [1.0 if a == b else 0.0, 1.0 if len(pa & pb) == 1 else 0.0,
                             1.0 if len(pa & pb) == 0 else 0.0]
    for cid in range(n):
        Xc = X103[cid * 36:(cid + 1) * 36].reshape(6, 6, 103)
        for a, b in UNORDERED:
            feat = np.concatenate([orient[cid], crit[cid], Xc[a, b], rel_cache[(a, b)]])
            block = Y[cid, a, b]
            if a == b:
                E = block[:16].reshape(4, 4)
                O = block[16:].reshape(4, 4)
                y = np.concatenate([[E[0, 0], E[0, 2], E[1, 1], E[2, 2], E[3, 3]],
                                    [O[0, 0], O[1, 1], O[2, 2], O[2, 3], O[3, 3]]])
                diag_rows.append(feat)
                diag_y.append(y)
                diag_cid.append(cid)
            else:
                off_rows.append(feat)
                off_y.append(block[OFF_IDX])
                off_cid.append(cid)
    return n, n18, configs, Y, (np.array(off_rows), np.array(off_y), np.array(off_cid)), \
        (np.array(diag_rows), np.array(diag_y), np.array(diag_cid))


def assemble(Di, Of, n):
    Di = Di.reshape(n, 6, 10)
    Of = Of.reshape(n, 15, 16)
    blocks = np.zeros((n, 6, 6, 32))
    for i in range(6):
        v = Di[:, i]
        E = np.zeros((n, 4, 4))
        E[:, 0, 0] = v[:, 0]
        E[:, 0, 2] = v[:, 1]
        E[:, 2, 0] = v[:, 1]
        E[:, 1, 1] = v[:, 2]
        E[:, 2, 2] = v[:, 3]
        E[:, 3, 3] = v[:, 4]
        O = np.zeros((n, 4, 4))
        O[:, 0, 0] = v[:, 5]
        O[:, 1, 1] = v[:, 6]
        O[:, 2, 2] = v[:, 7]
        O[:, 2, 3] = v[:, 8]
        O[:, 3, 2] = v[:, 8]
        O[:, 3, 3] = v[:, 9]
        blocks[:, i, i] = np.concatenate([E.reshape(n, 16), O.reshape(n, 16)], axis=1)
    off_pairs = [(a, b) for a in range(6) for b in range(a + 1, 6)]
    for i, (a, b) in enumerate(off_pairs):
        v = Of[:, i]
        full = np.zeros((n, 32))
        full[:, OFF_IDX] = v
        E = full[:, :16].reshape(n, 4, 4)
        O = full[:, 16:].reshape(n, 4, 4)
        blocks[:, a, b] = full
        blocks[:, b, a] = np.concatenate([E.transpose(0, 2, 1).reshape(n, 16),
                                          O.transpose(0, 2, 1).reshape(n, 16)], axis=1)
    return blocks


def errors(blocks, Y, ids):
    return np.array([np.linalg.norm(blocks[i] - Y[c]) / np.linalg.norm(Y[c]) for i, c in enumerate(ids)])


def summarize(e):
    return {"mean": float(e.mean()), "max": float(e.max()),
            "count_le_0p2": int((e <= 0.2).sum()), "median": float(np.median(e)),
            "per_config": [float(x) for x in e]}


def main():
    n, n18, configs, Y, off, diag = load_all()
    Xov, yov, cid_o = off
    Xdg, ydg, cid_d = diag
    old_test = np.array([c for c in range(n18) if c % 6 == 5])
    old_val = np.array([c for c in range(n18) if c % 6 == 2])
    old_train = np.array([c for c in range(n18) if c not in set(old_test) and c not in set(old_val)])
    train_ids = np.concatenate([old_train, np.arange(n18, n)])
    val_ids = old_val
    test_ids = old_test
    print("n", n, "train/val/test", len(train_ids), len(val_ids), len(test_ids))
    z18 = np.load("data/18_tail_extra_dataset.npz", allow_pickle=True)
    chi, chi_ks, f_H, Fmat = z18["chi_exact"], z18["chi_ks"], z18["f_H"], z18["F"]
    diag_b, zero_b = [], []
    for cid in test_ids:
        invk = np.linalg.inv(chi_ks[cid])
        Fd = np.diag(np.diag(Fmat[cid]))
        p = np.linalg.inv(invk - f_H[cid] - Fd)
        diag_b.append(np.linalg.norm(p - chi[cid]) / np.linalg.norm(chi[cid]))
        p0 = np.linalg.inv(invk - f_H[cid])
        zero_b.append(np.linalg.norm(p0 - chi[cid]) / np.linalg.norm(chi[cid]))
    res = {"n_configs": n, "n_train": len(train_ids), "n_val": len(val_ids),
           "n_test": len(test_ids), "train_ids": train_ids.tolist(),
           "test_ids": test_ids.tolist(),
           "baseline": {"diag_mean": float(np.mean(diag_b)), "diag_max": float(np.max(diag_b)),
                        "zero_mean": float(np.mean(zero_b))}}
    print("baseline diag", res["baseline"]["diag_mean"], res["baseline"]["diag_max"],
          "zero", res["baseline"]["zero_mean"])
    preds = {}
    for name, kw in [("et", dict(n_estimators=300, min_samples_leaf=2)),
                     ("et_leaf1", dict(n_estimators=400, min_samples_leaf=1))]:
        po, pd = {}, {}
        for kind, X, y, cids, store in [("off", Xov, yov, cid_o, po), ("diag", Xdg, ydg, cid_d, pd)]:
            tr, va, te = np.isin(cids, train_ids), np.isin(cids, val_ids), np.isin(cids, test_ids)
            est = ExtraTreesRegressor(n_jobs=-1, random_state=0, **kw)
            est.fit(X[tr], y[tr])
            store["train"] = est.predict(X[tr])
            store["val"] = est.predict(X[va])
            store["test"] = est.predict(X[te])
        preds[name] = (po, pd)
        res[name] = {}
        for split, ids in [("train", train_ids), ("val", val_ids), ("test", test_ids)]:
            blocks_pred = assemble(pd[split], po[split], len(ids))
            e = errors(blocks_pred, Y[ids], np.arange(len(ids)))
            res[name][split] = summarize(e)
            print(name, split, round(e.mean(), 4), round(e.max(), 4), int((e <= 0.2).sum()))
    res["et_avg"] = {}
    for split, ids in [("train", train_ids), ("val", val_ids), ("test", test_ids)]:
        po_avg = 0.5 * (preds["et"][0][split] + preds["et_leaf1"][0][split])
        pd_avg = 0.5 * (preds["et"][1][split] + preds["et_leaf1"][1][split])
        blocks_pred = assemble(pd_avg, po_avg, len(ids))
        e = errors(blocks_pred, Y[ids], np.arange(len(ids)))
        res["et_avg"][split] = summarize(e)
        print("et_avg", split, round(e.mean(), 4), round(e.max(), 4), int((e <= 0.2).sum()))
    top = np.argsort(-np.array(res["et_leaf1"]["test"]["per_config"]))[:8]
    res["et_leaf1_top_test"] = [{"cid": int(test_ids[i]),
                                 "err": res["et_leaf1"]["test"]["per_config"][i],
                                 "name": configs[int(test_ids[i])]["name"],
                                 "lam": configs[int(test_ids[i])]["lam"],
                                 "U": configs[int(test_ids[i])]["U"]} for i in top]
    print("ET top", res["et_leaf1_top_test"])
    Path("data/33_extra_training_frame_models.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                                               encoding="utf-8")
    np.savez("data/33_extra_training_frame_models.npz",
             test_ids=test_ids, Y_test=Y[test_ids],
             et_leaf1_test_blocks=assemble(preds["et_leaf1"][1]["test"], preds["et_leaf1"][0]["test"], len(test_ids)),
             et_test_blocks=assemble(preds["et"][1]["test"], preds["et"][0]["test"], len(test_ids)),
             et_avg_test_blocks=assemble(0.5 * (preds["et"][1]["test"] + preds["et_leaf1"][1]["test"]),
                                         0.5 * (preds["et"][0]["test"] + preds["et_leaf1"][0]["test"]),
                                         len(test_ids)))


if __name__ == "__main__":
    main()
