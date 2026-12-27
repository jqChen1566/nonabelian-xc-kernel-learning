import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor

EV_LOCAL = [0, 2, 3, 7]
OD_LOCAL = [1, 4, 5, 6]


def assembly_flat():
    flat = []
    for a in range(6):
        for b in range(6):
            for loc in (EV_LOCAL, OD_LOCAL):
                for i in range(4):
                    for j in range(4):
                        flat.append((a * 8 + loc[i]) * 48 + b * 8 + loc[j])
    return np.array(flat)


def assemble(blocks, flat_np):
    vals = blocks.reshape(blocks.shape[0], -1)
    C = np.zeros((blocks.shape[0], 2304))
    C[:, flat_np] = vals
    C = C.reshape(blocks.shape[0], 48, 48)
    return 0.5 * (C + C.transpose(0, 2, 1))


def rel_err(C_pred, C_true):
    return np.linalg.norm(C_pred - C_true, axis=(1, 2)) / np.linalg.norm(C_true, axis=(1, 2))


def main():
    z = np.load("data/15_targeted_expanded_dataset.npz", allow_pickle=True)
    X103 = z["X"]
    YC = z["YC"]
    chi = z["chi_exact"]
    meta = json.loads(Path("data/15_targeted_expanded_dataset.json").read_text(encoding="utf-8"))
    configs = meta["configs"]
    n = chi.shape[0]
    crit = np.array([np.concatenate([[c["lam"], c["U"]], c["onsite_vals"],
                                     [np.mean(c["onsite_vals"]), np.std(c["onsite_vals"])],
                                     c["occupancies"],
                                     [abs(c["occupancies"][0] - c["occupancies"][1]),
                                      abs(c["occupancies"][1] - c["occupancies"][2]),
                                      abs(c["occupancies"][2] - c["occupancies"][3])]]) for c in configs])
    X = np.zeros((n * 36, X103.shape[1] + crit.shape[1]))
    for cid in range(n):
        rows = slice(cid * 36, (cid + 1) * 36)
        X[rows, :X103.shape[1]] = X103[rows]
        X[rows, X103.shape[1]:] = crit[cid]
    test_ids = [cid for cid in range(n) if cid % 6 == 5]
    val_ids = [cid for cid in range(n) if cid % 6 == 2]
    train_ids = [cid for cid in range(n) if cid not in set(test_ids) and cid not in set(val_ids)]
    rows = lambda ids: np.concatenate([np.arange(cid * 36, (cid + 1) * 36) for cid in ids])
    Xtr, Ytr = X[rows(train_ids)], YC[rows(train_ids)]
    Xte = X[rows(test_ids)]
    flat_np = assembly_flat()
    C_true = chi[test_ids]
    old = np.load("data/16_targeted_response_model.npz")
    C_mlp = old["chi_pred_test_ensemble"]
    # old test ids in 16 are same order cid%6==5 -> compare
    out = {}
    for name, model in [
        ("extra_trees", ExtraTreesRegressor(n_estimators=300, random_state=0, n_jobs=-1, min_samples_leaf=2)),
        ("random_forest", RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1, min_samples_leaf=2)),
    ]:
        model.fit(Xtr, Ytr)
        pred = model.predict(Xte).reshape(len(test_ids), 36, 32)
        C = assemble(pred, flat_np)
        err = rel_err(C, C_true)
        out[name] = {"mean": float(err.mean()), "max": float(err.max()), "count_le_0p2": int(np.sum(err <= 0.2))}
        C_ens = 0.5 * (C + C_mlp)
        e2 = rel_err(C_ens, C_true)
        out[name + "_half_mlp"] = {"mean": float(e2.mean()), "max": float(e2.max()),
                                   "count_le_0p2": int(np.sum(e2 <= 0.2))}
        print(name, out[name], "half", out[name + "_half_mlp"])
    Path("data/17_tree_response_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
