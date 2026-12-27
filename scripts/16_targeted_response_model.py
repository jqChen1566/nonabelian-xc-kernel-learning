import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float64)
torch.set_num_threads(8)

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


def assemble_np(blocks, flat_np):
    vals = blocks.reshape(blocks.shape[0], -1)
    C = np.zeros((blocks.shape[0], 2304))
    C[:, flat_np] = vals
    C = C.reshape(blocks.shape[0], 48, 48)
    return 0.5 * (C + C.transpose(0, 2, 1))


def assemble_torch(pred_std, ymean_t, ystd_t, flat_idx):
    B = pred_std.shape[0]
    y = pred_std * ystd_t + ymean_t
    vals = y.reshape(B, 1152)
    C = torch.zeros((B, 2304))
    C = C.scatter(1, flat_idx.unsqueeze(0).expand_as(vals), vals)
    C = C.reshape(B, 48, 48)
    return 0.5 * (C + C.transpose(1, 2))


class RespMLP(nn.Module):
    def __init__(self, d_in, d_out=32, hidden=160):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, d_out),
        )

    def forward(self, x):
        return self.net(x)


def rel_err_per_config(C_pred, C_true):
    return np.linalg.norm(C_pred - C_true, axis=(1, 2)) / np.linalg.norm(C_true, axis=(1, 2))


def main():
    z = np.load("data/15_targeted_expanded_dataset.npz", allow_pickle=True)
    X103 = z["X"]
    YC = z["YC"]
    chi_exact = z["chi_exact"]
    chi_ks = z["chi_ks"]
    f_H = z["f_H"]
    F_all = z["F"]
    meta = json.loads(Path("data/15_targeted_expanded_dataset.json").read_text(encoding="utf-8"))
    configs = meta["configs"]
    n_cfg = chi_exact.shape[0]
    print("loaded", n_cfg, "configs", X103.shape, YC.shape)

    # 组装增强特征：局部 103 维 + 配置级参数/位点势/占据/对占据差
    def config_vec(c):
        occ = np.array(c["occupancies"])
        on = np.array(c["onsite_vals"])
        gaps = [abs(occ[0] - occ[1]), abs(occ[1] - occ[2]), abs(occ[2] - occ[3])]
        inv = [1.0 / (g + 1e-3) for g in gaps]
        return np.concatenate([[c["lam"], c["U"]], on, [on.mean(), on.std()], occ, gaps, inv])
    cfg_features = np.array([config_vec(c) for c in configs])
    X = np.zeros((n_cfg * 36, X103.shape[1] + cfg_features.shape[1]))
    for cid in range(n_cfg):
        rows = slice(cid * 36, (cid + 1) * 36)
        X[rows, :X103.shape[1]] = X103[rows]
        X[rows, X103.shape[1]:] = cfg_features[cid]
    print("augmented X", X.shape)

    flat_np = assembly_flat()
    flat_t = torch.tensor(flat_np, dtype=torch.long)
    # 统一按 cid%6 划分：测试含原 4 个尾部配置 113,101,89,65
    test_ids = [cid for cid in range(n_cfg) if cid % 6 == 5]
    val_ids = [cid for cid in range(n_cfg) if cid % 6 == 2]
    train_ids = [cid for cid in range(n_cfg) if cid not in set(test_ids) and cid not in set(val_ids)]
    tail_old = [113, 101, 89, 65]
    tail_old = [c for c in tail_old if c in test_ids]
    print("split", len(train_ids), len(val_ids), len(test_ids), "tail in test", tail_old)

    def rows_for(ids):
        return np.concatenate([np.arange(cid * 36, (cid + 1) * 36) for cid in ids])
    tr_rows = rows_for(train_ids)
    va_rows = rows_for(val_ids)
    te_rows = rows_for(test_ids)
    xmean = X[tr_rows].mean(0)
    xstd = X[tr_rows].std(0)
    xstd[xstd < 1e-12] = 1
    ymean = YC[tr_rows].mean(0)
    ystd = YC[tr_rows].std(0)
    ystd[ystd < 1e-12] = 1
    Xn = (X - xmean) / xstd
    X_t = torch.tensor(Xn)
    Y_t = torch.tensor((YC - ymean) / ystd)
    tr_rows_t = torch.tensor(tr_rows)
    va_rows_t = torch.tensor(va_rows)
    te_rows_t = torch.tensor(te_rows)
    chi_t = torch.tensor(chi_exact)
    ymean_t = torch.tensor(ymean)
    ystd_t = torch.tensor(ystd)
    C_true_te = chi_exact[test_ids]
    C_true_va = chi_exact[val_ids]

    inv_ks = np.array([np.linalg.inv(chi_ks[k]) for k in range(n_cfg)])
    diag_err = []
    zero_err = []
    for cid in test_ids:
        Fd = np.diag(np.diag(F_all[cid]))
        chi_d = np.linalg.inv(inv_ks[cid] - f_H[cid] - Fd)
        chi_0 = np.linalg.inv(inv_ks[cid] - f_H[cid])
        diag_err.append(np.linalg.norm(chi_d - chi_exact[cid]) / np.linalg.norm(chi_exact[cid]))
        zero_err.append(np.linalg.norm(chi_0 - chi_exact[cid]) / np.linalg.norm(chi_exact[cid]))
    print("baseline test diag/zero", float(np.mean(diag_err)), float(np.mean(zero_err)))

    def val_resp(net):
        net.eval()
        with torch.no_grad():
            pred = net(X_t[va_rows_t]).reshape(len(val_ids), 36, 32)
            Cva = assemble_torch(pred, ymean_t, ystd_t, flat_t).numpy()
        return float(rel_err_per_config(Cva, C_true_va).mean())

    def eval_all(net):
        net.eval()
        with torch.no_grad():
            out = {}
            for name, ids, rows in [("train", train_ids, tr_rows_t), ("val", val_ids, va_rows_t),
                                    ("test", test_ids, te_rows_t)]:
                pred = net(X_t[rows]).reshape(len(ids), 36, 32)
                C = assemble_torch(pred, ymean_t, ystd_t, flat_t)
                Cnp = C.numpy()
                err = rel_err_per_config(Cnp, chi_exact[ids])
                out[name] = {"mean": float(err.mean()), "max": float(err.max()),
                             "per_config": err.tolist(), "C_np": Cnp}
            return out

    def train_one(seed, weights=None, max_epochs=2000, patience_lim=70):
        torch.manual_seed(seed)
        net = RespMLP(X.shape[1], 32, hidden=160)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
        best_val = float("inf")
        best_state = None
        patience = 0
        w = torch.ones(len(train_ids)) if weights is None else torch.tensor(weights)
        w = w / w.mean()
        for epoch in range(max_epochs):
            net.train()
            opt.zero_grad()
            pred = net(X_t[tr_rows_t]).reshape(len(train_ids), 36, 32)
            C = assemble_torch(pred, ymean_t, ystd_t, flat_t)
            d = C - chi_t[train_ids]
            rel2 = (torch.linalg.norm(d.reshape(len(train_ids), -1), dim=1) /
                    torch.linalg.norm(chi_t[train_ids].reshape(len(train_ids), -1), dim=1)) ** 2
            loss = torch.mean(w * rel2)
            loss.backward()
            opt.step()
            if epoch % 25 == 0:
                vr = val_resp(net)
                if vr < best_val * (1 - 1e-5):
                    best_val = vr
                    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                    patience = 0
                else:
                    patience += 1
            if patience > patience_lim:
                break
        net.load_state_dict(best_state)
        return net, epoch, best_val

    results = {"baselines": {"test_diag_mean": float(np.mean(diag_err)),
                              "test_zero_mean": float(np.mean(zero_err))}}
    base_preds = []
    base_train_errs = []
    for seed in range(3):
        net, ep, bv = train_one(seed)
        ev = eval_all(net)
        base_preds.append(ev["test"]["C_np"])
        base_train_errs.append(np.array(ev["train"]["per_config"]))
        print("base", seed, "ep", ep, "train/val/test",
              round(ev["train"]["mean"], 4), round(ev["val"]["mean"], 4), round(ev["test"]["mean"], 4),
              "testmax", round(ev["test"]["max"], 4))
    C_base_ens = np.mean(base_preds, axis=0)
    base_err = rel_err_per_config(C_base_ens, C_true_te)
    results["base_3seeds"] = {"test_mean": float(base_err.mean()), "test_max": float(base_err.max()),
                              "test_per_config": base_err.tolist()}
    # 训练集困难配置权重：平均训练误差相对均值
    mean_train_err = np.mean(base_train_errs, axis=0)
    w = 1.0 + 2.0 * (mean_train_err / mean_train_err.mean())
    results["base_train_err_stats"] = {"mean": float(mean_train_err.mean()),
                                       "max": float(mean_train_err.max())}
    w_preds = []
    for seed in range(10, 13):
        net, ep, bv = train_one(seed, weights=w)
        ev = eval_all(net)
        w_preds.append(ev["test"]["C_np"])
        print("weighted", seed, "ep", ep, "train/val/test",
              round(ev["train"]["mean"], 4), round(ev["val"]["mean"], 4), round(ev["test"]["mean"], 4),
              "testmax", round(ev["test"]["max"], 4))
    C_w_ens = np.mean(w_preds, axis=0)
    w_err = rel_err_per_config(C_w_ens, C_true_te)
    results["weighted_3seeds"] = {"test_mean": float(w_err.mean()), "test_max": float(w_err.max()),
                                  "test_per_config": w_err.tolist()}
    C_all = np.mean(base_preds + w_preds, axis=0)
    all_err = rel_err_per_config(C_all, C_true_te)
    idx_map = {cid: i for i, cid in enumerate(test_ids)}
    tail_err = [float(all_err[idx_map[c]]) for c in tail_old]
    results["ensemble_6seeds"] = {
        "test_mean": float(all_err.mean()), "test_max": float(all_err.max()),
        "test_per_config": all_err.tolist(),
        "tail_old_errors": tail_err,
        "count_le_0p2": int(np.sum(all_err <= 0.2)),
    }
    print("base_ens", float(base_err.mean()), float(base_err.max()),
          "weighted_ens", float(w_err.mean()), float(w_err.max()),
          "all6", float(all_err.mean()), float(all_err.max()), "tail4", tail_err)
    out = {"model": "augmented local+config features, weighted hard-example loss, 6-seed response-adapted ensemble",
           "n_configs": n_cfg, "train_ids": train_ids, "val_ids": val_ids, "test_ids": test_ids,
           "results": results}
    Path("data/16_targeted_response_model.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez("data/16_targeted_response_model.npz", chi_pred_test_ensemble=C_all,
             chi_exact_test=C_true_te, test_ids=np.array(test_ids))


if __name__ == "__main__":
    main()
