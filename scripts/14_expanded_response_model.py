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
    def __init__(self, d_in=103, d_out=32, hidden=192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, d_out),
        )

    def forward(self, x):
        return self.net(x)


def rel_err_per_config(C_pred, C_true):
    return np.linalg.norm(C_pred - C_true, axis=(1, 2)) / np.linalg.norm(C_true, axis=(1, 2))


def main():
    z = np.load("data/13_expanded_response_dataset.npz", allow_pickle=True)
    X = z["X"]
    YC = z["YC"]
    chi_exact = z["chi_exact"]
    chi_ks = z["chi_ks"]
    f_H = z["f_H"]
    F_all = z["F"]
    meta = json.loads(Path("data/13_expanded_response_dataset.json").read_text(encoding="utf-8"))
    n_cfg = chi_exact.shape[0]
    flat_np = assembly_flat()
    flat_t = torch.tensor(flat_np, dtype=torch.long)
    test_ids = [cid for cid in range(n_cfg) if cid % 6 == 5]
    val_ids = [cid for cid in range(n_cfg) if cid % 6 == 2]
    train_ids = [cid for cid in range(n_cfg) if cid not in set(test_ids) and cid not in set(val_ids)]
    print("split", len(train_ids), len(val_ids), len(test_ids))
    # 训练/验证/测试的块行索引
    def rows_for(ids):
        return np.concatenate([np.arange(cid * 36, (cid + 1) * 36) for cid in ids])
    tr_rows = rows_for(train_ids)
    va_rows = rows_for(val_ids)
    xmean = X[tr_rows].mean(0)
    xstd = X[tr_rows].std(0)
    xstd[xstd < 1e-12] = 1
    ymean = YC[tr_rows].mean(0)
    ystd = YC[tr_rows].std(0)
    ystd[ystd < 1e-12] = 1
    Xn = (X - xmean) / xstd
    Yn = (YC - ymean) / ystd
    xmean_t = torch.tensor(xmean)
    xstd_t = torch.tensor(xstd)
    ymean_t = torch.tensor(ymean)
    ystd_t = torch.tensor(ystd)
    X_t = torch.tensor(Xn)
    Y_t = torch.tensor(Yn)
    chi_t = torch.tensor(chi_exact)
    tr_rows_t = torch.tensor(tr_rows)
    va_rows_t = torch.tensor(va_rows)
    C_true_va = chi_exact[val_ids]
    C_true_te = chi_exact[test_ids]

    inv_ks = np.array([np.linalg.inv(chi_ks[k]) for k in range(n_cfg)])
    # 基线：真对角核响应误差与零核
    diag_err = []
    zero_err = []
    for cid in test_ids:
        Fd = np.diag(np.diag(F_all[cid]))
        chi_d = np.linalg.inv(inv_ks[cid] - f_H[cid] - Fd)
        chi_0 = np.linalg.inv(inv_ks[cid] - f_H[cid])
        diag_err.append(np.linalg.norm(chi_d - chi_exact[cid]) / np.linalg.norm(chi_exact[cid]))
        zero_err.append(np.linalg.norm(chi_0 - chi_exact[cid]) / np.linalg.norm(chi_exact[cid]))
    print("baseline test diag/zero", float(np.mean(diag_err)), float(np.mean(zero_err)))

    def evaluate(net):
        net.eval()
        with torch.no_grad():
            pred_va = net(X_t[va_rows_t]).reshape(len(val_ids), 36, 32)
            Cva = assemble_torch(pred_va, ymean_t, ystd_t, flat_t).numpy()
            pred_te = net(X_t[torch.tensor(rows_for(test_ids))]).reshape(len(test_ids), 36, 32)
            Cte = assemble_torch(pred_te, ymean_t, ystd_t, flat_t).numpy()
            pred_tr = net(X_t[tr_rows_t]).reshape(len(train_ids), 36, 32)
            Ctr = assemble_torch(pred_tr, ymean_t, ystd_t, flat_t).numpy()
        return {
            "train_resp": float(rel_err_per_config(Ctr, chi_exact[train_ids]).mean()),
            "val_resp": float(rel_err_per_config(Cva, C_true_va).mean()),
            "val_resp_max": float(rel_err_per_config(Cva, C_true_va).max()),
            "test_resp": float(rel_err_per_config(Cte, C_true_te).mean()),
            "test_resp_max": float(rel_err_per_config(Cte, C_true_te).max()),
            "test_per_config": rel_err_per_config(Cte, C_true_te).tolist(),
            "C_test": Cte,
        }

    results = {"baselines": {"test_diag_mean": float(np.mean(diag_err)),
                              "test_zero_mean": float(np.mean(zero_err))}}
    best_models = {}
    response_seed_preds = []
    for loss_mode in ["mse", "response"]:
        best_for_mode = None
        for seed in range(3):
            torch.manual_seed(seed)
            net = RespMLP(X.shape[1], 32, hidden=192)
            opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
            best_val = float("inf")
            best_state = None
            patience = 0
            for epoch in range(3000):
                net.train()
                opt.zero_grad()
                pred = net(X_t[tr_rows_t]).reshape(len(train_ids), 36, 32)
                if loss_mode == "mse":
                    loss = torch.mean((pred - Y_t[tr_rows_t].reshape(len(train_ids), 36, 32)) ** 2)
                else:
                    C = assemble_torch(pred, ymean_t, ystd_t, flat_t)
                    d = C - chi_t[train_ids]
                    rel2 = (torch.linalg.norm(d.reshape(len(train_ids), -1), dim=1) /
                            torch.linalg.norm(chi_t[train_ids].reshape(len(train_ids), -1), dim=1)) ** 2
                    loss = torch.mean(rel2)
                loss.backward()
                opt.step()
                if epoch % 10 == 0:
                    ev = evaluate(net)
                    if ev["val_resp"] < best_val * (1 - 1e-5):
                        best_val = ev["val_resp"]
                        best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                        patience = 0
                    else:
                        patience += 1
                if patience > 100:
                    break
            net.load_state_dict(best_state)
            ev = evaluate(net)
            rec = {k: v for k, v in ev.items() if k != "C_test"}
            rec["seed"] = seed
            rec["epochs"] = epoch
            print(loss_mode, seed, json.dumps({k: rec[k] for k in ["epochs", "train_resp", "val_resp", "test_resp", "test_resp_max"]}, ensure_ascii=False))
            if loss_mode == "response":
                response_seed_preds.append(ev["C_test"])
            if best_for_mode is None or rec["val_resp"] < best_for_mode[0]["val_resp"]:
                best_for_mode = (rec, ev["C_test"], net)
        results[loss_mode] = best_for_mode[0]
        best_models[loss_mode] = (best_for_mode[1], best_for_mode[2])
        if loss_mode == "response":
            C_ens = np.mean(response_seed_preds, axis=0)
            ens_err = rel_err_per_config(C_ens, C_true_te)
            results["response_ensemble_3seeds"] = {
                "test_resp": float(ens_err.mean()), "test_resp_max": float(ens_err.max()),
                "test_per_config": ens_err.tolist(),
            }
            print("response_ensemble", float(ens_err.mean()), float(ens_err.max()))
            np.savez("data/14_response_ensemble.npz", chi_pred_test_ensemble=C_ens,
                     chi_exact_test=C_true_te, test_ids=np.array(test_ids))
    # 响应损失最佳种子与 MSE 最佳种子的简单平均集成
    C_avg = 0.5 * (best_models["mse"][0] + best_models["response"][0])
    avg_test = rel_err_per_config(C_avg, C_true_te)
    # 也用各模式三个种子需要重训；这里仅平均两种损失最佳单模型
    results["ensemble_mse_response"] = {
        "val_resp": None,
        "test_resp": float(avg_test.mean()), "test_resp_max": float(avg_test.max()),
        "test_per_config": avg_test.tolist(),
    }
    print("ensemble", avg_test.mean(), avg_test.max())
    # 3 个 response 种子的集成：保存每个种子的预测（重跑时 log；此处只保留最佳两模型平均以上）
    out = {
        "model": "response-adapted chi_exact block MLP on 120-config expanded dataset (80 train, 20 val, 20 test)",
        "train_ids": train_ids, "val_ids": val_ids, "test_ids": test_ids,
        "results": results,
    }
    Path("data/14_expanded_response_model.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez("data/14_expanded_response_model.npz",
             chi_pred_test_avg=C_avg, chi_exact_test=C_true_te,
             test_ids=np.array(test_ids))


if __name__ == "__main__":
    main()
