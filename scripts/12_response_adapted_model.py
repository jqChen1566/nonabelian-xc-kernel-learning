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


def chi_blocks(chi_arr):
    n_cfg = chi_arr.shape[0]
    out = np.zeros((n_cfg * 36, 32))
    for cid in range(n_cfg):
        chi = chi_arr[cid]
        k = 0
        for a in range(6):
            for b in range(6):
                ev = chi[np.ix_([a * 8 + x for x in EV_LOCAL], [b * 8 + x for x in EV_LOCAL])].ravel()
                od = chi[np.ix_([a * 8 + x for x in OD_LOCAL], [b * 8 + x for x in OD_LOCAL])].ravel()
                out[cid * 36 + k] = np.concatenate([ev, od])
                k += 1
    return out


def assemble_chi(yblocks, flat_np):
    vals = yblocks.reshape(yblocks.shape[0], -1)
    C = np.zeros((yblocks.shape[0], 2304))
    C[:, flat_np] = vals
    C = C.reshape(yblocks.shape[0], 48, 48)
    return 0.5 * (C + C.transpose(0, 2, 1))


def assemble_torch(vals, flat_idx):
    C = torch.zeros((vals.shape[0], 2304))
    C = C.scatter(1, flat_idx.unsqueeze(0).expand_as(vals), vals)
    C = C.reshape(vals.shape[0], 48, 48)
    return 0.5 * (C + C.transpose(1, 2))


class RespNet(nn.Module):
    def __init__(self, d_in=103, d_out=32, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, d_out),
        )

    def forward(self, x):
        return self.net(x)


def rel_err_batch(pred, target):
    return float(np.linalg.norm(pred - target) / np.linalg.norm(target))


def main():
    z = np.load("data/10_block_tensor_dataset.npz", allow_pickle=True)
    X = z["X"]
    cids = z["config_ids"].astype(int)
    chi_exact = z["chi_exact"]
    F_all = z["F"]
    n_cfg = F_all.shape[0]
    Ychi = chi_blocks(chi_exact)
    flat_np = assembly_flat()
    C_target = assemble_chi(Ychi.reshape(n_cfg, 36, 32), flat_np)
    print("chi assembly rel", np.linalg.norm(C_target - chi_exact) / np.linalg.norm(chi_exact))

    test_ids = [cid for cid in range(n_cfg) if cid % 5 == 4]
    val_ids = [cid for cid in range(n_cfg) if cid % 5 == 2][:8]
    train_ids = [cid for cid in range(n_cfg) if cid not in set(test_ids) and cid not in set(val_ids)]
    tr = np.isin(cids, train_ids)
    va = np.isin(cids, val_ids)

    xmean = X[tr].mean(0)
    xstd = X[tr].std(0)
    xstd[xstd < 1e-12] = 1
    ymean = Ychi[tr].mean(0)
    ystd = Ychi[tr].std(0)
    ystd[ystd < 1e-12] = 1
    Xn = (X - xmean) / xstd
    Yn = (Ychi - ymean) / ystd

    # 基线：每个输出分量用训练集均值
    Yconst = np.tile(ymean, (n_cfg * 36, 1))
    C_const = assemble_chi(Yconst.reshape(n_cfg, 36, 32), flat_np)

    def resp_err_from_blocks(yblocks, ids):
        C = assemble_chi(yblocks.reshape(n_cfg, 36, 32), flat_np)
        return float(np.mean([np.linalg.norm(C[cid] - chi_exact[cid]) / np.linalg.norm(chi_exact[cid]) for cid in ids]))

    print("mean-baseline val/test resp", resp_err_from_blocks(Yconst, val_ids), resp_err_from_blocks(Yconst, test_ids))

    results = {"mean_baseline": {"val_resp": resp_err_from_blocks(Yconst, val_ids),
                                 "test_resp": resp_err_from_blocks(Yconst, test_ids)}}
    # 岭回归
    ridge_out = {}
    for lam in [1e-6, 1e-4, 1e-2, 1.0, 100.0]:
        A = Xn[tr].T @ Xn[tr] + lam * np.eye(Xn.shape[1])
        theta = np.linalg.solve(A, Xn[tr].T @ Yn[tr])
        pred = (Xn @ theta) * ystd + ymean
        rv = resp_err_from_blocks(pred, val_ids)
        rt = resp_err_from_blocks(pred, test_ids)
        ridge_out[str(lam)] = {"val_resp": rv, "test_resp": rt}
        print("ridge", lam, round(rv, 4), round(rt, 4))
    results["ridge"] = ridge_out

    # MLP 监督
    net = RespNet(X.shape[1], 32, hidden=128)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    X_t = torch.tensor(Xn)
    Y_t = torch.tensor(Yn)
    tr_t = torch.tensor(tr)
    va_t = torch.tensor(va)
    best_val = float("inf")
    best_state = None
    patience = 0
    for epoch in range(2000):
        net.train()
        opt.zero_grad()
        pred = net(X_t[tr_t])
        loss = torch.mean((pred - Y_t[tr_t]) ** 2)
        loss.backward()
        opt.step()
        if epoch % 10 == 0:
            net.eval()
            with torch.no_grad():
                vl = float(torch.mean((net(X_t[va_t]) - Y_t[va_t]) ** 2))
            if vl < best_val * (1 - 1e-5):
                best_val = vl
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                patience = 0
            else:
                patience += 1
        if patience > 120:
            break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pred_std = net(X_t).numpy()
    pred_blocks = pred_std * ystd + ymean
    mlp_blocks = pred_blocks.reshape(n_cfg, 36, 32)
    mlp_val = resp_err_from_blocks(pred_blocks, val_ids)
    mlp_test = resp_err_from_blocks(pred_blocks, test_ids)
    # 逐配置误差
    C_mlp = assemble_chi(pred_blocks.reshape(n_cfg, 36, 32), flat_np)
    per_test = [float(np.linalg.norm(C_mlp[cid] - chi_exact[cid]) / np.linalg.norm(chi_exact[cid])) for cid in test_ids]
    per_val = [float(np.linalg.norm(C_mlp[cid] - chi_exact[cid]) / np.linalg.norm(chi_exact[cid])) for cid in val_ids]
    print("mlp epochs", epoch, "val_mse", best_val, "val_resp", mlp_val, "test_resp", mlp_test,
          "test_max", max(per_test))
    # 由预测响应反演核并与真实核比较（仅参考）
    chi_ks = z["chi_ks"]
    f_H = z["f_H"]
    inv_ks = np.array([np.linalg.inv(chi_ks[k]) for k in range(n_cfg)])
    F_pred = np.array([inv_ks[k] - np.linalg.inv(C_mlp[k]) - f_H[k] for k in range(n_cfg)])
    ker_test = [float(np.linalg.norm(F_pred[cid] - F_all[cid]) / np.linalg.norm(F_all[cid])) for cid in test_ids]
    # 直接核 Dyson 一致性
    chi_hat = np.array([np.linalg.inv(inv_ks[k] - f_H[k] - F_pred[k]) for k in range(n_cfg)])
    results["mlp"] = {
        "epochs": int(epoch), "best_val_mse": float(best_val),
        "val_resp": mlp_val, "test_resp": mlp_test,
        "test_resp_max": float(max(per_test)), "val_resp_max": float(max(per_val)),
        "test_per_config": per_test, "val_per_config": per_val,
        "test_kernel_mean": float(np.mean(ker_test)),
        "test_kernel_max": float(np.max(ker_test)),
    }
    out = {
        "model": "response-adapted chi_exact block MLP/ridge (60 configs, same features as block tensor dataset)",
        "train_ids": train_ids, "val_ids": val_ids, "test_ids": test_ids,
        "results": results,
    }
    Path("data/12_response_adapted_model.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez("data/12_response_adapted_model.npz", chi_pred_mlp=C_mlp, chi_exact=chi_exact)


if __name__ == "__main__":
    main()
