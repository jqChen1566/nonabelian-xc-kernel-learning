import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float64)
torch.set_num_threads(8)

PP_ORDER = ["01", "02", "03", "12", "13", "23"]
EV_LOCAL = [0, 2, 3, 7]
OD_LOCAL = [1, 4, 5, 6]


def assembly_indices():
    rows = []
    cols = []
    for a in range(6):
        for b in range(6):
            for loc, is_even in [(EV_LOCAL, True), (OD_LOCAL, False)]:
                for i in range(4):
                    for j in range(4):
                        rows.append(a * 8 + loc[i])
                        cols.append(b * 8 + loc[j])
    rows = np.array(rows)
    cols = np.array(cols)
    flat = rows * 48 + cols
    assert len(set(flat.tolist())) == 1152
    return torch.tensor(rows, dtype=torch.long), torch.tensor(cols, dtype=torch.long), torch.tensor(flat, dtype=torch.long)


class BlockNet(nn.Module):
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


def standardize_fit(X, Y):
    xmean = X.mean(0)
    xstd = X.std(0)
    xstd[xstd < 1e-12] = 1.0
    ymean = Y.mean(0)
    ystd = Y.std(0)
    ystd[ystd < 1e-12] = 1.0
    return (xmean, xstd, ymean, ystd)


def assemble_np(yblocks, flat_idx_np):
    # yblocks: (n_cfg, 36, 32)
    vals = yblocks.reshape(yblocks.shape[0], -1)
    F = np.zeros((yblocks.shape[0], 2304))
    F[:, flat_idx_np] = vals
    F = F.reshape(yblocks.shape[0], 48, 48)
    return 0.5 * (F + F.transpose(0, 2, 1))


def assemble_torch(vals, flat_idx):
    # vals: (n_cfg, 1152)
    F = torch.zeros((vals.shape[0], 2304))
    F = F.scatter(1, flat_idx.unsqueeze(0).expand_as(vals), vals)
    F = F.reshape(vals.shape[0], 48, 48)
    return 0.5 * (F + F.transpose(1, 2))


def response_metrics(F_pred, chi_exact, chi_ks, f_H, inv_ks):
    # numpy
    out = []
    for k in range(F_pred.shape[0]):
        ch = np.linalg.inv(inv_ks[k] - f_H[k] - F_pred[k])
        out.append(float(np.linalg.norm(ch - chi_exact[k]) / np.linalg.norm(chi_exact[k])))
    return np.array(out)


def main():
    z = np.load("data/10_block_tensor_dataset.npz", allow_pickle=True)
    X = z["X"]
    Y = z["Y"]
    cids = z["config_ids"]
    F_all = z["F"]
    chi_exact = z["chi_exact"]
    chi_ks = z["chi_ks"]
    f_H = z["f_H"]
    n_cfg = F_all.shape[0]
    rows_np, cols_np, flat_np = assembly_indices()
    F_target_assembled = assemble_np(Y.reshape(n_cfg, 36, 32), flat_np)
    print("assembly target vs F_all rel", np.linalg.norm(F_target_assembled - F_all) / np.linalg.norm(F_all))

    test_ids = [cid for cid in range(n_cfg) if cid % 5 == 4]
    val_ids = [cid for cid in range(n_cfg) if cid % 5 == 2][:8]
    train_ids = [cid for cid in range(n_cfg) if cid not in set(test_ids) and cid not in set(val_ids)]
    print("split", len(train_ids), len(val_ids), len(test_ids), "test", test_ids)

    block_cids = cids.astype(int)
    # 每个 block 样本对应 config/块序号（0..35）
    block_order = np.tile(np.arange(36), n_cfg)
    train_mask = np.isin(block_cids, train_ids)
    val_mask = np.isin(block_cids, val_ids)
    stats = standardize_fit(X[train_mask], Y[train_mask])
    xmean, xstd, ymean, ystd = [torch.tensor(v) for v in stats]

    X_t = torch.tensor(X)
    Y_t = torch.tensor(Y)
    block_order_t = torch.tensor(block_order)

    def blocks_to_F_torch(pred_std_blocks, ids):
        # pred_std_blocks: (len(ids),36,32) standardized
        y = pred_std_blocks * ystd + ymean
        vals = y.reshape(len(ids), -1)
        F = torch.zeros((len(ids), 2304))
        F = F.scatter(1, flat_np.unsqueeze(0).expand_as(vals), vals)
        F = F.reshape(len(ids), 48, 48)
        return 0.5 * (F + F.transpose(1, 2))

    def net_F_for_ids(net, ids):
        idxs = [np.where(block_cids == cid)[0] for cid in ids]
        xlist = np.concatenate([X[idx] for idx in idxs], axis=0)
        zt = (torch.tensor(xlist) - xmean) / xstd
        pred = net(zt).reshape(len(ids), 36, 32)
        return blocks_to_F_torch(pred, ids), pred

    net = BlockNet(X.shape[1], Y.shape[1], hidden=128)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    # 监督预训练
    Xtr_t = (X_t[train_mask] - xmean) / xstd
    Ytr_t = (Y_t[train_mask] - ymean) / ystd
    Xva_t = (X_t[val_mask] - xmean) / xstd
    Yva_t = (Y_t[val_mask] - ymean) / ystd
    best_val = float("inf")
    best_state = None
    patience = 0
    for epoch in range(2000):
        net.train()
        opt.zero_grad()
        pred = net(Xtr_t)
        loss = torch.mean((pred - Ytr_t) ** 2)
        loss.backward()
        opt.step()
        if epoch % 10 == 0:
            net.eval()
            with torch.no_grad():
                val_loss = float(torch.mean((net(Xva_t) - Yva_t) ** 2))
            if val_loss < best_val * (1 - 1e-5):
                best_val = val_loss
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                patience = 0
            else:
                patience += 1
        if patience > 120:
            break
    net.load_state_dict(best_state)
    print("supervised epochs", epoch, "val mse", best_val)

    inv_ks = np.array([np.linalg.inv(chi_ks[k]) for k in range(n_cfg)])

    def eval_ids(net, ids, label):
        Fpred, _ = net_F_for_ids(net, ids)
        Fnp = Fpred.detach().numpy()
        resp = response_metrics(Fnp, chi_exact[ids], chi_ks[ids], f_H[ids], inv_ks[ids])
        ker = np.array([np.linalg.norm(Fnp[k] - F_all[ids[k]]) / np.linalg.norm(F_all[ids[k]]) for k in range(len(ids))])
        # 基线：
        Fdiag = np.array([np.diag(np.diag(F_all[cid])) for cid in ids])
        resp_diag = response_metrics(Fdiag, chi_exact[ids], chi_ks[ids], f_H[ids], inv_ks[ids])
        zero = np.zeros((len(ids), 48, 48))
        resp_zero = response_metrics(zero, chi_exact[ids], chi_ks[ids], f_H[ids], inv_ks[ids])
        rec = {"label": label,
               "response_mean": float(resp.mean()), "response_max": float(resp.max()),
               "kernel_mean": float(ker.mean()), "kernel_max": float(ker.max()),
               "true_diag_response_mean": float(resp_diag.mean()),
               "zero_kernel_response_mean": float(resp_zero.mean()),
               "response_per_config": resp.tolist()}
        print(label, json.dumps({k: v for k, v in rec.items() if not k.endswith("per_config")}, ensure_ascii=False))
        return rec

    sup_val = eval_ids(net, val_ids, "supervised_val")
    sup_test = eval_ids(net, test_ids, "supervised_test")

    # Dyson 响应残差端到端微调
    chi_e_t = torch.tensor(chi_exact)
    chi_k_t = torch.tensor(chi_ks)
    f_h_t = torch.tensor(f_H)
    train_indices_by_cfg = [np.where(block_cids == cid)[0] for cid in train_ids]

    def dyson_loss(ids):
        # 一个批次所有训练配置
        xlist = np.concatenate([X[idx] for idx in train_indices_by_cfg], axis=0)
        zt = (torch.tensor(xlist) - xmean) / xstd
        pred = net(zt).reshape(len(ids), 36, 32)
        F = blocks_to_F_torch(pred, ids)
        # 响应残差
        ce = chi_e_t[ids]
        ck = chi_k_t[ids]
        fh = f_h_t[ids]
        R = ce - ck - ck @ (fh + F) @ ce
        ld = torch.mean((torch.linalg.norm(R.reshape(len(ids), -1), dim=1) / torch.linalg.norm(ce.reshape(len(ids), -1), dim=1)) ** 2)
        # 监督锚定
        ytr = Y_t[torch.concatenate([torch.tensor(idx) for idx in train_indices_by_cfg])]
        ytr = (ytr - ymean) / ystd
        lsup = torch.mean((pred.reshape(-1, 32) - ytr) ** 2)
        return pred, F, ld, lsup

    opt_ft = torch.optim.Adam(net.parameters(), lr=2e-4)
    best_val_resp = sup_val["response_mean"]
    best_state_ft = {k: v.detach().clone() for k, v in net.state_dict().items()}
    hist = []
    for step in range(300):
        net.train()
        opt_ft.zero_grad()
        pred, F, ld, lsup = dyson_loss(train_ids)
        loss = ld + 0.1 * lsup
        loss.backward()
        opt_ft.step()
        if step % 25 == 0 or step == 299:
            net.eval()
            val_rec = eval_ids(net, val_ids, f"ft_step_{step}")
            ld_v = float(ld.detach())
            ls_v = float(lsup.detach())
            hist.append({"step": step, "dyson_train": ld_v, "sup_train": ls_v,
                         "val_response_mean": val_rec["response_mean"]})
            if val_rec["response_mean"] < best_val_resp:
                best_val_resp = val_rec["response_mean"]
                best_state_ft = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state_ft)
    ft_val = eval_ids(net, val_ids, "best_ft_val")
    ft_test = eval_ids(net, test_ids, "best_ft_test")

    out = {
        "n_configs": n_cfg, "train_ids": train_ids, "val_ids": val_ids, "test_ids": test_ids,
        "supervised_val": sup_val, "supervised_test": sup_test,
        "finetuned_val": ft_val, "finetuned_test": ft_test,
        "finetune_history": hist,
        "assembly_target_rel": float(np.linalg.norm(F_target_assembled - F_all) / np.linalg.norm(F_all)),
    }
    Path("data/11_block_tensor_model.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    Fpred, _ = net_F_for_ids(net, test_ids)
    np.savez("data/11_block_tensor_model.npz", F_pred_test=Fpred.detach().numpy(),
             F_exact_test=F_all[test_ids], test_ids=np.array(test_ids))
    print("saved")


if __name__ == "__main__":
    main()
