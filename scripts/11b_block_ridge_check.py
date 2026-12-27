import json
from pathlib import Path

import numpy as np

EV_LOCAL = [0, 2, 3, 7]
OD_LOCAL = [1, 4, 5, 6]


def assembly_indices():
    flat = []
    for a in range(6):
        for b in range(6):
            for loc in (EV_LOCAL, OD_LOCAL):
                for i in range(4):
                    for j in range(4):
                        flat.append((a * 8 + loc[i]) * 48 + b * 8 + loc[j])
    return np.array(flat)


def assemble_np(yblocks, flat_idx):
    vals = yblocks.reshape(yblocks.shape[0], -1)
    F = np.zeros((yblocks.shape[0], 2304))
    F[:, flat_idx] = vals
    F = F.reshape(yblocks.shape[0], 48, 48)
    return 0.5 * (F + F.transpose(0, 2, 1))


def response_metrics(F_pred, chi_exact, chi_ks, f_H, inv_ks):
    out = []
    for k in range(F_pred.shape[0]):
        ch = np.linalg.inv(inv_ks[k] - f_H[k] - F_pred[k])
        out.append(float(np.linalg.norm(ch - chi_exact[k]) / np.linalg.norm(chi_exact[k])))
    return np.array(out)


def main():
    z = np.load("data/10_block_tensor_dataset.npz", allow_pickle=True)
    X = z["X"]
    Y = z["Y"]
    cids = z["config_ids"].astype(int)
    F_all = z["F"]
    chi_exact = z["chi_exact"]
    chi_ks = z["chi_ks"]
    f_H = z["f_H"]
    n_cfg = F_all.shape[0]
    flat_np = assembly_indices()
    test_ids = [cid for cid in range(n_cfg) if cid % 5 == 4]
    val_ids = [cid for cid in range(n_cfg) if cid % 5 == 2][:8]
    train_ids = [cid for cid in range(n_cfg) if cid not in set(test_ids) and cid not in set(val_ids)]
    tr = np.isin(cids, train_ids)
    Xmean = X[tr].mean(0)
    Xstd = X[tr].std(0)
    Xstd[Xstd < 1e-12] = 1
    Ymean = Y[tr].mean(0)
    Ystd = Y[tr].std(0)
    Ystd[Ystd < 1e-12] = 1
    Xn = (X - Xmean) / Xstd
    Yn = (Y - Ymean) / Ystd
    inv_ks = np.array([np.linalg.inv(chi_ks[k]) for k in range(n_cfg)])
    out = {}
    for lam in [1e-4, 1e-2, 1.0, 100.0]:
        A = Xn[tr].T @ Xn[tr] + lam * np.eye(Xn.shape[1])
        theta = np.linalg.solve(A, Xn[tr].T @ Yn[tr])
        pred_blocks = (Xn @ theta) * Ystd + Ymean
        pred_blocks = pred_blocks.reshape(n_cfg, 36, 32)
        Fpred = assemble_np(pred_blocks, flat_np)
        resp_val = response_metrics(Fpred[val_ids], chi_exact[val_ids], chi_ks[val_ids], f_H[val_ids], inv_ks[val_ids])
        resp_test = response_metrics(Fpred[test_ids], chi_exact[test_ids], chi_ks[test_ids], f_H[test_ids], inv_ks[test_ids])
        ker_test = np.array([np.linalg.norm(Fpred[cid] - F_all[cid]) / np.linalg.norm(F_all[cid]) for cid in test_ids])
        Fdiag = np.array([np.diag(np.diag(F_all[cid])) for cid in test_ids])
        true_diag = response_metrics(Fdiag, chi_exact[test_ids], chi_ks[test_ids], f_H[test_ids], inv_ks[test_ids])
        out[str(lam)] = {"val_resp_mean": float(resp_val.mean()), "val_resp_max": float(resp_val.max()),
                         "test_resp_mean": float(resp_test.mean()), "test_resp_max": float(resp_test.max()),
                         "test_kernel_mean": float(ker_test.mean()), "true_diag_mean": float(true_diag.mean())}
        print(lam, json.dumps(out[str(lam)], ensure_ascii=False))
    Path("data/11b_block_ridge.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
