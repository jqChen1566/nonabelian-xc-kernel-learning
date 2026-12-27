import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ring4_core import I2, build_ring


def fit_ridge(Xtr, ytr, lam):
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Xn = (Xtr - mu) / sd
    A = Xn.T @ Xn + lam * np.eye(Xn.shape[1])
    theta = np.linalg.solve(A, Xn.T @ ytr)
    return theta, mu, sd


def pred_ridge(X, theta, mu, sd):
    return ((X - mu) / sd) @ theta


def grouped_loo(X, Y, config_ids, lam_grid, target="linear"):
    Yt = np.log(Y) if target == "log" else Y
    n_cfg = int(config_ids.max()) + 1
    results = {}
    for lam in lam_grid:
        errs = []
        for held in range(n_cfg):
            tr = config_ids != held
            te = config_ids == held
            theta, mu, sd = fit_ridge(X[tr], Yt[tr], lam)
            pred = pred_ridge(X[te], theta, mu, sd)
            ytrue = Yt[te]
            if target == "log":
                pred = np.exp(pred)
                ytrue = np.exp(ytrue)
            errs.append(float(np.linalg.norm(pred - ytrue) / np.linalg.norm(ytrue)))
        results[str(lam)] = {"mean": float(np.mean(errs)), "max": float(np.max(errs)),
                             "per_config": errs}
    return results


def nested_grouped_loo(X, Y, config_ids, lam_grid):
    n_cfg = int(config_ids.max()) + 1
    errs = []
    chosen = []
    for held in range(n_cfg):
        tr_mask = config_ids != held
        inner_ids = config_ids[tr_mask]
        inner_cfg = sorted(set(inner_ids.tolist()))
        best_lam = None
        best_err = float("inf")
        for lam in lam_grid:
            err_inner = []
            for hid in inner_cfg:
                tr = inner_ids != hid
                te = inner_ids == hid
                Xtr = X[tr_mask][tr]
                Ytr = Y[tr_mask][tr]
                Xte = X[tr_mask][te]
                Yte = Y[tr_mask][te]
                theta, mu, sd = fit_ridge(Xtr, Ytr, lam)
                pr = pred_ridge(Xte, theta, mu, sd)
                err_inner.append(float(np.linalg.norm(pr - Yte) / np.linalg.norm(Yte)))
            mean_inner = float(np.mean(err_inner))
            if mean_inner < best_err:
                best_err = mean_inner
                best_lam = lam
        theta, mu, sd = fit_ridge(X[tr_mask], Y[tr_mask], best_lam)
        te_mask = ~tr_mask
        pr = pred_ridge(X[te_mask], theta, mu, sd)
        errs.append(float(np.linalg.norm(pr - Y[te_mask]) / np.linalg.norm(Y[te_mask])))
        chosen.append(best_lam)
    return {"mean": float(np.mean(errs)), "max": float(np.max(errs)),
            "per_config": errs, "chosen_lam": chosen}


def main():
    z = np.load("data/07_local_template_dataset.npz")
    Xr = z["X_rich"]
    Xb = z["X_base"]
    Y = z["Y"]
    cids = z["config_ids"]
    meta = json.loads(Path("data/07_local_template_dataset.json").read_text(encoding="utf-8"))
    configs = meta["configs"]
    n_cfg = len(configs)
    lam_grid = [1e-6, 1e-4, 1e-2, 1.0, 100.0, 1e4]
    out = {
        "dataset": {"n_configs": n_cfg, "n_samples": int(Y.shape[0]),
                    "rich_dim": int(Xr.shape[1]), "base_dim": int(Xb.shape[1])},
        "gauge_copy_summary": {
            "max_kernel_cov_rel": float(max(c["gauge_kernel_cov_rel"] for c in configs)),
            "max_feature_invariance_rel": float(max(c["gauge_feature_invariance_rel"] for c in configs)),
            "mean_feature_invariance_rel": float(np.mean([c["gauge_feature_invariance_rel"] for c in configs])),
        },
        "loo": {"base": grouped_loo(Xb, Y, cids, lam_grid),
                "rich": grouped_loo(Xr, Y, cids, lam_grid),
                "rich_log": grouped_loo(Xr, Y, cids, lam_grid, target="log")},
        "nested_loo": {
            "base": nested_grouped_loo(Xb, Y, cids, lam_grid),
            "rich": nested_grouped_loo(Xr, Y, cids, lam_grid),
        },
    }
    print("gauge", json.dumps(out["gauge_copy_summary"], ensure_ascii=False))
    for name in ["base", "rich", "rich_log"]:
        print("LOO", name)
        for lam, rec in out["loo"][name].items():
            print(" ", lam, round(rec["mean"], 4), round(rec["max"], 4))
    print("nested", json.dumps({k: {"mean": v["mean"], "max": v["max"]} for k, v in out["nested_loo"].items()}, ensure_ascii=False))

    # 留出 8 个配置（每 5 个取 1 个，共 8 个），报告对角核误差与响应误差
    test_ids = [3, 8, 13, 18, 23, 28, 33, 38]
    train_mask = ~np.isin(cids, test_ids)
    test_mask = np.isin(cids, test_ids)
    holdout = {}
    for name, X in [("base", Xb), ("rich", Xr)]:
        theta, mu, sd = fit_ridge(X[train_mask], Y[train_mask], 1e-2)
        pred_all = pred_ridge(X, theta, mu, sd)
        err_diag = []
        err_resp = []
        err_resp_true_diag = []
        for cid in test_ids:
            m = cids == cid
            ytrue = Y[m]
            ypred = pred_all[m]
            # gauge copies identical; evaluate both samples separately
            err_diag.append(float(np.linalg.norm(ypred - ytrue) / np.linalg.norm(ytrue)))
            cfg = configs[cid]
            onsite = None if all(v == 0.0 for v in cfg["onsite_vals"]) else [float(v) * I2 for v in cfg["onsite_vals"]]
            d = build_ring(lam=cfg["lam"], U=cfg["U"], onsite=onsite)
            chi = d["chi_exact_i"].real
            chis = d["chi_ks_i"].real
            fh = d["f_H_i"].real
            invk = np.linalg.inv(chis)
            # 以 base 样本（每组第一个 48 维）预测为准；副本特征相同
            d_pred = ypred[0:48]
            F_pred = np.diag(d_pred)
            F_true_diag = np.diag(ytrue[0:48])
            chi_pred = np.linalg.inv(invk - fh - F_pred)
            chi_true_diag = np.linalg.inv(invk - fh - F_true_diag)
            err_resp.append(float(np.linalg.norm(chi_pred - chi) / np.linalg.norm(chi)))
            err_resp_true_diag.append(float(np.linalg.norm(chi_true_diag - chi) / np.linalg.norm(chi)))
        holdout[name] = {
            "diag_rel_mean": float(np.mean(err_diag)), "diag_rel_max": float(np.max(err_diag)),
            "response_rel_mean": float(np.mean(err_resp)), "response_rel_max": float(np.max(err_resp)),
            "true_diag_only_response_mean": float(np.mean(err_resp_true_diag)),
            "per_config_diag": err_diag, "per_config_response": err_resp,
        }
        print("holdout", name, json.dumps({k: v for k, v in holdout[name].items()
                                           if not k.startswith("per_")}, ensure_ascii=False))
    out["holdout_8_configs"] = holdout
    Path("data/08_local_template_cv.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
