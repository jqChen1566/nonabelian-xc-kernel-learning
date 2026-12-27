import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ring4_core import I2, build_ring


def main():
    z = np.load("data/07_local_template_dataset.npz")
    X = z["X_rich"]
    Y = z["Y"]
    cids = z["config_ids"]
    flags = z["copy_flags"]
    keep = flags == 0
    X = X[keep]
    Y = Y[keep]
    cids = cids[keep]
    n_cfg = int(cids.max()) + 1
    models = {
        "random_forest": lambda: RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1),
        "extra_trees": lambda: ExtraTreesRegressor(n_estimators=300, random_state=0, n_jobs=-1),
        "hist_gradient_boosting": lambda: HistGradientBoostingRegressor(max_iter=300, random_state=0),
    }
    results = {}
    pred_all_best = None
    for target in ["linear", "log"]:
        Yt = np.log(Y) if target == "log" else Y
        for name, make in models.items():
            errs = []
            pred_all = np.zeros_like(Y)
            for fold in range(5):
                test_ids = [cid for cid in range(n_cfg) if cid % 5 == fold]
                tr = ~np.isin(cids, test_ids)
                te = np.isin(cids, test_ids)
                model = make()
                model.fit(X[tr], Yt[tr])
                pred = model.predict(X[te])
                if target == "log":
                    pred = np.exp(pred)
                pred_all[te] = pred
                for cid in test_ids:
                    m = cids == cid
                    errs.append(float(np.linalg.norm(pred[m[te]] - Y[te][m[te]]) / np.linalg.norm(Y[te][m[te]])))
            key = f"{name}_{target}"
            results[key] = {"mean": float(np.mean(errs)), "max": float(np.max(errs)), "per_config": errs}
            if key == "extra_trees_log":
                pred_all_best = pred_all
            print(key, round(results[key]["mean"], 4), round(results[key]["max"], 4))
    # MLP 用标准化特征与目标
    errs = []
    for fold in range(5):
        test_ids = [cid for cid in range(n_cfg) if cid % 5 == fold]
        tr = ~np.isin(cids, test_ids)
        te = np.isin(cids, test_ids)
        scaler = StandardScaler().fit(X[tr])
        Xtr = scaler.transform(X[tr])
        Xte = scaler.transform(X[te])
        model = MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=3000, random_state=0,
                             early_stopping=True, learning_rate_init=1e-3)
        model.fit(Xtr, Y[tr])
        pred = model.predict(Xte)
        for cid in test_ids:
            m = cids == cid
            errs.append(float(np.linalg.norm(pred[m[te]] - Y[te][m[te]]) / np.linalg.norm(Y[te][m[te]])))
    results["mlp"] = {"mean": float(np.mean(errs)), "max": float(np.max(errs)), "per_config": errs}
    print("mlp", round(results["mlp"]["mean"], 4), round(results["mlp"]["max"], 4))
    # 最佳非线性模型（extra_trees_log）的响应级误差；重建 40 个配置的精确/KS 响应
    meta = json.loads(Path("data/07_local_template_dataset.json").read_text(encoding="utf-8"))
    configs = meta["configs"]
    resp_err = []
    true_diag_err = []
    for cid in range(n_cfg):
        cfg = configs[cid]
        onsite = None if all(v == 0.0 for v in cfg["onsite_vals"]) else [float(v) * I2 for v in cfg["onsite_vals"]]
        d = build_ring(lam=cfg["lam"], U=cfg["U"], onsite=onsite)
        chi = d["chi_exact_i"].real
        chis = d["chi_ks_i"].real
        fh = d["f_H_i"].real
        invk = np.linalg.inv(chis)
        m = cids == cid
        ytrue = Y[m]
        ypred = pred_all_best[m]
        F_pred = np.diag(ypred)
        F_true_diag = np.diag(ytrue)
        chi_pred = np.linalg.inv(invk - fh - F_pred)
        chi_true_diag = np.linalg.inv(invk - fh - F_true_diag)
        resp_err.append(float(np.linalg.norm(chi_pred - chi) / np.linalg.norm(chi)))
        true_diag_err.append(float(np.linalg.norm(chi_true_diag - chi) / np.linalg.norm(chi)))
    results["extra_trees_log"]["response_rel_mean"] = float(np.mean(resp_err))
    results["extra_trees_log"]["response_rel_max"] = float(np.max(resp_err))
    results["extra_trees_log"]["true_diag_only_response_mean"] = float(np.mean(true_diag_err))
    results["extra_trees_log"]["response_per_config"] = resp_err
    print("extra_trees_log response mean/max/true_diag",
          round(float(np.mean(resp_err)), 4), round(float(np.max(resp_err)), 4),
          round(float(np.mean(true_diag_err)), 4))
    Path("data/09_nonlinear_local_model.json").write_text(
        json.dumps({"grouped_5fold_diag_rel": results, "n_configs": n_cfg}, ensure_ascii=False, indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    main()
