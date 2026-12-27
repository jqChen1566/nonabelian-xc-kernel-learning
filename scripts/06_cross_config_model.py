import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ring4_core import (
    I2,
    T_OP,
    adapted_basis,
    build_ring,
    sx,
    sy,
    sz,
)


def scalar_onsite(vals):
    return [float(v) * I2 for v in vals]


CONFIGS = [
    {"name": "base", "lam": 0.3, "U": 2.0, "onsite": None},
    {"name": "lam02", "lam": 0.2, "U": 2.0, "onsite": None},
    {"name": "lam04", "lam": 0.4, "U": 2.0, "onsite": None},
    {"name": "U15", "lam": 0.3, "U": 1.5, "onsite": None},
    {"name": "U25", "lam": 0.3, "U": 2.5, "onsite": None},
    {"name": "alt03", "lam": 0.3, "U": 2.0, "onsite": scalar_onsite([0.3, -0.3, 0.3, -0.3])},
    {"name": "alt06", "lam": 0.3, "U": 2.0, "onsite": scalar_onsite([0.6, -0.6, 0.6, -0.6])},
    {"name": "single04", "lam": 0.3, "U": 2.0, "onsite": scalar_onsite([0.4, 0.0, 0.0, 0.0])},
    {"name": "dimer04", "lam": 0.3, "U": 2.0, "onsite": scalar_onsite([0.4, 0.4, -0.4, -0.4])},
    {"name": "combo_low", "lam": 0.2, "U": 1.5, "onsite": scalar_onsite([0.3, -0.3, 0.3, -0.3])},
    {"name": "combo_high", "lam": 0.4, "U": 2.5, "onsite": scalar_onsite([0.4, 0.0, 0.0, 0.0])},
]


def canonicalize(d):
    spin_ops = [np.kron(np.eye(4), sz), np.kron(np.eye(4), sx), np.kron(np.eye(4), sy)]
    pairs_can = []
    for a, b, occ in d["pairs"]:
        V = np.column_stack([a, b])
        chosen = None
        for O in spin_ops:
            M = V.conj().T @ O @ V
            ev, evec = np.linalg.eigh(M)
            if abs(ev[1] - ev[0]) > 1e-7:
                v = V @ evec[:, 1]
                k = int(np.argmax(np.abs(v)))
                v = v * np.exp(-1j * np.angle(v[k]))
                v = v / np.linalg.norm(v)
                bn = T_OP @ v.conj()
                bn = bn / np.linalg.norm(bn)
                chosen = (v, bn, occ)
                break
        if chosen is None:
            raise RuntimeError("projected spin is degenerate in all three axes")
        pairs_can.append(chosen)
    ab_can, basis_can, labels_can, par_can, blocks_can, pp_can = adapted_basis(pairs_can)
    R = np.zeros((64, 64))
    for c, E in enumerate(d["basis"]):
        for a, Fb in enumerate(basis_can):
            R[c, a] = np.trace(E @ Fb).real
    if np.linalg.norm(R.T @ R - np.eye(64)) > 1e-8:
        raise RuntimeError("canonical basis mapping is not orthogonal")
    F64 = np.zeros((64, 64))
    inter = d["inter_idx"]
    F64[np.ix_(inter, inter)] = d["f_xc_i"].real
    Fcan = R.T @ F64 @ R
    return Fcan[np.ix_(inter, inter)], labels_can, par_can, pp_can, pairs_can, R


def features_for_config(occ, lam, U, onsite_vals, pp_labels, comp_labels, labels):
    n = len(labels)
    feats = []
    pps = sorted(set(pp_labels))
    comps = ["I", "sy", "ix", "iz", "sx", "sz", "iI", "iy"]
    for i in range(n):
        pp = pp_labels[i]
        p, q = int(pp[0]), int(pp[1])
        np_, nq_ = occ[p], occ[q]
        comp = labels[i].split("_")[-1]
        row = []
        for x in pps:
            row.append(1.0 if pp == x else 0.0)
        for c in comps:
            row.append(1.0 if comp == c else 0.0)
        row += [
            np_, nq_, np_ * nq_, abs(np_ - nq_), 1.0 / (abs(np_ - nq_) + 1e-3),
            lam, U, float(np.max(onsite_vals) - np.min(onsite_vals)),
        ]
        feats.append(row)
    return np.array(feats)


def main():
    all_diag = []
    all_feat = []
    all_true_F = []
    all_pp = []
    meta = []
    for cfg in CONFIGS:
        d = build_ring(lam=cfg["lam"], U=cfg["U"], onsite=cfg["onsite"])
        Fcan, labels_can, par_can, pp_can, pairs_can, R = canonicalize(d)
        inter = d["inter_idx"]
        labels_i = [labels_can[i] for i in inter]
        pp_i = [str(pp_can[i]) for i in inter]
        comp_i = [l.split("_")[-1] for l in labels_i]
        occ = [p[2] for p in pairs_can]
        onsite_vals = [0.0] * 4 if cfg["onsite"] is None else [float(np.real(x[0, 0])) for x in cfg["onsite"]]
        feats = features_for_config(occ, cfg["lam"], cfg["U"], onsite_vals, pp_i, comp_i, labels_i)
        diag = np.diag(Fcan)
        all_diag.append(diag)
        all_feat.append(feats)
        all_true_F.append(Fcan)
        all_pp.append(pp_i)
        meta.append({"name": cfg["name"], "lam": cfg["lam"], "U": cfg["U"],
                     "onsite_vals": onsite_vals, "occupancies": [float(x) for x in occ]})
        print(cfg["name"], "diag min/max", round(float(diag.min()), 2), round(float(diag.max()), 2))
    Y = np.concatenate(all_diag)
    X = np.vstack(all_feat)
    print("dataset", X.shape, Y.shape)
    # 留一配置交叉验证；分别拟合对角元原值与 log 对角元
    n_cfg = len(CONFIGS)
    n_per = 48
    Ylog = np.log(Y)
    results = []
    for target_name, Yt in [("linear", Y), ("log", Ylog)]:
        for lam_ridge in [1e-8, 1e-4, 1e-2, 1.0, 100.0]:
            errs = []
            for held in range(n_cfg):
                tr = np.ones(n_cfg, dtype=bool)
                tr[held] = False
                idx_tr = np.concatenate([np.arange(k * n_per, (k + 1) * n_per) for k in range(n_cfg) if tr[k]])
                idx_te = np.arange(held * n_per, (held + 1) * n_per)
                Xt = X[idx_tr]
                yt = Yt[idx_tr]
                Xs = X[idx_te]
                ys = Yt[idx_te]
                mu = Xt.mean(axis=0)
                sd = Xt.std(axis=0)
                sd[sd < 1e-12] = 1.0
                Xtn = (Xt - mu) / sd
                Xsn = (Xs - mu) / sd
                A = Xtn.T @ Xtn + lam_ridge * np.eye(Xtn.shape[1])
                b = Xtn.T @ yt
                theta = np.linalg.solve(A, b)
                pred = Xsn @ theta
                if target_name == "log":
                    pred = np.exp(pred)
                    ys = np.exp(ys)
                rel = np.linalg.norm(pred - ys) / np.linalg.norm(ys)
                errs.append(float(rel))
            results.append({"target": target_name, "ridge": lam_ridge,
                            "loo_rel_mean": float(np.mean(errs)),
                            "loo_rel_max": float(np.max(errs)), "per_config": errs})
            print("target", target_name, "ridge", lam_ridge, "LOO diag rel mean",
                  round(float(np.mean(errs)), 4), "max", round(float(np.max(errs)), 4))
    # 用全部数据拟合看对角元拟合误差（仅参考）
    mu = X.mean(axis=0); sd = X.std(axis=0); sd[sd < 1e-12] = 1.0
    Xn = (X - mu) / sd
    theta = np.linalg.solve(Xn.T @ Xn + 1e-2 * np.eye(Xn.shape[1]), Xn.T @ Y)
    pred_all = Xn @ theta
    fit_rel = float(np.linalg.norm(pred_all - Y) / np.linalg.norm(Y))
    print("in-sample diag rel", fit_rel)
    out = {
        "model": "cross-config canonical-gauge ring kernel diagonal feature regression",
        "meta": meta, "n_configs": n_cfg, "n_features": int(X.shape[1]),
        "ridge_loo": results, "in_sample_diag_rel": fit_rel,
    }
    Path("data").mkdir(exist_ok=True)
    Path("data/06_cross_config_model.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez("data/06_canonical_kernels.npz", X=X, Y=Y,
             Fcan=np.array(all_true_F), labels=[l for l in all_pp])


if __name__ == "__main__":
    main()
