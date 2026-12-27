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


def random_su2(rng):
    A = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.exp(-1j * np.angle(np.diag(R))))
    return Q / np.sqrt(np.linalg.det(Q))


def block_diag_sites(blocks):
    W = np.zeros((8, 8), dtype=complex)
    for s, U in enumerate(blocks):
        W[2 * s:2 * s + 2, 2 * s:2 * s + 2] = U
    return W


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
            raise RuntimeError("projected spin degenerate in all axes")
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
    Fcan_i = Fcan[np.ix_(inter, inter)]
    labels_inter = [labels_can[i] for i in inter]
    return {
        "F_i": Fcan_i, "basis_can": basis_can, "labels_can": labels_can,
        "labels_inter": labels_inter, "parity_can": par_can, "pp_can": pp_can,
        "pairs_can": pairs_can, "R_raw_to_can": R, "inter": inter,
    }


def local_template_features(pairs_can, h0, occ, lam, U, onsite_vals):
    n_pairs = 4
    site_data = np.zeros((n_pairs, 4, 3))
    Vs = [[None] * 4 for _ in range(n_pairs)]
    for p, (a, b, _o) in enumerate(pairs_can):
        for s in range(4):
            V = np.column_stack([a[2 * s:2 * s + 2], b[2 * s:2 * s + 2]])
            Vs[p][s] = V
            D = V @ V.conj().T
            Ppair = V.conj().T @ V
            ns = float(np.trace(D).real)
            mvec = np.array([np.trace(D @ sig).real for sig in (sx, sy, sz)])
            pvec = np.array([np.trace(Ppair @ sig).real for sig in (sx, sy, sz)])
            site_data[p, s] = [ns, float(np.linalg.norm(mvec)), float(np.linalg.norm(pvec))]
    overlap = np.zeros((n_pairs, n_pairs, 4))
    link_fwd = np.zeros((n_pairs, n_pairs, 4))
    link_bwd = np.zeros((n_pairs, n_pairs, 4))
    link_anti = np.zeros((n_pairs, n_pairs, 4))
    for p in range(n_pairs):
        for q in range(n_pairs):
            for s in range(4):
                G = Vs[p][s].conj().T @ Vs[q][s]
                overlap[p, q, s] = float(np.linalg.norm(G))
                j = (s + 1) % 4
                Mf = h0[2 * s:2 * s + 2, 2 * j:2 * j + 2]
                Mb = h0[2 * j:2 * j + 2, 2 * s:2 * s + 2]
                Lf = Vs[p][s].conj().T @ Mf @ Vs[q][j]
                Lb = Vs[p][j].conj().T @ Mb @ Vs[q][s]
                link_fwd[p, q, s] = float(np.linalg.norm(Lf))
                link_bwd[p, q, s] = float(np.linalg.norm(Lb))
                link_anti[p, q, s] = float(np.linalg.norm(Lf - Lf.conj().T))
    feats = []
    pps = ["01", "02", "03", "12", "13", "23"]
    comps = ["I", "sy", "ix", "iz", "sx", "sz", "iI", "iy"]
    onsite_range = float(np.max(onsite_vals) - np.min(onsite_vals))
    for pp in pps:
        p, q = int(pp[0]), int(pp[1])
        for comp in comps:
            row = []
            for x in pps:
                row.append(1.0 if pp == x else 0.0)
            for c in comps:
                row.append(1.0 if comp == c else 0.0)
            np_, nq_ = occ[p], occ[q]
            row += [np_, nq_, np_ * nq_, abs(np_ - nq_),
                    1.0 / (abs(np_ - nq_) + 1e-3), lam, U, onsite_range]
            row += site_data[p, :, :].ravel().tolist()
            row += site_data[q, :, :].ravel().tolist()
            row += overlap[p, q, :].tolist()
            row += link_fwd[p, q, :].tolist()
            row += link_bwd[p, q, :].tolist()
            feats.append(row)
    return np.array(feats)


def baseline_features(occ, lam, U, onsite_vals, pp_list, labels_inter):
    pps = sorted(set(pp_list))
    comps = ["I", "sy", "ix", "iz", "sx", "sz", "iI", "iy"]
    onsite_range = float(np.max(onsite_vals) - np.min(onsite_vals))
    rows = []
    for i, pp in enumerate(pp_list):
        p, q = int(pp[0]), int(pp[1])
        comp = labels_inter[i].split("_")[-1]
        row = []
        for x in pps:
            row.append(1.0 if pp == x else 0.0)
        for c in comps:
            row.append(1.0 if comp == c else 0.0)
        np_, nq_ = occ[p], occ[q]
        row += [np_, nq_, np_ * nq_, abs(np_ - nq_),
                1.0 / (abs(np_ - nq_) + 1e-3), lam, U, onsite_range]
        rows.append(row)
    return np.array(rows)


def main():
    lam_list = [0.16, 0.24, 0.32, 0.40, 0.48]
    U_list = [1.4, 1.8, 2.2, 2.6]
    configs = []
    idx = 0
    for lam in lam_list:
        for U in U_list:
            idx += 1
            configs.append({"name": f"c{idx:02d}_zero", "lam": lam, "U": U, "onsite": None})
            amp = 0.15 + 0.1 * (idx % 5)
            kind = idx % 4
            if kind == 0:
                vals = [amp, -amp, amp, -amp]
            elif kind == 1:
                vals = [amp, 0.0, 0.0, 0.0]
            elif kind == 2:
                vals = [amp, amp, -amp, -amp]
            else:
                vals = [amp, 0.5 * amp, -0.5 * amp, 0.0]
            configs.append({"name": f"c{idx:02d}_pot", "lam": lam, "U": U,
                            "onsite": scalar_onsite(vals)})
    configs = configs[:40]
    print("n_configs", len(configs))
    rng_gauge = np.random.default_rng(777)
    X_rich_all = []
    X_base_all = []
    Y_all = []
    config_ids = []
    copy_flags = []
    summary = []
    for cid, cfg in enumerate(configs):
        d = build_ring(lam=cfg["lam"], U=cfg["U"], onsite=cfg["onsite"])
        can = canonicalize(d)
        Fcan = can["F_i"]
        labels_i = can["labels_inter"]
        pp_i = [str(can["pp_can"][i]) for i in can["inter"]]
        occ = [float(p[2]) for p in can["pairs_can"]]
        onsite_vals = [0.0] * 4 if cfg["onsite"] is None else [float(np.real(x[0, 0])) for x in cfg["onsite"]]
        Xr = local_template_features(can["pairs_can"], d["h0"], occ, cfg["lam"], cfg["U"], onsite_vals)
        Xb = baseline_features(occ, cfg["lam"], cfg["U"], onsite_vals, pp_i, labels_i)
        Y = np.diag(Fcan)
        X_rich_all.append(Xr)
        X_base_all.append(Xb)
        Y_all.append(Y)
        config_ids.append(np.full(48, cid))
        copy_flags.append(np.zeros(48, dtype=int))
        # 局域 SU(2) 规范副本
        blocks = [random_su2(rng_gauge) for _ in range(4)]
        W = block_diag_sites(blocks)
        h0p = W @ d["h0"] @ W.conj().T
        dg = build_ring(h0=h0p, U=cfg["U"])
        cang = canonicalize(dg)
        Fg = cang["F_i"]
        Rcg = np.zeros((64, 64))
        for c, E in enumerate(can["basis_can"]):
            Ew = W @ E @ W.conj().T
            for a, Fb in enumerate(cang["basis_can"]):
                Rcg[c, a] = np.trace(Ew @ Fb).real
        Fg_full = np.zeros((64, 64))
        Fg_full[np.ix_(cang["inter"], cang["inter"])] = Fg
        Fg_orig_full = Rcg @ Fg_full @ Rcg.T
        Fg_orig_i = Fg_orig_full[np.ix_(can["inter"], can["inter"])]
        cov_res = float(np.linalg.norm(Fg_orig_i - Fcan) / np.linalg.norm(Fcan))
        # 规范副本的局域特征（使用规范模型自身的 canonical pairs 与 h0p）
        occ_g = [float(p[2]) for p in cang["pairs_can"]]
        Xrg = local_template_features(cang["pairs_can"], h0p, occ_g, cfg["lam"], cfg["U"], onsite_vals)
        Xbg = baseline_features(occ_g, cfg["lam"], cfg["U"], onsite_vals,
                                [str(cang["pp_can"][i]) for i in cang["inter"]],
                                cang["labels_inter"])
        feat_diff = float(np.linalg.norm(Xrg - Xr) / max(np.linalg.norm(Xr), 1e-30))
        X_rich_all.append(Xrg)
        X_base_all.append(Xbg)
        Y_all.append(np.diag(Fg_orig_i))
        config_ids.append(np.full(48, cid))
        copy_flags.append(np.ones(48, dtype=int))
        summary.append({
            "id": cid, "name": cfg["name"], "lam": cfg["lam"], "U": cfg["U"],
            "onsite_vals": onsite_vals, "occupancies": occ,
            "rank_exact_64": int(np.linalg.matrix_rank(d["chi_exact"].real, tol=1e-7)),
            "rank_ks_64": int(np.linalg.matrix_rank(d["chi_ks"].real, tol=1e-7)),
            "f_xc_norm": float(np.linalg.norm(Fcan)),
            "gauge_kernel_cov_rel": cov_res,
            "gauge_feature_invariance_rel": feat_diff,
        })
        print(cid, cfg["name"], "occ", np.round(occ, 4).tolist(),
              "norm", round(float(np.linalg.norm(Fcan)), 2),
              "gauge_cov", "%.2e" % cov_res, "feat_diff", "%.2e" % feat_diff)
    Xr = np.vstack(X_rich_all)
    Xb = np.vstack(X_base_all)
    Y = np.concatenate(Y_all)
    cids = np.concatenate(config_ids)
    flags = np.concatenate(copy_flags)
    print("dataset", Xr.shape, Xb.shape, Y.shape, "configs", len(configs), "samples", 2 * len(configs))
    Path("data").mkdir(exist_ok=True)
    np.savez("data/07_local_template_dataset.npz", X_rich=Xr, X_base=Xb, Y=Y,
             config_ids=cids, copy_flags=flags, n_configs=len(configs))
    Path("data/07_local_template_dataset.json").write_text(
        json.dumps({"n_configs": len(configs), "n_samples": 2 * len(configs),
                    "feature_dim_rich": int(Xr.shape[1]),
                    "feature_dim_base": int(Xb.shape[1]), "configs": summary},
                   ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
