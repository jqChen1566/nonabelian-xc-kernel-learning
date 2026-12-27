import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ring4_core import I2, T_OP, adapted_basis, build_ring, sx, sy, sz

EV_LOCAL = [0, 2, 3, 7]
OD_LOCAL = [1, 4, 5, 6]
PP_ORDER = ["01", "02", "03", "12", "13", "23"]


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
    ab_can, basis_can, labels, par, blocks, pp = adapted_basis(pairs_can)
    R = np.zeros((64, 64))
    for c, E in enumerate(d["basis"]):
        for a, Fb in enumerate(basis_can):
            R[c, a] = np.trace(E @ Fb).real
    inter = d["inter_idx"]
    S = R[np.ix_(inter, inter)]
    if np.linalg.norm(S.T @ S - np.eye(len(inter))) > 1e-8:
        raise RuntimeError("raw-to-canonical inter mapping is not orthogonal")
    F = S.T @ d["f_xc_i"].real @ S
    chi = S.T @ d["chi_exact_i"].real @ S
    chi_ks = S.T @ d["chi_ks_i"].real @ S
    f_H = S.T @ d["f_H_i"].real @ S
    labels_i = [labels[i] for i in inter]
    pp_i = [str(pp[i]) for i in inter]
    return {
        "F_i": F, "chi_i": chi, "chi_ks_i": chi_ks, "f_H_i": f_H,
        "labels_can": labels, "labels_i": labels_i, "pp_i": pp_i,
        "pairs_can": pairs_can, "basis_can": basis_can, "inter": inter,
    }


def pp_local_features(pairs, h0, occ, lam, U, onsite_vals, pp_pair):
    p, q = int(pp_pair[0]), int(pp_pair[1])
    Vs = [[None] * 4 for _ in range(4)]
    for pi, (a, b, _o) in enumerate(pairs):
        for s in range(4):
            Vs[pi][s] = np.column_stack([a[2 * s:2 * s + 2], b[2 * s:2 * s + 2]])
    def site_feats(pi):
        out = np.zeros((4, 3))
        for s in range(4):
            V = Vs[pi][s]
            D = V @ V.conj().T
            Ppair = V.conj().T @ V
            m = np.array([np.trace(D @ sig).real for sig in (sx, sy, sz)])
            pv = np.array([np.trace(Ppair @ sig).real for sig in (sx, sy, sz)])
            out[s] = [float(np.trace(D).real), float(np.linalg.norm(m)), float(np.linalg.norm(pv))]
        return out
    f_p = site_feats(p)
    f_q = site_feats(q)
    det = []
    link_f = []
    link_b = []
    for s in range(4):
        G = Vs[p][s].conj().T @ Vs[q][s]
        det.append(float(np.linalg.norm(G)))
        j = (s + 1) % 4
        Mf = h0[2 * s:2 * s + 2, 2 * j:2 * j + 2]
        Mb = h0[2 * j:2 * j + 2, 2 * s:2 * s + 2]
        Lf = Vs[p][s].conj().T @ Mf @ Vs[q][j]
        Lb = Vs[p][j].conj().T @ Mb @ Vs[q][s]
        link_f.append(float(np.linalg.norm(Lf)))
        link_b.append(float(np.linalg.norm(Lb)))
    np_, nq_ = occ[p], occ[q]
    row = []
    for x in PP_ORDER:
        row.append(1.0 if pp_pair == x else 0.0)
    row += [np_, nq_, np_ * nq_, abs(np_ - nq_), 1.0 / (abs(np_ - nq_) + 1e-3)]
    row += f_p.ravel().tolist() + f_q.ravel().tolist()
    row += det + link_f + link_b
    row += [lam, U, float(np.max(onsite_vals) - np.min(onsite_vals))]
    return np.array(row)


def block_indices(F, labels_i, pp_i):
    idx = {}
    for ppo in PP_ORDER:
        sel = [i for i, x in enumerate(pp_i) if x == ppo]
        ev = [i for i in sel if labels_i[i].split("_")[-1] in ("I", "ix", "iz", "iy")]
        od = [i for i in sel if labels_i[i].split("_")[-1] in ("sy", "sx", "sz", "iI")]
        idx[ppo] = (ev, od)
    return idx


def features_and_targets(d, can, cfg, F, labels_i, pp_i):
    occ = [float(p[2]) for p in can["pairs_can"]]
    onsite_vals = cfg["onsite_vals"]
    pp_feats = [pp_local_features(can["pairs_can"], d["h0"], occ, cfg["lam"], cfg["U"], onsite_vals, ppo)
                for ppo in PP_ORDER]
    idx = block_indices(F, labels_i, pp_i)
    rows = []
    yF = []
    yC = []
    for a in range(6):
        eva, oda = idx[PP_ORDER[a]]
        for b in range(6):
            evb, odb = idx[PP_ORDER[b]]
            rel = [1.0 if a == b else 0.0,
                   1.0 if len(set(PP_ORDER[a]) & set(PP_ORDER[b])) == 1 else 0.0,
                   1.0 if not (set(PP_ORDER[a]) & set(PP_ORDER[b])) else 0.0]
            rows.append(np.concatenate([pp_feats[a], pp_feats[b], rel]))
            yF.append(np.concatenate([F[np.ix_(eva, evb)].ravel(), F[np.ix_(oda, odb)].ravel()]))
            # 响应块目标在调用方用 chi 另外提取
    return np.array(rows), np.array(yF), occ


def chi_blocks_for(chi, idx):
    vals = []
    for a in range(6):
        eva, oda = idx[PP_ORDER[a]]
        for b in range(6):
            evb, odb = idx[PP_ORDER[b]]
            vals.append(np.concatenate([chi[np.ix_(eva, evb)].ravel(), chi[np.ix_(oda, odb)].ravel()]))
    return np.array(vals)


def main():
    z10 = np.load("data/10_block_tensor_dataset.npz", allow_pickle=True)
    meta10 = json.loads(Path("data/10_block_tensor_dataset.json").read_text(encoding="utf-8"))
    X_list = [z10["X"]]
    YF_list = [z10["Y"]]
    # 旧 chi 块目标需要从 chi_exact 提取：旧块顺序与 10 相同（6×6，局部 ev/od）
    def blocks_from_chi_arr(chi_arr):
        n = chi_arr.shape[0]
        out = np.zeros((n * 36, 32))
        for cid in range(n):
            chi = chi_arr[cid]
            k = 0
            for a in range(6):
                for b in range(6):
                    ev = chi[np.ix_([a * 8 + x for x in EV_LOCAL], [b * 8 + x for x in EV_LOCAL])].ravel()
                    od = chi[np.ix_([a * 8 + x for x in OD_LOCAL], [b * 8 + x for x in OD_LOCAL])].ravel()
                    out[cid * 36 + k] = np.concatenate([ev, od])
                    k += 1
        return out
    YC_list = [blocks_from_chi_arr(z10["chi_exact"])]
    F_list = [z10["F"][k] for k in range(60)]
    chi_list = [z10["chi_exact"][k] for k in range(60)]
    chik_list = [z10["chi_ks"][k] for k in range(60)]
    fh_list = [z10["f_H"][k] for k in range(60)]
    configs = list(meta10["configs"])
    rng = np.random.default_rng(20261227)
    n_new = 60
    new_cfgs = []
    for k in range(n_new):
        lam = float(rng.uniform(0.12, 0.52))
        U = float(rng.uniform(1.25, 2.75))
        mode = k % 5
        if mode == 0:
            vals = [0.0, 0.0, 0.0, 0.0]
        elif mode == 1:
            vals = rng.uniform(-0.65, 0.65, 4).tolist()
        else:
            amp = float(rng.uniform(0.15, 0.65))
            pat = k % 4
            if pat == 0:
                vals = [amp, -amp, amp, -amp]
            elif pat == 1:
                vals = [amp, 0.0, 0.0, 0.0]
            elif pat == 2:
                vals = [amp, amp, -amp, -amp]
            else:
                vals = [amp, 0.5 * amp, -0.5 * amp, 0.0]
        onsite = None if all(v == 0.0 for v in vals) else scalar_onsite(vals)
        new_cfgs.append({"name": f"r{k:02d}", "lam": lam, "U": U, "onsite": onsite,
                         "onsite_vals": [float(v) for v in vals]})
    new_records = []
    new_X_by_cid = {}
    for k, cfg in enumerate(new_cfgs):
        d = build_ring(lam=cfg["lam"], U=cfg["U"], onsite=cfg["onsite"])
        can = canonicalize(d)
        F = can["F_i"]
        labels_i = can["labels_i"]
        pp_i = can["pp_i"]
        idx = block_indices(F, labels_i, pp_i)
        Xr, YF, occ = features_and_targets(d, can, cfg, F, labels_i, pp_i)
        YC = chi_blocks_for(can["chi_i"], idx)
        cid = len(configs)
        configs.append({"id": cid, "name": cfg["name"], "lam": cfg["lam"], "U": cfg["U"],
                        "onsite_vals": cfg["onsite_vals"], "occupancies": occ,
                        "pair_gap": float(abs(occ[0] - occ[1])),
                        "f_xc_norm": float(np.linalg.norm(F))})
        X_list.append(Xr)
        new_X_by_cid[cid] = Xr
        YF_list.append(YF)
        YC_list.append(YC)
        F_list.append(F)
        chi_list.append(can["chi_i"])
        chik_list.append(can["chi_ks_i"])
        fh_list.append(can["f_H_i"])
        new_records.append((cid, cfg, d, can, F))
        if k % 10 == 0:
            print("new", cid, cfg["name"], "gap", round(abs(occ[0] - occ[1]), 5),
                  "norm", round(float(np.linalg.norm(F)), 1))
    # 对其中 20 个新配置生成局域 SU(2) 规范副本并验证协变/特征不变性
    gauge_records = []
    for cid, cfg, d, can, F in new_records[:20]:
        blocks = [random_su2(rng) for _ in range(4)]
        W = block_diag_sites(blocks)
        h0p = W @ d["h0"] @ W.conj().T
        dg = build_ring(h0=h0p, U=cfg["U"])
        cang = canonicalize(dg)
        R = np.zeros((64, 64))
        for c, E in enumerate(can["basis_can"]):
            Ew = W @ E @ W.conj().T
            for a, Fb in enumerate(cang["basis_can"]):
                R[c, a] = np.trace(Ew @ Fb).real
        Fg64 = np.zeros((64, 64))
        Fg64[np.ix_(cang["inter"], cang["inter"])] = cang["F_i"]
        Fg_orig = (R @ Fg64 @ R.T)[np.ix_(can["inter"], can["inter"])]
        cov_res = float(np.linalg.norm(Fg_orig - F) / np.linalg.norm(F))
        Xg, YFg, occg = features_and_targets(dg, cang, cfg, cang["F_i"], cang["labels_i"], cang["pp_i"])
        base_X = new_X_by_cid[cid]
        feat_diff = float(np.linalg.norm(Xg - base_X) / np.linalg.norm(base_X))
        gauge_records.append({"cid": cid, "gauge_kernel_cov_rel": cov_res,
                              "gauge_feature_invariance_rel": feat_diff})
        if cid % 5 == 0:
            print("gauge", cid, "cov", "%.2e" % cov_res, "feat_diff", "%.2e" % feat_diff)
    X = np.vstack(X_list)
    YF = np.vstack(YF_list)
    YC = np.vstack(YC_list)
    F_all = np.array(F_list)
    chi_all = np.array(chi_list)
    chik_all = np.array(chik_list)
    fh_all = np.array(fh_list)
    print("expanded", X.shape, YF.shape, YC.shape, "configs", len(configs), "gauge copies", len(gauge_records))
    np.savez("data/13_expanded_response_dataset.npz", X=X, YF=YF, YC=YC,
             F=F_all, chi_exact=chi_all, chi_ks=chik_all, f_H=fh_all)
    out = {
        "n_configs": len(configs), "n_gauge_copies": len(gauge_records),
        "configs": configs, "gauge_copies": gauge_records,
        "max_gauge_cov_rel": max(g["gauge_kernel_cov_rel"] for g in gauge_records),
        "max_gauge_feat_rel": max(g["gauge_feature_invariance_rel"] for g in gauge_records),
    }
    Path("data/13_expanded_response_dataset.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
