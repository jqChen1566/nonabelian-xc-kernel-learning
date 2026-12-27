import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ring4_core import I2, T_OP, adapted_basis, build_ring, sx, sy, sz

PP_ORDER = ["01", "02", "03", "12", "13", "23"]
EV_LOCAL = [0, 2, 3, 7]
OD_LOCAL = [1, 4, 5, 6]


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
    _ab, basis_can, labels, par, blocks, pp = adapted_basis(pairs_can)
    R = np.zeros((64, 64))
    for c, E in enumerate(d["basis"]):
        for a, Fb in enumerate(basis_can):
            R[c, a] = np.trace(E @ Fb).real
    inter = d["inter_idx"]
    S = R[np.ix_(inter, inter)]
    F = S.T @ d["f_xc_i"].real @ S
    chi = S.T @ d["chi_exact_i"].real @ S
    chi_ks = S.T @ d["chi_ks_i"].real @ S
    f_H = S.T @ d["f_H_i"].real @ S
    labels_i = [labels[i] for i in inter]
    pp_i = [str(pp[i]) for i in inter]
    return {"F_i": F, "chi_i": chi, "chi_ks_i": chi_ks, "f_H_i": f_H,
            "labels_i": labels_i, "pp_i": pp_i, "pairs_can": pairs_can,
            "basis_can": basis_can, "inter": inter}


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
    lf = []
    lb = []
    for s in range(4):
        G = Vs[p][s].conj().T @ Vs[q][s]
        det.append(float(np.linalg.norm(G)))
        j = (s + 1) % 4
        Mf = h0[2 * s:2 * s + 2, 2 * j:2 * j + 2]
        Mb = h0[2 * j:2 * j + 2, 2 * s:2 * s + 2]
        Lf = Vs[p][s].conj().T @ Mf @ Vs[q][j]
        Lb = Vs[p][j].conj().T @ Mb @ Vs[q][s]
        lf.append(float(np.linalg.norm(Lf)))
        lb.append(float(np.linalg.norm(Lb)))
    np_, nq_ = occ[p], occ[q]
    row = [1.0 if pp_pair == x else 0.0 for x in PP_ORDER]
    row += [np_, nq_, np_ * nq_, abs(np_ - nq_), 1.0 / (abs(np_ - nq_) + 1e-3)]
    row += f_p.ravel().tolist() + f_q.ravel().tolist()
    row += det + lf + lb + [lam, U, float(np.max(onsite_vals) - np.min(onsite_vals))]
    return np.array(row)


def block_indices(labels_i, pp_i):
    idx = {}
    for ppo in PP_ORDER:
        sel = [i for i, x in enumerate(pp_i) if x == ppo]
        idx[ppo] = ([i for i in sel if labels_i[i].split("_")[-1] in ("I", "ix", "iz", "iy")],
                    [i for i in sel if labels_i[i].split("_")[-1] in ("sy", "sx", "sz", "iI")])
    return idx


def features_and_targets(d, can, cfg, F, labels_i, pp_i):
    occ = [float(p[2]) for p in can["pairs_can"]]
    pp_feats = [pp_local_features(can["pairs_can"], d["h0"], occ, cfg["lam"], cfg["U"],
                                  cfg["onsite_vals"], ppo) for ppo in PP_ORDER]
    idx = block_indices(labels_i, pp_i)
    Xrows = []
    YF = []
    YC = []
    for a in range(6):
        for b in range(6):
            rel = [1.0 if a == b else 0.0,
                   1.0 if len(set(PP_ORDER[a]) & set(PP_ORDER[b])) == 1 else 0.0,
                   1.0 if not (set(PP_ORDER[a]) & set(PP_ORDER[b])) else 0.0]
            Xrows.append(np.concatenate([pp_feats[a], pp_feats[b], rel]))
            eva, oda = idx[PP_ORDER[a]]
            evb, odb = idx[PP_ORDER[b]]
            YF.append(np.concatenate([F[np.ix_(eva, evb)].ravel(), F[np.ix_(oda, odb)].ravel()]))
            YC.append(np.concatenate([can["chi_i"][np.ix_(eva, evb)].ravel(),
                                      can["chi_i"][np.ix_(oda, odb)].ravel()]))
    return np.array(Xrows), np.array(YF), np.array(YC), occ


def main():
    z15 = np.load("data/15_targeted_expanded_dataset.npz", allow_pickle=True)
    meta15 = json.loads(Path("data/15_targeted_expanded_dataset.json").read_text(encoding="utf-8"))
    X_list = [z15["X"]]
    YF_list = [z15["YF"]]
    YC_list = [z15["YC"]]
    F_list = [z15["F"][k] for k in range(180)]
    chi_list = [z15["chi_exact"][k] for k in range(180)]
    chik_list = [z15["chi_ks"][k] for k in range(180)]
    fh_list = [z15["f_H"][k] for k in range(180)]
    configs = list(meta15["configs"])
    rng = np.random.default_rng(20261229)
    cfgs = []
    # 10 强单点势 + 高 U/中低 lambda
    for k in range(10):
        lam = float(rng.uniform(0.15, 0.30))
        U = float(rng.uniform(1.8, 2.8))
        amp = float(rng.uniform(0.50, 0.80))
        vals = [amp, 0.0, 0.0, 0.0] if k % 2 == 0 else [0.0, amp, 0.0, 0.0]
        cfgs.append((f"t_strong{k:02d}", lam, U, vals))
    # 10 极近简并零势/弱势
    for k in range(10):
        lam = float(rng.uniform(0.16, 0.22))
        U = float(rng.uniform(1.30, 1.60))
        vals = [0.0, 0.0, 0.0, 0.0] if k % 2 == 0 else rng.uniform(-0.08, 0.08, 4).tolist()
        cfgs.append((f"t_nd{k:02d}", lam, U, vals))
    # 10 随机位点势
    for k in range(10):
        lam = float(rng.uniform(0.25, 0.40))
        U = float(rng.uniform(1.7, 2.2))
        vals = rng.uniform(-0.38, 0.38, 4).tolist()
        cfgs.append((f"t_rand{k:02d}", lam, U, vals))
    new_records = []
    new_X_by_cid = {}
    for k, (name, lam, U, vals) in enumerate(cfgs):
        cfg = {"name": name, "lam": lam, "U": U,
               "onsite": None if all(v == 0.0 for v in vals) else scalar_onsite(vals),
               "onsite_vals": [float(v) for v in vals]}
        d = build_ring(lam=cfg["lam"], U=cfg["U"], onsite=cfg["onsite"])
        can = canonicalize(d)
        F = can["F_i"]
        Xr, YF, YC, occ = features_and_targets(d, can, cfg, F, can["labels_i"], can["pp_i"])
        cid = len(configs)
        configs.append({"id": cid, "name": name, "lam": lam, "U": U,
                        "onsite_vals": cfg["onsite_vals"], "occupancies": occ,
                        "pair_gap": float(abs(occ[0] - occ[1])),
                        "f_xc_norm": float(np.linalg.norm(F))})
        X_list.append(Xr); new_X_by_cid[cid] = Xr
        YF_list.append(YF); YC_list.append(YC)
        F_list.append(F); chi_list.append(can["chi_i"])
        chik_list.append(can["chi_ks_i"]); fh_list.append(can["f_H_i"])
        new_records.append((cid, cfg, d, can, F))
        if k % 10 == 0:
            print("new", cid, name, "gap", round(abs(occ[0] - occ[1]), 5),
                  "norm", round(float(np.linalg.norm(F)), 1))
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
        Xg, _, _, _ = features_and_targets(dg, cang, cfg, cang["F_i"], cang["labels_i"], cang["pp_i"])
        base_X = new_X_by_cid[cid]
        feat_diff = float(np.linalg.norm(Xg - base_X) / np.linalg.norm(base_X))
        gauge_records.append({"cid": cid, "gauge_kernel_cov_rel": cov_res,
                              "gauge_feature_invariance_rel": feat_diff})
    X = np.vstack(X_list); YF = np.vstack(YF_list); YC = np.vstack(YC_list)
    F_all = np.array(F_list); chi_all = np.array(chi_list)
    chik_all = np.array(chik_list); fh_all = np.array(fh_list)
    gaps_new = [c["pair_gap"] for c in configs[180:]]
    total_gauge = len(meta15["gauge_copies"]) + len(gauge_records)
    print("dataset18", X.shape, YC.shape, "configs", len(configs),
          "new gauge", len(gauge_records), "total gauge", total_gauge,
          "new gap min/max", min(gaps_new), max(gaps_new),
          "new low<0.002", int(sum(1 for g in gaps_new if g < 0.002)),
          "gauge cov max", max(g["gauge_kernel_cov_rel"] for g in gauge_records),
          "feat diff max", max(g["gauge_feature_invariance_rel"] for g in gauge_records))
    np.savez("data/18_tail_extra_dataset.npz", X=X, YF=YF, YC=YC,
             F=F_all, chi_exact=chi_all, chi_ks=chik_all, f_H=fh_all)
    out = {"n_configs": len(configs), "n_gauge_copies": total_gauge,
           "new_gauge_copies": len(gauge_records), "configs": configs,
           "gauge_copies": gauge_records,
           "new_gaps_min": min(gaps_new), "new_gaps_max": max(gaps_new)}
    Path("data/18_tail_extra_dataset.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
