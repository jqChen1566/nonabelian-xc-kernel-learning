import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ring4_core import I2, T_OP, adapted_basis, build_ring, sx, sy, sz


def scalar_onsite(vals):
    return [float(v) * I2 for v in vals]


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
    if np.linalg.norm(S.T @ S - np.eye(len(inter))) > 1e-8:
        raise RuntimeError("raw-to-canonical inter basis mapping is not orthogonal")
    F = S.T @ d["f_xc_i"].real @ S
    chi = S.T @ d["chi_exact_i"].real @ S
    chi_ks = S.T @ d["chi_ks_i"].real @ S
    f_H = S.T @ d["f_H_i"].real @ S
    labels_i = [labels[i] for i in inter]
    pp_i = [str(pp[i]) for i in inter]
    par_i = d["parity"][inter]
    return F, chi, chi_ks, f_H, labels_i, par_i, pp_i, pairs_can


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
    pps = ["01", "02", "03", "12", "13", "23"]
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
    for x in pps:
        row.append(1.0 if pp_pair == x else 0.0)
    row += [np_, nq_, np_ * nq_, abs(np_ - nq_), 1.0 / (abs(np_ - nq_) + 1e-3)]
    row += f_p.ravel().tolist()
    row += f_q.ravel().tolist()
    row += det + link_f + link_b
    row += [lam, U, float(np.max(onsite_vals) - np.min(onsite_vals))]
    return np.array(row)


def block_entries(F, pp_order, pp_i, labels_i):
    # 按对块顺序提取每个 8×8 块的 even/odd 位置
    out = []
    for pp in pp_order:
        sel = [i for i, x in enumerate(pp_i) if x == pp]
        # 验证顺序
        ev = [i for i in sel if labels_i[i].split("_")[-1] in ("I", "ix", "iz", "iy")]
        od = [i for i in sel if labels_i[i].split("_")[-1] in ("sy", "sx", "sz", "iI")]
        out.append((ev, od))
    return out


def main():
    base_meta = json.loads(Path("data/07_local_template_dataset.json").read_text(encoding="utf-8"))
    base_configs = base_meta["configs"]
    base_list = []
    for c in base_configs:
        onsite = None if all(v == 0.0 for v in c["onsite_vals"]) else scalar_onsite(c["onsite_vals"])
        base_list.append({"name": c["name"], "lam": c["lam"], "U": c["U"], "onsite": onsite,
                          "onsite_vals": c["onsite_vals"]})
    rng = np.random.default_rng(20261226)
    cand = []
    lam_choices = [0.36, 0.42, 0.48, 0.50]
    U_choices = [1.35, 1.6, 1.85]
    for k in range(24):
        lam = lam_choices[k % len(lam_choices)]
        U = U_choices[(k // len(lam_choices)) % len(U_choices)]
        if k % 3 == 0:
            vals = [0.0, 0.0, 0.0, 0.0]
        elif k % 3 == 1:
            vals = rng.uniform(-0.6, 0.6, 4).tolist()
        else:
            amp = float(rng.uniform(0.2, 0.6))
            pat = k % 4
            if pat == 0:
                vals = [amp, -amp, amp, -amp]
            elif pat == 1:
                vals = [amp, 0.0, 0.0, 0.0]
            elif pat == 2:
                vals = [amp, amp, -amp, -amp]
            else:
                vals = [amp, 0.5 * amp, -0.5 * amp, 0.0]
        cand.append({"name": f"nd{k:02d}", "lam": lam, "U": U,
                     "onsite": None if all(v == 0.0 for v in vals) else scalar_onsite(vals),
                     "onsite_vals": [float(v) for v in vals]})
    cand_data = []
    for cfg in cand:
        d = build_ring(lam=cfg["lam"], U=cfg["U"], onsite=cfg["onsite"])
        F, chi_can, chi_ks_can, f_H_can, labels_i, par_i, pp_i, pairs_can = canonicalize(d)
        gap = abs(pairs_can[0][2] - pairs_can[1][2])
        cand_data.append((gap, cfg, d, F, labels_i, par_i, pp_i, pairs_can))
    cand_data.sort(key=lambda x: x[0])
    chosen_new = cand_data[:20]
    print("selected near-degenerate gaps", [round(x[0], 6) for x in chosen_new])
    new_list = [x[1] for x in chosen_new]

    all_configs = base_list + new_list
    n_cfg = len(all_configs)
    print("total configs", n_cfg)
    out = {"n_configs": n_cfg, "configs": []}
    F_all = np.zeros((n_cfg, 48, 48))
    chi_exact_all = np.zeros((n_cfg, 48, 48))
    chi_ks_all = np.zeros((n_cfg, 48, 48))
    f_H_all = np.zeros((n_cfg, 48, 48))
    X_blocks = []
    Y_blocks = []
    block_cfg_ids = []
    pp_order = ["01", "02", "03", "12", "13", "23"]
    for cid, cfg in enumerate(all_configs):
        d = build_ring(lam=cfg["lam"], U=cfg["U"], onsite=cfg["onsite"])
        F, chi_can, chi_ks_can, f_H_can, labels_i, par_i, pp_i, pairs_can = canonicalize(d)
        occ = [float(p[2]) for p in pairs_can]
        onsite_vals = cfg["onsite_vals"]
        # 验证对块顺序与标签
        pp_feats = [pp_local_features(pairs_can, d["h0"], occ, cfg["lam"], cfg["U"], onsite_vals, ppo)
                    for ppo in pp_order]
        # 每个对块 even/odd 索引（在 48 维中的位置）
        block_idx = []
        for ppo in pp_order:
            sel = [i for i, x in enumerate(pp_i) if x == ppo]
            ev = [i for i in sel if labels_i[i].split("_")[-1] in ("I", "ix", "iz", "iy")]
            od = [i for i in sel if labels_i[i].split("_")[-1] in ("sy", "sx", "sz", "iI")]
            block_idx.append((ev, od))
        for a_idx in range(6):
            eva, oda = block_idx[a_idx]
            for b_idx in range(6):
                evb, odb = block_idx[b_idx]
                rel = [1.0 if a_idx == b_idx else 0.0,
                       1.0 if len(set(pp_order[a_idx]) & set(pp_order[b_idx])) == 1 else 0.0,
                       1.0 if not (set(pp_order[a_idx]) & set(pp_order[b_idx])) else 0.0]
                feat = np.concatenate([pp_feats[a_idx], pp_feats[b_idx], rel])
                even_block = F[np.ix_(eva, evb)].ravel()
                odd_block = F[np.ix_(oda, odb)].ravel()
                y = np.concatenate([even_block, odd_block])
                X_blocks.append(feat)
                Y_blocks.append(y)
                block_cfg_ids.append(cid)
        F_all[cid] = F
        chi_exact_all[cid] = chi_can
        chi_ks_all[cid] = chi_ks_can
        f_H_all[cid] = f_H_can
        out["configs"].append({
            "id": cid, "name": cfg["name"], "lam": cfg["lam"], "U": cfg["U"],
            "onsite_vals": onsite_vals, "occupancies": occ,
            "pair_gap": float(abs(occ[0] - occ[1])),
            "f_xc_norm": float(np.linalg.norm(F)),
        })
        if cid < 40 or cid % 5 == 0:
            print(cid, cfg["name"], "gap", round(abs(occ[0] - occ[1]), 6),
                  "norm", round(float(np.linalg.norm(F)), 2))
    X = np.array(X_blocks)
    Y = np.array(Y_blocks)
    cids = np.array(block_cfg_ids)
    print("block dataset", X.shape, Y.shape)
    np.savez("data/10_block_tensor_dataset.npz", X=X, Y=Y, config_ids=cids,
             F=F_all, chi_exact=chi_exact_all, chi_ks=chi_ks_all, f_H=f_H_all,
             pp_order=np.array(pp_order))
    Path("data/10_block_tensor_dataset.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
