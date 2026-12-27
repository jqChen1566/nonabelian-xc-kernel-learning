import json
from pathlib import Path

import numpy as np

sx = np.array([[0, 1], [1, 0]], dtype=complex)
sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
sz = np.array([[1, 0], [0, -1]], dtype=complex)
I2 = np.eye(2, dtype=complex)
taux = np.array([[0, 1], [1, 0]], dtype=complex)
tauy = np.array([[0, -1j], [1j, 0]], dtype=complex)
tauz = np.array([[1, 0], [0, -1]], dtype=complex)
T_SPIN = np.kron(1j * sy, I2)

NS = 4
T = 1.0
LAM = 0.4
U = 2.0
N_PART = 3
STATES = [s for s in range(1 << NS) if bin(s).count("1") == N_PART]
POS = {s: i for i, s in enumerate(STATES)}


def one_body_site(delta):
    return T * np.kron(I2, taux) + LAM * np.kron(sx, tauy) + delta * np.kron(I2, tauz)


def tau_matrix(X):
    return T_SPIN @ X.conj() @ T_SPIN.conj().T


def ann(state, p):
    if not (state >> p) & 1:
        return None
    sign = -1 if bin(state & ((1 << p) - 1)).count("1") % 2 else 1
    return sign, state ^ (1 << p)


def cre(state, p):
    if (state >> p) & 1:
        return None
    sign = -1 if bin(state & ((1 << p) - 1)).count("1") % 2 else 1
    return sign, state | (1 << p)


def many_body_onebody(h_one):
    H = np.zeros((len(STATES), len(STATES)), dtype=complex)
    for p in range(NS):
        for q in range(NS):
            c = h_one[p, q]
            if abs(c) < 1e-14:
                continue
            for s in STATES:
                a = ann(s, q)
                if a is None:
                    continue
                sq, s1 = a
                b = cre(s1, p)
                if b is None:
                    continue
                sp, s2 = b
                H[POS[s2], POS[s]] += c * sq * sp
    return H


def many_body(h_one):
    H = many_body_onebody(h_one)
    for site in range(2):
        up = site
        dn = 2 + site
        for s in STATES:
            if ((s >> up) & 1) and ((s >> dn) & 1):
                H[POS[s], POS[s]] += U
    return H


def one_rdm_state(psi):
    gamma = np.zeros((NS, NS), dtype=complex)
    for p in range(NS):
        for q in range(NS):
            val = 0.0
            for s in STATES:
                a = ann(s, p)
                if a is None:
                    continue
                sp1, s1 = a
                b = cre(s1, q)
                if b is None:
                    continue
                sq1, s2 = b
                val += np.conj(psi[POS[s2]]) * psi[POS[s]] * sq1 * sp1
            gamma[p, q] = val
    return gamma


def exact_rho(H0, V_site, step):
    H = H0 + step * many_body_onebody(V_site)
    ev, vecs = np.linalg.eigh(H)
    order = np.argsort(ev)
    return 0.5 * (one_rdm_state(vecs[:, order[0]]) + one_rdm_state(vecs[:, order[1]]))


def ks_rho(h_ks, V_site, step):
    ev, vecs = np.linalg.eigh(h_ks + step * V_site)
    order = np.argsort(ev)
    C = vecs[:, order]
    rho = C[:, 0:2] @ C[:, 0:2].conj().T
    rho += 0.5 * (C[:, 2:3] @ C[:, 2:3].conj().T + C[:, 3:4] @ C[:, 3:4].conj().T)
    return rho


def kramers_pairs(U_orb):
    pairs = []
    used = set()
    for i in range(NS):
        if i in used:
            continue
        j = None
        best = 0.0
        for k in range(NS):
            if k == i or k in used:
                continue
            ov = abs(np.vdot(U_orb[:, k], T_SPIN @ U_orb[:, i].conj()))
            if ov > best:
                best = ov
                j = k
        assert best > 1.0 - 1e-8, (i, best)
        a = U_orb[:, i].copy()
        a = a / np.linalg.norm(a)
        b = T_SPIN @ a.conj()
        b = b / np.linalg.norm(b)
        pairs.append((a, b))
        used.add(i)
        used.add(j)
    return pairs


def adapted_basis(pairs):
    ab = np.column_stack([np.column_stack(p) for p in pairs])
    basis = []
    labels = []
    parity = []
    blocks = []
    for p in range(len(pairs)):
        for name, M in [("I", I2 / np.sqrt(2.0)), ("x", sx / np.sqrt(2.0)),
                        ("y", sy / np.sqrt(2.0)), ("z", sz / np.sqrt(2.0))]:
            C = np.zeros((NS, NS), dtype=complex)
            C[2 * p:2 * p + 2, 2 * p:2 * p + 2] = M
            E = ab @ C @ ab.conj().T
            basis.append(E)
            labels.append(f"intra{p}_{name}")
            parity.append(1 if name == "I" else -1)
            blocks.append("intra")
    for name, A in [("I", np.eye(2)), ("sy", sy), ("ix", 1j * sx), ("iz", 1j * sz),
                    ("sx", sx), ("sz", sz), ("iI", 1j * np.eye(2)), ("iy", 1j * sy)]:
        C = np.zeros((NS, NS), dtype=complex)
        C[0:2, 2:4] = A
        C[2:4, 0:2] = A.conj().T
        C = C / np.sqrt(np.trace(C @ C))
        X = ab @ C @ ab.conj().T
        par = tau_matrix(X)
        if np.linalg.norm(par - X) < 1e-8:
            parity.append(1)
        elif np.linalg.norm(par + X) < 1e-8:
            parity.append(-1)
        else:
            raise RuntimeError(f"inter-pair basis element is not T-adapted: {name}")
        basis.append(X)
        labels.append(f"inter_{name}")
        blocks.append("inter")
    return basis, labels, parity, blocks


def site_hermitian_basis():
    basis = []
    labels = []
    for i in range(NS):
        E = np.zeros((NS, NS), dtype=complex)
        E[i, i] = 1.0
        basis.append(E)
        labels.append(f"diag{i}")
    for i in range(NS):
        for j in range(i + 1, NS):
            E = np.zeros((NS, NS), dtype=complex)
            E[i, j] = E[j, i] = 1.0 / np.sqrt(2.0)
            basis.append(E)
            labels.append(f"sym{i}{j}")
    for i in range(NS):
        for j in range(i + 1, NS):
            E = np.zeros((NS, NS), dtype=complex)
            E[i, j] = -1j / np.sqrt(2.0)
            E[j, i] = 1j / np.sqrt(2.0)
            basis.append(E)
            labels.append(f"anti{i}{j}")
    return basis, labels


def response_matrices(H0, h_s, basis, step):
    n = len(basis)
    chi_exact = np.zeros((n, n))
    chi_ks = np.zeros((n, n))
    for b, E in enumerate(basis):
        rp = exact_rho(H0, E, step)
        rm = exact_rho(H0, E, -step)
        dr = (rp - rm) / (2 * step)
        rpk = ks_rho(h_s, E, step)
        rmk = ks_rho(h_s, E, -step)
        drk = (rpk - rmk) / (2 * step)
        for a, F in enumerate(basis):
            chi_exact[a, b] = np.trace(F @ dr).real
            chi_ks[a, b] = np.trace(F @ drk).real
    return 0.5 * (chi_exact + chi_exact.T), 0.5 * (chi_ks + chi_ks.T)


def physical_channels():
    P_L = np.kron(I2, np.diag([1.0, 0.0]))
    P_R = np.kron(I2, np.diag([0.0, 1.0]))
    curr_site = np.array([[0, 1], [-1, 0]], dtype=complex)
    return {
        "n_L": P_L,
        "n_R": P_R,
        "m_L_z": np.kron(sz, np.diag([1.0, 0.0])),
        "m_L_x": np.kron(sx, np.diag([1.0, 0.0])),
        "m_L_y": np.kron(sy, np.diag([1.0, 0.0])),
        "m_R_z": np.kron(sz, np.diag([0.0, 1.0])),
        "j_p": 1j * T * np.kron(I2, curr_site),
        "j_s_z": 1j * T * np.kron(sz, curr_site),
        "j_s_x": 1j * T * np.kron(sx, curr_site),
    }


def make_state(delta):
    h_ext = one_body_site(delta)
    H0 = many_body(h_ext)
    ev, vecs = np.linalg.eigh(H0)
    order = np.argsort(ev)
    ev = ev[order]
    vecs = vecs[:, order]
    assert abs(ev[0] - ev[1]) < 1e-9
    gap3 = float(ev[2] - ev[0])
    rho_ens = 0.5 * (one_rdm_state(vecs[:, 0]) + one_rdm_state(vecs[:, 1]))
    w, U_w = np.linalg.eigh(rho_ens)
    order_w = np.argsort(w)[::-1]
    w = w[order_w]
    U_orb = U_w[:, order_w]
    pairs = kramers_pairs(U_orb)
    occ_pair = [float(np.trace(np.outer(a, a.conj()) @ rho_ens).real) for a, b in pairs]
    pair_order = np.argsort(occ_pair)[::-1]
    pairs = [pairs[i] for i in pair_order]
    occ_pair = [occ_pair[i] for i in pair_order]
    ab = np.column_stack([np.column_stack(p) for p in pairs])
    assert np.allclose(ab.conj().T @ ab, np.eye(NS), atol=1e-8)
    rho_nat = ab.conj().T @ rho_ens @ ab
    diag_occ = np.diag(rho_nat).real
    assert np.allclose(rho_nat - np.diag(np.diag(rho_nat)), 0.0, atol=1e-8)
    assert abs(diag_occ[0] - diag_occ[1]) < 1e-8
    assert abs(diag_occ[2] - diag_occ[3]) < 1e-8
    basis, labels, parity, blocks = adapted_basis(pairs)
    G = np.zeros((16, 16), dtype=complex)
    for i, A in enumerate(basis):
        for j, B in enumerate(basis):
            G[i, j] = np.trace(A @ B)
    assert np.allclose(G, np.eye(16), atol=1e-8)
    return {
        "delta": delta, "h_ext": h_ext, "H0": H0, "ground_energy": [float(ev[0]), float(ev[1])],
        "gap_to_third": gap3, "occupancies": [float(x) for x in diag_occ],
        "pair_occupancies": [float(x) for x in occ_pair], "ab": ab,
        "basis": basis, "labels": labels, "parity": np.array(parity), "blocks": np.array(blocks),
    }


def analyze(delta, gap_ks, step=1e-5, detail=True):
    state = make_state(delta)
    ab = state["ab"]
    H0 = state["H0"]
    basis = state["basis"]
    labels = state["labels"]
    parity = state["parity"]
    blocks = state["blocks"]
    h_s_site = ab @ np.diag([-gap_ks, -gap_ks, 0.0, 0.0]).astype(complex) @ ab.conj().T
    chi_exact, chi_ks = response_matrices(H0, h_s_site, basis, step)

    PL = np.zeros((NS, NS), dtype=complex)
    PR = np.zeros((NS, NS), dtype=complex)
    for p in [0, 2]:
        PL[p, p] = 1.0
    for p in [1, 3]:
        PR[p, p] = 1.0
    proj = np.zeros((16, 2))
    for a, F in enumerate(basis):
        proj[a, 0] = np.trace(F @ PL).real
        proj[a, 1] = np.trace(F @ PR).real
    f_H = 0.5 * U * (proj @ proj.T)

    we, Ve = np.linalg.eigh(chi_exact)
    wk, Vk = np.linalg.eigh(chi_ks)
    tol = 1e-7
    supp_e = np.abs(we) > tol
    supp_k = np.abs(wk) > tol
    rank_e = int(supp_e.sum())
    rank_k = int(supp_k.sum())
    Ue = Ve[:, supp_e]
    Uk = Vk[:, supp_k]
    overlap = np.linalg.svd(Ue.T @ Uk, compute_uv=False)
    null_overlap = np.linalg.svd(Ve[:, ~supp_e].T @ Vk[:, ~supp_k], compute_uv=False)
    chi_exact_S = Ue.T @ chi_exact @ Ue
    chi_ks_S = Ue.T @ chi_ks @ Ue
    f_H_S = Ue.T @ f_H @ Ue
    inv_exact = np.linalg.inv(chi_exact_S)
    inv_ks = np.linalg.inv(chi_ks_S)
    f_xc_S = inv_ks - inv_exact - f_H_S
    f_xc = Ue @ f_xc_S @ Ue.T
    sym_res = np.linalg.norm(f_xc_S - f_xc_S.T) / np.linalg.norm(f_xc_S)
    dyson_res = np.linalg.norm(inv_ks - inv_exact - f_H_S - f_xc_S) / np.linalg.norm(inv_ks)
    chi_pred = np.linalg.inv(inv_ks - f_H_S - f_xc_S)
    pred_res = np.linalg.norm(chi_pred - chi_exact_S) / np.linalg.norm(chi_exact_S)
    f_noh_S = inv_ks - inv_exact

    even_idx = np.where(parity == 1)[0]
    odd_idx = np.where(parity == -1)[0]
    intra_idx = np.where(blocks == "intra")[0]
    inter_idx = np.where(blocks == "inter")[0]
    idx = {lab: i for i, lab in enumerate(labels)}

    def nblock(M, rows, cols):
        return float(np.linalg.norm(M[np.ix_(rows, cols)]))

    block_norms = {
        "full": float(np.linalg.norm(f_xc)),
        "cross_parity": nblock(f_xc, even_idx, odd_idx),
        "even_even": nblock(f_xc, even_idx, even_idx),
        "odd_odd": nblock(f_xc, odd_idx, odd_idx),
        "intra_intra": nblock(f_xc, intra_idx, intra_idx),
        "intra_inter": nblock(f_xc, intra_idx, inter_idx),
        "inter_intra": nblock(f_xc, inter_idx, intra_idx),
        "inter_inter": nblock(f_xc, inter_idx, inter_idx),
    }
    diagnostic = {
        "diagonal": {labels[i]: float(f_xc[i, i]) for i in inter_idx},
        "row_norm": {labels[i]: float(np.linalg.norm(f_xc[i])) for i in inter_idx},
    }

    # 检查零空间是否恰好等于对内扰动子空间
    P_null = np.eye(16) - Ue @ Ue.T
    P_intra = np.diag(np.isin(np.arange(16), intra_idx).astype(float))
    null_equals_intra = float(np.linalg.norm(P_null - P_intra))
    # 支持子空间中的 T 奇偶维数
    rank_even = int(np.linalg.matrix_rank(Ue.T @ np.diag((parity == 1).astype(float)) @ Ue, tol=1e-8))
    rank_odd = int(np.linalg.matrix_rank(Ue.T @ np.diag((parity == -1).astype(float)) @ Ue, tol=1e-8))

    def ablate(keep_labels):
        keep = np.array([idx[l] for l in keep_labels]) if keep_labels else np.array([], dtype=int)
        P = np.zeros((16, 16))
        if len(keep):
            P[keep, keep] = 1.0
        f_abl_S = Ue.T @ (P @ f_xc @ P) @ Ue
        f_abl_S = 0.5 * (f_abl_S + f_abl_S.T)
        chi_abl = np.linalg.inv(inv_ks - f_H_S - f_abl_S)
        err = float(np.linalg.norm(chi_abl - chi_exact_S) / np.linalg.norm(chi_exact_S))
        return err, Ue @ chi_abl @ Ue.T

    scalar_even = ["inter_I"]
    vector_even = ["inter_sy", "inter_ix", "inter_iz"]
    odd_all = ["inter_sx", "inter_sz", "inter_iI", "inter_iy"]
    even_all = scalar_even + vector_even
    sets = {
        "zero_kernel": [],
        "scalar_even_only": scalar_even,
        "scalar_even_and_iI": ["inter_I", "inter_iI"],
        "vector_even_only": vector_even,
        "even_sector_only": even_all,
        "odd_sector_only": odd_all,
        "all_inter": inter_idx.tolist(),
        "all_intra": intra_idx.tolist(),
    }
    channels = physical_channels()
    C = np.zeros((16, len(channels)))
    for j, (name, op) in enumerate(channels.items()):
        for a, F in enumerate(basis):
            C[a, j] = np.trace(F @ op).real
    chi_exact_chan = C.T @ chi_exact @ C
    ablation = {}
    for name, keep in sets.items():
        err, chi_abl_full = ablate([labels[i] for i in keep] if isinstance(keep, list) and keep and isinstance(keep[0], int) else keep)
        chan_err = float(np.linalg.norm(C.T @ chi_abl_full @ C - chi_exact_chan) / np.linalg.norm(chi_exact_chan))
        ablation[name] = {"response_rel_error": err, "channel_rel_error": chan_err}

    T_mat = np.zeros((16, 16))
    for i, E in enumerate(basis):
        te = tau_matrix(E)
        for j, F in enumerate(basis):
            T_mat[j, i] = np.trace(F @ te).real
    cov_res = float(np.linalg.norm(chi_exact - T_mat.T @ chi_exact @ T_mat) / np.linalg.norm(chi_exact))
    f_cov_res = float(np.linalg.norm(f_xc - T_mat.T @ f_xc @ T_mat) / np.linalg.norm(f_xc))
    Iop = np.eye(NS, dtype=complex)
    c_I = np.array([np.trace(F @ Iop).real for F in basis])
    num_res_exact = float(np.linalg.norm(chi_exact @ c_I))
    num_res_ks = float(np.linalg.norm(chi_ks @ c_I))
    # 支持子空间上 χ 是否各向同性
    chi_exact_S_mat = chi_exact_S

    f09_cmp = {}
    if delta == 0.0 and detail:
        site_basis, site_labels = site_hermitian_basis()
        S = np.zeros((16, 16))
        for a, A in enumerate(basis):
            for b, B in enumerate(site_basis):
                S[a, b] = np.trace(A @ B).real
        f_xc_site = S.T @ f_xc @ S
        f09_path = Path("data/external_validation/f09_dyson_response_inversion.json")
        if f09_path.exists():
            f09 = json.loads(f09_path.read_text(encoding="utf-8"))
            f09_mat = np.array(f09["f_xc_real"], dtype=float)
            P_site = S.T @ Ue @ Ue.T @ S
            f09_proj = P_site @ f09_mat @ P_site
            f09_cmp = {
                "f09_norm": float(np.linalg.norm(f09_mat)),
                "ours_site_norm": float(np.linalg.norm(f_xc_site)),
                "diff_norm": float(np.linalg.norm(f_xc_site - f09_mat)),
                "diff_rel": float(np.linalg.norm(f_xc_site - f09_mat) / np.linalg.norm(f09_mat)),
                "f09_support_proj_norm": float(np.linalg.norm(f09_proj)),
                "diff_proj_norm": float(np.linalg.norm(f_xc_site - f09_proj)),
                "diff_proj_rel": float(np.linalg.norm(f_xc_site - f09_proj) / np.linalg.norm(f09_proj)),
                "f09_nullspace_norm": float(np.linalg.norm(f09_mat - f09_proj)),
            }

    out = {
        "delta": delta, "ks_gap": gap_ks, "step": step,
        "ground_energy": state["ground_energy"], "gap_to_third": state["gap_to_third"],
        "occupancies": state["occupancies"], "labels": labels,
        "parity": [int(x) for x in parity], "blocks": [str(x) for x in blocks],
        "rank_exact": rank_e, "rank_ks": rank_k,
        "support_overlap_min": float(np.min(overlap)),
        "nullspace_overlap_min": float(np.min(null_overlap)),
        "nullspace_equals_intra_subspace_residual": null_equals_intra,
        "support_dim_even": rank_even, "support_dim_odd": rank_odd,
        "chi_exact_support_eigs": np.round(np.linalg.eigvalsh(chi_exact_S), 8).tolist(),
        "chi_ks_support_eigs": np.round(np.linalg.eigvalsh(chi_ks_S), 8).tolist(),
        "f_xc_norm": float(np.linalg.norm(f_xc_S)),
        "f_xc_minus_fH_support_norm": float(np.linalg.norm(f_noh_S)),
        "f_xc_sym_residual": float(sym_res),
        "dyson_residual": float(dyson_res),
        "response_reconstruction_residual": float(pred_res),
        "block_norms": block_norms,
        "inter_diagonal": diagnostic["diagonal"],
        "inter_row_norm": diagnostic["row_norm"],
        "ablation": ablation,
        "T_covariance_residual_chi": cov_res,
        "T_covariance_residual_fxc": f_cov_res,
        "particle_number_residual_exact": num_res_exact,
        "particle_number_residual_ks": num_res_ks,
        "chi_exact_norm": float(np.linalg.norm(chi_exact)),
        "chi_ks_norm": float(np.linalg.norm(chi_ks)),
        "channels": list(channels.keys()),
        "f09_comparison": f09_cmp,
    }
    if detail:
        out["f_xc_full_matrix"] = np.round(f_xc, 10).tolist()
        out["f_xc_S_matrix"] = np.round(f_xc_S, 10).tolist()
        out["chi_exact_chan"] = np.round(chi_exact_chan, 10).tolist()
    return out, state


def main():
    results = {"delta_scan": {}, "ks_gap_scan": {}}
    for delta in [0.0, 1.0]:
        out, _ = analyze(delta, 1.0, detail=True)
        results["delta_scan"][str(delta)] = out
    for gap_ks in [0.5, 1.0, 2.0]:
        out, _ = analyze(0.0, gap_ks, detail=False)
        results["ks_gap_scan"][str(gap_ks)] = out
    # 步长收敛检查
    out_conv, _ = analyze(0.0, 1.0, step=1e-4, detail=False)
    results["step_convergence"] = {
        "step_1e-5_f_xc_norm": results["delta_scan"]["0.0"]["f_xc_norm"],
        "step_1e-4_f_xc_norm": out_conv["f_xc_norm"],
        "rel_diff": float(abs(out_conv["f_xc_norm"] - results["delta_scan"]["0.0"]["f_xc_norm"]) / results["delta_scan"]["0.0"]["f_xc_norm"]),
        "step_1e-4_ablation": out_conv["ablation"],
    }
    results["model"] = "two-site spinor Hubbard, t=1, lambda=0.4, U=2, N=3, delta site potential"
    Path("data").mkdir(exist_ok=True)
    Path("data/01_two_site_kramers_kernel_audit.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    for key in ["delta_scan", "ks_gap_scan"]:
        for name, d in results[key].items():
            print(key, name, json.dumps({
                "f_xc_norm": d["f_xc_norm"], "block_norms": d["block_norms"],
                "ablation": d["ablation"],
                "nullspace_equals_intra": d["nullspace_equals_intra_subspace_residual"],
                "support_dims": [d["support_dim_even"], d["support_dim_odd"]],
            }, ensure_ascii=False))
    print("step_convergence", json.dumps(results["step_convergence"], ensure_ascii=False))


if __name__ == "__main__":
    main()
