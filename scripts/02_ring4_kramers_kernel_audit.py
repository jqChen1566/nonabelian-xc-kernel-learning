import json
from pathlib import Path

import numpy as np

sx = np.array([[0, 1], [1, 0]], dtype=complex)
sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
sz = np.array([[1, 0], [0, -1]], dtype=complex)
I2 = np.eye(2, dtype=complex)

NS = 8
N_PART = 3
U = 2.0
LAM = 0.3
T_OP = np.kron(np.eye(4, dtype=complex), 1j * sy)

STATES = [s for s in range(1 << NS) if bin(s).count("1") == N_PART]
POS = {s: i for i, s in enumerate(STATES)}


def tau_matrix(X):
    return T_OP @ X.conj() @ T_OP.conj().T


def one_body_ring():
    h = np.zeros((NS, NS), dtype=complex)
    M = I2 + 1j * LAM * sy
    for i in range(4):
        j = (i + 1) % 4
        h[2 * i:2 * i + 2, 2 * j:2 * j + 2] += M
        h[2 * j:2 * j + 2, 2 * i:2 * i + 2] += M.conj().T
    return h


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
    for site in range(4):
        up, dn = 2 * site, 2 * site + 1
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


def density_kramers_pairs(rho):
    w, V = np.linalg.eigh(rho)
    order = np.argsort(w)
    w = w[order]
    V = V[:, order]
    pairs = []
    i = 0
    while i < len(w):
        j = i + 1
        while j < len(w) and abs(w[j] - w[i]) < 1e-6:
            j += 1
        assert j - i == 2, (i, j, w)
        a = V[:, i].copy()
        a = a / np.linalg.norm(a)
        b = T_OP @ a.conj()
        b = b / np.linalg.norm(b)
        ov = np.abs(V[:, i:j].conj().T @ b)
        assert float(np.max(ov)) > 1.0 - 1e-8
        pairs.append((a, b, float(w[i])))
        i = j
    pairs.sort(key=lambda x: x[2])
    return pairs


def adapted_basis(pairs):
    ab = np.column_stack([np.column_stack((p[0], p[1])) for p in pairs])
    basis = []
    labels = []
    parity = []
    blocks = []
    pairpairs = []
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
            pairpairs.append(str(p))
    for p in range(len(pairs)):
        for q in range(p + 1, len(pairs)):
            for name, A in [("I", np.eye(2)), ("sy", sy), ("ix", 1j * sx), ("iz", 1j * sz),
                            ("sx", sx), ("sz", sz), ("iI", 1j * np.eye(2)), ("iy", 1j * sy)]:
                C = np.zeros((NS, NS), dtype=complex)
                C[2 * p:2 * p + 2, 2 * q:2 * q + 2] = A
                C[2 * q:2 * q + 2, 2 * p:2 * p + 2] = A.conj().T
                C = C / np.sqrt(np.trace(C @ C))
                E = ab @ C @ ab.conj().T
                par = tau_matrix(E)
                if np.linalg.norm(par - E) < 1e-8:
                    par_val = 1
                elif np.linalg.norm(par + E) < 1e-8:
                    par_val = -1
                else:
                    raise RuntimeError(f"inter-pair basis element is not T-adapted: {name}")
                basis.append(E)
                labels.append(f"inter{p}{q}_{name}")
                parity.append(par_val)
                blocks.append("inter")
                pairpairs.append(f"{p}{q}")
    return ab, basis, labels, parity, blocks, pairpairs


def response_exact(H0, basis, step):
    n = len(basis)
    chi = np.zeros((n, n))
    for b, E in enumerate(basis):
        rp = exact_rho(H0, E, step)
        rm = exact_rho(H0, E, -step)
        dr = (rp - rm) / (2 * step)
        for a, F in enumerate(basis):
            chi[a, b] = np.trace(F @ dr).real
    return 0.5 * (chi + chi.T)


def ks_rho_pair(h_s, V_site, step, ab, occ_pairs):
    ev, vecs = np.linalg.eigh(h_s + step * V_site)
    coef = ab.conj().T @ vecs
    d = vecs.shape[1]
    assign = np.zeros(d, dtype=int)
    for i in range(d):
        weights = np.zeros(len(occ_pairs))
        for p in range(len(occ_pairs)):
            weights[p] = np.sum(np.abs(coef[2 * p:2 * p + 2, i]) ** 2)
        assign[i] = int(np.argmax(weights))
    counts = np.bincount(assign, minlength=len(occ_pairs))
    assert np.all(counts == 2), counts
    rho = np.zeros((NS, NS), dtype=complex)
    for i in range(d):
        p = assign[i]
        rho += occ_pairs[p] * np.outer(vecs[:, i], vecs[:, i].conj())
    return rho


def response_ks(h_s, basis, step, ab, occ_pairs):
    n = len(basis)
    chi = np.zeros((n, n))
    for b, E in enumerate(basis):
        rp = ks_rho_pair(h_s, E, step, ab, occ_pairs)
        rm = ks_rho_pair(h_s, E, -step, ab, occ_pairs)
        dr = (rp - rm) / (2 * step)
        for a, F in enumerate(basis):
            chi[a, b] = np.trace(F @ dr).real
    return 0.5 * (chi + chi.T)


def site_projectors():
    P = []
    for s in range(4):
        M = np.zeros((NS, NS), dtype=complex)
        M[2 * s:2 * s + 2, 2 * s:2 * s + 2] = I2
        P.append(M)
    return P


def site_spin_basis16():
    basis = []
    labels = []
    for s in range(4):
        for name, op in [("I", I2), ("x", sx), ("y", sy), ("z", sz)]:
            E = np.zeros((NS, NS), dtype=complex)
            E[2 * s:2 * s + 2, 2 * s:2 * s + 2] = op
            basis.append(E)
            labels.append(f"s{s}_{name}")
    return basis, labels


def f09_validation():
    p = Path("data/external_validation/f09_1d_ring_occupations.json")
    ctx = Path("data/external_validation/f09_1d_generalized_response.json")
    if not p.exists() or not ctx.exists():
        return {"available": False}
    d = json.loads(p.read_text(encoding="utf-8"))
    ref = json.loads(ctx.read_text(encoding="utf-8"))
    occ = np.array(d["kramers_ensemble_1rdm_eigenvalues"], dtype=float)
    nats = np.array(d["natural_orbitals_real"], dtype=float) + 1j * np.array(d["natural_orbitals_imag"], dtype=float)
    h0 = one_body_ring()
    H0 = many_body(h0)
    eps = 0.1 * np.arange(NS)
    h_s = nats @ np.diag(eps) @ nats.conj().T

    def ks_rho_f09(V, step):
        ev, vecs = np.linalg.eigh(h_s + step * V)
        order = np.argsort(ev)
        C = vecs[:, order]
        rho = np.zeros((NS, NS), dtype=complex)
        for i in range(NS):
            rho += occ[i] * np.outer(C[:, i], C[:, i].conj())
        return rho

    basis, labels = site_spin_basis16()
    step = 1e-4
    chi_exact = np.zeros((16, 16))
    chi_ks = np.zeros((16, 16))
    for b, E in enumerate(basis):
        rp = exact_rho(H0, E, step)
        rm = exact_rho(H0, E, -step)
        dr = (rp - rm) / (2 * step)
        rpk = ks_rho_f09(E, step)
        rmk = ks_rho_f09(E, -step)
        drk = (rpk - rmk) / (2 * step)
        for a, F in enumerate(basis):
            chi_exact[a, b] = np.trace(F @ dr).real
            chi_ks[a, b] = np.trace(F @ drk).real
    chi_exact = 0.5 * (chi_exact + chi_exact.T)
    chi_ks = 0.5 * (chi_ks + chi_ks.T)
    Pmat = site_projectors()
    proj = np.zeros((16, 4))
    for a, F in enumerate(basis):
        for s in range(4):
            proj[a, s] = np.trace(F @ Pmat[s]).real
    f_H = 0.5 * U * (proj @ proj.T)
    pinv_s = np.linalg.pinv(chi_ks, rcond=1e-7)
    pinv_e = np.linalg.pinv(chi_exact, rcond=1e-7)
    f_xc = pinv_s - pinv_e - f_H
    ref_mat = np.array(ref["f_xc_real"], dtype=float)
    return {
        "available": True,
        "diff_norm_vs_ref_fxc": float(np.linalg.norm(f_xc - ref_mat)),
        "diff_rel_vs_ref_fxc": float(np.linalg.norm(f_xc - ref_mat) / np.linalg.norm(ref_mat)),
        "f_xc_norm": float(np.linalg.norm(f_xc)),
        "ref_f_xc_norm": float(np.linalg.norm(ref_mat)),
        "rank_exact": int(np.linalg.matrix_rank(chi_exact, tol=1e-7)),
        "rank_ks": int(np.linalg.matrix_rank(chi_ks, tol=1e-7)),
        "chi_exact_norm": float(np.linalg.norm(chi_exact)),
        "ref_chi_exact_norm": float(ref["chi_exact_norm"]),
        "chi_ks_norm": float(np.linalg.norm(chi_ks)),
        "ref_chi_ks_norm": float(ref["chi_ks_norm"]),
        "f_H_norm": float(np.linalg.norm(f_H)),
    }


def physical_channels():
    ops = {}
    for s in range(4):
        site = np.zeros((4, 4), dtype=complex)
        site[s, s] = 1.0
        ops[f"n{s}"] = np.kron(site, I2)
        for name, sig in [("x", sx), ("y", sy), ("z", sz)]:
            ops[f"m{s}_{name}"] = np.kron(site, sig)
    for i in range(4):
        j = (i + 1) % 4
        bond = np.zeros((4, 4), dtype=complex)
        bond[i, j] = 1.0
        bond[j, i] = -1.0
        ops[f"j_p{i}{j}"] = 1j * np.kron(bond, I2)
        ops[f"j_s{i}{j}_z"] = 1j * np.kron(bond, sz)
    return ops


def basis_coefficients(basis, ops):
    C = np.zeros((len(basis), len(ops)))
    for j, (name, op) in enumerate(ops.items()):
        for a, E in enumerate(basis):
            C[a, j] = np.trace(E @ op).real
    return C


def t_matrix_64(basis, parity):
    Tmat = np.zeros((64, 64))
    for i, E in enumerate(basis):
        te = tau_matrix(E)
        for j, F in enumerate(basis):
            Tmat[j, i] = np.trace(F @ te).real
    return Tmat


def analyze_ring():
    h0 = one_body_ring()
    assert np.allclose(T_OP @ h0.conj() @ T_OP.conj().T, h0, atol=1e-10)
    H0 = many_body(h0)
    ev, vecs = np.linalg.eigh(H0)
    order = np.argsort(ev)
    ev = ev[order]
    vecs = vecs[:, order]
    assert abs(ev[0] - ev[1]) < 1e-9
    gap3 = float(ev[2] - ev[0])
    rho_ens = 0.5 * (one_rdm_state(vecs[:, 0]) + one_rdm_state(vecs[:, 1]))
    pairs = density_kramers_pairs(rho_ens)
    occ_pairs = [p[2] for p in pairs]
    ab, basis, labels, parity, blocks, pairpairs = adapted_basis(pairs)
    assert np.allclose(ab.conj().T @ ab, np.eye(NS), atol=1e-8)
    rho_nat = ab.conj().T @ rho_ens @ ab
    assert np.allclose(rho_nat - np.diag(np.diag(rho_nat)), 0.0, atol=1e-8)
    G = np.zeros((64, 64), dtype=complex)
    for i, A in enumerate(basis):
        for j, B in enumerate(basis):
            G[i, j] = np.trace(A @ B)
    assert np.allclose(G, np.eye(64), atol=1e-8)
    basis = np.array(basis)
    parity = np.array(parity)
    blocks = np.array(blocks)
    pairpairs = np.array(pairpairs)
    idx = {lab: i for i, lab in enumerate(labels)}

    chi_exact = response_exact(H0, basis, 1e-5)
    chi_exact_1e4 = response_exact(H0, basis, 1e-4)
    exact_step_convergence = float(np.linalg.norm(chi_exact_1e4 - chi_exact) / np.linalg.norm(chi_exact))
    Pmat = site_projectors()
    proj = np.zeros((64, 4))
    for a, F in enumerate(basis):
        for s in range(4):
            proj[a, s] = np.trace(F @ Pmat[s]).real
    f_H = 0.5 * U * (proj @ proj.T)

    def ks_matrix(pair_energies, tag):
        h_s = ab @ np.diag([pair_energies[0], pair_energies[0], pair_energies[1], pair_energies[1],
                            pair_energies[2], pair_energies[2], pair_energies[3], pair_energies[3]]).astype(complex) @ ab.conj().T
        chi_ks = response_ks(h_s, basis, 1e-5, ab, occ_pairs)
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
        P_ks = Uk @ Uk.T
        P_ks_null = np.eye(64) - P_ks
        intra_idx = np.where(blocks == "intra")[0]
        P_intra = np.diag(np.isin(np.arange(64), intra_idx).astype(float))
        ks_null_equals_intra = float(np.linalg.norm(P_ks_null - P_intra))
        Iop = np.eye(NS, dtype=complex)
        c_I = np.array([np.trace(F @ Iop).real for F in basis])
        c_I_norm = c_I / np.linalg.norm(c_I)
        P_exact_null = np.eye(64) - Ue @ Ue.T
        identity_null_res = float(np.linalg.norm(P_exact_null @ c_I_norm - c_I_norm))
        null_e_basis = Ve[:, ~supp_e]
        null_e_components = []
        for col in range(null_e_basis.shape[1]):
            vec = null_e_basis[:, col]
            top = np.argsort(np.abs(vec))[::-1][:8]
            null_e_components.append({
                labels[int(i)]: float(vec[int(i)]) for i in top if abs(vec[int(i)]) > 1e-4
            })
        chi_exact_S = Uk.T @ chi_exact @ Uk
        chi_ks_S = Uk.T @ chi_ks @ Uk
        f_H_S = Uk.T @ f_H @ Uk
        eigs_exact_S = np.linalg.eigvalsh(chi_exact_S)
        eigs_ks_S = np.linalg.eigvalsh(chi_ks_S)
        assert np.min(np.abs(eigs_exact_S)) > tol
        assert np.min(np.abs(eigs_ks_S)) > tol
        inv_exact = np.linalg.inv(chi_exact_S)
        inv_ks = np.linalg.inv(chi_ks_S)
        f_xc_S = inv_ks - inv_exact - f_H_S
        f_xc = Uk @ f_xc_S @ Uk.T
        g_S = inv_ks - inv_exact
        g_full = Uk @ g_S @ Uk.T
        alpha_total = float(np.trace(g_full) / rank_k)
        scalar_res_total = float(np.linalg.norm(g_full - alpha_total * P_ks) / np.linalg.norm(g_full))
        alpha_xc = float(np.trace(f_xc_S) / rank_k)
        scalar_res_xc = float(np.linalg.norm(f_xc - alpha_xc * P_ks) / np.linalg.norm(f_xc))
        alpha_h = float(np.trace(f_H_S) / rank_k)
        scalar_res_h = float(np.linalg.norm(f_H_S - alpha_h * np.eye(rank_k)) / max(np.linalg.norm(f_H_S), 1e-30))
        exact_outside_ks = chi_exact - P_ks @ chi_exact @ P_ks
        exact_outside_ks_norm = float(np.linalg.norm(exact_outside_ks))
        exact_outside_ks_relative = float(exact_outside_ks_norm / np.linalg.norm(chi_exact))

        even_idx = np.where(parity == 1)[0]
        odd_idx = np.where(parity == -1)[0]
        intra_idx = np.where(blocks == "intra")[0]
        inter_idx = np.where(blocks == "inter")[0]
        scalar_idx = np.array([i for i, l in enumerate(labels) if l.endswith("_I") or l.endswith("_iI")])
        vector_idx = np.array([i for i, l in enumerate(labels) if (l.startswith("inter") and not (l.endswith("_I") or l.endswith("_iI")))])
        pairpair_diag_mask = np.zeros((64, 64), dtype=bool)
        for i in range(64):
            for j in range(64):
                if blocks[i] == "inter" and blocks[j] == "inter" and pairpairs[i] == pairpairs[j]:
                    pairpair_diag_mask[i, j] = True

        def nblock(rows, cols):
            return float(np.linalg.norm(f_xc[np.ix_(rows, cols)]))

        block_norms = {
            "full": float(np.linalg.norm(f_xc)),
            "even_even": nblock(even_idx, even_idx),
            "odd_odd": nblock(odd_idx, odd_idx),
            "cross_parity": nblock(even_idx, odd_idx),
            "intra_intra": nblock(intra_idx, intra_idx),
            "intra_inter": nblock(intra_idx, inter_idx),
            "inter_inter": nblock(inter_idx, inter_idx),
        }
        pairpair_coupling_norm = float(np.linalg.norm(f_xc[~pairpair_diag_mask]))
        pairpair_diag_norm = float(np.linalg.norm(f_xc[pairpair_diag_mask]))
        rank_even = int(np.linalg.matrix_rank(Uk.T @ np.diag((parity == 1).astype(float)) @ Uk, tol=1e-8))
        rank_odd = int(np.linalg.matrix_rank(Uk.T @ np.diag((parity == -1).astype(float)) @ Uk, tol=1e-8))

        def ablate(keep_labels):
            keep = np.array([idx[l] for l in keep_labels], dtype=int)
            P = np.zeros((64, 64))
            if len(keep):
                P[keep, keep] = 1.0
            f_abl_S = Uk.T @ (P @ f_xc @ P) @ Uk
            f_abl_S = 0.5 * (f_abl_S + f_abl_S.T)
            chi_abl = np.linalg.inv(inv_ks - f_H_S - f_abl_S)
            err_support = float(np.linalg.norm(chi_abl - chi_exact_S) / np.linalg.norm(chi_exact_S))
            chi_abl_full = Uk @ chi_abl @ Uk.T
            err_full = float(np.linalg.norm(chi_abl_full - chi_exact) / np.linalg.norm(chi_exact))
            return err_support, err_full, chi_abl_full

        inter_labels = [labels[i] for i in inter_idx]
        scalar_labels = [labels[i] for i in scalar_idx if blocks[i] == "inter"]
        vector_labels = [labels[i] for i in vector_idx]
        even_labels = [labels[i] for i in even_idx if blocks[i] == "inter"]
        odd_labels = [labels[i] for i in odd_idx if blocks[i] == "inter"]
        I_labels = [l for l in inter_labels if l.endswith("_I")]
        iI_labels = [l for l in inter_labels if l.endswith("_iI")]
        sets = {
            "zero_kernel": [],
            "scalar_even_only": I_labels,
            "scalar_even_and_iI": I_labels + iI_labels,
            "vector_only": vector_labels,
            "even_sector_only": even_labels,
            "odd_sector_only": odd_labels,
            "all_inter": inter_labels,
            "all_intra": [labels[i] for i in intra_idx],
        }
        chans = physical_channels()
        Cchan = basis_coefficients(basis, chans)
        chi_exact_chan = Cchan.T @ chi_exact @ Cchan
        ablation = {}
        for name, keep in sets.items():
            err, err_full, chi_abl_full = ablate(keep)
            chan_err = float(np.linalg.norm(Cchan.T @ chi_abl_full @ Cchan - chi_exact_chan) / np.linalg.norm(chi_exact_chan))
            ablation[name] = {
                "response_rel_error_on_ks_support": err,
                "full_response_rel_error": err_full,
                "channel_rel_error": chan_err,
            }
        # 只保留同一个 Kramers 对对的核矩阵元素，去掉不同 Kramers 对之间的核耦合
        f_abl_diagpair_S = Uk.T @ (f_xc * pairpair_diag_mask) @ Uk
        f_abl_diagpair_S = 0.5 * (f_abl_diagpair_S + f_abl_diagpair_S.T)
        chi_abl_dp = np.linalg.inv(inv_ks - f_H_S - f_abl_diagpair_S)
        err_dp_support = float(np.linalg.norm(chi_abl_dp - chi_exact_S) / np.linalg.norm(chi_exact_S))
        chi_abl_dp_full = Uk @ chi_abl_dp @ Uk.T
        err_dp_full = float(np.linalg.norm(chi_abl_dp_full - chi_exact) / np.linalg.norm(chi_exact))
        chan_dp = float(np.linalg.norm(Cchan.T @ chi_abl_dp_full @ Cchan - chi_exact_chan) / np.linalg.norm(chi_exact_chan))

        Tmat = t_matrix_64(basis, parity)
        cov_chi = float(np.linalg.norm(chi_exact - Tmat.T @ chi_exact @ Tmat) / np.linalg.norm(chi_exact))
        cov_ks = float(np.linalg.norm(chi_ks - Tmat.T @ chi_ks @ Tmat) / np.linalg.norm(chi_ks))
        cov_fxc = float(np.linalg.norm(f_xc - Tmat.T @ f_xc @ Tmat) / np.linalg.norm(f_xc))
        tmat_orth = float(np.linalg.norm(Tmat.T @ Tmat - np.eye(64)))
        num_exact = float(np.linalg.norm(chi_exact @ c_I))
        num_ks = float(np.linalg.norm(chi_ks @ c_I))
        sym_f = float(np.linalg.norm(f_xc_S - f_xc_S.T) / np.linalg.norm(f_xc_S))
        dyson = float(np.linalg.norm(inv_ks - inv_exact - f_H_S - f_xc_S) / np.linalg.norm(inv_ks))
        chi_pred = np.linalg.inv(inv_ks - f_H_S - f_xc_S)
        pred_res = float(np.linalg.norm(chi_pred - chi_exact_S) / np.linalg.norm(chi_exact_S))
        out = {
            "tag": tag,
            "ks_pair_energies": [float(x) for x in pair_energies],
            "rank_exact": rank_e, "rank_ks": rank_k,
            "support_overlap_min": float(np.min(overlap)),
            "ks_null_equals_intra_residual": ks_null_equals_intra,
            "identity_null_residual": identity_null_res,
            "exact_null_dim": 64 - rank_e,
            "ks_null_dim": 64 - rank_k,
            "exact_outside_ks_support_norm": exact_outside_ks_norm,
            "exact_outside_ks_support_relative": exact_outside_ks_relative,
            "support_dim_even": rank_even, "support_dim_odd": rank_odd,
            "f_xc_norm": float(np.linalg.norm(f_xc_S)),
            "f_xc_scalar_alpha": alpha_xc,
            "f_xc_scalar_residual": scalar_res_xc,
            "total_kernel_scalar_alpha": alpha_total,
            "total_kernel_scalar_residual": scalar_res_total,
            "total_kernel_norm": float(np.linalg.norm(g_full)),
            "f_H_scalar_residual": scalar_res_h,
            "f_xc_sym_residual": sym_f,
            "dyson_residual": dyson,
            "response_reconstruction_residual": pred_res,
            "block_norms": block_norms,
            "pairpair_diag_norm": pairpair_diag_norm,
            "pairpair_coupling_norm": pairpair_coupling_norm,
            "ablation": ablation,
            "pairpair_coupling_ablation": {
                "response_rel_error_on_ks_support": err_dp_support,
                "full_response_rel_error": err_dp_full,
                "channel_rel_error": chan_dp,
            },
            "T_covariance_residual_chi_exact": cov_chi,
            "T_covariance_residual_chi_ks": cov_ks,
            "T_covariance_residual_f_xc": cov_fxc,
            "T_matrix_orthogonality_residual": tmat_orth,
            "particle_number_residual_exact": num_exact,
            "particle_number_residual_ks": num_ks,
            "chi_exact_norm": float(np.linalg.norm(chi_exact)),
            "chi_ks_norm": float(np.linalg.norm(chi_ks)),
            "f_H_norm": float(np.linalg.norm(f_H)),
            "channels": list(chans.keys()),
            "chi_exact_chan": np.round(chi_exact_chan, 8).tolist(),
        }
        if tag == "pair_scale_0.1":
            out["f_xc_S_matrix"] = np.round(f_xc_S, 8).tolist()
            out["f_xc_full_matrix"] = np.round(f_xc, 8).tolist()
            out["labels"] = labels
            out["parity"] = [int(x) for x in parity]
            out["blocks"] = [str(x) for x in blocks]
            out["pairpairs"] = [str(x) for x in pairpairs]
            out["f_xc_diagonal"] = {labels[i]: float(f_xc[i, i]) for i in range(64)}
            out["f_xc_row_norm"] = {labels[i]: float(np.linalg.norm(f_xc[i])) for i in range(64)}
            pp_norms = {}
            for pp_val in sorted(set(str(x) for x in pairpairs[blocks == "inter"])):
                sel = np.array([i for i in range(64) if blocks[i] == "inter" and str(pairpairs[i]) == pp_val])
                pp_norms[pp_val] = float(np.linalg.norm(f_xc[np.ix_(sel, sel)]))
            comp_norms = {}
            for suffix in ["I", "sy", "ix", "iz", "sx", "sz", "iI", "iy"]:
                sel = np.array([i for i in range(64) if blocks[i] == "inter" and labels[i].endswith("_" + suffix)])
                comp_norms[suffix] = float(np.linalg.norm(f_xc[np.ix_(sel, sel)]))
            out["pairpair_block_norms"] = pp_norms
            out["component_block_norms"] = comp_norms
            out["f_xc_diagonal_norm"] = float(np.linalg.norm(np.diag(f_xc)))
            out["f_xc_offdiagonal_norm"] = float(np.linalg.norm(f_xc - np.diag(np.diag(f_xc))))
            out["chi_exact_support_eigs"] = np.round(eigs_exact_S, 8).tolist()
            out["chi_ks_support_eigs"] = np.round(eigs_ks_S, 8).tolist()
            out["chi_exact_full_eigs"] = np.round(we, 10).tolist()
            out["chi_ks_full_eigs"] = np.round(wk, 10).tolist()
            out["exact_null_components"] = null_e_components
        return out

    out_main = ks_matrix([0.0, 0.1, 0.2, 0.3], "pair_scale_0.1")
    out_scale = {}
    for scale in [0.05, 0.2]:
        out_scale[str(scale)] = ks_matrix([scale * p for p in range(4)], f"pair_scale_{scale}")
    # 步长收敛：只对主规范计算 1e-4 的精确响应核范数需要重算精确 χ；此处通过 f09_validation 间接验证精确响应。
    out = {
        "model": "4-site 1D ring, t=1, lambda=0.3, U=2, N=3, 4 Kramers pairs, 64-dim Hermitian space",
        "ground_energy": [float(ev[0]), float(ev[1])],
        "ground_gap_to_third": gap3,
        "occupancies": [float(x) for x in np.diag(rho_nat).real],
        "pair_occupancies": occ_pairs,
        "exact_step_convergence_1e4_vs_1e5": exact_step_convergence,
        "main": out_main,
        "pair_scale_scan": out_scale,
        "f09_validation": f09_validation(),
    }
    return out


def main():
    out = analyze_ring()
    Path("data").mkdir(exist_ok=True)
    Path("data/02_ring4_kramers_kernel_audit.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ["model", "ground_energy", "ground_gap_to_third", "pair_occupancies", "exact_step_convergence_1e4_vs_1e5", "f09_validation"]}, ensure_ascii=False, indent=2))
    keys = ["rank_exact", "rank_ks", "support_overlap_min", "ks_null_equals_intra_residual",
            "identity_null_residual", "exact_null_dim", "ks_null_dim",
            "exact_outside_ks_support_relative", "support_dim_even", "support_dim_odd",
            "f_xc_norm", "f_xc_scalar_alpha", "f_xc_scalar_residual", "total_kernel_scalar_alpha",
            "total_kernel_scalar_residual", "block_norms", "pairpair_diag_norm", "pairpair_coupling_norm",
            "ablation", "pairpair_coupling_ablation", "T_covariance_residual_chi_exact",
            "T_covariance_residual_chi_ks", "T_covariance_residual_f_xc",
            "f_xc_sym_residual", "dyson_residual", "response_reconstruction_residual"]
    for tag, d in [("main", out["main"])] + [(f"scale{k}", v) for k, v in out["pair_scale_scan"].items()]:
        print(tag, json.dumps({k: d[k] for k in keys}, ensure_ascii=False))


if __name__ == "__main__":
    main()
