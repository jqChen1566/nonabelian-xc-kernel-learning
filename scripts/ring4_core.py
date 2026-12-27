import numpy as np

sx = np.array([[0, 1], [1, 0]], dtype=complex)
sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
sz = np.array([[1, 0], [0, -1]], dtype=complex)
I2 = np.eye(2, dtype=complex)

NS = 8
N_PART = 3
T_OP = np.kron(np.eye(4, dtype=complex), 1j * sy)

STATES = [s for s in range(1 << NS) if bin(s).count("1") == N_PART]
POS = {s: i for i, s in enumerate(STATES)}


def tau_matrix(X):
    return T_OP @ X.conj() @ T_OP.conj().T


def one_body_ring(lam=0.3, onsite=None):
    h = np.zeros((NS, NS), dtype=complex)
    M = I2 + 1j * lam * sy
    for i in range(4):
        j = (i + 1) % 4
        h[2 * i:2 * i + 2, 2 * j:2 * j + 2] += M
        h[2 * j:2 * j + 2, 2 * i:2 * i + 2] += M.conj().T
    if onsite is not None:
        for s in range(4):
            h[2 * s:2 * s + 2, 2 * s:2 * s + 2] += onsite[s]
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


def many_body(h_one, U=2.0):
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
        if j - i != 2:
            raise RuntimeError((i, j, w))
        a = V[:, i].copy()
        a = a / np.linalg.norm(a)
        b = T_OP @ a.conj()
        b = b / np.linalg.norm(b)
        ov = np.abs(V[:, i:j].conj().T @ b)
        if float(np.max(ov)) < 1.0 - 1e-8:
            raise RuntimeError("Kramers pairing overlap failed")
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
    if not np.all(counts == 2):
        raise RuntimeError(f"KS pair assignment counts {counts}")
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


def t_matrix_64(basis):
    Tmat = np.zeros((64, 64))
    for i, E in enumerate(basis):
        te = tau_matrix(E)
        for j, F in enumerate(basis):
            Tmat[j, i] = np.trace(F @ te).real
    return Tmat


def build_ring(lam=0.3, U=2.0, onsite=None, step=1e-5, ks_scale=0.1, h0=None):
    if h0 is None:
        h0 = one_body_ring(lam=lam, onsite=onsite)
    if not np.allclose(T_OP @ h0.conj() @ T_OP.conj().T, h0, atol=1e-9):
        raise RuntimeError("one-body Hamiltonian violates time-reversal invariance")
    H0 = many_body(h0, U=U)
    ev, vecs = np.linalg.eigh(H0)
    order = np.argsort(ev)
    ev = ev[order]
    vecs = vecs[:, order]
    if abs(ev[0] - ev[1]) > 1e-8:
        raise RuntimeError(f"ground state is not a Kramers doublet: {ev[:4]}")
    gap3 = float(ev[2] - ev[0])
    rho_ens = 0.5 * (one_rdm_state(vecs[:, 0]) + one_rdm_state(vecs[:, 1]))
    pairs = density_kramers_pairs(rho_ens)
    occ_pairs = [p[2] for p in pairs]
    ab, basis, labels, parity, blocks, pairpairs = adapted_basis(pairs)
    if not np.allclose(ab.conj().T @ ab, np.eye(NS), atol=1e-8):
        raise RuntimeError("natural-orbital basis is not unitary")
    rho_nat = ab.conj().T @ rho_ens @ ab
    if not np.allclose(rho_nat - np.diag(np.diag(rho_nat)), 0.0, atol=1e-8):
        raise RuntimeError("1-RDM is not diagonal in natural-orbital basis")
    basis = np.array(basis)
    parity = np.array(parity)
    blocks = np.array(blocks)
    pairpairs = np.array(pairpairs)
    chi_exact = response_exact(H0, basis, step)
    Pmat = site_projectors()
    proj = np.zeros((64, 4))
    for a, F in enumerate(basis):
        for s in range(4):
            proj[a, s] = np.trace(F @ Pmat[s]).real
    f_H = 0.5 * U * (proj @ proj.T)
    pair_energies = [ks_scale * p for p in range(4)]
    h_s = ab @ np.diag([pair_energies[0], pair_energies[0], pair_energies[1], pair_energies[1],
                        pair_energies[2], pair_energies[2], pair_energies[3], pair_energies[3]]).astype(complex) @ ab.conj().T
    chi_ks = response_ks(h_s, basis, step, ab, occ_pairs)
    inter_idx = np.where(blocks == "inter")[0]
    intra_idx = np.where(blocks == "intra")[0]
    chi_exact_i = chi_exact[np.ix_(inter_idx, inter_idx)]
    chi_ks_i = chi_ks[np.ix_(inter_idx, inter_idx)]
    f_H_i = f_H[np.ix_(inter_idx, inter_idx)]
    f_xc_i = np.linalg.inv(chi_ks_i) - np.linalg.inv(chi_exact_i) - f_H_i
    return {
        "h0": h0, "H0": H0, "ground_energy": [float(ev[0]), float(ev[1])], "gap_to_third": gap3,
        "pairs": pairs, "occ_pairs": occ_pairs, "ab": ab, "basis": basis,
        "labels": labels, "parity": parity, "blocks": blocks, "pairpairs": pairpairs,
        "inter_idx": inter_idx, "intra_idx": intra_idx,
        "chi_exact": chi_exact, "chi_ks": chi_ks, "f_H": f_H,
        "chi_exact_i": chi_exact_i, "chi_ks_i": chi_ks_i, "f_H_i": f_H_i, "f_xc_i": f_xc_i,
        "Tmat": t_matrix_64(basis),
    }
