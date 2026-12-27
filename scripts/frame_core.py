import numpy as np

from ring4_core import I2, T_OP, adapted_basis, sx, sy, sz

PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
PP_ORDER = ["01", "02", "03", "12", "13", "23"]
UNORDERED = [(a, b) for a in range(6) for b in range(a, 6)]
IW = np.array([1.0, 2.0, 3.0, 4.0, 1.5, 2.5, 3.5, 4.5, 0.5, 1.25, 2.25, 3.25])
REF_EDGE = 5


def canonicalize_full(d):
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
            raise RuntimeError("projected spin degenerate")
        pairs_can.append(chosen)
    _ab, basis_can, labels, par, blocks, pp = adapted_basis(pairs_can)
    R = np.zeros((64, 64))
    for c, E in enumerate(d["basis"]):
        for a, Fb in enumerate(basis_can):
            R[c, a] = np.trace(E @ Fb).real
    inter = d["inter_idx"]
    S = R[np.ix_(inter, inter)]
    chi = S.T @ d["chi_exact_i"].real @ S
    F = S.T @ d["f_xc_i"].real @ S
    labels_i = [labels[i] for i in inter]
    pp_i = [str(pp[i]) for i in inter]
    return chi, F, labels_i, pp_i, pairs_can


def site_blocks(pairs_can):
    Vs = np.zeros((4, 4, 2, 2), dtype=complex)
    for p, (a, b, _o) in enumerate(pairs_can):
        for s in range(4):
            Vs[p, s] = np.column_stack([a[2 * s:2 * s + 2], b[2 * s:2 * s + 2]])
    return Vs


def orientation_channels(Vs, h0):
    H = np.zeros((4, 4, 2, 2), dtype=complex)
    K = np.zeros((6, 12, 2, 2), dtype=complex)
    for p in range(4):
        for s in range(4):
            H[p, s] = Vs[p, s].conj().T @ Vs[p, s]
    for k, (p, q) in enumerate(PAIRS):
        for s in range(4):
            j = (s + 1) % 4
            K[k, s] = Vs[p, s].conj().T @ Vs[q, s]
            Mf = h0[2 * s:2 * s + 2, 2 * j:2 * j + 2]
            Mb = h0[2 * j:2 * j + 2, 2 * s:2 * s + 2]
            K[k, 4 + s] = Vs[p, s].conj().T @ Mf @ Vs[q, j]
            K[k, 8 + s] = Vs[p, j].conj().T @ Mb @ Vs[q, s]
    return H, K


def edge_combo(K, edge):
    Q = np.einsum("c,cij->ij", IW, K[edge])
    g = Q / np.sqrt(np.linalg.det(Q))
    return Q, g


def relative_frames(K):
    U = np.zeros((4, 2, 2), dtype=complex)
    U[0] = np.eye(2, dtype=complex)
    for q in (1, 2, 3):
        edge = PAIRS.index((0, q))
        _, g = edge_combo(K, edge)
        U[q] = g.conj().T
    return U


def frame_channels(K, U):
    Khat = np.zeros_like(K)
    for k, (p, q) in enumerate(PAIRS):
        Khat[k] = np.einsum("ji,ajk,kl->ail", U[p].conj(), K[k], U[q])
    return Khat


def global_frame(Khat):
    _, g1 = edge_combo(Khat, REF_EDGE)
    ev, V = np.linalg.eig(g1)
    order = np.argsort(np.angle(ev))
    ev = ev[order]
    V = V[:, order]
    V = V / np.sqrt(np.linalg.det(V))
    P = V
    gap1 = float(abs(ev[1] - ev[0]))
    return P, gap1


def pack_complex_mats(A):
    return np.stack([A[..., 0, 0].real, A[..., 1, 1].real,
                     A[..., 0, 1].real, A[..., 0, 1].imag,
                     A[..., 1, 0].real, A[..., 1, 0].imag,
                     A[..., 0, 0].imag, A[..., 1, 1].imag], axis=-1)


def rotation_blocks(U):
    even_mats = [I2, 1j * sx, 1j * sz, 1j * sy]
    odd_mats = [sy, sx, sz, 1j * I2]
    R = {}
    for a, (p, q) in enumerate(PAIRS):
        Up, Uq = U[p], U[q]
        Rev = np.zeros((4, 4))
        Rod = np.zeros((4, 4))
        for col, A in enumerate(even_mats):
            M = Up @ A @ Uq.conj().T
            for row, B in enumerate(even_mats):
                Rev[row, col] = 0.5 * np.trace(B.conj().T @ M).real
        for col, A in enumerate(odd_mats):
            M = Up @ A @ Uq.conj().T
            for row, B in enumerate(odd_mats):
                Rod[row, col] = 0.5 * np.trace(B.conj().T @ M).real
        R[a] = (Rev, Rod)
    return R


def block_indices(labels_i, pp_i):
    idx = {}
    for ppo in PP_ORDER:
        sel = [i for i, x in enumerate(pp_i) if x == ppo]
        idx[ppo] = ([i for i in sel if labels_i[i].split("_")[-1] in ("I", "ix", "iz", "iy")],
                    [i for i in sel if labels_i[i].split("_")[-1] in ("sy", "sx", "sz", "iI")])
    return idx


def invariant_target_and_orient(H, K, chi, labels_i, pp_i):
    U = relative_frames(K)
    Khat = frame_channels(K, U)
    P, gap = global_frame(Khat)
    Khat_fin = np.zeros_like(Khat)
    for k, (p, q) in enumerate(PAIRS):
        Khat_fin[k] = P.conj().T @ Khat[k] @ P
    orient = pack_complex_mats(Khat_fin)[..., [0, 1, 6, 7]].reshape(288)
    idx = block_indices(labels_i, pp_i)
    YC = np.zeros((6, 6, 32))
    for a in range(6):
        eva, oda = idx[PP_ORDER[a]]
        for b in range(6):
            evb, odb = idx[PP_ORDER[b]]
            YC[a, b] = np.concatenate([chi[np.ix_(eva, evb)].ravel(),
                                       chi[np.ix_(oda, odb)].ravel()])
    Rblocks = rotation_blocks(U)
    Y_frame = np.zeros((6, 6, 32))
    for a in range(6):
        Rev_a, Rod_a = Rblocks[a]
        for b in range(6):
            Rev_b, Rod_b = Rblocks[b]
            E = Rev_a.T @ YC[a, b, :16].reshape(4, 4) @ Rev_b
            O = Rod_a.T @ YC[a, b, 16:].reshape(4, 4) @ Rod_b
            Y_frame[a, b] = np.concatenate([E.ravel(), O.ravel()])
    Rev, Rod = rotation_blocks(np.array([P, P, P, P]))[0]
    Y_fin = np.zeros((6, 6, 32))
    for a in range(6):
        for b in range(6):
            E = Rev.T @ Y_frame[a, b, :16].reshape(4, 4) @ Rev
            O = Rod.T @ Y_frame[a, b, 16:].reshape(4, 4) @ Rod
            Y_fin[a, b] = np.concatenate([E.ravel(), O.ravel()])
    return orient, Y_fin, gap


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


def scalar_block_features(pairs_can, h0, lam, U, onsite_vals):
    occ = [float(p[2]) for p in pairs_can]
    pp_feats = {ppo: pp_local_features(pairs_can, h0, occ, lam, U, onsite_vals, ppo) for ppo in PP_ORDER}
    rows = []
    for a in range(6):
        for b in range(6):
            pa, pb = set(PP_ORDER[a]), set(PP_ORDER[b])
            rel = [1.0 if a == b else 0.0, 1.0 if len(pa & pb) == 1 else 0.0,
                   1.0 if len(pa & pb) == 0 else 0.0]
            rows.append(np.concatenate([pp_feats[PP_ORDER[a]], pp_feats[PP_ORDER[b]], rel]))
    return np.array(rows), occ
