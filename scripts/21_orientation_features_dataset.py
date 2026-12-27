import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ring4_core import I2, T_OP, adapted_basis, build_ring, sx, sy, sz

PP_ORDER = ["01", "02", "03", "12", "13", "23"]
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
EV_LOCAL = [0, 2, 3, 7]
OD_LOCAL = [1, 4, 5, 6]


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
    labels_i = [labels[i] for i in inter]
    pp_i = [str(pp[i]) for i in inter]
    return chi, labels_i, pp_i, pairs_can


def chi_blocks(chi, labels_i, pp_i):
    idx = {}
    for ppo in PP_ORDER:
        sel = [i for i, x in enumerate(pp_i) if x == ppo]
        idx[ppo] = ([i for i in sel if labels_i[i].split("_")[-1] in ("I", "ix", "iz", "iy")],
                    [i for i in sel if labels_i[i].split("_")[-1] in ("sy", "sx", "sz", "iI")])
    out = []
    for a in range(6):
        eva, oda = idx[PP_ORDER[a]]
        for b in range(6):
            evb, odb = idx[PP_ORDER[b]]
            out.append(np.concatenate([chi[np.ix_(eva, evb)].ravel(), chi[np.ix_(oda, odb)].ravel()]))
    return np.array(out)


def orientation_channels(pairs_can, h0):
    H = np.zeros((4, 4, 2, 2), dtype=complex)
    K = np.zeros((6, 12, 2, 2), dtype=complex)
    Vs = [[None] * 4 for _ in range(4)]
    for p, (a, b, _o) in enumerate(pairs_can):
        for s in range(4):
            V = np.column_stack([a[2 * s:2 * s + 2], b[2 * s:2 * s + 2]])
            Vs[p][s] = V
            H[p, s] = V.conj().T @ V
    for k, (p, q) in enumerate(PAIRS):
        for s in range(4):
            j = (s + 1) % 4
            K[k, s] = Vs[p][s].conj().T @ Vs[q][s]
            Mf = h0[2 * s:2 * s + 2, 2 * j:2 * j + 2]
            Mb = h0[2 * j:2 * j + 2, 2 * s:2 * s + 2]
            K[k, 4 + s] = Vs[p][s].conj().T @ Mf @ Vs[q][j]
            K[k, 8 + s] = Vs[p][j].conj().T @ Mb @ Vs[q][s]
    return H, K


def main():
    meta = json.loads(Path("data/18_tail_extra_dataset.json").read_text(encoding="utf-8"))
    configs = meta["configs"]
    n = len(configs)
    H_all = np.zeros((n, 4, 4, 2, 2), dtype=complex)
    K_all = np.zeros((n, 6, 12, 2, 2), dtype=complex)
    chi_all = np.zeros((n, 48, 48))
    YU_all = np.zeros((n, 21, 32))
    UNORDERED = [(a, b) for a in range(6) for b in range(a, 6)]
    for cid, c in enumerate(configs):
        onsite = None if all(v == 0.0 for v in c["onsite_vals"]) else scalar_onsite(c["onsite_vals"])
        d = build_ring(lam=c["lam"], U=c["U"], onsite=onsite)
        chi, labels_i, pp_i, pairs_can = canonicalize(d)
        H, K = orientation_channels(pairs_can, d["h0"])
        H_all[cid] = H
        K_all[cid] = K
        chi_all[cid] = chi
        Yb = chi_blocks(chi, labels_i, pp_i).reshape(6, 6, 32)
        for k, (a, b) in enumerate(UNORDERED):
            YU_all[cid, k] = Yb[a, b]
        if cid % 30 == 0:
            print("orientation", cid, c["name"])
    print("saved", H_all.shape, K_all.shape, YU_all.shape)
    np.savez("data/21_orientation_features.npz", H=H_all, K=K_all, chi=chi_all, YU=YU_all)


if __name__ == "__main__":
    main()
