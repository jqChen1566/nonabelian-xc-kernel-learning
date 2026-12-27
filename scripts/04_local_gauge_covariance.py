import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ring4_core import build_ring


def random_su2(rng):
    A = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.exp(-1j * np.angle(np.diag(R))))
    Q = Q / np.sqrt(np.linalg.det(Q))
    return Q


def block_diag_sites(blocks):
    W = np.zeros((8, 8), dtype=complex)
    for s, U in enumerate(blocks):
        W[2 * s:2 * s + 2, 2 * s:2 * s + 2] = U
    return W


def kernel64(d):
    F = np.zeros((64, 64))
    F[np.ix_(d["inter_idx"], d["inter_idx"])] = d["f_xc_i"].real
    return F


def mapping(W, basis_orig, basis_new):
    R = np.zeros((64, 64))
    for c, E in enumerate(basis_orig):
        Ew = W @ E @ W.conj().T
        for a, Fb in enumerate(basis_new):
            R[c, a] = np.trace(Ew @ Fb).real
    return R


def main():
    rng = np.random.default_rng(20261225)
    d0 = build_ring()
    F0 = kernel64(d0)
    chi0 = d0["chi_exact"].real
    trials = []
    for t in range(3):
        blocks = [random_su2(rng) for _ in range(4)]
        W = block_diag_sites(blocks)
        h0p = W @ d0["h0"] @ W.conj().T
        d1 = build_ring(h0=h0p)
        F1 = kernel64(d1)
        chi1 = d1["chi_exact"].real
        R = mapping(W, d0["basis"], d1["basis"])
        orth = float(np.linalg.norm(R.T @ R - np.eye(64)))
        parity_comm = float(np.linalg.norm(R.T @ d0["Tmat"] @ R - d0["Tmat"]))
        F_cov = R.T @ F0 @ R
        chi_cov = R.T @ chi0 @ R
        trials.append({
            "trial": t,
            "mapping_orth": orth,
            "mapping_parity_comm": parity_comm,
            "kernel_covariance_rel": float(np.linalg.norm(F1 - F_cov) / np.linalg.norm(F0)),
            "response_covariance_rel": float(np.linalg.norm(chi1 - chi_cov) / np.linalg.norm(chi0)),
            "kernel_norm_orig": float(np.linalg.norm(F0)),
            "kernel_norm_gauge": float(np.linalg.norm(F1)),
            "rank_exact_orig": int(np.linalg.matrix_rank(chi0, tol=1e-7)),
            "rank_exact_gauge": int(np.linalg.matrix_rank(chi1, tol=1e-7)),
            "support_leakage_orig": float((np.linalg.norm(F0[d0["intra_idx"], :]) + np.linalg.norm(F0[:, d0["intra_idx"]])) / np.linalg.norm(F0)),
            "support_leakage_gauge": float((np.linalg.norm(F1[d1["intra_idx"], :]) + np.linalg.norm(F1[:, d1["intra_idx"]])) / np.linalg.norm(F1)),
        })
        print(json.dumps(trials[-1], ensure_ascii=False))
    out = {
        "model": "4-site ring, local SU(2) spin-frame gauge covariance of exact Kramers kernel and response",
        "trials": trials,
    }
    Path("data").mkdir(exist_ok=True)
    Path("data/04_local_gauge_covariance.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("max kernel_covariance_rel", max(x["kernel_covariance_rel"] for x in trials))
    print("max response_covariance_rel", max(x["response_covariance_rel"] for x in trials))


if __name__ == "__main__":
    main()
