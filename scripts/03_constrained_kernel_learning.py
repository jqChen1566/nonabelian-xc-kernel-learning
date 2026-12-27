import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ring4_core import (
    basis_coefficients,
    build_ring,
    physical_channels,
)


def sym_basis(idx, dim=48):
    idx = np.array(idx, dtype=int)
    n = len(idx)
    basis = []
    for a in range(n):
        B = np.zeros((dim, dim))
        B[idx[a], idx[a]] = 1.0
        basis.append(B)
    for a in range(n):
        for b in range(a + 1, n):
            B = np.zeros((dim, dim))
            val = 1.0 / np.sqrt(2.0)
            B[idx[a], idx[b]] = val
            B[idx[b], idx[a]] = val
            basis.append(B)
    return basis


def make_mode_basis(mode, even_pos, odd_pos, pair_blocks_even, pair_blocks_odd):
    if mode == "constrained":
        return sym_basis(even_pos) + sym_basis(odd_pos)
    if mode == "unconstrained":
        return sym_basis(np.arange(48))
    if mode == "even_only":
        return sym_basis(even_pos)
    if mode == "odd_only":
        return sym_basis(odd_pos)
    if mode == "pairdiag":
        out = []
        for be, bo in zip(pair_blocks_even, pair_blocks_odd):
            out += sym_basis(be) + sym_basis(bo)
        return out
    if mode == "scalar":
        return [np.eye(48)]
    raise RuntimeError(mode)


def build_design(mode, data, train_dirs, chan_weight):
    chi = data["chi_exact_i"]
    chis = data["chi_ks_i"]
    fh = data["f_H_i"]
    C = data["C_i"]
    R0 = chi - chis - chis @ fh @ chi
    sw = np.sqrt(chan_weight)
    target = -np.concatenate([
        (R0 @ train_dirs).ravel(),
        sw * (C.T @ R0 @ C).ravel(),
    ])
    basis = make_mode_basis(mode, data["even_pos"], data["odd_pos"],
                            data["pair_blocks_even"], data["pair_blocks_odd"])
    design = np.empty((len(target), len(basis)))
    for k, B in enumerate(basis):
        M = -chis @ B @ chi
        design[:, k] = np.concatenate([
            (M @ train_dirs).ravel(),
            sw * (C.T @ M @ C).ravel(),
        ])
    return basis, design, target


def evaluate_F(F, data, train_dirs, test_dirs):
    chi = data["chi_exact_i"]
    chis = data["chi_ks_i"]
    fh = data["f_H_i"]
    F_exact = data["f_xc_i"]
    inv_ks = data["inv_ks_i"]
    C = data["C_i"]
    chi_pred = np.linalg.inv(inv_ks - fh - F)
    R_pred = chi - chis - chis @ (fh + F) @ chi
    chan_exact = C.T @ chi @ C
    chan_pred = C.T @ chi_pred @ C
    return {
        "train_resp": float(np.linalg.norm((chi_pred - chi) @ train_dirs) / np.linalg.norm(chi @ train_dirs)),
        "test_resp": float(np.linalg.norm((chi_pred - chi) @ test_dirs) / np.linalg.norm(chi @ test_dirs)),
        "channel": float(np.linalg.norm(chan_pred - chan_exact) / np.linalg.norm(chan_exact)),
        "kernel": float(np.linalg.norm(F - F_exact) / np.linalg.norm(F_exact)),
        "dyson_test_residual": float(np.linalg.norm(R_pred @ test_dirs) / np.linalg.norm(chi @ test_dirs)),
    }


def fit_mode(mode, data, train_dirs, test_dirs, chan_weight=0.05):
    basis, design, target = build_design(mode, data, train_dirs, chan_weight)
    theta, _, rank, sv = np.linalg.lstsq(design, target, rcond=None)
    F = np.zeros((48, 48))
    for k, B in enumerate(basis):
        F += theta[k] * B
    F = 0.5 * (F + F.T)
    out = {
        "mode": mode, "n_params": int(len(basis)),
        "theta_norm": float(np.linalg.norm(theta)),
        "fit_residual_norm": float(np.linalg.norm(design @ theta - target)),
        "lstsq_rank": int(rank),
        "lstsq_cond": float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf"),
        **evaluate_F(F, data, train_dirs, test_dirs),
    }
    return out, F


def constraint_residuals(F64, Tmat, intra_idx, basis):
    cI = np.array([np.trace(F @ np.eye(8)).real for F in basis])
    nF = np.linalg.norm(F64)
    return {
        "sym": float(np.linalg.norm(F64 - F64.T) / nF),
        "T_covariance": float(np.linalg.norm(F64 - Tmat.T @ F64 @ Tmat) / nF),
        "support_leakage": float((np.linalg.norm(F64[intra_idx, :]) + np.linalg.norm(F64[:, intra_idx])) / nF),
        "particle_number": float(np.linalg.norm(F64 @ cI)),
    }


def local_pair_rotation_check(F64, d, rng, n_trials=3):
    ab = d["ab"]
    basis = d["basis"]
    intra_idx = d["intra_idx"]
    Tmat = d["Tmat"]
    resid = []
    for _ in range(n_trials):
        blocks = []
        for _p in range(4):
            A = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
            Q, Rmat = np.linalg.qr(A)
            Q = Q @ np.diag(np.exp(-1j * np.angle(np.diag(Rmat))))
            Q = Q / np.sqrt(np.linalg.det(Q))
            blocks.append(Q)
        W_coord = np.zeros((8, 8), dtype=complex)
        for p, Q in enumerate(blocks):
            W_coord[2 * p:2 * p + 2, 2 * p:2 * p + 2] = Q
        W = ab @ W_coord @ ab.conj().T
        R = np.zeros((64, 64))
        for a, E in enumerate(basis):
            Ep = W @ E @ W.conj().T
            for b, Fb in enumerate(basis):
                R[b, a] = np.trace(Fb @ Ep).real
        orth = float(np.linalg.norm(R.T @ R - np.eye(64)))
        parity_comm = float(np.linalg.norm(R.T @ Tmat @ R - Tmat))
        Fp = R.T @ F64 @ R
        ch = constraint_residuals(Fp, Tmat, intra_idx, basis)
        resid.append({"orth": orth, "parity_comm": parity_comm, **ch})
    return resid


def main():
    d = build_ring()
    inter_idx = d["inter_idx"]
    intra_idx = d["intra_idx"]
    labels_i = [d["labels"][i] for i in inter_idx]
    parity_i = d["parity"][inter_idx]
    even_pos = np.where(parity_i == 1)[0]
    odd_pos = np.where(parity_i == -1)[0]
    pairpairs_i = [str(x) for x in d["pairpairs"][inter_idx]]
    pair_blocks_even = []
    pair_blocks_odd = []
    for pp in sorted(set(pairpairs_i)):
        sel = [i for i, x in enumerate(pairpairs_i) if x == pp]
        pair_blocks_even.append([i for i in sel if parity_i[i] == 1])
        pair_blocks_odd.append([i for i in sel if parity_i[i] == -1])

    chans = physical_channels()
    Cchan = basis_coefficients(d["basis"], chans)
    C_i = Cchan[inter_idx, :]
    data = {
        "chi_exact_i": d["chi_exact_i"].real,
        "chi_ks_i": d["chi_ks_i"].real,
        "f_H_i": d["f_H_i"].real,
        "f_xc_i": d["f_xc_i"].real,
        "inv_ks_i": np.linalg.inv(d["chi_ks_i"].real),
        "C_i": C_i,
        "even_pos": even_pos, "odd_pos": odd_pos,
        "pair_blocks_even": pair_blocks_even, "pair_blocks_odd": pair_blocks_odd,
    }
    rng = np.random.default_rng(20261225)

    def ortho(m, n):
        Q, _ = np.linalg.qr(rng.standard_normal((m, n)))
        return Q

    q_even = ortho(24, 24)
    q_odd = ortho(24, 24)
    train_even = np.zeros((48, 18))
    train_even[even_pos, :] = q_even[:, :18]
    train_odd = np.zeros((48, 18))
    train_odd[odd_pos, :] = q_odd[:, :18]
    test_even = np.zeros((48, 6))
    test_even[even_pos, :] = q_even[:, 18:]
    test_odd = np.zeros((48, 6))
    test_odd[odd_pos, :] = q_odd[:, 18:]
    train_dirs = np.concatenate([train_even, train_odd], axis=1)
    test_dirs = np.concatenate([test_even, test_odd], axis=1)
    # 训练/测试方向在各自奇偶块内正交
    assert np.allclose(train_dirs.T @ train_dirs, np.eye(36), atol=1e-10)
    assert np.allclose(test_dirs.T @ test_dirs, np.eye(12), atol=1e-10)
    assert np.allclose(train_dirs.T @ test_dirs, 0.0, atol=1e-10)

    results = {}
    learned = {}
    for mode in ["constrained", "unconstrained", "pairdiag", "even_only", "odd_only", "scalar"]:
        res, F = fit_mode(mode, data, train_dirs, test_dirs, chan_weight=0.05)
        results[mode] = res
        learned[mode] = F
        print(mode, json.dumps(res, ensure_ascii=False))

    Tmat = d["Tmat"]
    basis = d["basis"]
    constraints_all = {}
    for mode, F in learned.items():
        F64 = np.zeros((64, 64))
        F64[np.ix_(inter_idx, inter_idx)] = F
        constraints_all[mode] = constraint_residuals(F64, Tmat, intra_idx, basis)
    F48 = learned["constrained"]
    F64 = np.zeros((64, 64))
    F64[np.ix_(inter_idx, inter_idx)] = F48
    rot_check = local_pair_rotation_check(F64, d, rng, n_trials=3)

    # 噪声稳健性：同一噪声向量加到响应残差和目标通道残差，比较约束模型与无约束模型
    noise_rng = np.random.default_rng(4242)
    noise_study = {}
    designs = {}
    for mode in ["constrained", "unconstrained"]:
        basis_m, design, target = build_design(mode, data, train_dirs, 0.05)
        designs[mode] = (basis_m, design, target)
    sigmas = [0.0, 1e-4, 1e-3, 1e-2]
    for sigma in sigmas:
        noise = noise_rng.standard_normal(len(target))
        noise = noise / np.linalg.norm(noise) * np.linalg.norm(target) * sigma
        row = {}
        for mode in ["constrained", "unconstrained"]:
            basis_m, design, target = designs[mode]
            theta = np.linalg.lstsq(design, target + noise, rcond=None)[0]
            F = np.zeros((48, 48))
            for k, B in enumerate(basis_m):
                F += theta[k] * B
            F = 0.5 * (F + F.T)
            F64m = np.zeros((64, 64))
            F64m[np.ix_(inter_idx, inter_idx)] = F
            ev = evaluate_F(F, data, train_dirs, test_dirs)
            row[mode] = {"test_resp": ev["test_resp"], "channel": ev["channel"],
                         "kernel": ev["kernel"], **constraint_residuals(F64m, Tmat, intra_idx, basis)}
        noise_study[str(sigma)] = row

    # 二次能量 Hessian 的导数一致性数值检查
    rng2 = np.random.default_rng(7)
    xs = rng2.standard_normal(64)
    eps = 1e-6
    grad_fd = np.zeros(64)
    for i in range(64):
        xp = xs.copy()
        xp[i] += eps
        xm = xs.copy()
        xm[i] -= eps
        grad_fd[i] = (0.5 * xp @ F64 @ xp - 0.5 * xm @ F64 @ xm) / (2 * eps)
    grad_analytic = F64 @ xs
    deriv_res = {
        "gradient_fd_vs_analytic": float(np.linalg.norm(grad_fd - grad_analytic) / np.linalg.norm(grad_analytic)),
        "symmetry_supplies_hessian_consistency": float(np.linalg.norm(F64 - F64.T) / np.linalg.norm(F64)),
    }

    out = {
        "model": "ring4 48-dim KS support constrained kernel learning prototype (Dyson response residual regression)",
        "train_directions": 36, "test_directions": 12,
        "channel_loss_weight": 0.05,
        "results": results,
        "constraints_all_modes": constraints_all,
        "local_pair_su2_rotation_check_constrained": rot_check,
        "noise_study": noise_study,
        "derivative_consistency": deriv_res,
        "target_kernel_norm": float(np.linalg.norm(data["f_xc_i"])),
    }
    Path("data").mkdir(exist_ok=True)
    Path("data/03_constrained_kernel_learning.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez("data/03_constrained_kernel_learning.npz",
             F48_constrained=learned["constrained"], F48_exact=data["f_xc_i"],
             inter_idx=inter_idx, train_dirs=train_dirs, test_dirs=test_dirs,
             F48_unconstrained=learned["unconstrained"])
    print("constraints", json.dumps(constraints_all["constrained"], ensure_ascii=False))
    print("rotation", json.dumps(rot_check[0], ensure_ascii=False))
    print("noise")
    for sigma, row in noise_study.items():
        print(sigma, json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
