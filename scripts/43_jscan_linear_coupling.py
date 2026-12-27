import json
import runpy
import sys
import time
from pathlib import Path

import numpy as np
from pyscf import dft, gto
from scipy.sparse.linalg import LinearOperator, gmres

ns = runpy.run_path("scripts/37_jscan_energy_potential.py", run_name="jscan_mod")
BASIS = "x2c-svpall"
UNIT = "Bohr"
MOLECULES = {"HI": "H 0 0 0; I 0 0 3.0", "HAt": "H 0 0 0; At 0 0 3.2"}


def make_perturbations(mol):
    nao = mol.nao
    aoslice = mol.aoslice_by_atom()
    ops, labels = [], []
    for ia in range(mol.natm):
        p0, p1 = aoslice[ia, 2], aoslice[ia, 3]
        w = np.zeros(nao)
        w[p0:p1] = 1.0
        P = np.diag(w)
        Z = np.zeros((nao, nao), dtype=complex)
        for comp in ["0", "x", "y", "z"]:
            if comp == "0":
                B = np.block([[P, Z], [Z, P]])
            elif comp == "z":
                B = np.block([[P, Z], [Z, -P]])
            elif comp == "x":
                B = np.block([[Z, P], [P, Z]])
            else:
                B = np.block([[Z, -1j * P], [1j * P, Z]])
            ops.append(B.astype(complex))
            labels.append(f"{mol.atom_symbol(ia)}_{comp}")
    return ops, labels


def response_metrics(chi_ref, chi_base):
    ref_norm = float(np.linalg.norm(chi_ref))
    err = chi_base - chi_ref
    na = [1, 2, 5, 6]
    ab = [0, 3, 4, 7]
    na_ref = chi_ref[np.ix_(na, na)]
    na_base = chi_base[np.ix_(na, na)]
    trunc = np.zeros_like(chi_ref)
    trunc[np.ix_(ab, ab)] = chi_ref[np.ix_(ab, ab)]
    return {
        "rel_response_error": float(np.linalg.norm(err) / ref_norm),
        "max_abs_diff": float(np.max(np.abs(err))),
        "na_block_norm_ref": float(np.linalg.norm(na_ref) / ref_norm),
        "na_block_norm_base": float(np.linalg.norm(na_base) / ref_norm),
        "na_block_diff_rel": float(np.linalg.norm(na_base - na_ref) / np.linalg.norm(na_ref)),
        "abelian_truncation_error_ref": float(np.linalg.norm(trunc - chi_ref) / ref_norm),
    }


def solve_response(mol, cache, name, cols=None):
    t0 = time.time()
    mf0 = dft.GKS(mol, xc="LDA,VWN").x2c1e()
    mf0.conv_tol = 1e-8
    mf0.kernel()
    nocc = int(np.sum(mf0.mo_occ > 0))
    mf = ns["make_jscan_mf"](mol, cache, True, nocc)
    mf.mo_coeff = mf0.mo_coeff.copy()
    mf.mo_occ = mf0.mo_occ.copy()
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("base JSCAN SCF failed")
    base_time = time.time() - t0
    print(name, "base", mf.e_tot, "cycles", mf.cycles, "time", round(base_time, 2), flush=True)
    C = mf.mo_coeff
    occ = mf.mo_occ > 0
    Co = C[:, occ]
    Cv = C[:, ~occ]
    nvir, nocc_ = Cv.shape[1], Co.shape[1]
    e = mf.mo_energy
    evir = e[~occ]
    eocc = e[occ]
    h1_ops, labels = make_perturbations(mol)
    dm0 = mf.make_rdm1()
    Cocc = Co.copy()
    dm_mo = Cocc @ Cocc.conj().T
    dm_match = float(np.linalg.norm(dm_mo - dm0))
    print(name, "dm convention check", dm_match, flush=True)
    _, _, diag0 = ns["build_vxc"](cache, Cocc, jscan=True)
    print(name, "base diag", diag0, flush=True)

    def kernel_action(Uflat):
        U = Uflat.reshape(nvir, nocc_)
        CvU = Cv @ U
        norm = float(np.linalg.norm(CvU))
        step = 1e-6 / max(norm, 1e-12)
        _, vp, _ = ns["build_vxc"](cache, Cocc + step * CvU, jscan=True)
        _, vm, _ = ns["build_vxc"](cache, Cocc - step * CvU, jscan=True)
        V1 = (vp - vm) / (2.0 * step)
        D1 = CvU @ Co.conj().T
        D1 = D1 + D1.conj().T
        J1 = mf.get_j(mol, D1, 1)
        F1 = V1 + J1
        proj = Cv.conj().T @ F1 @ Co
        base = (evir[:, None] - eocc[None, :]) * U
        return (base + proj).reshape(-1)

    # preconditioner diagonal inverse
    diag = (evir[:, None] - eocc[None, :]).reshape(-1)
    M = LinearOperator((nvir * nocc_, nvir * nocc_), matvec=lambda x: x / diag, dtype=complex)
    ncols = len(h1_ops)
    chi = np.zeros((ncols, ncols))
    selected = list(range(ncols)) if cols is None else [int(c) for c in cols]
    times = []
    iters = []
    for j in selected:
        hj = Cv.conj().T @ h1_ops[j] @ Co
        rhs = -hj.reshape(-1)
        count = [0]

        def mv(x):
            count[0] += 1
            return kernel_action(x)

        A = LinearOperator((nvir * nocc_, nvir * nocc_), matvec=mv, dtype=complex)
        t1 = time.time()
        Uflat, info = gmres(A, rhs, M=M, rtol=1e-6, atol=1e-8, maxiter=15, restart=15)
        dt = time.time() - t1
        if info != 0:
            raise RuntimeError(f"gmres failed col {j} info {info}")
        U = Uflat.reshape(nvir, nocc_)
        CvU = Cv @ U
        D1 = CvU @ Co.conj().T
        D1 = D1 + D1.conj().T
        for i, Bi in enumerate(h1_ops):
            chi[i, j] = np.trace(Bi @ D1).real
        times.append(dt)
        iters.append(count[0])
        print(name, "column", j, labels[j], "gmres_iters", count[0], "time", round(dt, 2),
              "elapsed", round(time.time() - t0, 1), flush=True)
    return {"labels": labels, "base_energy_ha": float(mf.e_tot), "base_cycles": int(mf.cycles),
            "base_time_s": base_time, "base_diagnostics": diag0,
            "selected_columns": selected, "gmres_iters": iters, "column_times_s": times,
            "response_partial": chi.tolist()}


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "HI"
    cols = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    mol = gto.M(atom=MOLECULES[name], basis=BASIS, unit=UNIT, verbose=0)
    cache = ns["GridCache"](mol)
    rec = solve_response(mol, cache, name, cols)
    out_path = Path(f"data/43_jscan_linear_coupling_{name}.json")
    out_path.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", out_path, flush=True)


if __name__ == "__main__":
    main()
