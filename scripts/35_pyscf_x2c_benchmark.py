import json
import time
from pathlib import Path

import numpy as np
from pyscf import dft, gto, scf
from pyscf.dft import libxc
from pyscf.scf import cphf

DELTA = 1e-4
CONV_TOL = 1e-12
CONV_GRAD = 1e-6
MOLECULES = [("HI", "H 0 0 0; I 0 0 3.0"), ("HAt", "H 0 0 0; At 0 0 3.2")]
BASIS = "x2c-svpall"
UNIT = "Bohr"
COMPS = ["0", "x", "y", "z"]


def random_su2(rng):
    A = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.exp(-1j * np.angle(np.diag(R))))
    return Q / np.sqrt(np.linalg.det(Q))


def make_perturbations(mol):
    nao = mol.nao
    aoslice = mol.aoslice_by_atom()
    ops = []
    labels = []
    for ia in range(mol.natm):
        p0, p1 = aoslice[ia, 2], aoslice[ia, 3]
        w = np.zeros(nao)
        w[p0:p1] = 1.0
        P = np.diag(w)
        Z = np.zeros((nao, nao), dtype=complex)
        for comp in COMPS:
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


def make_x2c_mf(mol, method):
    if method == "x2c_ghf":
        mf = scf.GHF(mol).x2c1e()
        mf.conv_tol_grad = CONV_GRAD
    elif method == "x2c_gks_lsda":
        mf = dft.GKS(mol, xc="LDA,VWN").x2c1e()
        mf.conv_tol_grad = 1e-5
    else:
        raise ValueError(method)
    mf.max_cycle = 200
    mf.conv_tol = CONV_TOL
    return mf


def solve_base(mol, method):
    mf = make_x2c_mf(mol, method)
    t0 = time.time()
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"base SCF failed: {method}")
    return mf, mf.get_hcore().copy(), mf.mo_coeff.copy(), mf.mo_occ.copy(), time.time() - t0


def response_from_basis(mf, h0, base_mo, base_occ, Bs, delta=DELTA):
    n = len(Bs)
    vals_plus = np.zeros((n, n))
    vals_minus = np.zeros((n, n))
    for j, Bj in enumerate(Bs):
        for sign, store in [(1.0, vals_plus), (-1.0, vals_minus)]:
            mf.get_hcore = lambda *args, _h=h0, _B=Bj, _s=sign: _h + _s * delta * _B
            mf.mo_coeff = base_mo.copy()
            mf.mo_occ = base_occ.copy()
            mf.conv_tol = CONV_TOL
            mf.kernel()
            if not mf.converged:
                raise RuntimeError(f"perturbed SCF failed at column {j}")
            dm = mf.make_rdm1()
            for i, Bi in enumerate(Bs):
                store[i, j] = np.trace(Bi @ dm).real
    chi_raw = (vals_plus - vals_minus) / (2.0 * delta)
    sym = float(np.linalg.norm(chi_raw - chi_raw.T) / np.linalg.norm(chi_raw))
    chi = 0.5 * (chi_raw + chi_raw.T)
    return chi, chi_raw, sym


def response_ghf_cphf(mf, mol, Bs, tol=1e-10):
    C = mf.mo_coeff
    occ = mf.mo_occ > 0
    vir = ~occ
    Co = C[:, occ]
    Cv = C[:, vir]
    nocc, nvir = Co.shape[1], Cv.shape[1]
    e = mf.mo_energy

    def fvind(mo1):
        mo1 = np.asarray(mo1).reshape(-1, nvir, nocc)
        out = np.zeros_like(mo1, dtype=complex)
        for k, u in enumerate(mo1):
            D1 = Cv @ u @ Co.conj().T
            D1 = D1 + D1.conj().T
            v1 = mf.get_veff(mol, D1)
            out[k] = Cv.conj().T @ v1 @ Co
        return out.reshape(np.asarray(mo1).shape)

    n = len(Bs)
    chi_raw = np.zeros((n, n))
    for j, Bj in enumerate(Bs):
        h_ai = Cv.conj().T @ Bj @ Co
        u, _ = cphf.solve(fvind, e, mf.mo_occ, h_ai, tol=tol, max_cycle=100, verbose=0)
        D1 = Cv @ u @ Co.conj().T
        D1 = D1 + D1.conj().T
        for i, Bi in enumerate(Bs):
            chi_raw[i, j] = np.trace(Bi @ D1).real
    sym = float(np.linalg.norm(chi_raw - chi_raw.T) / np.linalg.norm(chi_raw))
    chi = 0.5 * (chi_raw + chi_raw.T)
    return chi, chi_raw, sym


def local_rotation_matrix(mol, rotations):
    nao = mol.nao
    aoslice = mol.aoslice_by_atom()
    W = np.eye(2 * nao, dtype=complex)
    for ia, U in rotations.items():
        p0, p1 = aoslice[ia, 2], aoslice[ia, 3]
        for p in range(p0, p1):
            idx = [p, nao + p]
            W[np.ix_(idx, idx)] = U
    return W


def response_metrics(chi_ref, chi_base):
    ref_norm = float(np.linalg.norm(chi_ref))
    err = chi_base - chi_ref
    na = [1, 2, 5, 6]
    ab = [0, 3, 4, 7]
    chi_ref_na = chi_ref[np.ix_(na, na)]
    chi_base_na = chi_base[np.ix_(na, na)]
    na_norm = float(np.linalg.norm(chi_ref_na))
    trunc = np.zeros_like(chi_ref)
    trunc[np.ix_(ab, ab)] = chi_ref[np.ix_(ab, ab)]
    return {
        "rel_response_error": float(np.linalg.norm(err) / ref_norm),
        "max_abs_diff": float(np.max(np.abs(err))),
        "na_block_norm_ref": float(na_norm / ref_norm),
        "na_block_norm_base": float(np.linalg.norm(chi_base_na) / ref_norm),
        "na_block_diff_rel": float(np.linalg.norm(chi_base_na - chi_ref_na) / max(na_norm, 1e-30)),
        "abelian_truncation_error_ref": float(np.linalg.norm(trunc - chi_ref) / ref_norm),
        "cross_site_norm_ref": float(np.linalg.norm(chi_ref[:4, 4:]) / ref_norm),
        "cross_site_norm_base": float(np.linalg.norm(chi_base[:4, 4:]) / ref_norm),
    }


def main():
    out = {"pyscf_version": __import__("pyscf").__version__, "basis": BASIS,
           "unit": UNIT, "delta": DELTA, "conv_tol": CONV_TOL,
           "conv_tol_grad": CONV_GRAD, "molecules": {}, "blocking": {}}
    for xcname in ["JSCAN", "jscan"]:
        try:
            libxc.parse_xc(xcname)
            out["blocking"]["jscan_available"] = True
        except Exception as e:
            out["blocking"]["jscan_available"] = False
            out["blocking"]["jscan_error"] = f"{type(e).__name__}: {str(e)[:160]}"
    out["blocking"]["basis_elements"] = {}
    for el in ["H", "I", "At", "Mo", "Se"]:
        try:
            gto.basis.load(BASIS, el)
            out["blocking"]["basis_elements"][el] = True
        except Exception as e:
            out["blocking"]["basis_elements"][el] = False
    out["blocking"]["static_response_method"] = "analytic GHF CPHF for X2C-GHF; central finite difference for X2C-GKS-LSDA"
    out["blocking"]["full_td_response_used"] = False
    out["blocking"]["full_td_note"] = "TDGHF on X2C1E_GSCF with 82 spinors did not finish within 240 s; static finite-difference response used"
    out["blocking"]["mose2_note"] = "MoSe2 periodic/layer response not attempted; only basis availability and diatomic basis size probed"
    rng = np.random.default_rng(20261234)
    for name, atom in MOLECULES:
        mol = gto.M(atom=atom, basis=BASIS, unit=UNIT, verbose=0)
        ops, labels = make_perturbations(mol)
        rec = {"atom": atom, "nao_spatial": mol.nao, "n_spin_orbitals": 2 * mol.nao,
               "nelectron": mol.nelectron, "perturbation_labels": labels, "methods": {}}
        chis = {}
        for method in ["x2c_ghf", "x2c_gks_lsda"]:
            mf, h0, base_mo, base_occ, tbase = solve_base(mol, method)
            t0 = time.time()
            if method == "x2c_ghf":
                chi, chi_raw, sym = response_ghf_cphf(mf, mol, ops)
            else:
                chi, chi_raw, sym = response_from_basis(mf, h0, base_mo, base_occ, ops)
            tauss = time.time() - t0
            chis[method] = chi
            rec["methods"][method] = {
                "converged": bool(mf.converged), "energy_ha": float(mf.e_tot),
                "base_time_s": float(tbase), "response_time_s": float(tauss),
                "symmetry_residual": sym, "response": chi.tolist()}
            print(name, method, "E", mf.e_tot, "base", round(tbase, 2), "resp", round(tauss, 2),
                  "sym", sym)
        rec["metrics"] = response_metrics(chis["x2c_ghf"], chis["x2c_gks_lsda"])
        if name == "HI":
            rec["gauge_test"] = {}
            U = random_su2(rng)
            W = local_rotation_matrix(mol, {0: U, 1: random_su2(rng)})
            Bs_rot = [W @ B @ W.conj().T for B in ops]
            vec = np.stack([B.reshape(-1) for B in ops], axis=1)
            vec_rot = np.stack([B.reshape(-1) for B in Bs_rot], axis=1)
            Qtr = np.linalg.lstsq(vec, vec_rot, rcond=None)[0]
            Qc = Qtr.T
            Q = Qc.real
            q_imag = float(np.linalg.norm(Qc.imag))
            rec_t = np.linalg.norm(vec @ Qtr - vec_rot) / np.linalg.norm(vec_rot)
            for method in ["x2c_ghf", "x2c_gks_lsda"]:
                mf, h0, base_mo, base_occ, tbase = solve_base(mol, method)
                if method == "x2c_ghf":
                    chi2, _, sym2 = response_ghf_cphf(mf, mol, Bs_rot)
                else:
                    chi2, _, sym2 = response_from_basis(mf, h0, base_mo, base_occ, Bs_rot)
                chi2_sym = 0.5 * (chi2 + chi2.T)
                expected = Q @ chis[method] @ Q.T
                cov = np.linalg.norm(chi2_sym - expected) / np.linalg.norm(expected)
                rec["gauge_test"][method] = {
                    "Q_orthogonality_residual": float(np.linalg.norm(Q @ Q.T - np.eye(8))),
                    "Q_imag_norm": q_imag,
                    "basis_reconstruction_residual": float(rec_t),
                    "response_covariance_residual": float(cov),
                    "raw_symmetry_residual": float(sym2),
                    "rotated_response": chi2_sym.tolist(), "Q": Q.tolist()}
                print(name, method, "gauge cov", cov, "Qorth",
                      rec["gauge_test"][method]["Q_orthogonality_residual"])
        out["molecules"][name] = rec
        Path("data/35_pyscf_x2c_benchmark.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("checkpoint saved", name)
    try:
        mol_mose = gto.M(atom="Mo 0 0 0; Se 0 0 2.6", basis=BASIS, unit=UNIT, verbose=0)
        out["blocking"]["MoSe_diatomic_nspin_orbitals"] = 2 * mol_mose.nao
        out["blocking"]["MoSe_diatomic_nbasis"] = int(mol_mose.nbas)
    except Exception as e:
        out["blocking"]["MoSe_diatomic_error"] = f"{type(e).__name__}: {str(e)[:160]}"
    Path("data/35_pyscf_x2c_benchmark.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                        encoding="utf-8")
    print("saved data/35_pyscf_x2c_benchmark.json")


if __name__ == "__main__":
    main()
