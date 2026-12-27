import basis_set_exchange as bse
import json
import time
from pathlib import Path

import numpy as np
from pyscf import gto, scf
from pyscf.scf import cphf

MOLECULES = [("HI", "H 0 0 0; I 0 0 3.0"), ("HAt", "H 0 0 0; At 0 0 3.2")]
ENERGY_TOL = 1e-10
RESPONSE_TOL = 1e-8


def uncontracted_element(z):
    data = bse.get_basis(
        "x2c-SVPall",
        elements=[str(z)],
        uncontract_general=True,
        uncontract_segmented=True,
    )
    shells = []
    for sh in data["elements"][str(z)]["electron_shells"]:
        ang = sh["angular_momentum"]
        if len(ang) != 1:
            raise RuntimeError(f"multi-l shell for Z={z}: {ang}")
        exps = sh["exponents"]
        coeffs = sh["coefficients"]
        if len(exps) != 1 or len(coeffs) != 1 or len(coeffs[0]) != 1:
            raise RuntimeError(f"shell not fully uncontracted for Z={z}")
        shells.append([int(ang[0]), [float(exps[0]), float(coeffs[0][0])]])
    return shells


def build_uncontracted_basis():
    return {
        "H": uncontracted_element(1),
        "I": uncontracted_element(53),
        "At": uncontracted_element(85),
    }


def dipole_operators(mol):
    nao = mol.nao
    r = mol.intor("int1e_r", comp=3)
    ops = []
    for mu in range(3):
        D = r[mu]
        B = np.block([[D, np.zeros_like(D)], [np.zeros_like(D), D]])
        ops.append(B.astype(complex))
    return ops


def response_ghf_cphf(mf, mol, Bs, tol):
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
    chi = np.zeros((n, n))
    for j, Bj in enumerate(Bs):
        h_ai = Cv.conj().T @ Bj @ Co
        u, _ = cphf.solve(fvind, e, mf.mo_occ, h_ai, tol=tol, max_cycle=100, verbose=0)
        D1 = Cv @ u @ Co.conj().T
        D1 = D1 + D1.conj().T
        for i, Bi in enumerate(Bs):
            chi[i, j] = np.trace(Bi @ D1).real
    return chi


def main():
    basis = build_uncontracted_basis()
    out = {
        "pyscf_version": __import__("pyscf").__version__,
        "basis": "x2c-svpall",
        "uncontracted": True,
        "unit": "Bohr",
        "molecules": {},
    }
    for name, atom in MOLECULES:
        mol = gto.M(atom=atom, basis=basis, unit="Bohr", verbose=0)
        mf = scf.GHF(mol).x2c1e()
        mf.conv_tol = ENERGY_TOL
        mf.conv_tol_grad = 1e-6
        mf.max_cycle = 200
        t0 = time.time()
        mf.kernel()
        if not mf.converged:
            raise RuntimeError(f"GHF failed {name}")
        tbase = time.time() - t0
        ops = dipole_operators(mol)
        t1 = time.time()
        chi = response_ghf_cphf(mf, mol, ops, RESPONSE_TOL)
        alpha = -chi
        rec = {
            "atom": atom,
            "nao_spatial": int(mol.nao),
            "n_spin_orbitals": int(2 * mol.nao),
            "energy_ha": float(mf.e_tot),
            "base_time_s": tbase,
            "response_time_s": time.time() - t1,
            "response_chi_au": chi.tolist(),
            "polarizability_au": alpha.tolist(),
            "polarizability_isotropic_au": float(np.trace(alpha) / 3.0),
            "polarizability_zz_au": float(alpha[2, 2]),
            "polarizability_xx_au": float(alpha[0, 0]),
        }
        out["molecules"][name] = rec
        print(name, rec, flush=True)
        Path("data/59_2c_x2c_ghf_svpall_uncontracted_polarizability.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
