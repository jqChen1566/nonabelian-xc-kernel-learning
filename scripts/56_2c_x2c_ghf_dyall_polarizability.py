import json
import time
from pathlib import Path

import numpy as np
from pyscf import gto, scf
from pyscf.scf import cphf

BASIS = "dyall-ae2z"
MOLECULES = [("HI", "H 0 0 0; I 0 0 3.0"), ("HAt", "H 0 0 0; At 0 0 3.2")]


def dipole_operators(mol):
    nao = mol.nao
    r = mol.intor("int1e_r", comp=3)
    ops = []
    for mu in range(3):
        D = r[mu]
        B = np.block([[D, np.zeros_like(D)], [np.zeros_like(D), D]])
        ops.append(B.astype(complex))
    return ops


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
    out = {"pyscf_version": __import__("pyscf").__version__, "basis": BASIS,
           "unit": "Bohr", "molecules": {}}
    for name, atom in MOLECULES:
        mol = gto.M(atom=atom, basis=BASIS, unit="Bohr", verbose=0)
        mf = scf.GHF(mol).x2c1e()
        mf.conv_tol = 1e-10
        mf.conv_tol_grad = 1e-6
        mf.max_cycle = 200
        t0 = time.time()
        mf.kernel()
        if not mf.converged:
            raise RuntimeError(f"GHF failed {name}")
        tbase = time.time() - t0
        ops = dipole_operators(mol)
        t1 = time.time()
        chi = response_ghf_cphf(mf, mol, ops, tol=1e-8)
        alpha = -chi
        rec = {
            "atom": atom, "nao_spatial": mol.nao, "n_spin_orbitals": 2 * mol.nao,
            "energy_ha": float(mf.e_tot), "base_time_s": tbase,
            "response_time_s": time.time() - t1,
            "response_chi_au": chi.tolist(),
            "polarizability_au": alpha.tolist(),
            "polarizability_isotropic_au": float(np.trace(alpha) / 3.0),
            "polarizability_zz_au": float(alpha[2, 2]),
            "polarizability_xx_au": float(alpha[0, 0]),
        }
        out["molecules"][name] = rec
        print(name, rec, flush=True)
        Path("data/56_2c_x2c_ghf_dyall_polarizability.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
