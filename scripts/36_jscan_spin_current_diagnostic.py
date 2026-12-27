import json
from pathlib import Path

import numpy as np
from pyscf import dft, gto, scf

BASIS = "x2c-svpall"
UNIT = "Bohr"
MOLECULES = [("HI", "H 0 0 0; I 0 0 3.0"), ("HAt", "H 0 0 0; At 0 0 3.2")]
PAULI = {
    "x": np.array([[0, 1], [1, 0]], dtype=complex),
    "y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "z": np.array([[1, 0], [0, -1]], dtype=complex),
}


def make_mf(mol, method):
    if method == "x2c_ghf":
        mf = scf.GHF(mol).x2c1e()
    elif method == "x2c_gks_lsda":
        mf = dft.GKS(mol, xc="LDA,VWN").x2c1e()
        mf.conv_tol_grad = 1e-5
    else:
        raise ValueError(method)
    mf.conv_tol = 1e-9
    mf.max_cycle = 100
    return mf


def spin_current_density(mol, mo_coeff, mo_occ):
    nao = mol.nao
    nspinor = mo_coeff.shape[0]
    assert nspinor == 2 * nao
    occ = mo_occ > 0
    Cocc = mo_coeff[:, occ]
    Cup = Cocc[:nao, :]
    Cdn = Cocc[nao:, :]
    grid = dft.gen_grid.Grids(mol)
    grid.build()
    coords = grid.coords
    weights = grid.weights
    ni = dft.numint.NumInt()
    ao = ni.eval_ao(mol, coords, deriv=1)
    a0 = ao[0]
    ag = ao[1:4]
    up = a0 @ Cup
    dn = a0 @ Cdn
    gup = np.einsum("pgr,ri->pgi", ag, Cup)
    gdn = np.einsum("pgr,ri->pgi", ag, Cdn)
    n = np.sum(np.abs(up) ** 2 + np.abs(dn) ** 2, axis=1).real
    grad_n = 2.0 * np.sum(
        np.real(np.conj(up)[None, :, :] * gup + np.conj(dn)[None, :, :] * gdn), axis=2)
    tau = 0.5 * np.sum(np.abs(gup) ** 2 + np.abs(gdn) ** 2, axis=(0, 2)).real
    J = np.zeros((3, 3, len(weights)), dtype=float)
    for s, name in enumerate(["x", "y", "z"]):
        sigma = PAULI[name]
        left = np.conj(up)[None, :, :] * (sigma[0, 0] * gup + sigma[0, 1] * gdn)
        left += np.conj(dn)[None, :, :] * (sigma[1, 0] * gup + sigma[1, 1] * gdn)
        J[s] = np.imag(left.sum(axis=2))
    return {"n": n, "grad_n": grad_n, "tau": tau, "J": J, "weights": weights}


def summarize(mol, method):
    mf = make_mf(mol, method)
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"SCF failed: {method}")
    data = spin_current_density(mol, mf.mo_coeff, mf.mo_occ)
    n, gn, tau, J, w = data["n"], data["grad_n"], data["tau"], data["J"], data["weights"]
    mask = n > 1e-8
    nm = n[mask]
    j2 = np.sum(J[:, :, mask] ** 2, axis=(0, 1))
    tau_w = np.sum(gn[:, mask] ** 2, axis=0) / (8.0 * nm)
    tau_unif = 0.3 * (3.0 * np.pi ** 2) ** (2.0 / 3.0) * nm ** (5.0 / 3.0)
    alpha = (tau[mask] - tau_w) / tau_unif
    alpha_tilde = alpha - j2 / (2.0 * nm * tau_unif)
    wmask = w[mask]
    out = {
        "method": method, "converged": bool(mf.converged), "energy_ha": float(mf.e_tot),
        "n_occ": int(np.sum(mf.mo_occ > 0)), "n_spin_orbitals": int(2 * mol.nao),
        "ngrid": int(len(w)), "active_grid_points": int(np.sum(mask)),
        "integrals": {
            "electron_number": float(np.sum(w * n)),
            "spin_current_sq_integral": float(np.sum(w * np.sum(J ** 2, axis=(0, 1)))),
            "alpha_weighted_mean": float(np.sum(wmask * alpha) / np.sum(wmask)),
            "alpha_tilde_weighted_mean": float(np.sum(wmask * alpha_tilde) / np.sum(wmask)),
            "delta_alpha_weighted_mean": float(np.sum(wmask * (alpha - alpha_tilde)) / np.sum(wmask)),
            "alpha_n_weighted_mean": float(np.sum(wmask * nm * alpha) / np.sum(wmask * nm)),
            "alpha_tilde_n_weighted_mean": float(np.sum(wmask * nm * alpha_tilde) / np.sum(wmask * nm)),
            "delta_alpha_n_weighted_mean": float(np.sum(wmask * nm * (alpha - alpha_tilde)) / np.sum(wmask * nm)),
            "alpha_positive_grid_points": int(np.sum(alpha >= -1e-10)),
            "alpha_tilde_positive_grid_points": int(np.sum(alpha_tilde >= -1e-10)),
            "alpha_tilde_min": float(np.min(alpha_tilde)),
        },
    }
    print(mol.atom, method, "E", mf.e_tot, out["integrals"])
    return out


def main():
    res = {"purpose": "JSCAN spin-current ingredients from arXiv:2401.07581v2", "molecules": {}}
    for name, atom in MOLECULES:
        mol = gto.M(atom=atom, basis=BASIS, unit=UNIT, verbose=0)
        res["molecules"][name] = {}
        for method in ["x2c_gks_lsda"]:
            res["molecules"][name][method] = summarize(mol, method)
    Path("data/36_jscan_spin_current_diagnostic.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved data/36_jscan_spin_current_diagnostic.json")


if __name__ == "__main__":
    main()
