import json
import runpy
import time
from pathlib import Path

import numpy as np
from pyscf import gto, scf
from pyscf.scf import cphf

M59 = runpy.run_path("scripts/59_2c_x2c_ghf_svpall_uncontracted_polarizability.py")
MOLECULES = [
    ("HI", "H 0 0 0; I 0 0 3.0", ["H", "I"]),
    ("HAt", "H 0 0 0; At 0 0 3.2", ["H", "At"]),
]
SPIN = {
    "0": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex),
    "x": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex),
    "y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex),
    "z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex),
}
ENERGY_TOL = 1e-10
RESPONSE_TOL = 1e-8


def orthonormalized_projectors(mol, site_labels):
    S = mol.intor("int1e_ovlp")
    w, V = np.linalg.eigh(S)
    X = (V * np.sqrt(w)) @ V.T
    aoslice = mol.aoslice_by_atom()
    nao = mol.nao
    ops = []
    labels = []
    for ia, site in enumerate(site_labels):
        p0, p1 = int(aoslice[ia, 2]), int(aoslice[ia, 3])
        D = np.zeros((nao, nao))
        D[p0:p1, p0:p1] = np.eye(p1 - p0)
        P = X @ D @ X
        for comp in ["0", "x", "y", "z"]:
            ops.append(np.kron(SPIN[comp], P).astype(complex))
            labels.append(f"{site}_{comp}")
    return ops, labels, {"s_eig_min": float(w[0]), "s_eig_max": float(w[-1]), "s_cond": float(w[-1] / w[0])}


def response_ghf_cphf(mf, mol, Bs, tol, checkpoint_path, meta):
    C = mf.mo_coeff
    occ = mf.mo_occ > 0
    vir = ~occ
    Co = C[:, occ]
    Cv = C[:, vir]
    nvir, nocc = Cv.shape[1], Co.shape[1]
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
    columns = []
    for j, Bj in enumerate(Bs):
        t0 = time.time()
        h_ai = Cv.conj().T @ Bj @ Co
        u, _ = cphf.solve(fvind, e, mf.mo_occ, h_ai, tol=tol, max_cycle=100, verbose=0)
        D1 = Cv @ u @ Co.conj().T
        D1 = D1 + D1.conj().T
        for i, Bi in enumerate(Bs):
            chi[i, j] = np.trace(Bi @ D1).real
        columns.append({"column": j, "label": meta["labels"][j], "time_s": time.time() - t0})
        rec = dict(meta)
        rec["selected_columns"] = [c["column"] for c in columns]
        rec["column_records"] = columns
        rec["response"] = chi.tolist()
        Path(checkpoint_path).write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    return chi


def main():
    basis = M59["build_uncontracted_basis"]()
    out = {
        "pyscf_version": __import__("pyscf").__version__,
        "basis": "x2c-svpall",
        "uncontracted": True,
        "cart": True,
        "unit": "Bohr",
        "operator": "orthonormalized AO projector S^{1/2} D_A S^{1/2} (projector onto orthonormalized AOs of atom A) times 2-spin Pauli matrices",
        "molecules": {},
    }
    out_path = Path("data/72_2c_x2c_ghf_cart_ao_projector_orth_response.json")
    for name, atom, sites in MOLECULES:
        mol = gto.M(atom=atom, basis=basis, unit="Bohr", cart=True, verbose=0)
        mf = scf.GHF(mol).x2c1e()
        mf.conv_tol = ENERGY_TOL
        mf.conv_tol_grad = 1e-6
        mf.max_cycle = 200
        t0 = time.time()
        mf.kernel()
        if not mf.converged:
            raise RuntimeError(f"GHF failed {name}")
        base_time = time.time() - t0
        ops, labels, sinfo = orthonormalized_projectors(mol, sites)
        aoslice = mol.aoslice_by_atom()
        meta = {
            "name": name,
            "atom": atom,
            "sites": sites,
            "labels": labels,
            "ao_counts_per_atom": [int(aoslice[i, 3] - aoslice[i, 2]) for i in range(mol.natm)],
            "nao_spatial": int(mol.nao),
            "n_spin_orbitals": int(2 * mol.nao),
            "energy_ha": float(mf.e_tot),
            "base_time_s": base_time,
            "overlap": sinfo,
        }
        t1 = time.time()
        chi = response_ghf_cphf(mf, mol, ops, RESPONSE_TOL, out_path, meta)
        meta["response_time_s"] = time.time() - t1
        meta["response"] = chi.tolist()
        meta["response_asymmetry_rel_self"] = float(
            np.linalg.norm(chi - chi.T) / max(float(np.linalg.norm(chi)), 1e-300))
        out["molecules"][name] = meta
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(name, "energy", meta["energy_ha"], "nao", meta["nao_spatial"],
              "s_cond", sinfo["s_cond"], "base_s", base_time,
              "response_s", meta["response_time_s"], flush=True)
        print(name, "response", meta["response"], flush=True)


if __name__ == "__main__":
    main()
