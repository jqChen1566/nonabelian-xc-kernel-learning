import json
import runpy
import time
from pathlib import Path

import numpy as np
from pyscf import gto, scf
from pyscf.scf import cphf

M59 = runpy.run_path("scripts/59_2c_x2c_ghf_svpall_uncontracted_polarizability.py")
MOLECULES = [
    ("HI", "H 0 0 0; I 0 0 3.0", [(0.0, 0.0, 0.0), (0.0, 0.0, 3.0)], ["H", "I"]),
    ("HAt", "H 0 0 0; At 0 0 3.2", [(0.0, 0.0, 0.0), (0.0, 0.0, 3.2)], ["H", "At"]),
]
SPIN = {
    "0": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex),
    "x": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex),
    "y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex),
    "z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex),
}
FC_FACTOR = 4.0 * np.pi * 2.0 / 3.0
ENERGY_TOL = 1e-10
RESPONSE_TOL = 1e-8


def local_operators(mol, coords, site_labels):
    aos = mol.eval_gto("GTOval_sph", np.array(coords, dtype=float))
    ops = []
    labels = []
    for site, vec in zip(site_labels, aos):
        D = np.outer(vec, vec)
        for comp in ["0", "x", "y", "z"]:
            ops.append(np.kron(SPIN[comp], D).astype(complex))
            labels.append(f"{site}_{comp}")
    return ops, labels


def response_ghf_cphf(mf, mol, Bs, tol, checkpoint_path, meta):
    C = mf.mo_coeff
    occ = mf.mo_occ > 0
    vir = ~occ
    Co = C[:, occ]
    Cv = C[:, ~occ]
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
        rec["response_raw_delta"] = chi.tolist()
        Path(checkpoint_path).write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    return chi


def main():
    basis = M59["build_uncontracted_basis"]()
    out = {
        "pyscf_version": __import__("pyscf").__version__,
        "basis": "x2c-svpall",
        "uncontracted": True,
        "unit": "Bohr",
        "operator": "delta(r-R_A) times 2-spin Pauli matrices; FC-scaled by (8*pi/3)^2",
        "fc_factor": float(FC_FACTOR),
        "fc_factor_sq": float(FC_FACTOR ** 2),
        "molecules": {},
    }
    out_path = Path("data/61_2c_x2c_ghf_local_fc_response.json")
    for name, atom, coords, sites in MOLECULES:
        mol = gto.M(atom=atom, basis=basis, unit="Bohr", verbose=0)
        mf = scf.GHF(mol).x2c1e()
        mf.conv_tol = ENERGY_TOL
        mf.conv_tol_grad = 1e-6
        mf.max_cycle = 200
        t0 = time.time()
        mf.kernel()
        if not mf.converged:
            raise RuntimeError(f"GHF failed {name}")
        base_time = time.time() - t0
        ops, labels = local_operators(mol, coords, sites)
        meta = {
            "name": name,
            "atom": atom,
            "coords_bohr": coords,
            "sites": sites,
            "labels": labels,
            "nao_spatial": int(mol.nao),
            "n_spin_orbitals": int(2 * mol.nao),
            "energy_ha": float(mf.e_tot),
            "base_time_s": base_time,
        }
        t1 = time.time()
        chi = response_ghf_cphf(
            mf, mol, ops, RESPONSE_TOL, out_path, meta
        )
        meta["response_time_s"] = time.time() - t1
        meta["response_raw_delta"] = chi.tolist()
        meta["response_fc_scaled"] = (chi * FC_FACTOR ** 2).tolist()
        out["molecules"][name] = meta
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(name, "energy", meta["energy_ha"], "base_s", base_time,
              "response_s", meta["response_time_s"], flush=True)
        print(name, "response_fc_scaled", meta["response_fc_scaled"], flush=True)


if __name__ == "__main__":
    main()
