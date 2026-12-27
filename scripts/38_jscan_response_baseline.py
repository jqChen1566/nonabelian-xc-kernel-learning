import json
import runpy
import sys
import time
from pathlib import Path

import numpy as np
from pyscf import dft, gto

ns = runpy.run_path("scripts/37_jscan_energy_potential.py", run_name="jscan_mod")
BASIS = "x2c-svpall"
UNIT = "Bohr"
DELTA = 1e-4
MOLECULES = {"HI": "H 0 0 0; I 0 0 3.0", "HAt": "H 0 0 0; At 0 0 3.2"}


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


def run_molecule(name, atom):
    mol = gto.M(atom=atom, basis=BASIS, unit=UNIT, verbose=0)
    cache = ns["GridCache"](mol)
    ops, labels = make_perturbations(mol)
    mf0 = dft.GKS(mol, xc="LDA,VWN").x2c1e()
    mf0.conv_tol = 1e-8
    mf0.kernel()
    nocc = int(np.sum(mf0.mo_occ > 0))
    base_mf = ns["make_jscan_mf"](mol, cache, True, nocc)
    base_mf.mo_coeff = mf0.mo_coeff.copy()
    base_mf.mo_occ = mf0.mo_occ.copy()
    t0 = time.time()
    base_mf.kernel()
    if not base_mf.converged:
        raise RuntimeError("base JSCAN SCF failed")
    base_time = time.time() - t0
    base_mo = base_mf.mo_coeff.copy()
    base_occ = base_mf.mo_occ.copy()
    h0 = base_mf.get_hcore().copy()
    occ = base_occ > 0
    gap = float(np.min(base_mf.mo_energy[~occ]) - np.max(base_mf.mo_energy[occ]))
    print(name, "base JSCAN", base_mf.e_tot, "gap", gap, "cycles", base_mf.cycles,
          "time", round(base_time, 2), flush=True)
    n = len(ops)
    vals_plus = np.zeros((n, n))
    vals_minus = np.zeros((n, n))
    times = []
    cycles = []
    for j, Bj in enumerate(ops):
        for sign, store in [(1.0, vals_plus), (-1.0, vals_minus)]:
            t1 = time.time()
            mf = ns["make_jscan_mf"](mol, cache, True, nocc)
            mf.get_hcore = lambda *args, _h=h0, _B=Bj, _s=sign: _h + _s * DELTA * _B
            mf.mo_coeff = base_mo.copy()
            mf.mo_occ = base_occ.copy()
            mf.kernel()
            if not mf.converged:
                raise RuntimeError(f"perturbed SCF failed {labels[j]} {sign}")
            dm = mf.make_rdm1()
            for i, Bi in enumerate(ops):
                store[i, j] = np.trace(Bi @ dm).real
            times.append(time.time() - t1)
            cycles.append(int(mf.cycles))
        print(name, "column", j, labels[j], "cycles", cycles[-2:],
              "time", round(times[-2] + times[-1], 2), "elapsed", round(time.time() - t0, 1),
              flush=True)
    chi_raw = (vals_plus - vals_minus) / (2.0 * DELTA)
    sym_res = float(np.linalg.norm(chi_raw - chi_raw.T) / np.linalg.norm(chi_raw))
    chi = 0.5 * (chi_raw + chi_raw.T)
    return {
        "atom": atom, "unit": UNIT, "labels": labels, "nocc": nocc, "ngrid": cache.ngrid,
        "base_energy_ha": float(base_mf.e_tot), "base_gap_ha": gap,
        "base_cycles": int(base_mf.cycles), "base_time_s": base_time,
        "perturbation_mean_time_s": float(np.mean(times)),
        "perturbation_mean_cycles": float(np.mean(cycles)),
        "symmetry_residual": sym_res, "response": chi.tolist(),
        "diagnostics": base_mf._jscan_last,
    }


def main():
    names = sys.argv[1:] if len(sys.argv) > 1 else ["HI", "HAt"]
    out_path = Path("data/38_jscan_response_baseline.json")
    if out_path.exists():
        out = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        out = {"delta": DELTA, "molecules": {}}
    ground = json.loads(Path("data/35_pyscf_x2c_benchmark.json").read_text(encoding="utf-8"))
    for name in names:
        rec = run_molecule(name, MOLECULES[name])
        chi_ghf = np.array(ground["molecules"][name]["methods"]["x2c_ghf"]["response"])
        chi_lsda = np.array(ground["molecules"][name]["methods"]["x2c_gks_lsda"]["response"])
        chi_j = np.array(rec["response"])
        rec["metrics_vs_ghf"] = response_metrics(chi_ghf, chi_j)
        rec["metrics_lsda_vs_ghf"] = response_metrics(chi_ghf, chi_lsda)
        rec["metrics_jscan_vs_lsda"] = {
            "rel_diff": float(np.linalg.norm(chi_j - chi_lsda) / np.linalg.norm(chi_lsda)),
            "max_abs_diff": float(np.max(np.abs(chi_j - chi_lsda))),
        }
        out["molecules"][name] = rec
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(name, "JSCAN vs GHF", rec["metrics_vs_ghf"],
              "LSDA vs GHF", rec["metrics_lsda_vs_ghf"], flush=True)


if __name__ == "__main__":
    main()
