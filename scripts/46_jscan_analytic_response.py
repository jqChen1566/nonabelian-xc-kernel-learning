import json
import runpy
import sys
import time
from pathlib import Path

import numpy as np
from pyscf import dft, gto
from scipy.sparse.linalg import LinearOperator, gmres

ns = runpy.run_path("scripts/37_jscan_energy_potential.py", run_name="jscan_mod")
ak = runpy.run_path("scripts/45_jscan_analytic_kernel.py", run_name="ak")
lc = runpy.run_path("scripts/43_jscan_linear_coupling.py", run_name="lc")

BASIS = "x2c-svpall"
UNIT = "Bohr"
MOLECULES = {k: v for k, v in ak["MOLECULES"].items() if k in ("HI", "HAt")}


def run_molecule(name, columns=None):
    atom = MOLECULES[name]
    mol = gto.M(atom=atom, basis=BASIS, unit=UNIT, verbose=0)
    cache = ns["GridCache"](mol)
    ops, labels = lc["make_perturbations"](mol)
    mf0 = dft.GKS(mol, xc="LDA,VWN").x2c1e()
    mf0.conv_tol = 1e-8
    mf0.kernel()
    nocc = int(np.sum(mf0.mo_occ > 0))
    mf = ns["make_jscan_mf"](mol, cache, True, nocc)
    mf.mo_coeff = mf0.mo_coeff.copy()
    mf.mo_occ = mf0.mo_occ.copy()
    t0 = time.time()
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("base JSCAN SCF failed")
    base_time = time.time() - t0
    print(name, "base JSCAN", mf.e_tot, "cycles", mf.cycles,
          "time", round(base_time, 2), flush=True)
    C = mf.mo_coeff
    occ = mf.mo_occ > 0
    Co = C[:, occ]
    Cv = C[:, ~occ]
    nvir, nocc_mo = Cv.shape[1], Co.shape[1]
    e = mf.mo_energy
    evir = e[~occ]
    eocc = e[occ]
    dm0 = mf.make_rdm1()
    dm_mo = Co @ Co.conj().T
    dm_match = float(np.linalg.norm(dm_mo - dm0))
    print(name, "dm convention check", dm_match, flush=True)
    t1 = time.time()
    kernel = ak["JScanAnalyticKernel"](cache, Co, jscan=True, xc="R2SCAN")
    kernel_init_s = time.time() - t1
    baseV, herm_base = kernel.potential()
    Vref = ns["build_vxc"](cache, Co, jscan=True, xc="R2SCAN")[1]
    baseV_diff = float(np.linalg.norm(baseV - Vref))
    print(name, "kernel init", round(kernel_init_s, 2), "baseV diff", baseV_diff,
          "herm", herm_base, flush=True)

    diag = (evir[:, None] - eocc[None, :]).reshape(-1)
    M = LinearOperator((nvir * nocc_mo, nvir * nocc_mo),
                       matvec=lambda x: x / diag, dtype=complex)
    selected = list(range(len(ops))) if columns is None else [int(c) for c in columns]
    chi_full = np.zeros((len(ops), len(ops)))
    column_records = []
    for j in selected:
        hj = Cv.conj().T @ ops[j] @ Co
        rhs = -hj.reshape(-1)
        count = [0]
        t_col = time.time()

        def mv(x):
            count[0] += 1
            U = x.reshape(nvir, nocc_mo)
            CvU = Cv @ U
            dV, _ = kernel.apply_delta(CvU)
            D1 = CvU @ Co.conj().T
            D1 = D1 + D1.conj().T
            J1 = mf.get_j(mol, D1, 1)
            F1 = dV + J1
            proj = Cv.conj().T @ F1 @ Co
            return ((evir[:, None] - eocc[None, :]) * U + proj).reshape(-1)

        A = LinearOperator((nvir * nocc_mo, nvir * nocc_mo), matvec=mv, dtype=complex)
        Uflat, info = gmres(A, rhs, M=M, rtol=1e-7, atol=1e-9, maxiter=20, restart=20)
        if info != 0:
            raise RuntimeError(f"gmres failed col {j} info {info}")
        dt = time.time() - t_col
        U = Uflat.reshape(nvir, nocc_mo)
        CvU = Cv @ U
        D1 = CvU @ Co.conj().T
        D1 = D1 + D1.conj().T
        for i, Bi in enumerate(ops):
            chi_full[i, j] = np.trace(Bi @ D1).real
        rec = {"column": j, "label": labels[j], "gmres_iters": count[0],
               "time_s": dt, "elapsed_s": time.time() - t0}
        column_records.append(rec)
        print(name, "column", j, labels[j], "iters", count[0], "time", round(dt, 2),
              "elapsed", round(time.time() - t0, 1), flush=True)
        # checkpoint after each column: only columns solved so far are meaningful
        data = {"name": name, "atom": atom, "basis": BASIS, "unit": UNIT, "labels": labels,
                "base_energy_ha": float(mf.e_tot), "base_cycles": int(mf.cycles),
                "base_time_s": base_time, "dm_convention_check": dm_match,
                "kernel_init_s": kernel_init_s, "base_V_diff": baseV_diff,
                "base_hermiticity": herm_base,
                "selected_columns": selected, "column_records": column_records,
                "response_columns": chi_full.tolist()}
        Path(f"data/46_jscan_analytic_response_{name}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    chi = chi_full
    sym_res = 0.0
    metrics = {}
    metrics_fd = {}
    if len(selected) == len(ops):
        sym_res = float(np.linalg.norm(chi - chi.T) / max(np.linalg.norm(chi), 1e-30))
        chi_sym = 0.5 * (chi + chi.T)
        ground = json.loads(Path("data/35_pyscf_x2c_benchmark.json").read_text(encoding="utf-8"))
        chi_ghf = np.array(ground["molecules"][name]["methods"]["x2c_ghf"]["response"])
        chi_lsda = np.array(ground["molecules"][name]["methods"]["x2c_gks_lsda"]["response"])
        metrics["vs_ghf"] = lc["response_metrics"](chi_ghf, chi_sym)
        metrics["lsda_vs_ghf"] = lc["response_metrics"](chi_ghf, chi_lsda)
        metrics["vs_lsda"] = {"rel_diff": float(np.linalg.norm(chi_sym - chi_lsda) / np.linalg.norm(chi_lsda)),
                              "max_abs_diff": float(np.max(np.abs(chi_sym - chi_lsda)))}
        try:
            fd_data = json.loads(Path("data/38_jscan_response_baseline.json").read_text(encoding="utf-8"))
            if fd_data.get("unit", "Angstrom") == UNIT:
                chi_fd = np.array(fd_data["molecules"][name]["response"])
                metrics_fd = {"rel_diff_vs_fd": float(np.linalg.norm(chi_sym - chi_fd) / np.linalg.norm(chi_fd)),
                              "max_abs_diff_vs_fd": float(np.max(np.abs(chi_sym - chi_fd)))}
            else:
                metrics_fd = {"skipped": "stored FD baseline has different geometry unit"}
        except Exception:
            metrics_fd = {}
        chi = chi_sym
    rec = {"name": name, "atom": atom, "basis": BASIS, "unit": UNIT, "labels": labels,
           "base_energy_ha": float(mf.e_tot), "base_cycles": int(mf.cycles),
           "base_time_s": base_time, "dm_convention_check": dm_match,
           "kernel_init_s": kernel_init_s, "base_V_diff": baseV_diff,
           "base_hermiticity": herm_base, "selected_columns": selected,
           "column_records": column_records, "symmetry_residual_raw": sym_res,
           "response_raw": chi_full.tolist(), "response": chi.tolist() if len(selected) == len(ops) else None,
           "metrics": metrics, "metrics_fd": metrics_fd}
    Path(f"data/46_jscan_analytic_response_{name}.json").write_text(
        json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    print(name, "sym_res", sym_res, "metrics", metrics, "fd", metrics_fd, flush=True)
    return rec


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "HI"
    cols = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    print("start", name, cols, flush=True)
    run_molecule(name, cols)


if __name__ == "__main__":
    main()
