import json
import runpy
import sys
import time
from pathlib import Path

import numpy as np
from pyscf import dft, gto

ns = runpy.run_path("scripts/37_jscan_energy_potential.py", run_name="jscan_mod")
SIGMA = ns["SIGMA"]
BASIS = "x2c-svpall"
UNIT = "Bohr"
MOLECULES = {"HI": "H 0 0 0; I 0 0 3.0", "HAt": "H 0 0 0; At 0 0 3.2",
             "H2": "H 0 0 0; H 0 0 1.4"}


def occ_fields(cache, Cocc):
    nao = cache.nao
    Cup = Cocc[:nao, :]
    Cdn = Cocc[nao:, :]
    a0 = cache.a0
    da = cache.da
    up = a0 @ Cup
    dn = a0 @ Cdn
    nocc = Cup.shape[1]
    gup = np.empty((3, cache.ngrid, nocc), dtype=complex)
    gdn = np.empty((3, cache.ngrid, nocc), dtype=complex)
    for mu in range(3):
        gup[mu] = da[mu] @ Cup
        gdn[mu] = da[mu] @ Cdn
    return up, dn, gup, gdn


def base_fields_from_orbitals(cache, up, dn, gup, gdn):
    n = np.sum(np.abs(up) ** 2 + np.abs(dn) ** 2, axis=1).real
    gn = 2.0 * np.sum(np.real(np.conj(up)[None] * gup + np.conj(dn)[None] * gdn), axis=2)
    tau = 0.5 * np.sum(np.abs(gup) ** 2 + np.abs(gdn) ** 2, axis=(0, 2)).real
    J = np.zeros((3, 3, cache.ngrid))
    for s, sigma in enumerate(SIGMA):
        left = np.conj(up)[None] * (sigma[0, 0] * gup + sigma[0, 1] * gdn)
        left += np.conj(dn)[None] * (sigma[1, 0] * gup + sigma[1, 1] * gdn)
        J[s] = np.imag(left.sum(axis=2))
    return n, gn, tau, J


def eval_second_derivatives(n, gn, tau_eff, xc):
    rho = np.zeros((6, len(n)))
    rho[0] = n
    rho[1:4] = gn
    rho[5] = tau_eff
    exc, vx, fxc, _ = ns["libxc"].eval_xc(xc, rho, spin=0, deriv=2)
    A = np.asarray(vx[0])
    B = np.asarray(vx[1])
    C = np.asarray(vx[3])
    def arr(x):
        a = np.asarray(x)
        if a.ndim == 0:
            return np.full(len(n), float(a))
        return a
    A_n = arr(fxc[0])
    A_sig = arr(fxc[1])
    B_sig = arr(fxc[2])
    C_tau = arr(fxc[4])
    A_tau = arr(fxc[6])
    B_tau = arr(fxc[9])
    return exc, A, B, C, A_n, A_sig, B_sig, C_tau, A_tau, B_tau


class JScanAnalyticKernel:
    def __init__(self, cache, Cocc, jscan=True, xc="R2SCAN"):
        self.cache = cache
        self.nao = cache.nao
        self.jscan = jscan
        self.xc = xc
        self.Cocc = Cocc.copy()
        self.up, self.dn, self.gup, self.gdn = occ_fields(cache, Cocc)
        n, gn, tau, J = base_fields_from_orbitals(cache, self.up, self.dn,
                                                   self.gup, self.gdn)
        self.n, self.gn, self.tau, self.J = n, gn, tau, J
        w = cache.weights
        mask = n > 1e-8
        self.mask = mask
        J2 = np.sum(J ** 2, axis=(0, 1))
        self.J2 = J2
        taueff = tau.copy()
        if jscan:
            taueff[mask] = tau[mask] - J2[mask] / (2.0 * n[mask])
        if np.min(taueff[mask]) < -1e-10:
            raise RuntimeError("negative effective tau")
        self.taueff = taueff
        (exc, A, B, C, A_n, A_sig, B_sig, C_tau, A_tau, B_tau) = eval_second_derivatives(
            n, gn, tau, xc) if not jscan else eval_second_derivatives(n, gn, taueff, xc)
        self.exc, self.A, self.B, self.C = exc, A, B, C
        self.A_n, self.A_sig, self.B_sig = A_n, A_sig, B_sig
        self.C_tau, self.A_tau, self.B_tau = C_tau, A_tau, B_tau
        self.energy = float(np.sum(w * n * exc))
        self._prepare_base_coefficients()

    def _prepare_base_coefficients(self):
        n = self.n
        gn = self.gn
        mask = self.mask
        w = self.cache.weights
        A, B, C = self.A, self.B, self.C
        g2 = np.sum(gn * gn, axis=0)
        self.gvec = gn
        self.fn = A.copy()
        self.fg = 2.0 * B[None, :] * gn
        self.ftau = C.copy()
        self.fJ = np.zeros((3, 3, len(n)))
        if self.jscan:
            J = self.J
            nz = np.where(mask)[0]
            self.fn[nz] += C[nz] * self.J2[nz] / (2.0 * n[nz] ** 2)
            coeff = np.zeros(len(n))
            coeff[nz] = -C[nz] / n[nz]
            self.fJ = coeff[None, None, :] * J
            self.q = np.zeros(len(n))
            self.q[nz] = self.J2[nz] / (2.0 * n[nz] ** 2)
            self.q_n = np.zeros(len(n))
            self.q_n[nz] = -self.J2[nz] / n[nz] ** 3
            self.t = np.zeros((3, 3, len(n)))
            self.t[:, :, nz] = -J[:, :, nz] / n[nz]
            self.inv_n = np.zeros(len(n))
            self.inv_n[nz] = 1.0 / n[nz]
        else:
            self.q = np.zeros(len(n))
            self.q_n = np.zeros(len(n))
            self.t = np.zeros((3, 3, len(n)))
            self.inv_n = np.zeros(len(n))
        # cache factors for assembling matrices
        self.w = w

    @staticmethod
    def assemble_vxc(cache, fn, fg, ftau, fJ, jscan=True):
        w = cache.weights
        a0 = cache.a0
        da = cache.da
        nao = cache.nao
        M = (a0 * (w * fn)[:, None]).T @ a0
        for a in range(3):
            T = (da[a] * (w * fg[a])[:, None]).T @ a0
            M += T + T.T
        for a in range(3):
            M += 0.5 * (da[a] * (w * ftau)[:, None]).T @ da[a]
        V = np.zeros((2 * nao, 2 * nao), dtype=complex)
        V[:nao, :nao] = M
        V[nao:, nao:] = M
        if jscan:
            for a in range(3):
                Csum = np.zeros((nao, nao), dtype=float)
                for mu in range(3):
                    wf = w * fJ[a, mu]
                    C0 = (a0 * wf[:, None]).T @ da[mu]
                    Csum += C0 - C0.T
                for si in range(2):
                    for sj in range(2):
                        V[si * nao:(si + 1) * nao, sj * nao:(sj + 1) * nao] += (
                            1.0 / (2.0j)) * Csum * SIGMA[a][si, sj]
        herm = float(np.linalg.norm(V - V.conj().T))
        V = 0.5 * (V + V.conj().T)
        return V, herm

    def potential(self):
        return self.assemble_vxc(self.cache, self.fn, self.fg, self.ftau,
                                 self.fJ, jscan=self.jscan)

    def apply_delta(self, dCocc):
        cache = self.cache
        nao = self.nao
        a0 = cache.a0
        da = cache.da
        dup, ddn, dgup, dgdn = occ_fields(cache, dCocc)
        up, dn, gup, gdn = self.up, self.dn, self.gup, self.gdn
        n = self.n
        gn = self.gn
        mask = self.mask
        # first-order orbital-field variations
        dn_g = 2.0 * np.sum(np.conj(up) * dup + np.conj(dn) * ddn, axis=1).real
        dg = np.empty((3, len(n)))
        for mu in range(3):
            val = (np.conj(up) * dgup[mu] + np.conj(dup) * gup[mu] +
                   np.conj(dn) * dgdn[mu] + np.conj(ddn) * gdn[mu])
            dg[mu] = 2.0 * np.sum(val, axis=1).real
        dtau = np.zeros(len(n))
        for mu in range(3):
            dtau += np.sum(np.real(np.conj(gup[mu]) * dgup[mu] +
                                   np.conj(gdn[mu]) * dgdn[mu]), axis=1)
        dJ = np.zeros((3, 3, len(n)))
        if self.jscan:
            for s, sigma in enumerate(SIGMA):
                for mu in range(3):
                    left = (np.conj(dup) * (sigma[0, 0] * gup[mu] + sigma[0, 1] * gdn[mu])
                            + np.conj(up) * (sigma[0, 0] * dgup[mu] + sigma[0, 1] * dgdn[mu])
                            + np.conj(ddn) * (sigma[1, 0] * gup[mu] + sigma[1, 1] * gdn[mu])
                            + np.conj(dn) * (sigma[1, 0] * dgup[mu] + sigma[1, 1] * dgdn[mu]))
                    dJ[s, mu] = np.sum(left, axis=1).imag
        # chain rule for local coefficients
        A_n, A_sig, B_sig = self.A_n, self.A_sig, self.B_sig
        C_tau, A_tau, B_tau = self.C_tau, self.A_tau, self.B_tau
        gdotdg = np.sum(gn * dg, axis=0)
        if self.jscan:
            J = self.J
            nz = np.where(mask)[0]
            # quantities on active grid points only
            dn_a = dn_g[nz]
            gd_a = gdotdg[nz]
            dtau_a = dtau[nz]
            invn = 1.0 / n[nz]
            J_a = J[:, :, nz]
            dJ_a = dJ[:, :, nz]
            dT = dtau_a + self.q[nz] * dn_a + np.sum(self.t[:, :, nz] * dJ_a, axis=(0, 1))
            dA = A_n[nz] * dn_a + 2.0 * A_sig[nz] * gd_a + A_tau[nz] * dT
            dC = A_tau[nz] * dn_a + 2.0 * B_tau[nz] * gd_a + C_tau[nz] * dT
            dB = A_sig[nz] * dn_a + 2.0 * B_sig[nz] * gd_a + B_tau[nz] * dT
            dq = self.q_n[nz] * dn_a + np.sum((J_a / n[nz] ** 2) * dJ_a, axis=(0, 1))
            d_fn = np.zeros(len(n))
            d_ftau = np.zeros(len(n))
            d_fg = np.zeros((3, len(n)))
            d_fJ = np.zeros((3, 3, len(n)))
            C_a = self.C[nz]
            B_a = self.B[nz]
            d_fn[nz] = dA + self.q[nz] * dC + C_a * dq
            d_ftau[nz] = dC
            d_fg[:, nz] = 2.0 * B_a[None, :] * dg[:, nz] + 2.0 * dB[None, :] * gn[:, nz]
            # d f_J = t_k dC + C dt_k, t_k=-J_k/n
            d_fJ[:, :, nz] = (-J_a * invn[None, None, :]) * dC[None, None, :] + C_a[None, None, :] * (
                -dJ_a * invn[None, None, :] + J_a * (invn ** 2)[None, None, :] * dn_a[None, None, :])
        else:
            dT = dtau
            dA = A_n * dn_g + 2.0 * A_sig * gdotdg + A_tau * dT
            dC = A_tau * dn_g + 2.0 * B_tau * gdotdg + C_tau * dT
            dB = A_sig * dn_g + 2.0 * B_sig * gdotdg + B_tau * dT
            d_fn = dA
            d_ftau = dC
            d_fg = 2.0 * self.B[None, :] * dg + 2.0 * dB[None, :] * gn
            d_fJ = np.zeros((3, 3, len(n)))
        dV, herm = self.assemble_vxc(cache, d_fn, d_fg, d_ftau, d_fJ, jscan=self.jscan)
        return dV, {"hermiticity_before_sym": herm, "dn_integral": float(np.sum(self.w * dn_g)),
                    "dtau_integral": float(np.sum(self.w * dtau)),
                    "dJ_norm": float(np.linalg.norm(dJ))}


def validate(mol_name="H2", jscan=True, basis="sto-3g", nrand=1):
    atom = MOLECULES[mol_name]
    unit = UNIT if mol_name in ("HI", "HAt") else "Angstrom"
    mol = gto.M(atom=atom, basis=basis, unit=unit, verbose=0)
    cache = ns["GridCache"](mol)
    mf0 = dft.GKS(mol, xc="LDA,VWN").x2c1e()
    mf0.conv_tol = 1e-8
    mf0.kernel()
    nocc = int(np.sum(mf0.mo_occ > 0))
    mf = ns["make_jscan_mf"](mol, cache, jscan, nocc)
    mf.conv_tol = 1e-8
    mf.mo_coeff = mf0.mo_coeff.copy()
    mf.mo_occ = mf0.mo_occ.copy()
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("base SCF failed")
    C = mf.mo_coeff
    occ = mf.mo_occ > 0
    Cocc = C[:, occ]
    nvir = C.shape[1] - nocc
    print("mol", mol_name, "basis", basis, "jscan", jscan, "nao", mol.nao,
          "nocc", nocc, "nvir", nvir, "ngrid", cache.ngrid, flush=True)
    t0 = time.time()
    ker = JScanAnalyticKernel(cache, Cocc, jscan=jscan, xc="R2SCAN")
    print("kernel init time", round(time.time() - t0, 2), "energy", ker.energy, flush=True)
    baseV, herm0 = ker.potential()
    Vref = ns["build_vxc"](cache, Cocc, jscan=jscan, xc="R2SCAN")[1]
    print("base V diff", float(np.linalg.norm(baseV - Vref)), "herm", herm0, flush=True)
    rng = np.random.default_rng(12345 + (0 if jscan else 100))
    results = []
    for trial in range(nrand):
        U = rng.standard_normal((nvir, nocc)) + 1j * rng.standard_normal((nvir, nocc))
        U /= np.linalg.norm(U)
        dC = C[:, ~occ] @ U
        eps = 1e-6 / max(np.linalg.norm(dC), 1e-12)
        t1 = time.time()
        dV, diag = ker.apply_delta(dC)
        t_an = time.time() - t1
        t1 = time.time()
        Vp = ns["build_vxc"](cache, Cocc + eps * dC, jscan=jscan, xc="R2SCAN")[1]
        Vm = ns["build_vxc"](cache, Cocc - eps * dC, jscan=jscan, xc="R2SCAN")[1]
        dV_fd = (Vp - Vm) / (2.0 * eps)
        t_fd = time.time() - t1
        rel = float(np.linalg.norm(dV - dV_fd) / max(np.linalg.norm(dV_fd), 1e-30))
        # Hermiticity / symmetry checks on projected matrices
        proj_an = C[:, ~occ].conj().T @ dV @ Cocc
        proj_fd = C[:, ~occ].conj().T @ dV_fd @ Cocc
        rel_proj = float(np.linalg.norm(proj_an - proj_fd) / max(np.linalg.norm(proj_fd), 1e-30))
        print("trial", trial, "rel V", rel, "rel CvVCo", rel_proj,
              "time analytic", round(t_an, 3), "time fd", round(t_fd, 3), diag, flush=True)
        results.append({"trial": trial, "rel_V": rel, "rel_proj": rel_proj,
                        "time_analytic_s": t_an, "time_fd_s": t_fd,
                        "diag": diag})
    return {"mol": mol_name, "basis": basis, "unit": unit, "jscan": jscan, "nrand": nrand,
            "base_V_diff": float(np.linalg.norm(baseV - Vref)),
            "kernel_init_s": t0, "results": results}


def main():
    args = sys.argv[1:]
    mol_name = args[0] if len(args) > 0 else "H2"
    basis = args[1] if len(args) > 1 else "sto-3g"
    jscan = bool(int(args[2])) if len(args) > 2 else True
    nrand = int(args[3]) if len(args) > 3 else 1
    out = validate(mol_name, jscan, basis, nrand)
    path = Path(f"data/45_validate_{mol_name}_{basis}_{'jscan' if jscan else 'r2scan'}.json")
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()
