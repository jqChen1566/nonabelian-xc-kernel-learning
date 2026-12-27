import json
import time
import types
from pathlib import Path

import numpy as np
from pyscf import dft, gto, lib
from pyscf.dft import libxc

SIGMA = [
    np.array([[0, 1], [1, 0]], dtype=complex),
    np.array([[0, -1j], [1j, 0]], dtype=complex),
    np.array([[1, 0], [0, -1]], dtype=complex),
]
BASIS = "x2c-svpall"
UNIT = "Bohr"
MOLECULES = [("HI", "H 0 0 0; I 0 0 3.0"), ("HAt", "H 0 0 0; At 0 0 3.2")]
EPS = 1e-5


def local_energy_rks(n, g, tau, j2, xc="R2SCAN"):
    rho = np.zeros((6, len(n)))
    rho[0] = n
    rho[1:4] = g
    rho[5] = tau
    exc = libxc.eval_xc(xc, rho, spin=0, deriv=0)[0]
    return n * exc


def validate_rks_formula():
    mol = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="sto-3g", verbose=0)
    mf = dft.RKS(mol, xc="R2SCAN")
    mf.kernel()
    grid = dft.gen_grid.Grids(mol)
    grid.build()
    ni = dft.numint.NumInt()
    ao = ni.eval_ao(mol, grid.coords, deriv=1)
    dm = mf.make_rdm1()
    Cocc = mf.mo_coeff[:, mf.mo_occ > 0]
    up = ao[0] @ Cocc
    gup = np.einsum("pgr,ri->pgi", ao[1:4], Cocc)
    n = 2.0 * np.sum(np.abs(up) ** 2, axis=1).real
    gn = 4.0 * np.sum(np.real(np.conj(up)[None] * gup), axis=2)
    tau = np.sum(np.abs(gup) ** 2, axis=(0, 2)).real
    rho = np.zeros((6, len(n)))
    rho[0] = n; rho[1:4] = gn; rho[5] = tau
    exc, vx, _, _ = libxc.eval_xc("R2SCAN", rho, spin=0, deriv=1)
    vrho, vsigma, vlapl, vtau = vx[:4]
    w = grid.weights
    a0 = ao[0]; da = ao[1:4]
    M = np.einsum("g,gp,gq->pq", w * vrho, a0, a0)
    fg = 2.0 * vsigma[None, :] * gn
    for a in range(3):
        M += np.einsum("g,gp,gq->pq", w * fg[a], da[a], a0)
        M += np.einsum("g,gp,gq->pq", w * fg[a], a0, da[a])
    for a in range(3):
        M += 0.5 * np.einsum("g,gp,gq->pq", w * vtau, da[a], da[a])
    nps, exc_ps, vxc_ps = ni.get_vxc(mol, grid, "R2SCAN", dm)
    return {
        "energy_diff": float(abs(np.sum(w * n * exc) - exc_ps)),
        "vxc_rel_diff": float(np.linalg.norm(M - vxc_ps) / np.linalg.norm(vxc_ps)),
        "density_integral": float(np.sum(w * n)),
    }


class GridCache:
    def __init__(self, mol):
        self.mol = mol
        self.nao = mol.nao
        self.grid = dft.gen_grid.Grids(mol)
        self.grid.build()
        self.coords = self.grid.coords
        self.weights = self.grid.weights
        self.ni = dft.numint.NumInt()
        ao = self.ni.eval_ao(mol, self.coords, deriv=1)
        self.a0 = ao[0]
        self.da = ao[1:4]
        self.ngrid = len(self.weights)


def occupied_from_dm(mf, dm, nocc_expected):
    S = mf.get_ovlp()
    w, V = np.linalg.eigh(S)
    Sh = V @ (np.sqrt(w)[:, None] * V.conj().T)
    Sih = V @ (1.0 / np.sqrt(w)[:, None] * V.conj().T)
    Dorth = Sh @ dm @ Sh
    ev, U = np.linalg.eigh(Dorth)
    idx = np.argsort(ev)[::-1]
    occ = idx[:nocc_expected]
    Cocc = Sih @ U[:, occ]
    return Cocc


def orbital_fields(cache, Cocc):
    nao = cache.nao
    Cup = Cocc[:nao, :]
    Cdn = Cocc[nao:, :]
    a0 = cache.a0
    da = cache.da
    up = a0 @ Cup
    dn = a0 @ Cdn
    gup = np.empty((3, cache.ngrid, Cup.shape[1]), dtype=complex)
    gdn = np.empty((3, cache.ngrid, Cdn.shape[1]), dtype=complex)
    for mu in range(3):
        gup[mu] = da[mu] @ Cup
        gdn[mu] = da[mu] @ Cdn
    n = np.sum(np.abs(up) ** 2 + np.abs(dn) ** 2, axis=1).real
    gn = 2.0 * np.sum(np.real(np.conj(up)[None] * gup + np.conj(dn)[None] * gdn), axis=2)
    tau = 0.5 * np.sum(np.abs(gup) ** 2 + np.abs(gdn) ** 2, axis=(0, 2)).real
    J = np.zeros((3, 3, cache.ngrid))
    for s, sigma in enumerate(SIGMA):
        left = np.conj(up)[None] * (sigma[0, 0] * gup + sigma[0, 1] * gdn)
        left += np.conj(dn)[None] * (sigma[1, 0] * gup + sigma[1, 1] * gdn)
        J[s] = np.imag(left.sum(axis=2))
    return n, gn, tau, J


def build_vxc(cache, Cocc, jscan=True, xc="R2SCAN"):
    n, gn, tau, J = orbital_fields(cache, Cocc)
    w = cache.weights
    mask = n > 1e-8
    J2 = np.sum(J ** 2, axis=(0, 1))
    taueff = tau.copy()
    if jscan:
        taueff[mask] = tau[mask] - J2[mask] / (2.0 * n[mask])
    if np.min(taueff[mask]) < -1e-10:
        raise RuntimeError("negative effective tau")
    rho = np.zeros((6, cache.ngrid))
    rho[0] = n
    rho[1:4] = gn
    rho[5] = taueff
    exc, vx, _, _ = libxc.eval_xc(xc, rho, spin=0, deriv=1)
    vrho, vsigma, vlapl, vtau = vx[:4]
    fn = vrho.copy()
    if jscan:
        fn[mask] += vtau[mask] * J2[mask] / (2.0 * n[mask] ** 2)
    fg = 2.0 * vsigma[None, :] * gn
    ftau = vtau
    a0 = cache.a0
    da = cache.da
    nao = cache.nao
    M = (a0 * (w * fn)[:, None]).T @ a0
    for a in range(3):
        M += (da[a] * (w * fg[a])[:, None]).T @ a0
        M += (a0 * (w * fg[a])[:, None]).T @ da[a]
    for a in range(3):
        M += 0.5 * (da[a] * (w * ftau)[:, None]).T @ da[a]
    V = np.zeros((2 * nao, 2 * nao), dtype=complex)
    V[:nao, :nao] = M
    V[nao:, nao:] = M
    if jscan:
        coeff = np.zeros(cache.ngrid)
        coeff[mask] = -vtau[mask] / n[mask]
        fJ = coeff[None, None, :] * J
        for a in range(3):
            Csum = np.zeros((nao, nao), dtype=float)
            for mu in range(3):
                wf = w * fJ[a, mu]
                C = (a0 * wf[:, None]).T @ da[mu]
                C -= (da[mu] * wf[:, None]).T @ a0
                Csum += C
            for si in range(2):
                for sj in range(2):
                    V[si * nao:(si + 1) * nao, sj * nao:(sj + 1) * nao] += (
                        1.0 / (2.0j)) * Csum * SIGMA[a][si, sj]
    hermiticity = float(np.linalg.norm(V - V.conj().T))
    V = 0.5 * (V + V.conj().T)
    energy = float(np.sum(w * n * exc))
    diagnostics = {"j2_integral": float(np.sum(w * J2)), "min_taueff": float(np.min(taueff[mask])),
                   "hermiticity_before_sym": hermiticity}
    return energy, V, diagnostics


def make_jscan_mf(mol, cache, jscan, nocc, xc="R2SCAN"):
    mf = dft.GKS(mol, xc=xc).x2c1e()
    mf.conv_tol = 1e-8
    mf.max_cycle = 80

    def custom_get_veff(ks, mol=None, dm=None, dm_last=None, vhf_last=None, hermi=1):
        if mol is None:
            mol = ks.mol
        if dm is None:
            dm = ks.make_rdm1()
        Cocc = occupied_from_dm(ks, dm, nocc)
        exc, vxc, diag = build_vxc(cache, Cocc, jscan=jscan, xc=xc)
        if dm_last is not None and getattr(vhf_last, "vj", None) is not None:
            vj = ks.get_j(mol, np.asarray(dm) - np.asarray(dm_last), hermi) + vhf_last.vj
        else:
            vj = ks.get_j(mol, dm, hermi)
        ecoul = 0.5 * np.einsum("ij,ji->", dm, vj).real
        vtot = vxc + vj
        ks._jscan_last = diag
        return lib.tag_array(vtot, ecoul=ecoul, exc=exc, vj=vj, vk=None)

    mf.get_veff = types.MethodType(custom_get_veff, mf)
    return mf


def run_custom(mol, cache, jscan, nocc_guess, init_mo, init_occ, xc="R2SCAN"):
    mf = make_jscan_mf(mol, cache, jscan, nocc_guess, xc=xc)
    mf.mo_coeff = init_mo.copy()
    mf.mo_occ = init_occ.copy()
    t0 = time.time()
    mf.kernel()
    elapsed = time.time() - t0
    if not mf.converged:
        raise RuntimeError(f"custom SCF failed jscan={jscan}")
    occ = mf.mo_occ > 0
    e_occ = mf.mo_energy[occ]
    e_vir = mf.mo_energy[~occ]
    gap = float(np.min(e_vir) - np.max(e_occ))
    return {"energy_ha": float(mf.e_tot), "gap_ha": gap, "time_s": elapsed,
            "cycles": int(mf.cycles), "jscan_last": mf._jscan_last,
            "mo_energy": mf.mo_energy.tolist(), "mo_occ": mf.mo_occ.tolist()}


def main():
    out = {"pyscf_version": __import__("pyscf").__version__, "unit": UNIT,
           "validation_rks": validate_rks_formula(), "molecules": {}}
    print("validation", out["validation_rks"])
    for name, atom in MOLECULES:
        mol = gto.M(atom=atom, basis=BASIS, unit=UNIT, verbose=0)
        cache = GridCache(mol)
        mf0 = dft.GKS(mol, xc="LDA,VWN").x2c1e()
        mf0.conv_tol = 1e-8
        mf0.kernel()
        nocc = int(np.sum(mf0.mo_occ > 0))
        rec = {"unit": UNIT, "nao_spatial": mol.nao, "n_spin_orbitals": 2 * mol.nao, "nocc": nocc,
               "ngrid": cache.ngrid, "init_lsda_energy": float(mf0.e_tot)}
        for jscan in [False, True]:
            key = "jscan" if jscan else "r2scan"
            rec[key] = run_custom(mol, cache, jscan, nocc, mf0.mo_coeff, mf0.mo_occ)
            print(name, key, rec[key]["energy_ha"], "gap", rec[key]["gap_ha"],
                  "time", round(rec[key]["time_s"], 2), "cycles", rec[key]["cycles"],
                  rec[key]["jscan_last"])
        rec["energy_jscan_minus_r2scan_ha"] = rec["jscan"]["energy_ha"] - rec["r2scan"]["energy_ha"]
        rec["gap_jscan_minus_r2scan_ha"] = rec["jscan"]["gap_ha"] - rec["r2scan"]["gap_ha"]
        out["molecules"][name] = rec
        Path("data/37_jscan_energy_potential.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("checkpoint", name, "dE", rec["energy_jscan_minus_r2scan_ha"],
              "dGap", rec["gap_jscan_minus_r2scan_ha"])


if __name__ == "__main__":
    main()
