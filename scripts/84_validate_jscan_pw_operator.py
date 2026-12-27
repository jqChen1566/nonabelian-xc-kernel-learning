import json
from pathlib import Path

import numpy as np
from pyscf.dft import libxc

SIGMA = [
    np.array([[0, 1], [1, 0]], dtype=complex),
    np.array([[0, -1j], [1j, 0]], dtype=complex),
    np.array([[1, 0], [0, -1]], dtype=complex),
]


def make_problem(n_grid=10, length=4.0):
    half = np.arange(-1, 2)
    g_int = np.array([[ix, iy, iz] for ix in half for iy in half for iz in half], dtype=float)
    g_cart = g_int * (2.0 * np.pi / length)
    grid_1d = np.arange(n_grid) * (length / n_grid)
    xx, yy, zz = np.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
    coords = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    volume = length ** 3
    n_points = coords.shape[0]
    phase = np.exp(1j * (g_cart @ coords.T)) / np.sqrt(volume)
    return {"g_cart": g_cart, "coords": coords, "volume": volume, "n_points": n_points, "phase": phase}


def fft_derivative(field, axis, length, n_grid):
    q = 2.0 * np.pi * np.fft.fftfreq(n_grid, d=length / n_grid)
    shape = [1, 1, 1]
    shape[axis] = n_grid
    q_grid = q.reshape(shape)
    return np.fft.ifftn(1j * q_grid * np.fft.fftn(field.reshape(n_grid, n_grid, n_grid))).reshape(-1)


def orbital_fields(problem, coeff):
    phase = problem["phase"]
    u = coeff @ phase
    n = np.sum(np.abs(u) ** 2, axis=0)
    n_grid = int(round(problem["n_points"] ** (1.0 / 3.0)))
    length = problem["volume"] ** (1.0 / 3.0)
    u_deriv = np.zeros((3, 2, problem["n_points"]), dtype=complex)
    for mu in range(3):
        for s in range(2):
            u_deriv[mu, s] = fft_derivative(u[s], mu, length, n_grid)
    grad_n = np.zeros((3, problem["n_points"]))
    for mu in range(3):
        grad_n[mu] = 2.0 * np.real(np.conj(u[0]) * u_deriv[mu, 0] + np.conj(u[1]) * u_deriv[mu, 1])
    tau = 0.5 * np.sum(np.abs(u_deriv) ** 2, axis=(0, 1))
    j_tensor = np.zeros((3, 3, problem["n_points"]))
    for a in range(3):
        for mu in range(3):
            left = (
                np.conj(u[0]) * (SIGMA[a][0, 0] * u_deriv[mu, 0] + SIGMA[a][0, 1] * u_deriv[mu, 1])
                + np.conj(u[1]) * (SIGMA[a][1, 0] * u_deriv[mu, 0] + SIGMA[a][1, 1] * u_deriv[mu, 1])
            )
            j_tensor[a, mu] = np.imag(left)
    return u, u_deriv, n, grad_n, tau, j_tensor


def energy_and_fields(problem, coeff, mask_threshold=1e-10, jscan=True):
    u, u_deriv, n, grad_n, tau, j_tensor = orbital_fields(problem, coeff)
    mask = n > mask_threshold
    j2 = np.sum(j_tensor ** 2, axis=(0, 1))
    tau_eff = tau.copy()
    if jscan:
        tau_eff[mask] = tau[mask] - j2[mask] / (2.0 * n[mask])
    rho = np.zeros((6, problem["n_points"]))
    rho[0] = n
    rho[1:4] = grad_n
    rho[5] = tau_eff
    exc, vx = libxc.eval_xc("R2SCAN", rho, spin=0, deriv=1)[:2]
    vrho, vsigma, vlapl, vtau = vx[:4]
    weight = problem["volume"] / problem["n_points"]
    energy = float(np.sum(weight * n * exc))
    return {
        "energy": energy,
        "mask": mask,
        "n": n,
        "grad_n": grad_n,
        "tau_eff": tau_eff,
        "j_tensor": j_tensor,
        "j2": j2,
        "vrho": vrho,
        "vsigma": vsigma,
        "vtau": vtau,
        "u": u,
        "u_deriv": u_deriv,
    }


def analytic_gradient(problem, coeff, jscan=True):
    fields = energy_and_fields(problem, coeff, jscan=jscan)
    mask = fields["mask"]
    n = fields["n"]
    j2 = fields["j2"]
    j_tensor = fields["j_tensor"]
    u = fields["u"]
    u_deriv = fields["u_deriv"]
    vrho = fields["vrho"]
    vsigma = fields["vsigma"]
    vtau = fields["vtau"]
    n_points = problem["n_points"]
    n_grid = int(round(n_points ** (1.0 / 3.0)))
    length = problem["volume"] ** (1.0 / 3.0)

    fn = np.where(mask, vrho + (vtau * j2 / (2.0 * n ** 2) if jscan else 0.0), 0.0)
    fg = 2.0 * vsigma[None, :] * fields["grad_n"] * mask[None, :]
    ftau = np.where(mask, vtau, 0.0)
    fj = np.zeros((3, 3, n_points))
    for a in range(3):
        for mu in range(3):
            fj[a, mu] = np.where(mask, -vtau * j_tensor[a, mu] / n, 0.0)

    gradient = np.zeros((2, n_points), dtype=complex)
    div_fg = np.zeros(n_points)
    for mu in range(3):
        div_fg += np.real(fft_derivative(fg[mu], mu, length, n_grid))
    for s in range(2):
        gradient[s] += fn * u[s] - div_fg * u[s]

    q_u = np.zeros((3, 2, n_points), dtype=complex)
    for mu in range(3):
        for s in range(2):
            q_u[mu, s] = fft_derivative(u[s], mu, length, n_grid)
    for s in range(2):
        for mu in range(3):
            tmp = ftau * q_u[mu, s]
            tmp_deriv = fft_derivative(tmp, mu, length, n_grid)
            gradient[s] += -0.5 * tmp_deriv

    if jscan:
        for mu in range(3):
            for s in range(2):
                term = np.zeros(n_points, dtype=complex)
                for a in range(3):
                    spin_field = (
                        SIGMA[a][s, 0] * u_deriv[mu, 0] + SIGMA[a][s, 1] * u_deriv[mu, 1]
                    )
                    term += (1.0 / (2.0j)) * fj[a, mu] * spin_field
                    spin_wave = SIGMA[a][s, 0] * u[0] + SIGMA[a][s, 1] * u[1]
                    term += (1.0 / (2.0j)) * fft_derivative(fj[a, mu] * spin_wave, mu, length, n_grid)
                gradient[s] += term

    g_basis = np.zeros((2, coeff.shape[1]), dtype=complex)
    index = np_mod_indices(problem["g_cart"], length, n_grid)
    for s in range(2):
        g_grid = np.fft.fftn(gradient[s].reshape(n_grid, n_grid, n_grid))
        g_basis[s] = (np.sqrt(problem["volume"]) / n_points) * g_grid[index]
    return fields["energy"], g_basis


def np_mod_indices(g_cart, length, n_grid):
    integers = np.rint(g_cart * length / (2.0 * np.pi)).astype(int)
    return tuple(integers[:, dim] % n_grid for dim in range(3))


def validate():
    problem = make_problem()
    rng = np.random.default_rng(7)
    nb = problem["g_cart"].shape[0]
    coeff = 0.2 * (rng.standard_normal((2, nb)) + 1j * rng.standard_normal((2, nb)))
    energy, g_basis = analytic_gradient(problem, coeff)
    eps = 1.0e-6
    abs_errors = []
    rel_errors = []
    for s in range(2):
        for g_index in [0, nb // 2, nb - 1]:
            for part in ["real", "imag"]:
                perturb = np.zeros_like(coeff)
                perturb[s, g_index] = eps if part == "real" else 1j * eps
                e_plus = energy_and_fields(problem, coeff + perturb)["energy"]
                e_minus = energy_and_fields(problem, coeff - perturb)["energy"]
                numeric = (e_plus - e_minus) / (2.0 * eps)
                if part == "real":
                    analytic = 2.0 * g_basis[s, g_index].real
                else:
                    analytic = 2.0 * g_basis[s, g_index].imag
                abs_errors.append(abs(numeric - analytic))
                rel_errors.append(abs(numeric - analytic) / max(abs(analytic), 1e-12))
    output = {
        "functional": "R2SCAN with tau_eff = tau - J^2/(2n) in a 3D periodic plane-wave basis",
        "grid": [10, 10, 10],
        "plane_waves": nb,
        "energy_ha": energy,
        "max_abs_gradient_error": float(max(abs_errors)),
        "max_rel_gradient_error": float(max(rel_errors)),
        "samples": len(abs_errors),
    }
    Path("data/84_jscan_pw_operator_validation.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    validate()
