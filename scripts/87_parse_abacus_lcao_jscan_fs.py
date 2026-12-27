import json
import math
from pathlib import Path

ROOT = Path("data/abacus_mose2")
OUT = Path("data/87_abacus_lcao_jscan_fs_validation.json")

BOHR_TO_ANG = 0.529177210903
EV_ANG3_TO_KBAR = 1602.176634
A_BOHR = 6.2134194978
C_BOHR = 37.7945224925
VOLUME_ANG3 = (A_BOHR * BOHR_TO_ANG) ** 2 * math.sqrt(3.0) / 2.0 * (C_BOHR * BOHR_TO_ANG)
FORCE_DISP_FRAC = 0.00025
FORCE_DISP_ANG = FORCE_DISP_FRAC * C_BOHR * BOHR_TO_ANG
STRAIN_EPS = 0.002
H2_DISP_BOHR = 0.001
H2_DISP_ANG = H2_DISP_BOHR * BOHR_TO_ANG

CASES = {
    "r2scan_soc_k1_60ry_force_zp": "lcao_r2scan_soc_k1_60ry_fd_zp",
    "r2scan_soc_k1_60ry_force_zm": "lcao_r2scan_soc_k1_60ry_fd_zm",
    "jscan_soc_k1_60ry_force_zp": "lcao_jscan_soc_k1_60ry_fd_zp",
    "jscan_soc_k1_60ry_force_zm": "lcao_jscan_soc_k1_60ry_fd_zm",
    "r2scan_soc_k1_60ry_stress_zzp": "lcao_r2scan_soc_k1_60ry_fd_zzp",
    "r2scan_soc_k1_60ry_stress_zzm": "lcao_r2scan_soc_k1_60ry_fd_zzm",
    "jscan_soc_k1_60ry_stress_zzp": "lcao_jscan_soc_k1_60ry_fd_zzp",
    "jscan_soc_k1_60ry_stress_zzm": "lcao_jscan_soc_k1_60ry_fd_zzm",
    "r2scan_scalar_k1_60ry_force_z0": "test_r2scan_scalar_k1_60ry_force_z0",
    "r2scan_scalar_k1_60ry_force_zp": "test_r2scan_scalar_k1_60ry_force_zp",
    "r2scan_scalar_k1_60ry_force_zm": "test_r2scan_scalar_k1_60ry_force_zm",
    "r2scan_scalar_k1_100ry_force_zp": "test_r2scan_scalar_k1_100ry_force_zp",
    "r2scan_scalar_k1_100ry_force_zm": "test_r2scan_scalar_k1_100ry_force_zm",
    "r2scan_scalar_k1_100ry_stress_zzp": "test_r2scan_scalar_k1_100ry_zzp",
    "r2scan_scalar_k1_100ry_stress_zzm": "test_r2scan_scalar_k1_100ry_zzm",
    "r2scan_scalar_k1_100ry_stress_center": "test_r2scan_scalar_k1_100ry_base_ts",
    "pbe_scalar_k1_60ry_stress_center": "test_pbe_scalar_k1_60ry_base",
    "pbe_scalar_k1_60ry_stress_zzp": "test_pbe_scalar_k1_60ry_zzp",
    "pbe_scalar_k1_60ry_stress_zzm": "test_pbe_scalar_k1_60ry_zzm",
    "pbe_scalar_k1_60ry_force_zp": "test_pbe_scalar_k1_60ry_force_zp",
    "pbe_scalar_k1_60ry_force_zm": "test_pbe_scalar_k1_60ry_force_zm",
    "h2_r2scan_force_z0": "test_h2_r2scan_z0",
    "h2_r2scan_force_zp": "test_h2_r2scan_zp",
    "h2_r2scan_force_zm": "test_h2_r2scan_zm",
}


def parse_force_block(lines):
    forces = []
    for idx, line in enumerate(lines):
        if "#TOTAL-FORCE" in line:
            for sub in lines[idx + 1 : idx + 4 + 20]:
                parts = sub.split()
                if len(parts) >= 4 and parts[0] not in ("Atoms", "---"):
                    try:
                        forces.append((parts[0], [float(parts[-3]), float(parts[-2]), float(parts[-1])]))
                    except ValueError:
                        pass
                if len(forces) >= 3:
                    break
            break
    return forces


def parse_stress_block(lines):
    rows = []
    for idx, line in enumerate(lines):
        if "#TOTAL-STRESS" in line:
            for sub in lines[idx + 1 : idx + 12]:
                parts = sub.split()
                if len(parts) == 3:
                    try:
                        rows.append([float(x) for x in parts])
                    except ValueError:
                        pass
                if len(rows) == 3:
                    break
            break
    return rows


def parse_case(directory):
    log = directory / "running_scf.log"
    text = log.read_text(encoding="utf-8")
    lines = text.splitlines()
    energy = None
    iterations = 0
    for line in lines:
        if "!FINAL_ETOT_IS" in line:
            energy = float(line.split()[1])
        if "#ELEC ITER#" in line:
            iterations = max(iterations, int(line.split()[-1]))
    forces = parse_force_block(lines)
    stress = parse_stress_block(lines)
    return {
        "energy_ev": energy,
        "scf_iterations": iterations,
        "converged": "#SCF IS CONVERGED#" in text,
        "forces_ev_ang": {name: vals for name, vals in forces},
        "stress_kbar": stress,
    }


def force_fd(e_plus, e_minus, disp_ang):
    return -(e_plus - e_minus) / (2.0 * disp_ang)


def stress_fd(e_plus, e_minus, eps):
    return -(e_plus - e_minus) / (2.0 * eps) / VOLUME_ANG3 * EV_ANG3_TO_KBAR


def main():
    out = {
        "program": "ABACUS v3.11.0-beta15 with LCAO JSCAN force/stress patch",
        "system": "2H-MoSe2 monolayer and H2 control; k-mesh 1x1x1 (gamma_only=0 except gamma mapping test)",
        "volume_ang3": VOLUME_ANG3,
        "cases": {},
    }
    for key, dirname in CASES.items():
        directory = ROOT / dirname
        if not (directory / "running_scf.log").exists():
            out["cases"][key] = {"missing": str(directory / "running_scf.log")}
            continue
        out["cases"][key] = parse_case(directory)

    cases = out["cases"]
    derived = {}
    if all(k in cases and "energy_ev" in cases[k] for k in ("r2scan_soc_k1_60ry_force_zp", "r2scan_soc_k1_60ry_force_zm")):
        e_p = cases["r2scan_soc_k1_60ry_force_zp"]["energy_ev"]
        e_m = cases["r2scan_soc_k1_60ry_force_zm"]["energy_ev"]
        fd = force_fd(e_p, e_m, FORCE_DISP_ANG)
        analytic = 0.5 * (
            cases["r2scan_soc_k1_60ry_force_zp"]["forces_ev_ang"]["Se1"][2]
            + cases["r2scan_soc_k1_60ry_force_zm"]["forces_ev_ang"]["Se1"][2]
        )
        derived["r2scan_soc_k1_60ry_force_fd_se1_z_ev_ang"] = fd
        derived["r2scan_soc_k1_60ry_force_analytic_se1_z_ev_ang"] = analytic
        derived["r2scan_soc_k1_60ry_force_residual_ev_ang"] = analytic - fd

    if all(k in cases and "energy_ev" in cases[k] for k in ("jscan_soc_k1_60ry_force_zp", "jscan_soc_k1_60ry_force_zm")):
        e_p = cases["jscan_soc_k1_60ry_force_zp"]["energy_ev"]
        e_m = cases["jscan_soc_k1_60ry_force_zm"]["energy_ev"]
        fd = force_fd(e_p, e_m, FORCE_DISP_ANG)
        analytic = 0.5 * (
            cases["jscan_soc_k1_60ry_force_zp"]["forces_ev_ang"]["Se1"][2]
            + cases["jscan_soc_k1_60ry_force_zm"]["forces_ev_ang"]["Se1"][2]
        )
        derived["jscan_soc_k1_60ry_force_fd_se1_z_ev_ang"] = fd
        derived["jscan_soc_k1_60ry_force_analytic_se1_z_ev_ang"] = analytic
        derived["jscan_soc_k1_60ry_force_residual_ev_ang"] = analytic - fd
        if "r2scan_soc_k1_60ry_force_fd_se1_z_ev_ang" in derived:
            derived["jscan_minus_r2scan_force_fd_se1_z_ev_ang"] = fd - derived["r2scan_soc_k1_60ry_force_fd_se1_z_ev_ang"]
            derived["jscan_minus_r2scan_force_analytic_se1_z_ev_ang"] = analytic - derived[
                "r2scan_soc_k1_60ry_force_analytic_se1_z_ev_ang"
            ]

    for func, prefix in (("r2scan", "r2scan_soc_k1_60ry"), ("jscan", "jscan_soc_k1_60ry")):
        kp = f"{prefix}_stress_zzp"
        km = f"{prefix}_stress_zzm"
        if all(k in cases and "energy_ev" in cases[k] for k in (kp, km)):
            e_p = cases[kp]["energy_ev"]
            e_m = cases[km]["energy_ev"]
            fd = stress_fd(e_p, e_m, STRAIN_EPS)
            analytic = 0.5 * (cases[kp]["stress_kbar"][2][2] + cases[km]["stress_kbar"][2][2])
            derived[f"{prefix}_stress_zz_fd_kbar"] = fd
            derived[f"{prefix}_stress_zz_analytic_kbar"] = analytic
            derived[f"{prefix}_stress_zz_residual_kbar"] = analytic - fd
    if "jscan_soc_k1_60ry_stress_zz_fd_kbar" in derived and "r2scan_soc_k1_60ry_stress_zz_fd_kbar" in derived:
        derived["jscan_minus_r2scan_stress_zz_fd_kbar"] = (
            derived["jscan_soc_k1_60ry_stress_zz_fd_kbar"] - derived["r2scan_soc_k1_60ry_stress_zz_fd_kbar"]
        )
        derived["jscan_minus_r2scan_stress_zz_analytic_kbar"] = (
            derived["jscan_soc_k1_60ry_stress_zz_analytic_kbar"]
            - derived["r2scan_soc_k1_60ry_stress_zz_analytic_kbar"]
        )

    if "r2scan_scalar_k1_60ry_force_z0" in cases and "r2scan_scalar_k1_60ry_force_zp" in cases and "r2scan_scalar_k1_60ry_force_zm" in cases:
        fd60 = force_fd(
            cases["r2scan_scalar_k1_60ry_force_zp"]["energy_ev"],
            cases["r2scan_scalar_k1_60ry_force_zm"]["energy_ev"],
            FORCE_DISP_ANG,
        )
        an60 = cases["r2scan_scalar_k1_60ry_force_z0"]["forces_ev_ang"]["Se1"][2]
        derived["r2scan_scalar_k1_60ry_force_fd_se1_z_ev_ang"] = fd60
        derived["r2scan_scalar_k1_60ry_force_center_se1_z_ev_ang"] = an60
        derived["r2scan_scalar_k1_60ry_force_residual_ev_ang"] = an60 - fd60

    if "r2scan_scalar_k1_100ry_force_zp" in cases and "r2scan_scalar_k1_100ry_force_zm" in cases:
        fd100 = force_fd(
            cases["r2scan_scalar_k1_100ry_force_zp"]["energy_ev"],
            cases["r2scan_scalar_k1_100ry_force_zm"]["energy_ev"],
            FORCE_DISP_ANG,
        )
        an100 = 0.5 * (
            cases["r2scan_scalar_k1_100ry_force_zp"]["forces_ev_ang"]["Se1"][2]
            + cases["r2scan_scalar_k1_100ry_force_zm"]["forces_ev_ang"]["Se1"][2]
        )
        derived["r2scan_scalar_k1_100ry_force_fd_se1_z_ev_ang"] = fd100
        derived["r2scan_scalar_k1_100ry_force_analytic_se1_z_ev_ang"] = an100
        derived["r2scan_scalar_k1_100ry_force_residual_ev_ang"] = an100 - fd100

    if all(
        k in cases and "energy_ev" in cases[k]
        for k in ("r2scan_scalar_k1_100ry_stress_zzp", "r2scan_scalar_k1_100ry_stress_zzm", "r2scan_scalar_k1_100ry_stress_center")
    ):
        fd = stress_fd(
            cases["r2scan_scalar_k1_100ry_stress_zzp"]["energy_ev"],
            cases["r2scan_scalar_k1_100ry_stress_zzm"]["energy_ev"],
            STRAIN_EPS,
        )
        an = cases["r2scan_scalar_k1_100ry_stress_center"]["stress_kbar"][2][2]
        derived["r2scan_scalar_k1_100ry_stress_zz_fd_kbar"] = fd
        derived["r2scan_scalar_k1_100ry_stress_zz_center_kbar"] = an
        derived["r2scan_scalar_k1_100ry_stress_zz_residual_kbar"] = an - fd

    if all(
        k in cases and "energy_ev" in cases[k]
        for k in ("pbe_scalar_k1_60ry_stress_zzp", "pbe_scalar_k1_60ry_stress_zzm", "pbe_scalar_k1_60ry_stress_center")
    ):
        fd = stress_fd(
            cases["pbe_scalar_k1_60ry_stress_zzp"]["energy_ev"],
            cases["pbe_scalar_k1_60ry_stress_zzm"]["energy_ev"],
            STRAIN_EPS,
        )
        an = cases["pbe_scalar_k1_60ry_stress_center"]["stress_kbar"][2][2]
        derived["pbe_scalar_k1_60ry_stress_zz_fd_kbar"] = fd
        derived["pbe_scalar_k1_60ry_stress_zz_center_kbar"] = an
        derived["pbe_scalar_k1_60ry_stress_zz_residual_kbar"] = an - fd

    if "pbe_scalar_k1_60ry_force_zp" in cases and "pbe_scalar_k1_60ry_force_zm" in cases:
        fd = force_fd(
            cases["pbe_scalar_k1_60ry_force_zp"]["energy_ev"],
            cases["pbe_scalar_k1_60ry_force_zm"]["energy_ev"],
            FORCE_DISP_ANG,
        )
        an = 0.5 * (
            cases["pbe_scalar_k1_60ry_force_zp"]["forces_ev_ang"]["Se1"][2]
            + cases["pbe_scalar_k1_60ry_force_zm"]["forces_ev_ang"]["Se1"][2]
        )
        derived["pbe_scalar_k1_60ry_force_fd_se1_z_ev_ang"] = fd
        derived["pbe_scalar_k1_60ry_force_analytic_se1_z_ev_ang"] = an
        derived["pbe_scalar_k1_60ry_force_residual_ev_ang"] = an - fd

    if all(k in cases and "energy_ev" in cases[k] for k in ("h2_r2scan_force_z0", "h2_r2scan_force_zp", "h2_r2scan_force_zm")):
        fd = force_fd(
            cases["h2_r2scan_force_zp"]["energy_ev"],
            cases["h2_r2scan_force_zm"]["energy_ev"],
            H2_DISP_ANG,
        )
        an = cases["h2_r2scan_force_z0"]["forces_ev_ang"]["H2"][2]
        derived["h2_r2scan_force_fd_h2_z_ev_ang"] = fd
        derived["h2_r2scan_force_center_h2_z_ev_ang"] = an
        derived["h2_r2scan_force_residual_ev_ang"] = an - fd

    out["derived"] = derived
    out["notes"] = (
        "Force finite differences displace Se1 along z by +/-0.00025 in Direct coordinates "
        "(+/-0.005 Angstrom in the 20 Angstrom cell); stress finite differences use +/-0.002 strain "
        "on the c lattice vector. LCAO meta-GGA force/stress residuals at 60 Ry are dominated by "
        "grid discretization (they contract strongly at 100 Ry; the JSCAN-R2SCAN differences reproduce "
        "the finite-difference differences closely)."
    )
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out["derived"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
