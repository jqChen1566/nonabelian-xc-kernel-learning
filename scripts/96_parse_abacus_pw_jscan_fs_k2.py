import json
import math
from pathlib import Path

ROOT = Path("data/abacus_mose2")
OUT = Path("data/96_abacus_pw_jscan_fs_k2_validation.json")

BOHR_TO_ANG = 0.529177210903
A_BOHR = 6.2134194978
C_BOHR = 37.7945224925
VOLUME_ANG3 = (A_BOHR * BOHR_TO_ANG) ** 2 * math.sqrt(3.0) / 2.0 * (C_BOHR * BOHR_TO_ANG)
STRAIN_EPS = 0.004
DISP_DIRECT = 0.00005
DISP_ANG = DISP_DIRECT * C_BOHR * BOHR_TO_ANG
EV_ANG3_TO_KBAR = 1602.176634


def parse_energy(lines):
    energy = None
    iterations = 0
    converged = False
    for line in lines:
        if "!FINAL_ETOT_IS" in line:
            energy = float(line.split()[1])
        if "#ELEC ITER#" in line:
            iterations = max(iterations, int(line.split()[-1]))
        if "#SCF IS CONVERGED#" in line:
            converged = True
    return energy, iterations, converged


def parse_force(lines):
    forces = {}
    for idx, line in enumerate(lines):
        if "TOTAL-FORCE" in line:
            for sub in lines[idx + 1 : idx + 15]:
                parts = sub.split()
                if len(parts) == 4 and parts[0] not in ("Atoms", "---"):
                    try:
                        forces[parts[0]] = [float(parts[1]), float(parts[2]), float(parts[3])]
                    except ValueError:
                        pass
            break
    return forces


def parse_stress(lines):
    rows = []
    for idx, line in enumerate(lines):
        if "TOTAL-STRESS" in line:
            for sub in lines[idx + 1 : idx + 12]:
                parts = sub.split()
                if len(parts) == 3:
                    try:
                        values = [float(x) for x in parts]
                    except ValueError:
                        continue
                    rows.append(values)
                    if len(rows) == 3:
                        break
            break
    return rows


def parse_case(directory):
    lines = (directory / "running_scf.log").read_text(encoding="utf-8").splitlines()
    energy, iterations, converged = parse_energy(lines)
    return {
        "energy_ev": energy,
        "scf_iterations": iterations,
        "converged": converged,
        "forces_ev_ang": parse_force(lines),
        "stress_kbar": parse_stress(lines),
    }


def force_fd(e_plus, e_minus):
    return -(e_plus - e_minus) / (2.0 * DISP_ANG)


def stress_fd(e_plus, e_minus):
    return -(e_plus - e_minus) / (2.0 * STRAIN_EPS) / VOLUME_ANG3 * EV_ANG3_TO_KBAR


def main():
    out = {
        "program": "ABACUS v3.11.0-beta15 with PW/LCAO JSCAN and PW mGGA stress patches",
        "system": "2H-MoSe2 monolayer, 2x2x1 k-mesh, SOC, 40/160 Ry, scf_thr=1e-10",
        "volume_ang3": VOLUME_ANG3,
        "strain_eps": STRAIN_EPS,
        "force_disp_direct": DISP_DIRECT,
        "force_disp_ang": DISP_ANG,
        "cases": {},
        "derived": {},
    }
    for tag in ("r2scan", "jscan"):
        for mode in ("base", "zp", "zm", "zzp", "zzm"):
            name = f"pw_{tag}_soc_k2_40ry_{mode}"
            out["cases"][f"{tag}_{mode}"] = parse_case(ROOT / name)

    derived = out["derived"]
    for tag in ("r2scan", "jscan"):
        base = out["cases"][f"{tag}_base"]
        zp = out["cases"][f"{tag}_zp"]
        zm = out["cases"][f"{tag}_zm"]
        zzp = out["cases"][f"{tag}_zzp"]
        zzm = out["cases"][f"{tag}_zzm"]
        fd_force = force_fd(zp["energy_ev"], zm["energy_ev"])
        an_force_base = base["forces_ev_ang"]["Se1"][2]
        an_force_avg = 0.5 * (zp["forces_ev_ang"]["Se1"][2] + zm["forces_ev_ang"]["Se1"][2])
        fd_stress = stress_fd(zzp["energy_ev"], zzm["energy_ev"])
        an_stress_base = base["stress_kbar"][2][2]
        an_stress_avg = 0.5 * (zzp["stress_kbar"][2][2] + zzm["stress_kbar"][2][2])
        derived[f"{tag}_force_fd_se1_z_ev_ang"] = fd_force
        derived[f"{tag}_force_analytic_base_ev_ang"] = an_force_base
        derived[f"{tag}_force_analytic_fd_average_ev_ang"] = an_force_avg
        derived[f"{tag}_force_residual_base_ev_ang"] = an_force_base - fd_force
        derived[f"{tag}_force_residual_fd_average_ev_ang"] = an_force_avg - fd_force
        derived[f"{tag}_stress_zz_fd_kbar"] = fd_stress
        derived[f"{tag}_stress_zz_analytic_base_kbar"] = an_stress_base
        derived[f"{tag}_stress_zz_analytic_fd_average_kbar"] = an_stress_avg
        derived[f"{tag}_stress_zz_residual_base_kbar"] = an_stress_base - fd_stress
        derived[f"{tag}_stress_zz_residual_fd_average_kbar"] = an_stress_avg - fd_stress

    derived["jscan_minus_r2scan_energy_base_ev"] = (
        out["cases"]["jscan_base"]["energy_ev"] - out["cases"]["r2scan_base"]["energy_ev"]
    )
    derived["jscan_minus_r2scan_force_analytic_base_ev_ang"] = (
        derived["jscan_force_analytic_base_ev_ang"] - derived["r2scan_force_analytic_base_ev_ang"]
    )
    derived["jscan_minus_r2scan_force_analytic_fd_average_ev_ang"] = (
        derived["jscan_force_analytic_fd_average_ev_ang"] - derived["r2scan_force_analytic_fd_average_ev_ang"]
    )
    derived["jscan_minus_r2scan_force_fd_ev_ang"] = (
        derived["jscan_force_fd_se1_z_ev_ang"] - derived["r2scan_force_fd_se1_z_ev_ang"]
    )
    derived["jscan_minus_r2scan_stress_analytic_base_kbar"] = (
        derived["jscan_stress_zz_analytic_base_kbar"] - derived["r2scan_stress_zz_analytic_base_kbar"]
    )
    derived["jscan_minus_r2scan_stress_analytic_fd_average_kbar"] = (
        derived["jscan_stress_zz_analytic_fd_average_kbar"] - derived["r2scan_stress_zz_analytic_fd_average_kbar"]
    )
    derived["jscan_minus_r2scan_stress_fd_kbar"] = (
        derived["jscan_stress_zz_fd_kbar"] - derived["r2scan_stress_zz_fd_kbar"]
    )
    out["patch_files"] = [
        "scripts/patches/abacus_3.11.0-beta15_nspin4_mgga.patch",
        "scripts/patches/abacus_3.11.0-beta15_pw_spinor_mgga.patch",
        "scripts/patches/abacus_3.11.0-beta15_pw_jscan.patch",
        "scripts/patches/abacus_3.11.0-beta15_lcao_jscan.patch",
        "scripts/patches/abacus_3.11.0-beta15_lcao_jscan_fs.patch",
        "scripts/patches/abacus_3.11.0-beta15_pw_jscan_fs.patch",
    ]
    out["notes"] = (
        "2x2x1 k-mesh SOC force/stress finite-difference validation at 40/160 Ry with scf_thr=1e-10. "
        "The coarse k-mesh selects a finite JSCAN spin-current correction while keeping tight SCF "
        "convergence affordable; force displaces Se1 along direct z by +/-0.00005 and stress strains "
        "the c lattice vector by +/-0.004."
    )
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(derived, indent=2))


if __name__ == "__main__":
    main()
