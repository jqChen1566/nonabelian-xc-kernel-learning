import json
import math
from pathlib import Path

ROOT = Path("data/abacus_mose2")
OUT = Path("data/92_abacus_pw_jscan_fs_4k_check.json")

BOHR_TO_ANG = 0.529177210903
A_BOHR = 6.2134194978
C_BOHR = 37.7945224925
VOLUME_ANG3 = (A_BOHR * BOHR_TO_ANG) ** 2 * math.sqrt(3.0) / 2.0 * (C_BOHR * BOHR_TO_ANG)
STRAIN_EPS = 0.004
DISP_DIRECT = 0.00025
DISP_ANG = DISP_DIRECT * C_BOHR * BOHR_TO_ANG
EV_ANG3_TO_KBAR = 1602.176634


def parse_energy(path):
    energy = None
    iterations = 0
    converged = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if "!FINAL_ETOT_IS" in line:
            energy = float(line.split()[1])
        if "#ELEC ITER#" in line:
            iterations = max(iterations, int(line.split()[-1]))
        if "#SCF IS CONVERGED#" in line:
            converged = True
    return {"energy_ev": energy, "scf_iterations": iterations, "converged": converged}


def parse_stress_zz(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    for idx, line in enumerate(lines):
        if "TOTAL-STRESS" in line:
            rows = []
            for sub in lines[idx + 1 : idx + 12]:
                parts = sub.split()
                if len(parts) == 3:
                    try:
                        rows.append([float(x) for x in parts])
                    except ValueError:
                        continue
                    if len(rows) == 3:
                        return rows[2][2]
    raise RuntimeError(f"TOTAL-STRESS not parsed from {path}")


def force_fd(e_plus, e_minus):
    return -(e_plus - e_minus) / (2.0 * DISP_ANG)


def stress_fd(e_plus, e_minus, eps):
    return -(e_plus - e_minus) / (2.0 * eps) / VOLUME_ANG3 * EV_ANG3_TO_KBAR


def main():
    out = {
        "program": "ABACUS v3.11.0-beta15 with PW JSCAN and PW mGGA stress patches",
        "system": "2H-MoSe2 monolayer, 4x4x1 k-mesh with SOC, 40/160 Ry",
        "volume_ang3": VOLUME_ANG3,
        "strain_eps": STRAIN_EPS,
        "force_disp_direct": DISP_DIRECT,
        "force_disp_ang": DISP_ANG,
    }

    base = ROOT / "pw_r2scan_soc_k4_40ry_fs" / "running_scf.log"
    zp = ROOT / "pw_r2scan_soc_k4_40ry_fd_zp" / "running_scf.log"
    zm = ROOT / "pw_r2scan_soc_k4_40ry_fd_zm" / "running_scf.log"
    e_zp = parse_energy(zp)["energy_ev"]
    e_zm = parse_energy(zm)["energy_ev"]
    lines = base.read_text(encoding="utf-8").splitlines()
    analytic_force = None
    for idx, line in enumerate(lines):
        if "TOTAL-FORCE" in line:
            for sub in lines[idx + 1 : idx + 12]:
                parts = sub.split()
                if len(parts) == 4 and parts[0] == "Se1":
                    analytic_force = float(parts[3])
                    break
    fd_force = force_fd(e_zp, e_zm)
    out["r2scan_4x4_force_check"] = {
        "base_energy_ev": parse_energy(base)["energy_ev"],
        "zp_energy_ev": e_zp,
        "zm_energy_ev": e_zm,
        "analytic_se1_z_ev_ang": analytic_force,
        "finite_difference_se1_z_ev_ang": fd_force,
        "residual_ev_ang": analytic_force - fd_force,
    }

    pbe_base = ROOT / "pw_pbe_scalar_k4_100ry_fs" / "running_scf.log"
    pbe_zp = ROOT / "pw_pbe_scalar_k4_100ry_fd_zzp" / "running_scf.log"
    pbe_zm = ROOT / "pw_pbe_scalar_k4_100ry_fd_zzm" / "running_scf.log"
    e_zzp = parse_energy(pbe_zp)["energy_ev"]
    e_zzm = parse_energy(pbe_zm)["energy_ev"]
    pbe_an = parse_stress_zz(pbe_base)
    pbe_fd = stress_fd(e_zzp, e_zzm, 0.002)
    out["pbe_100ry_stress_check"] = {
        "analytic_stress_zz_kbar": pbe_an,
        "finite_difference_stress_zz_kbar": pbe_fd,
        "residual_kbar": pbe_an - pbe_fd,
        "energy_ev": parse_energy(pbe_base)["energy_ev"],
        "zzp_energy_ev": e_zzp,
        "zzm_energy_ev": e_zzm,
    }

    pbe_stress = {}
    for label, dirname in (
        ("40ry", "pw_pbe_scalar_k4_40ry_fs"),
        ("60ry", "pw_pbe_scalar_k4_60ry_fs"),
        ("100ry", "pw_pbe_scalar_k4_100ry_fs"),
    ):
        pbe_stress[label] = parse_stress_zz(ROOT / dirname / "running_scf.log")
    out["pbe_scalar_stress_zz_cutoff_kbar"] = pbe_stress

    out["notes"] = (
        "4x4x1 SOC force/stress finite-difference attempt at 40/160 Ry. The R2SCAN pair "
        "(scf_thr 1e-8, displacement +/-0.00025 direct) retains an O(1e-2) eV/Ang force "
        "residual from SCF/SCC convergence; the JSCAN 4x4x1 finite-difference pair was not "
        "completed. Dedicated force/stress validation therefore uses the 2x2x1 scf_thr 1e-10 "
        "suite in data/96. The PBE scalar 100 Ry stress check uses scf_thr 1e-8 with "
        "epsilon=+/-0.002; the 40/60/100 Ry stress entries document the cutoff/Pulay residual."
    )
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
