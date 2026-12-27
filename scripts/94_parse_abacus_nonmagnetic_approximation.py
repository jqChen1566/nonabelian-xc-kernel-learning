import json
from pathlib import Path

ROOT = Path("data/abacus_mose2")
OUT = Path("data/94_nonmagnetic_total_density_approximation.json")
CASES = [
    ("r2scan_scalar", "pw_r2scan_scalar_k4_40ry_fs", "R2SCAN scalar nspin=1"),
    ("r2scan_nspin4_nosoc", "pw_r2scan_nspin4_nosoc_k4_40ry_fs", "R2SCAN nspin=4 no SOC"),
    ("jscan_nspin4_nosoc", "pw_jscan_nosoc_k4_40ry_fs", "JSCAN nspin=4 no SOC"),
    ("r2scan_nspin4_soc", "pw_r2scan_soc_k4_40ry_fs", "R2SCAN nspin=4 SOC"),
    ("jscan_nspin4_soc", "pw_jscan_soc_k4_40ry_fs", "JSCAN nspin=4 SOC"),
]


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


def parse_force(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    forces = {}
    for idx, line in enumerate(lines):
        if "#TOTAL-FORCE" in line:
            for sub in lines[idx + 1 : idx + 15]:
                parts = sub.split()
                if len(parts) == 4 and parts[0] not in ("Atoms", "---"):
                    try:
                        forces[parts[0]] = [float(parts[1]), float(parts[2]), float(parts[3])]
                    except ValueError:
                        pass
            break
    return forces


def parse_stress(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = []
    for idx, line in enumerate(lines):
        if "#TOTAL-STRESS" in line:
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
    log = directory / "running_scf.log"
    record = parse_energy(log)
    record["forces_ev_ang"] = parse_force(log)
    record["stress_kbar"] = parse_stress(log)
    return record


def max_force_diff(a, b):
    diffs = []
    for atom in sorted(set(a) & set(b)):
        for i in range(3):
            diffs.append(abs(a[atom][i] - b[atom][i]))
    return max(diffs) if diffs else None


def max_stress_diff(a, b):
    return max(abs(a[i][j] - b[i][j]) for i in range(3) for j in range(3))


def main():
    out = {
        "program": "ABACUS v3.11.0-beta15 with PW JSCAN and unpolarized nspin=4 mGGA patches",
        "system": "2H-MoSe2 monolayer, 4x4x1 k-mesh, 40/160 Ry, nspin=4 spinor SCF when SOC is on",
        "cases": {},
    }
    for key, dirname, label in CASES:
        directory = ROOT / dirname
        log = directory / "running_scf.log"
        if not log.exists():
            out["cases"][key] = {"missing": str(log), "label": label}
            continue
        rec = parse_case(directory)
        rec["label"] = label
        out["cases"][key] = rec
    c = out["cases"]
    val = {}
    if all("energy_ev" in c[k] for k in ("r2scan_scalar", "r2scan_nspin4_nosoc", "jscan_nspin4_nosoc")):
        val["r2scan_nspin4_minus_scalar_energy_ev"] = (
            c["r2scan_nspin4_nosoc"]["energy_ev"] - c["r2scan_scalar"]["energy_ev"]
        )
        val["jscan_minus_r2scan_scalar_energy_ev"] = (
            c["jscan_nspin4_nosoc"]["energy_ev"] - c["r2scan_scalar"]["energy_ev"]
        )
        val["jscan_minus_r2scan_nspin4_nosoc_energy_ev"] = (
            c["jscan_nspin4_nosoc"]["energy_ev"] - c["r2scan_nspin4_nosoc"]["energy_ev"]
        )
        val["r2scan_nspin4_vs_scalar_max_force_diff_ev_ang"] = max_force_diff(
            c["r2scan_scalar"]["forces_ev_ang"], c["r2scan_nspin4_nosoc"]["forces_ev_ang"]
        )
        val["jscan_vs_r2scan_scalar_max_force_diff_ev_ang"] = max_force_diff(
            c["r2scan_scalar"]["forces_ev_ang"], c["jscan_nspin4_nosoc"]["forces_ev_ang"]
        )
        val["r2scan_nspin4_vs_scalar_max_stress_diff_kbar"] = max_stress_diff(
            c["r2scan_scalar"]["stress_kbar"], c["r2scan_nspin4_nosoc"]["stress_kbar"]
        )
        val["jscan_vs_r2scan_scalar_max_stress_diff_kbar"] = max_stress_diff(
            c["r2scan_scalar"]["stress_kbar"], c["jscan_nspin4_nosoc"]["stress_kbar"]
        )
    if all("energy_ev" in c[k] for k in ("r2scan_nspin4_soc", "jscan_nspin4_soc")):
        val["jscan_minus_r2scan_soc_energy_ev"] = (
            c["jscan_nspin4_soc"]["energy_ev"] - c["r2scan_nspin4_soc"]["energy_ev"]
        )
        val["jscan_minus_r2scan_soc_max_force_diff_ev_ang"] = max_force_diff(
            c["r2scan_nspin4_soc"]["forces_ev_ang"], c["jscan_nspin4_soc"]["forces_ev_ang"]
        )
        val["jscan_minus_r2scan_soc_stress_zz_diff_kbar"] = (
            c["jscan_nspin4_soc"]["stress_kbar"][2][2] - c["r2scan_nspin4_soc"]["stress_kbar"][2][2]
        )
    out["validation"] = val
    out["patch_files"] = [
        "scripts/patches/abacus_3.11.0-beta15_nspin4_mgga.patch",
        "scripts/patches/abacus_3.11.0-beta15_pw_spinor_mgga.patch",
        "scripts/patches/abacus_3.11.0-beta15_pw_jscan.patch",
        "scripts/patches/abacus_3.11.0-beta15_lcao_jscan.patch",
        "scripts/patches/abacus_3.11.0-beta15_lcao_jscan_fs.patch",
        "scripts/patches/abacus_3.11.0-beta15_pw_jscan_fs.patch",
    ]
    out["notes"] = (
        "nspin=4 nonmagnetic SOC spinors are evaluated with unpolarized R2SCAN on the total charge density "
        "and total kinetic energy density, keeping the J^2/(2n) spin-current correction. "
        "Without SOC the spin-current density vanishes and JSCAN reduces to R2SCAN; the nspin=4 results "
        "are compared against the scalar nspin=1 calculation to verify the total-density approximation "
        "for energy, forces and stress."
    )
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(val, indent=2))


if __name__ == "__main__":
    main()
