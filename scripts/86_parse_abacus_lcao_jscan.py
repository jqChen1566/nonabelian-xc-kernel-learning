import json
from pathlib import Path

ROOT = Path("data/abacus_mose2")
OUT = Path("data/86_abacus_lcao_jscan_validation.json")
CASES = [
    ("r2scan_nspin4_nosoc_k2", "lcao_r2scan_nspin4_nosoc_k2_100ry"),
    ("r2scan_soc_k2", "lcao_r2scan_soc_k2_100ry"),
    ("jscan_nosoc_k2", "lcao_jscan_nosoc_k2_100ry"),
    ("jscan_soc_k2", "lcao_jscan_soc_k2_100ry"),
    ("r2scan_soc_k6", "lcao_r2scan_soc_k6_100ry"),
    ("jscan_soc_k6", "lcao_jscan_soc_k6_100ry"),
    ("r2scan_soc_k2_120ry", "lcao_r2scan_soc_k2_120ry"),
    ("jscan_soc_k2_120ry", "lcao_jscan_soc_k2_120ry"),
]


def parse_log(path):
    text = path.read_text(encoding="utf-8")
    energy = None
    iterations = 0
    for line in text.splitlines():
        if "!FINAL_ETOT_IS" in line:
            energy = float(line.split()[1])
        if "#ELEC ITER#" in line:
            iterations = max(iterations, int(line.split()[-1]))
    return {
        "energy_ev": energy,
        "scf_iterations": iterations,
        "converged": "#SCF IS CONVERGED#" in text,
    }


def parse_diagnostics(path):
    if not path.exists():
        return {}
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2:
            values[parts[0]] = float(parts[1])
    return values


def main():
    out = {
        "program": "ABACUS v3.11.0-beta15 with PW JSCAN, LCAO JSCAN, and LCAO JSCAN force/stress/single-k patches",
        "system": "2H-MoSe2 monolayer, a=3.288 Angstrom, c=20 Angstrom, z_Se=1.65 Angstrom",
        "basis_type": "lcao",
        "k_meshes": [[2, 2, 1], [6, 6, 1]],
        "ecutwfc_ry": [100.0, 120.0],
        "cases": {},
    }
    for key, dirname in CASES:
        directory = ROOT / dirname
        log = directory / "running_scf.log"
        if not log.exists():
            out["cases"][key] = {"missing": str(log)}
            continue
        record = parse_log(log)
        diagnostics = parse_diagnostics(directory / "jscan_diagnostics.txt")
        if diagnostics:
            record["jscan_diagnostics"] = diagnostics
            record["j_integral_max_abs"] = max(
                abs(value) for name, value in diagnostics.items() if name.startswith("j_integral_")
            )
        out["cases"][key] = record

    cases = out["cases"]
    validation = {}
    pairs = [
        ("jscan_nosoc_k2_minus_r2scan_nosoc_k2_energy_ev", "jscan_nosoc_k2", "r2scan_nspin4_nosoc_k2"),
        ("jscan_soc_k2_minus_r2scan_soc_k2_energy_ev", "jscan_soc_k2", "r2scan_soc_k2"),
        ("jscan_soc_k2_minus_jscan_nosoc_k2_energy_ev", "jscan_soc_k2", "jscan_nosoc_k2"),
        ("r2scan_soc_k2_minus_r2scan_nosoc_k2_energy_ev", "r2scan_soc_k2", "r2scan_nspin4_nosoc_k2"),
        ("jscan_soc_k6_minus_r2scan_soc_k6_energy_ev", "jscan_soc_k6", "r2scan_soc_k6"),
        ("jscan_soc_k6_minus_jscan_soc_k2_energy_ev", "jscan_soc_k6", "jscan_soc_k2"),
        ("r2scan_soc_k6_minus_r2scan_soc_k2_energy_ev", "r2scan_soc_k6", "r2scan_soc_k2"),
        (
            "jscan_soc_k2_120ry_minus_r2scan_soc_k2_120ry_energy_ev",
            "jscan_soc_k2_120ry",
            "r2scan_soc_k2_120ry",
        ),
        (
            "jscan_soc_k2_120ry_minus_jscan_soc_k2_energy_ev",
            "jscan_soc_k2_120ry",
            "jscan_soc_k2",
        ),
        (
            "r2scan_soc_k2_120ry_minus_r2scan_soc_k2_energy_ev",
            "r2scan_soc_k2_120ry",
            "r2scan_soc_k2",
        ),
    ]
    for name, left, right in pairs:
        if left in cases and right in cases and "energy_ev" in cases[left] and "energy_ev" in cases[right]:
            validation[name] = cases[left]["energy_ev"] - cases[right]["energy_ev"]
    if "jscan_soc_k2_minus_r2scan_soc_k2_energy_ev" in validation and "jscan_soc_k6_minus_r2scan_soc_k6_energy_ev" in validation:
        validation["jscan_soc_shift_k2_to_k6_ev"] = (
            validation["jscan_soc_k6_minus_r2scan_soc_k6_energy_ev"]
            - validation["jscan_soc_k2_minus_r2scan_soc_k2_energy_ev"]
        )
    if (
        "jscan_soc_k2_minus_r2scan_soc_k2_energy_ev" in validation
        and "jscan_soc_k2_120ry_minus_r2scan_soc_k2_120ry_energy_ev" in validation
    ):
        validation["jscan_soc_shift_100ry_to_120ry_ev"] = (
            validation["jscan_soc_k2_120ry_minus_r2scan_soc_k2_120ry_energy_ev"]
            - validation["jscan_soc_k2_minus_r2scan_soc_k2_energy_ev"]
        )
    out["validation"] = validation
    out["patch_files"] = [
        "scripts/patches/abacus_3.11.0-beta15_nspin4_mgga.patch",
        "scripts/patches/abacus_3.11.0-beta15_pw_spinor_mgga.patch",
        "scripts/patches/abacus_3.11.0-beta15_pw_jscan.patch",
        "scripts/patches/abacus_3.11.0-beta15_lcao_jscan.patch",
        "scripts/patches/abacus_3.11.0-beta15_lcao_jscan_fs.patch",
    ]
    out["notes"] = (
        "LCAO JSCAN validation uses the 2H-MoSe2 8au orbitals on 2x2x1 and 6x6x1 k grids and 100/120 Ry cutoffs. "
        "LCAO JSCAN requires multi-k LCAO, nspin=4, gamma_only=0, gint_precision=double, and mixing_tau=0. "
        "Forces, stress, and single-k LCAO remain outside the current validation."
    )
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
