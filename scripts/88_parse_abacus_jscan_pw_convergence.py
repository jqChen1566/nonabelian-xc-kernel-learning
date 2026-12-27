import json
from pathlib import Path

ROOT = Path("data/abacus_mose2")
OUT = Path("data/88_abacus_pw_jscan_convergence.json")
CASES = [
    ("r2scan_soc_k4_40ry", "pw_r2scan_soc_k4_40ry_rerun"),
    ("jscan_soc_k4_40ry", "pw_jscan_soc_k4_40ry"),
    ("r2scan_soc_k6_40ry", "pw_r2scan_soc_k6_40ry"),
    ("jscan_soc_k6_40ry", "pw_jscan_soc_k6_40ry"),
    ("r2scan_soc_k4_60ry", "pw_r2scan_soc_k4_60ry"),
    ("jscan_soc_k4_60ry", "pw_jscan_soc_k4_60ry"),
    ("r2scan_soc_k4_80ry", "pw_r2scan_soc_k4_80ry"),
    ("jscan_soc_k4_80ry", "pw_jscan_soc_k4_80ry"),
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
            try:
                values[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return values


def main():
    out = {
        "program": "ABACUS v3.11.0-beta15 with PW JSCAN patch",
        "system": "2H-MoSe2 monolayer, a=3.288 Angstrom, c=20 Angstrom, z_Se=1.65 Angstrom",
        "basis_type": "pw",
        "cutoff_pairs_ry": [[40.0, 160.0], [60.0, 240.0], [80.0, 320.0]],
        "k_meshes": [[4, 4, 1], [6, 6, 1]],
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
            jvals = [abs(v) for k, v in diagnostics.items() if k.startswith("j_integral_")]
            if jvals:
                record["j_integral_max_abs"] = max(jvals)
        out["cases"][key] = record

    cases = out["cases"]
    validation = {}
    pairs = [
        ("jscan_soc_k4_40ry_minus_r2scan_soc_k4_40ry_energy_ev", "jscan_soc_k4_40ry", "r2scan_soc_k4_40ry"),
        ("jscan_soc_k6_40ry_minus_r2scan_soc_k6_40ry_energy_ev", "jscan_soc_k6_40ry", "r2scan_soc_k6_40ry"),
        ("jscan_soc_k4_60ry_minus_r2scan_soc_k4_60ry_energy_ev", "jscan_soc_k4_60ry", "r2scan_soc_k4_60ry"),
        ("jscan_soc_k6_40ry_minus_jscan_soc_k4_40ry_energy_ev", "jscan_soc_k6_40ry", "jscan_soc_k4_40ry"),
        ("r2scan_soc_k6_40ry_minus_r2scan_soc_k4_40ry_energy_ev", "r2scan_soc_k6_40ry", "r2scan_soc_k4_40ry"),
        ("jscan_soc_k4_60ry_minus_jscan_soc_k4_40ry_energy_ev", "jscan_soc_k4_60ry", "jscan_soc_k4_40ry"),
        ("r2scan_soc_k4_60ry_minus_r2scan_soc_k4_40ry_energy_ev", "r2scan_soc_k4_60ry", "r2scan_soc_k4_40ry"),
        ("jscan_soc_k4_80ry_minus_r2scan_soc_k4_80ry_energy_ev", "jscan_soc_k4_80ry", "r2scan_soc_k4_80ry"),
        ("jscan_soc_k4_80ry_minus_jscan_soc_k4_60ry_energy_ev", "jscan_soc_k4_80ry", "jscan_soc_k4_60ry"),
        ("r2scan_soc_k4_80ry_minus_r2scan_soc_k4_60ry_energy_ev", "r2scan_soc_k4_80ry", "r2scan_soc_k4_60ry"),
    ]
    for name, left, right in pairs:
        if all(k in cases and "energy_ev" in cases[k] for k in (left, right)):
            validation[name] = cases[left]["energy_ev"] - cases[right]["energy_ev"]
    if (
        "jscan_soc_k4_40ry_minus_r2scan_soc_k4_40ry_energy_ev" in validation
        and "jscan_soc_k6_40ry_minus_r2scan_soc_k6_40ry_energy_ev" in validation
    ):
        validation["jscan_r2scan_shift_k4_to_k6_ev"] = (
            validation["jscan_soc_k6_40ry_minus_r2scan_soc_k6_40ry_energy_ev"]
            - validation["jscan_soc_k4_40ry_minus_r2scan_soc_k4_40ry_energy_ev"]
        )
    if (
        "jscan_soc_k4_40ry_minus_r2scan_soc_k4_40ry_energy_ev" in validation
        and "jscan_soc_k4_60ry_minus_r2scan_soc_k4_60ry_energy_ev" in validation
    ):
        validation["jscan_r2scan_shift_40ry_to_60ry_ev"] = (
            validation["jscan_soc_k4_60ry_minus_r2scan_soc_k4_60ry_energy_ev"]
            - validation["jscan_soc_k4_40ry_minus_r2scan_soc_k4_40ry_energy_ev"]
        )
    if (
        "jscan_soc_k4_60ry_minus_r2scan_soc_k4_60ry_energy_ev" in validation
        and "jscan_soc_k4_80ry_minus_r2scan_soc_k4_80ry_energy_ev" in validation
    ):
        validation["jscan_r2scan_shift_60ry_to_80ry_ev"] = (
            validation["jscan_soc_k4_80ry_minus_r2scan_soc_k4_80ry_energy_ev"]
            - validation["jscan_soc_k4_60ry_minus_r2scan_soc_k4_60ry_energy_ev"]
        )
    out["validation"] = validation
    out["patch_files"] = [
        "scripts/patches/abacus_3.11.0-beta15_nspin4_mgga.patch",
        "scripts/patches/abacus_3.11.0-beta15_pw_spinor_mgga.patch",
        "scripts/patches/abacus_3.11.0-beta15_pw_jscan.patch",
        "scripts/patches/abacus_3.11.0-beta15_lcao_jscan.patch",
        "scripts/patches/abacus_3.11.0-beta15_lcao_jscan_fs.patch",
        "scripts/patches/abacus_3.11.0-beta15_pw_jscan_fs.patch",
    ]
    out["notes"] = (
        "PW k-mesh convergence compares 4x4x1 and 6x6x1 at 40/160 Ry; cutoff convergence compares "
        "40/160, 60/240, and 80/320 Ry at 4x4x1. All calculations use nspin=4, lspinorb=1, gamma_only=0, "
        "mixing_tau=0, scf_thr=1e-5."
    )
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
