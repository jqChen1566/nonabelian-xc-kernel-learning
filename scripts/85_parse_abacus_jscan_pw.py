import json
from pathlib import Path

ROOT = Path("data/abacus_mose2")
OUT = Path("data/85_abacus_pw_jscan_validation.json")
CASES = [
    ("r2scan_scalar", "pw_r2scan_scalar_k4_40ry"),
    ("r2scan_soc", "pw_r2scan_soc_k4_40ry_rerun"),
    ("r2scan_nspin4_nosoc", "pw_r2scan_nspin4_nosoc_k4_40ry"),
    ("jscan_nosoc", "pw_jscan_nosoc_k4_40ry"),
    ("jscan_soc", "pw_jscan_soc_k4_40ry"),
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
        "program": "ABACUS v3.11.0-beta15 with nspin=4 meta-GGA, PW spinor tau, and PW JSCAN patches",
        "system": "2H-MoSe2 monolayer, a=3.288 Angstrom, c=20 Angstrom, z_Se=1.65 Angstrom",
        "k_mesh": [4, 4, 1],
        "ecutwfc_ry": 40.0,
        "ecutrho_ry": 160.0,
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
    if "jscan_nosoc" in cases and "r2scan_scalar" in cases:
        validation["jscan_nosoc_minus_r2scan_scalar_energy_ev"] = (
            cases["jscan_nosoc"]["energy_ev"] - cases["r2scan_scalar"]["energy_ev"]
        )
    if "jscan_soc" in cases and "r2scan_soc" in cases:
        validation["jscan_soc_minus_r2scan_soc_energy_ev"] = (
            cases["jscan_soc"]["energy_ev"] - cases["r2scan_soc"]["energy_ev"]
        )
        validation["jscan_soc_minus_jscan_nosoc_energy_ev"] = (
            cases["jscan_soc"]["energy_ev"] - cases["jscan_nosoc"]["energy_ev"]
        )
        validation["r2scan_soc_minus_r2scan_scalar_energy_ev"] = (
            cases["r2scan_soc"]["energy_ev"] - cases["r2scan_scalar"]["energy_ev"]
        )
    if "r2scan_nspin4_nosoc" in cases and "r2scan_scalar" in cases:
        validation["r2scan_nspin4_nosoc_minus_scalar_energy_ev"] = (
            cases["r2scan_nspin4_nosoc"]["energy_ev"] - cases["r2scan_scalar"]["energy_ev"]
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
        "PW self-consistent checks use nspin=4, lspinorb=1, gamma_only=0, mixing_tau=0, scf_thr=1e-5. "
        "The corrected spin-current operator uses 1/(2i) in both terms and the nonmagnetic total-density "
        "approximation evaluates R2SCAN on total density and kinetic density with the J^2/(2n) correction. "
        "PW K-point gaps and valence splittings at 6x6x1 are reported separately in data/90 and "
        "scripts/90_parse_abacus_pw_kpoint_gap.py."
    )
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
