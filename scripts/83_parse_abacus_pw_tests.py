import json
from pathlib import Path

ROOT = Path("data/abacus_mose2")
OUT = Path("data/82_abacus_pw_spinor_mgga_validation.json")


def read_energy(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if "!FINAL_ETOT_IS" in line:
            return float(line.split()[1])
    return None


def read_iter(path):
    count = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if "#ELEC ITER#" in line:
            count = max(count, int(line.split()[-1]))
    return count


def main():
    cases = {
        "r2scan_scalar_pw_k4_40ry": "pw_r2scan_scalar_k4_40ry",
        "r2scan_soc_pw_k4_40ry": "pw_r2scan_soc_test",
    }
    out = {
        "program": "ABACUS v3.11.0-beta15 with nspin=4 meta-GGA and PW spinor tau patches",
        "k_mesh": [4, 4, 1],
        "ecutwfc_ry": 40.0,
        "ecutrho_ry": 160.0,
        "cases": {},
        "patch_files": [
            "scripts/patches/abacus_3.11.0-beta15_nspin4_mgga.patch",
            "scripts/patches/abacus_3.11.0-beta15_pw_spinor_mgga.patch",
        ],
        "note": "Coarse-cutoff PW consistency check only; quantitative MoSe2 K-point results use the LCAO calculations in data/81.",
    }
    for key, dirname in cases.items():
        log = ROOT / dirname / "running_scf.log"
        out["cases"][key] = {
            "energy_ev": read_energy(log),
            "scf_iterations": read_iter(log),
        }
    out["validation"] = {
        "soc_minus_scalar_energy_ev": out["cases"]["r2scan_soc_pw_k4_40ry"]["energy_ev"]
        - out["cases"]["r2scan_scalar_pw_k4_40ry"]["energy_ev"]
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
