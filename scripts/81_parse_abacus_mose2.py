import json
import re
from pathlib import Path

ROOT = Path("data/abacus_mose2")
OUT = Path("data/81_abacus_mose2_r2scan_soc.json")
CASES = [
    ("pbe_scalar_lcao", "PBE scalar", 23, False, 15),
    ("pbe_soc_lcao", "PBE SOC", 46, True, 15),
    ("r2scan_scalar_lcao", "R2SCAN scalar", 23, False, 15),
    ("r2scan_nspin4_nosoc_lcao", "R2SCAN nspin4 no SOC", 46, True, 15),
    ("r2scan_soc_lcao", "R2SCAN SOC 8au", 46, True, 15),
    ("r2scan_soc_lcao_10au", "R2SCAN SOC 10au", 46, True, 15),
    ("r2scan_soc_lcao_k12", "R2SCAN SOC 8au k12", 46, True, 53),
]


def parse_eig(path):
    kdata = {}
    cur = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if "k-point=" in line:
            m = re.search(r"k-point=(\d+)/(\d+)", line)
            cur = int(m.group(1))
            kdata[cur] = []
        elif cur is not None and line.strip() and line.strip()[0].isdigit():
            p = line.split()
            if len(p) >= 3:
                kdata[cur].append((int(p[0]), float(p[1]), float(p[2])))
    return kdata


def parse_energy(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if "!FINAL_ETOT_IS" in line:
            return float(line.split()[1])
    return None


def main():
    out = {
        "program": "ABACUS v3.11.0-beta15 with local nspin=4 meta-GGA patch",
        "system": "2H-MoSe2 monolayer, a=3.288 Angstrom, c=20 Angstrom, z_Se=1.65 Angstrom",
        "structure": "3 atoms, 46 valence electrons (PseudoDojo fully relativistic ONCV Mo.upf/Se.upf)",
        "k_mesh": [6, 6, 1],
        "k_target_direct": [0.3333333333, 0.3333333333, 0.0],
        "ecutwfc_ry": 100.0,
        "cases": {},
    }
    for dirname, label, nocc, has_soc, k_target in CASES:
        d = ROOT / dirname
        eig = parse_eig(d / "eig_occ.txt")
        energies = [v for _, v, _ in eig[k_target]]
        gap = energies[nocc] - energies[nocc - 1]
        split = energies[nocc - 1] - energies[nocc - 2] if has_soc else 0.0
        rec = {
            "label": label,
            "energy_ev": parse_energy(d / "running_scf.log"),
            "n_occupied": nocc,
            "k_gap_ev": gap,
            "k_valence_splitting_ev": split,
            "k_homo_ev": energies[nocc - 1],
            "k_lumo_ev": energies[nocc],
        }
        out["cases"][dirname] = rec
        print(dirname, rec)
    out["validation"] = {
        "pbe_soc_abacus_vs_qe": {
            "abacus_lcao_pbe_soc_k_gap_ev": out["cases"]["pbe_soc_lcao"]["k_gap_ev"],
            "qe_pbe_soc_k_gap_ev": 1.4005,
            "abacus_lcao_pbe_soc_k_split_ev": out["cases"]["pbe_soc_lcao"]["k_valence_splitting_ev"],
            "qe_pbe_soc_k_split_ev": 0.1868,
        },
        "r2scan_nspin4_nosoc_vs_scalar_energy_diff_ev": abs(
            out["cases"]["r2scan_scalar_lcao"]["energy_ev"]
            - out["cases"]["r2scan_nspin4_nosoc_lcao"]["energy_ev"]
        ),
        "r2scan_scalar_vs_nspin4_nosoc_gap_diff_ev": abs(
            out["cases"]["r2scan_scalar_lcao"]["k_gap_ev"]
            - out["cases"]["r2scan_nspin4_nosoc_lcao"]["k_gap_ev"]
        ),
        "pbe_scalar_to_soc_gap_reduction_ev": out["cases"]["pbe_scalar_lcao"]["k_gap_ev"]
        - out["cases"]["pbe_soc_lcao"]["k_gap_ev"],
        "r2scan_scalar_to_soc_gap_reduction_ev": out["cases"]["r2scan_scalar_lcao"]["k_gap_ev"]
        - out["cases"]["r2scan_soc_lcao"]["k_gap_ev"],
        "r2scan_8au_to_10au_gap_shift_ev": out["cases"]["r2scan_soc_lcao_10au"]["k_gap_ev"]
        - out["cases"]["r2scan_soc_lcao"]["k_gap_ev"],
        "r2scan_8au_to_10au_split_shift_ev": out["cases"]["r2scan_soc_lcao_10au"]["k_valence_splitting_ev"]
        - out["cases"]["r2scan_soc_lcao"]["k_valence_splitting_ev"],
    }
    out["patch"] = "scripts/patches/abacus_3.11.0-beta15_nspin4_mgga.patch"
    out["notes"] = (
        "nspin=4 nonmagnetic SOC meta-GGA is evaluated as unpolarized R2SCAN on total charge density "
        "and total kinetic energy density; rows 1-3 of v and vofk are zero. "
        "The patch reproduces nspin=1 R2SCAN exactly when SOC is disabled."
    )
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
