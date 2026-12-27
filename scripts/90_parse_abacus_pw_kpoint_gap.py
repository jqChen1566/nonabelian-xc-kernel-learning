import json
import re
from pathlib import Path

ROOT = Path("data/abacus_mose2")
OUT = Path("data/90_abacus_pw_kpoint_gap_validation.json")
K_TARGET = (1.0 / 3.0, 1.0 / 3.0, 0.0)
CASES = [
    ("pw_r2scan_soc_k6_40ry", "PW R2SCAN SOC 6x6x1 40/160 Ry", "pw"),
    ("pw_jscan_soc_k6_40ry", "PW JSCAN SOC 6x6x1 40/160 Ry", "pw"),
    ("r2scan_soc_lcao", "LCAO R2SCAN SOC 6x6x1 100 Ry 8au", "lcao"),
    ("lcao_jscan_soc_k6_100ry", "LCAO JSCAN SOC 6x6x1 100 Ry 8au", "lcao"),
]


def parse_kpoints(path):
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 5 and parts[0].isdigit():
            result[int(parts[0])] = [float(parts[1]), float(parts[2]), float(parts[3])]
    return result


def find_k_index(kpoints):
    matches = []
    for idx, coords in kpoints.items():
        if all(abs(coords[i] - K_TARGET[i]) < 1.0e-4 for i in range(3)):
            matches.append(idx)
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one K-point match, got {matches}")
    return matches[0]


def parse_eig(path):
    kdata = {}
    cur = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if "k-point=" in line:
            m = re.search(r"k-point=(\d+)/", line)
            cur = int(m.group(1))
            kdata[cur] = []
        elif cur is not None and line.strip() and line.strip()[0].isdigit():
            parts = line.split()
            if len(parts) >= 3:
                kdata[cur].append((int(parts[0]), float(parts[1]), float(parts[2])))
    return kdata


def parse_energy(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if "!FINAL_ETOT_IS" in line:
            return float(line.split()[1])
    return None


def main():
    out = {
        "program": "ABACUS v3.11.0-beta15 with PW/LCAO JSCAN and PW mGGA stress patches",
        "system": "2H-MoSe2 monolayer, a=3.288 Angstrom, c=20 Angstrom, z_Se=1.65 Angstrom",
        "k_point_direct": list(K_TARGET),
        "electron_count": 46,
        "cases": {},
    }
    for dirname, label, basis in CASES:
        d = ROOT / dirname
        kpoints = parse_kpoints(d / "KPT.info")
        k_index = find_k_index(kpoints)
        eig = parse_eig(d / "eig_occ.txt")
        bands = eig[k_index]
        occupied = [row for row in bands if row[2] > 1.0e-6]
        nocc = len(occupied)
        if nocc != 46:
            raise RuntimeError(f"{dirname}: expected 46 occupied bands, got {nocc}")
        energies = [row[1] for row in bands]
        record = {
            "label": label,
            "basis": basis,
            "k_index": k_index,
            "k_direct": kpoints[k_index],
            "n_occupied": nocc,
            "total_energy_ev": parse_energy(d / "running_scf.log"),
            "k_homo_ev": energies[nocc - 1],
            "k_lumo_ev": energies[nocc],
            "k_gap_ev": energies[nocc] - energies[nocc - 1],
            "k_valence_splitting_ev": energies[nocc - 1] - energies[nocc - 2],
        }
        out["cases"][dirname] = record
        print(dirname, record)

    c = out["cases"]
    out["validation"] = {
        "pw_jscan_minus_r2scan_gap_ev": c["pw_jscan_soc_k6_40ry"]["k_gap_ev"] - c["pw_r2scan_soc_k6_40ry"]["k_gap_ev"],
        "pw_jscan_minus_r2scan_splitting_ev": c["pw_jscan_soc_k6_40ry"]["k_valence_splitting_ev"]
        - c["pw_r2scan_soc_k6_40ry"]["k_valence_splitting_ev"],
        "pw_minus_lcao_r2scan_gap_ev": c["pw_r2scan_soc_k6_40ry"]["k_gap_ev"] - c["r2scan_soc_lcao"]["k_gap_ev"],
        "pw_minus_lcao_r2scan_splitting_ev": c["pw_r2scan_soc_k6_40ry"]["k_valence_splitting_ev"]
        - c["r2scan_soc_lcao"]["k_valence_splitting_ev"],
        "pw_minus_lcao_jscan_gap_ev": c["pw_jscan_soc_k6_40ry"]["k_gap_ev"]
        - c["lcao_jscan_soc_k6_100ry"]["k_gap_ev"],
        "pw_minus_lcao_jscan_splitting_ev": c["pw_jscan_soc_k6_40ry"]["k_valence_splitting_ev"]
        - c["lcao_jscan_soc_k6_100ry"]["k_valence_splitting_ev"],
        "lcao_jscan_minus_r2scan_gap_ev": c["lcao_jscan_soc_k6_100ry"]["k_gap_ev"]
        - c["r2scan_soc_lcao"]["k_gap_ev"],
        "lcao_jscan_minus_r2scan_splitting_ev": c["lcao_jscan_soc_k6_100ry"]["k_valence_splitting_ev"]
        - c["r2scan_soc_lcao"]["k_valence_splitting_ev"],
    }
    out["patch_files"] = [
        "scripts/patches/abacus_3.11.0-beta15_nspin4_mgga.patch",
        "scripts/patches/abacus_3.11.0-beta15_pw_spinor_mgga.patch",
        "scripts/patches/abacus_3.11.0-beta15_pw_jscan.patch",
        "scripts/patches/abacus_3.11.0-beta15_lcao_jscan.patch",
        "scripts/patches/abacus_3.11.0-beta15_lcao_jscan_fs.patch",
        "scripts/patches/abacus_3.11.0-beta15_pw_jscan_fs.patch",
    ]
    out["notes"] = (
        "K-point path is direct (1/3, 1/3, 0) in the 6x6x1 Gamma-centered mesh. All cases use "
        "nspin=4, lspinorb=1 and spinor bands with one electron per occupied band. PW cases use "
        "the 40/160 Ry cutoff with the corrected 1/(2i) spin-current operator; LCAO cases use "
        "8au orbitals at 100 Ry."
    )
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
