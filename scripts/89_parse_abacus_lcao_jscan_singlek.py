import json
import re
from pathlib import Path

ROOT = Path("data/abacus_mose2")
OUT = Path("data/89_abacus_lcao_jscan_singlek_validation.json")
CASES = [
    ("gamma0", "lcao_jscan_soc_k1_60ry_gamma0"),
    ("gamma1", "lcao_jscan_soc_k1_60ry_gamma1"),
]


def parse_force_block(lines):
    forces = {}
    for idx, line in enumerate(lines):
        if "#TOTAL-FORCE" in line:
            for sub in lines[idx + 1 : idx + 24]:
                parts = sub.split()
                if len(parts) >= 4 and parts[0] not in ("Atoms", "---"):
                    try:
                        forces[parts[0]] = [float(parts[-3]), float(parts[-2]), float(parts[-1])]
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
    text = (directory / "running_scf.log").read_text(encoding="utf-8")
    lines = text.splitlines()
    energy = None
    iterations = 0
    for line in lines:
        if "!FINAL_ETOT_IS" in line:
            energy = float(line.split()[1])
        if "#ELEC ITER#" in line:
            iterations = max(iterations, int(line.split()[-1]))
    nkstot = None
    m = re.search(r"nkstot\s*=\s*(\d+)", text)
    if m:
        nkstot = int(m.group(1))
    gamma_only_log = None
    if "gamma_only=false" in text:
        gamma_only_log = False
    elif "gamma_only=true" in text:
        gamma_only_log = True
    return {
        "energy_ev": energy,
        "scf_iterations": iterations,
        "converged": "#SCF IS CONVERGED#" in text,
        "nkstot": nkstot,
        "gamma_only_log": gamma_only_log,
        "forces_ev_ang": parse_force_block(lines),
        "stress_kbar": parse_stress_block(lines),
    }


def main():
    out = {
        "program": "ABACUS v3.11.0-beta15 with LCAO JSCAN force/stress/single-k patch",
        "system": "2H-MoSe2 monolayer, 8au orbitals, ecutwfc=60 Ry, nspin=4, lspinorb=1, JSCAN",
        "notes": "gamma_only=1 with nspin=4 LCAO is mapped by read_inp_estruc.cpp to gamma_only=0 and a 1x1x1 Gamma KPT file on the complex spinor path.",
        "cases": {},
    }
    for key, dirname in CASES:
        directory = ROOT / dirname
        log = directory / "running_scf.log"
        if not log.exists():
            out["cases"][key] = {"missing": str(log)}
            continue
        out["cases"][key] = parse_case(directory)
    cases = out["cases"]
    validation = {}
    if all(k in cases and "energy_ev" in cases[k] for k in ("gamma0", "gamma1")):
        validation["gamma1_minus_gamma0_energy_ev"] = cases["gamma1"]["energy_ev"] - cases["gamma0"]["energy_ev"]
        forces0 = cases["gamma0"]["forces_ev_ang"]
        forces1 = cases["gamma1"]["forces_ev_ang"]
        force_diffs = []
        for atom in sorted(set(forces0) & set(forces1)):
            for comp in range(3):
                force_diffs.append(abs(forces1[atom][comp] - forces0[atom][comp]))
        if force_diffs:
            validation["gamma1_gamma0_max_force_abs_diff_ev_ang"] = max(force_diffs)
        stress0 = cases["gamma0"]["stress_kbar"]
        stress1 = cases["gamma1"]["stress_kbar"]
        if stress0 and stress1:
            stress_diffs = [
                abs(stress1[i][j] - stress0[i][j]) for i in range(3) for j in range(3)
            ]
            validation["gamma1_gamma0_max_stress_abs_diff_kbar"] = max(stress_diffs)
    out["validation"] = validation
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(validation, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
