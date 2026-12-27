import json
import re
from pathlib import Path

out_path = Path("data/dirac_external/HAt_4c_hf_HAt.out")
text = out_path.read_text(encoding="utf-8", errors="replace")
lines = text.splitlines()
total_energy = None
electronic_energy = None
homo = lumo = None
for line in lines:
    if "Electronic energy" in line and ":" in line:
        electronic_energy = float(line.split(":")[1].split()[0])
    if "Total energy" in line and ":" in line:
        try:
            total_energy = float(line.split(":")[1].split()[0])
        except ValueError:
            pass
    m = re.search(r"E\(LUMO\)\s*:\s*([-\d.]+)\s*au", line)
    if m:
        lumo = float(m.group(1))
# fall back to iteration line if summary values not found
if homo is None or lumo is None:
    for line in reversed(lines):
        m = re.search(r"E_HOMO\.\.\.E_LUMO.*:\s*\d+\s*([-\d.]+)\s+\d+\s*([-\d.]+)", line)
        if m:
            homo, lumo = float(m.group(1)), float(m.group(2))
            break
# correct homo parsing: line "- E(HOMO) : -0.3264" means E(HOMO)=-0.3264; regex currently multiplies -1 incorrectly
for line in lines:
    m = re.search(r"E\(HOMO\)\s*:\s*([-\d.]+)\s*au", line)
    if m:
        homo = float(m.group(1))
gap = lumo - homo if (homo is not None and lumo is not None) else None
out = {
    "program": "DIRAC (4-component Dirac-Coulomb Hartree-Fock)",
    "input": "data/dirac_external/HAt_4c_hf.inp",
    "molecule": "data/dirac_external/HAt.mol",
    "output": "data/dirac_external/HAt_4c_hf_HAt.out",
    "geometry": "HAt.mol 1.69302 Angstrom = 3.199344 bohr; PySCF 2c reference 3.2 bohr (linear, CINFV)",
    "basis": "dyall.ae2z, all-electron, large component; small component generated internally",
    "electrons_orbitals_line": next((l.strip() for l in lines if "Closed shell SCF calculation" in l), None),
    "electronic_energy_ha": electronic_energy,
    "total_energy_ha": total_energy,
    "homo_ha": homo,
    "lumo_ha": lumo,
    "gap_ha": gap,
    "gap_ev": gap * 27.211386245988 if gap is not None else None,
    "pyscf_x2c_ghf_reference": {
        "basis": "x2c-svpall",
        "energy_ha": -22854.835649554734,
        "homo_ha": -0.3192797960762538,
        "lumo_ha": 0.10691247376403655,
        "gap_ha": 0.42619226984029035,
        "gap_ev": 11.597282469678483,
    },
    "note": "DIRAC 4c HF all-electron gap 11.16 eV vs PySCF 2c X2C-GHF 11.60 eV; basis and Hamiltonian differ; single-point reference only, 4c response kernel not computed",
}
Path("data/54_dirac_hAt_4c_hf.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=2))
