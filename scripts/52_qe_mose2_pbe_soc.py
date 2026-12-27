import json
import re
from pathlib import Path

output_path = Path("data/qe_external/mose2_pbe_2h_k12.out")
text = output_path.read_text(encoding="utf-8", errors="replace")
lines = text.splitlines()

energy_ry = None
for line in lines:
    if "!    total energy" in line:
        energy_ry = float(line.split("=")[1].split()[0])

k_blocks = {}
for idx, line in enumerate(lines):
    if "bands (ev):" not in line or "k =" not in line:
        continue
    head = line.split("bands (ev):")[0]
    coords = [float(x) for x in re.findall(r"[-+]?\d+\.\d+", head)][:3]
    if len(coords) != 3:
        continue
    vals = []
    j = idx + 1
    while j < len(lines) and len(vals) < 32:
        for tok in lines[j].split():
            try:
                vals.append(float(tok))
            except ValueError:
                pass
        j += 1
        if "occupation numbers" in lines[j - 1]:
            break
    if vals:
        k_blocks[tuple(round(x, 4) for x in coords)] = vals

k_key = (0.3333, 0.5774, 0.0)
k_vals = k_blocks[k_key]
# nbnd=32; 26 electrons in noncollinear spinor calculation -> 26 occupied spinor bands
nocc = 26
homo = k_vals[nocc - 1]
next_valence = k_vals[nocc - 2]
lumo = k_vals[nocc]
gap = lumo - homo
split = homo - next_valence
homo_line = None
for line in lines:
    if "highest occupied, lowest unoccupied level" in line:
        homo_line = [float(x) for x in re.findall(r"[-+]?\d+\.\d+", line)]

out = {
    "program": "Quantum ESPRESSO 7.6 pw.x",
    "calculation": "scf, PBE, fully relativistic PAW, noncollinear spin-orbit",
    "input": "data/qe_external/mose2_pbe_2h_k12.in",
    "output": "data/qe_external/mose2_pbe_2h_k12.out",
    "structure": "2H-MoSe2 monolayer, a=3.288 Angstrom, c=20 Angstrom, z_Se=1.65 Angstrom",
    "k_mesh": [12, 12, 1],
    "ecutwfc_ry": 60.0,
    "ecutrho_ry": 480.0,
    "pseudopotentials": ["Mo.rel-pbe-spn-kjpaw_psl.1.0.0.UPF",
                         "Se.rel-pbe-n-kjpaw_psl.1.0.0.UPF"],
    "total_energy_ry": energy_ry,
    "k_point_tpiba": list(k_key),
    "k_bands_ev": k_vals,
    "n_occupied_spinor_bands": nocc,
    "k_valence_band_splitting_ev": split,
    "k_gap_ev": gap,
    "highest_occupied_lowest_unoccupied_qe_ev": homo_line,
    "reference_paper_r2scan": {"split_ev": 0.14, "gap_ev": 1.57},
    "reference_paper_jscan": {"split_ev": 0.20, "gap_ev": 1.53},
    "reference_experiment_split_ev": 0.18,
}
Path("data/52_qe_mose2_pbe_soc.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(out)
