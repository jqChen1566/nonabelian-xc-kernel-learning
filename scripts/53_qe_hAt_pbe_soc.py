import json
import re
from pathlib import Path

pairs = {
    "scalar": ("data/qe_external/hAt_pbe_scalar.out", "data/qe_external/hAt_pbe_scalar.in"),
    "soc": ("data/qe_external/hAt_pbe_soc_small.out", "data/qe_external/hAt_pbe_soc_small.in"),
}
rec = {
    "program": "Quantum ESPRESSO 7.6 pw.x",
    "geometry": "H-At 3.2 bohr, cubic box 16 Angstrom, gamma point",
    "ecutwfc_ry": 40.0,
    "ecutrho_ry": 320.0,
    "pseudopotentials_scalar": ["H.pbe-kjpaw_psl.1.0.0.UPF", "At.pbe-dn-kjpaw_psl.1.0.0.UPF"],
    "pseudopotentials_soc": ["H.rel-pbe-kjpaw_psl.1.0.0.UPF", "At.rel-pbe-dn-kjpaw_psl.1.0.0.UPF"],
    "methods": {},
}
for key, (outpath, inpath) in pairs.items():
    text = Path(outpath).read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    energy = None
    homo = lumo = None
    for line in lines:
        if "!    total energy" in line:
            energy = float(line.split("=")[1].split()[0])
        if "highest occupied, lowest unoccupied level" in line:
            vals = [float(x) for x in re.findall(r"[-+]?\d+\.\d+", line)]
            homo, lumo = vals[-2], vals[-1]
    rec["methods"][key] = {
        "output": outpath, "input": inpath, "total_energy_ry": energy,
        "homo_ev": homo, "lumo_ev": lumo, "gap_ev": lumo - homo,
    }
rec["soc_shift_signed_ev"] = rec["methods"]["soc"]["gap_ev"] - rec["methods"]["scalar"]["gap_ev"]
rec["soc_shift_abs_ev"] = abs(rec["soc_shift_signed_ev"])
rec["pyscf_x2c_reference"] = {
    "pbe_scalar_gap_ev": 4.5702, "pbe_soc_gap_ev": 3.9141, "pbe_soc_shift_ev": -0.6562,
    "r2scan_scalar_gap_ev": 5.1677, "r2scan_soc_gap_ev": 4.4669, "r2scan_soc_shift_ev": -0.7007,
    "basis": "x2c-svpall, unit=Bohr, H-At 3.2 bohr",
}
Path("data/53_qe_hAt_pbe_soc.json").write_text(
    json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(rec, ensure_ascii=False, indent=2))
