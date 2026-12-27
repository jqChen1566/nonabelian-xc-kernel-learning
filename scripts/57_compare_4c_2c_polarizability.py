import json
import re
from pathlib import Path

files = {
    "HI": Path("data/dirac_external/HI_4c_pol_HI.out"),
    "HAt": Path("data/dirac_external/HAt_4c_pol_HAt.out"),
}
res = {"program": "DIRAC 4c Dirac-Coulomb HF linear response (.POLARIZABILITY)",
       "basis": "dyall.ae2z", "unit": "a.u.", "molecules": {}}
pyscf_x2c = json.loads(Path("data/55_2c_x2c_ghf_polarizability.json").read_text(encoding="utf-8"))
pyscf_dyall = json.loads(Path("data/56_2c_x2c_ghf_dyall_polarizability.json").read_text(encoding="utf-8"))
for name, path in files.items():
    text = path.read_text(encoding="utf-8", errors="replace")
    vals = {}
    total_energy = None
    for line in text.splitlines():
        if "Total energy" in line and ":" in line:
            try:
                total_energy = float(line.split(":")[1].split()[0])
            except ValueError:
                pass
        m = re.match(r"\s*@\s+(xx|yy|zz|average)\s+([-\d.]+)\s+a\.u\.", line)
        if m and m.group(1) not in vals:
            vals[m.group(1)] = float(m.group(2))
    rec = {"output": str(path), "total_energy_ha": total_energy,
           "polarizability_4c_au": {k: vals.get(k) for k in ["xx", "yy", "zz", "average"]}}
    p2 = pyscf_x2c["molecules"][name]
    rec["pyscf_2c_x2c_svpall_au"] = {
        "xx": p2["polarizability_xx_au"], "zz": p2["polarizability_zz_au"],
        "average": p2["polarizability_isotropic_au"]}
    rec["pyscf_2c_x2c_svpall_vs_4c_rel_diff"] = {
        "xx": (p2["polarizability_xx_au"] - vals["xx"]) / vals["xx"],
        "zz": (p2["polarizability_zz_au"] - vals["zz"]) / vals["zz"],
        "average": (p2["polarizability_isotropic_au"] - vals["average"]) / vals["average"]}
    if name in pyscf_dyall["molecules"]:
        pd = pyscf_dyall["molecules"][name]
        rec["pyscf_2c_x2c_dyall_au"] = {
            "xx": pd["polarizability_xx_au"], "zz": pd["polarizability_zz_au"],
            "average": pd["polarizability_isotropic_au"]}
        rec["pyscf_2c_x2c_dyall_vs_4c_rel_diff"] = {
            "xx": (pd["polarizability_xx_au"] - vals["xx"]) / vals["xx"],
            "zz": (pd["polarizability_zz_au"] - vals["zz"]) / vals["zz"],
            "average": (pd["polarizability_isotropic_au"] - vals["average"]) / vals["average"]}
    else:
        rec["pyscf_2c_x2c_dyall_au"] = None
        rec["pyscf_2c_x2c_dyall_vs_4c_rel_diff"] = None
    res["molecules"][name] = rec
Path("data/57_compare_4c_2c_polarizability.json").write_text(
    json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=2))
