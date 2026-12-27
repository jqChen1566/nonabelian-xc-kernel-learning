import json
import re
from pathlib import Path

OUT_FILES = {
    "HI": Path("data/dirac_external/HI_4c_pol_uncont_HI_x2c_svpall_uncontracted.out"),
    "HAt": Path("data/dirac_external/HAt_4c_pol_uncont_HAt_x2c_svpall_uncontracted.out"),
}
INVALID_FILES = {
    "HI": Path("data/dirac_external/HI_4c_pol_contracted_invalid.out"),
    "HAt": Path("data/dirac_external/HAt_4c_pol_contracted_invalid.out"),
}
DATA_2C_UNCONT = json.loads(
    Path("data/59_2c_x2c_ghf_svpall_uncontracted_polarizability.json").read_text(encoding="utf-8")
)
DATA_2C_CONT = json.loads(
    Path("data/55_2c_x2c_ghf_polarizability.json").read_text(encoding="utf-8")
)


def parse_dirac(path):
    text = path.read_text(encoding="utf-8", errors="replace")
    vals = {}
    total_energy = None
    for line in text.splitlines():
        if "Total energy" in line and ":" in line:
            parts = line.split(":")[1].split()
            if parts:
                try:
                    total_energy = float(parts[0])
                except ValueError:
                    pass
        m = re.match(r"\s*@\s+(xx|yy|zz|average)\s+([-\d.]+)\s+a\.u\.", line)
        if m and m.group(1) not in vals:
            vals[m.group(1)] = float(m.group(2))
    return {
        "output": str(path),
        "total_energy_ha": total_energy,
        "polarizability_au": {k: vals.get(k) for k in ["xx", "yy", "zz", "average"]},
    }


def main():
    out = {
        "program": "DIRAC 4c Dirac-Coulomb HF vs PySCF 2c X2C-GHF, x2c-SVPall",
        "basis": "x2c-SVPall",
        "unit": "Bohr",
        "molecules": {},
    }
    for name in ["HI", "HAt"]:
        rec4 = parse_dirac(OUT_FILES[name])
        rec2u = DATA_2C_UNCONT["molecules"][name]
        p2u = {
            "xx": rec2u["polarizability_xx_au"],
            "zz": rec2u["polarizability_zz_au"],
            "average": rec2u["polarizability_isotropic_au"],
        }
        p4u = rec4["polarizability_au"]
        rel_u = {
            k: (p2u[k] - p4u[k]) / p4u[k] for k in ["xx", "zz", "average"]
        }
        rec2c = DATA_2C_CONT["molecules"][name]
        p2c = {
            "xx": rec2c["polarizability_xx_au"],
            "zz": rec2c["polarizability_zz_au"],
            "average": rec2c["polarizability_isotropic_au"],
        }
        invalid = parse_dirac(INVALID_FILES[name])
        invalid["note"] = (
            "Contracted large x2c-SVPAll with DIRAC default decontracted small component; "
            "explicit S contraction of At/HI produced spurious deep SCF states. Not a valid 4c reference."
        )
        out["molecules"][name] = {
            "dirac_4c_uncontracted": rec4,
            "pyscf_2c_uncontracted": {
                "nao_spatial": rec2u["nao_spatial"],
                "n_spin_orbitals": rec2u["n_spin_orbitals"],
                "energy_ha": rec2u["energy_ha"],
                "polarizability_au": p2u,
                "base_time_s": rec2u["base_time_s"],
                "response_time_s": rec2u["response_time_s"],
            },
            "pyscf_2c_uncontracted_vs_dirac_4c_uncontracted_rel_diff": rel_u,
            "pyscf_2c_contracted": {
                "energy_ha": rec2c["energy_ha"],
                "polarizability_au": p2c,
            },
            "dirac_4c_contracted_invalid": invalid,
        }
    Path("data/60_compare_4c_2c_svpall_polarizability.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
