from pathlib import Path

MOLECULES = {
    "HI": {"title": "HI 4c x2c-SVPall uncontracted local 1/r potentials", "electrons": 54,
           "atoms": [("H", "H", "POT.E H "), ("I", "I", "POT.E I ")]},
    "HAt": {"title": "HAt 4c x2c-SVPall uncontracted local 1/r potentials", "electrons": 86,
            "atoms": [("H", "H", "POT.E H "), ("At", "At", "POT.E At")]},
}
COMPONENTS = [("0", "DIAGONAL"), ("x", "XSIGMA"), ("y", "YSIGMA"), ("z", "ZSIGMA")]


def make_nosym_mol(name):
    src = Path(f"data/dirac_external/{name}_x2c_svpall_uncontracted.mol")
    lines = src.read_text(encoding="utf-8").splitlines()
    if len(lines[3]) != 20:
        raise RuntimeError(f"unexpected card4 length in {src}")
    lines[3] = "C" + "   2" + "   " + "0          " + "A"
    out = Path(f"data/dirac_external/{name}_x2c_svpall_uncontracted_nosym.mol")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", out)


def make_input(name, rec):
    lines = [
        "**DIRAC",
        ".TITLE",
        rec["title"],
        ".WAVE FUNCTION",
        ".PROPERTIES",
        "**MOLECULE",
        "*SYMMETRY",
        ".NOSYM",
        "**WAVE FUNCTION",
        ".SCF",
        "*SCF",
        ".CLOSED SHELL",
        f" {rec['electrons']}",
        ".MAXITR",
        " 80",
        ".EVCCNV",
        " 1.0D-6 1.0D-5",
        "**PROPERTIES",
        "*LINEAR RESPONSE",
        ".THRESH",
        " 1.0D-5",
    ]
    for kind in ["A", "B"]:
        for site_name, atom_name, label in rec["atoms"]:
            for comp, optype in COMPONENTS:
                prop = f"{site_name}_{comp}"
                lines.extend([
                    f".{kind} OPERATOR",
                    f" '{prop}'",
                    f" {optype}",
                    f" '{label}'",
                ])
    lines.append("*END OF INPUT")
    path = Path(f"data/dirac_external/{name}_4c_local_nucpot.inp")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", path, "lines", len(lines))


def main():
    for name, rec in MOLECULES.items():
        make_nosym_mol(name)
        make_input(name, rec)


if __name__ == "__main__":
    main()
