from pathlib import Path

MOLECULES = {
    "HI": {"title": "HI 4c x2c-SVPall uncontracted local FC response", "electrons": 54,
           "atoms": [("H", "H", 1), ("I", "I", 2)]},
    "HAt": {"title": "HAt 4c x2c-SVPall uncontracted local FC response", "electrons": 86,
            "atoms": [("H", "H", 1), ("At", "At", 2)]},
}
COMPONENTS = [("0", "DIAGONAL"), ("x", "XSIGMA"), ("y", "YSIGMA"), ("z", "ZSIGMA")]
PROJECTION_TYPES = {
    "0": ("DIAGONAL", "BETA"),
    "x": ("XSIGMA", "XBETASIG"),
    "y": ("YSIGMA", "YBETASIG"),
    "z": ("ZSIGMA", "ZBETASIG"),
}


def fc_label(atom_name, idx):
    if len(atom_name) == 1:
        name = atom_name + "  "
    elif len(atom_name) == 2:
        name = atom_name + " "
    else:
        name = atom_name
    label = "FC " + name + f"{idx:02d}"
    if len(label) != 8:
        raise RuntimeError(f"bad FC label length: {label}")
    return label


def operator_block(kind, site_name, atom_name, atom_idx, comp, optype):
    prop = f"{site_name}_{comp}"
    label = fc_label(atom_name, atom_idx)
    return [
        f".{kind} OPERATOR",
        f" '{prop}'",
        f" {optype}",
        f" '{label}'",
    ]


def make_input(name, rec, projection=False):
    lines = [
        "**DIRAC",
        ".TITLE",
        rec["title"] + (" LL projection" if projection else ""),
        ".WAVE FUNCTION",
        ".PROPERTIES",
        "**MOLECULE",
        ".SYMMETRY",
        "CINFV",
        "**WAVE FUNCTION",
        ".SCF",
        "*SCF",
        ".CLOSED SHELL",
        f" {rec['electrons']}",
        ".MAXITR",
        " 80",
        "**PROPERTIES",
        "*LINEAR RESPONSE",
        ".THRESH",
        " 1.0D-6",
    ]
    for kind in ["A", "B"]:
        for site_name, atom_name, atom_idx in rec["atoms"]:
            if projection:
                for comp, (plus_type, minus_type) in PROJECTION_TYPES.items():
                    for suffix, optype in [("p", plus_type), ("m", minus_type)]:
                        prop = f"{site_name}_{comp}_{suffix}"
                        label = fc_label(atom_name, atom_idx)
                        lines.extend([
                            f".{kind} OPERATOR",
                            f" '{prop}'",
                            f" {optype}",
                            f" '{label}'",
                        ])
            else:
                for comp, optype in COMPONENTS:
                    lines.extend(operator_block(kind, site_name, atom_name, atom_idx, comp, optype))
    lines.append("*END OF INPUT")
    tag = "llproj" if projection else "fc"
    path = Path("data/dirac_external") / f"{name}_4c_local_{tag}.inp"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", path, "lines", len(lines))


def main():
    for name, rec in MOLECULES.items():
        make_input(name, rec, projection=False)
        make_input(name, rec, projection=True)


if __name__ == "__main__":
    main()
