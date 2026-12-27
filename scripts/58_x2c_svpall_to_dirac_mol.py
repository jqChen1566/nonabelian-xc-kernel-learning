import basis_set_exchange as bse
import json
from pathlib import Path

BOHR_TO_ANG = 0.529177210903
LABELS = ["S", "P", "D", "F", "G", "H"]
MOLECULES = {
    "HI": {"atoms": [("H", 1, 0.0), ("I", 53, 3.0 * BOHR_TO_ANG)]},
    "HAt": {"atoms": [("H", 1, 0.0), ("At", 85, 3.2 * BOHR_TO_ANG)]},
}


def fetch_shells(z, uncontract):
    data = bse.get_basis(
        "x2c-SVPall",
        elements=[str(z)],
        uncontract_general=uncontract,
        uncontract_segmented=uncontract,
    )
    shells = data["elements"][str(z)]["electron_shells"]
    by_l = {}
    for sh in shells:
        ang = sh["angular_momentum"]
        if len(ang) != 1:
            raise RuntimeError(f"multi-l shell not supported for Z={z}: {ang}")
        by_l.setdefault(int(ang[0]), []).append(sh)
    return by_l


def combined_block(z, by_l, l, uncontract):
    exps = []
    rows = []
    for sh in by_l.get(l, []):
        sh_exp = [float(x) for x in sh["exponents"]]
        offset = len(exps)
        exps.extend(sh_exp)
        for crow in sh["coefficients"]:
            coeffs = [float(x) for x in crow]
            if len(coeffs) != len(sh_exp):
                raise RuntimeError("coefficient/exponent length mismatch")
            rows.append((offset, coeffs))
    nprim = len(exps)
    ncont = 0 if uncontract else len(rows)
    full_rows = []
    if not uncontract:
        for offset, coeffs in rows:
            row = [0.0] * nprim
            row[offset:offset + len(coeffs)] = coeffs
            full_rows.append(row)
    lines = [f"$ {LABELS[l]}-TYPE FUNCTIONS", f"F{nprim:4d}{ncont:5d}{0:5d}"]
    if uncontract:
        for exp in exps:
            lines.append(f"{exp:20.10f}")
    else:
        for ip, exp in enumerate(exps):
            values = [full_rows[ic][ip] for ic in range(ncont)]
            fields = f"{exp:20.10f}" + "".join(f"{v:20.10f}" for v in values[:3])
            lines.append(fields)
            start = 3
            while start < ncont:
                chunk = values[start:start + 3]
                lines.append(" " * 20 + "".join(f"{v:20.10f}" for v in chunk))
                start += 3
        for line in lines:
            if len(line) > 80:
                raise RuntimeError(f"line exceeds 80 chars: {len(line)}")
    return lines, {"nprim": nprim, "ncont": nprim if uncontract else ncont}


def write_molecule(name, rec, uncontract):
    tag = "uncontracted" if uncontract else "contracted"
    lines = ["INTGRL", f"{name} 4c x2c-SVPall {tag}", "", "C   2              A"]
    info = {}
    for sym, z, zang in rec["atoms"]:
        by_l = fetch_shells(z, uncontract)
        nl = max(by_l) + 1
        lines.append(f"{f'{z}.':>10s}    1")
        lines.append(f"{sym:<2s}    0.0000000000        0.0000000000        {zang:12.10f}")
        lines.append("LARGE EXPLICIT" + f"{nl:5d}" + "".join("    1" for _ in range(nl)))
        elem = {}
        for l in range(nl):
            block, binfo = combined_block(z, by_l, l, uncontract)
            lines.extend(block)
            elem[LABELS[l]] = binfo
        info[sym] = {"Z": z, "lmax": nl - 1, "shells": elem}
    lines.append("FINISH")
    path = Path("data/dirac_external") / f"{name}_x2c_svpall_{tag}.mol"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if max(len(x) for x in lines) > 80:
        raise RuntimeError(f"{path} has lines longer than 80 chars")
    print(name, tag, path, "lines", len(lines), "maxlen", max(len(x) for x in lines))
    return info


def main():
    out = {"basis": "x2c-SVPall", "format": "DIRAC explicit large basis", "molecules": {}}
    for name, rec in MOLECULES.items():
        out["molecules"][name] = {
            "contracted": write_molecule(name, rec, False),
            "uncontracted": write_molecule(name, rec, True),
        }
    out["note"] = (
        "DIRAC decontracts only the small component by default; contracted large x2c-SVPall "
        "with automatically decontracted small component gave spurious collapsed SCF for At. "
        "Use the uncontracted explicit basis (large and small uncontracted) for 4c Dirac-Coulomb."
    )
    Path("data/58_x2c_svpall_dirac_conversion.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
