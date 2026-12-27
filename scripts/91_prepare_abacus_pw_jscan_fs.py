from pathlib import Path

ROOT = Path("data/abacus_mose2")
STRAIN = 0.004
DISP_DIRECT = 0.00025
CASES = {
    "r2scan": ("pw_r2scan_soc_k4_40ry_rerun", "MGGA_X_R2SCAN+MGGA_C_R2SCAN"),
    "jscan": ("pw_jscan_soc_k4_40ry", "JSCAN"),
}


def write_input(dst, suffix, functional, scf_thr):
    text = (ROOT / "pw_jscan_soc_k4_40ry" / "INPUT").read_text(encoding="utf-8")
    lines = []
    skip = {"cal_force", "cal_stress", "test_stress"}
    for line in text.splitlines():
        key = line.split()[0] if line.split() else ""
        if key in skip:
            continue
        if key == "suffix":
            line = f"suffix                  {suffix}"
        elif key == "dft_functional":
            line = f"dft_functional          {functional}"
        elif key == "scf_thr":
            line = f"scf_thr                 {scf_thr}"
        elif key == "scf_nmax":
            line = "scf_nmax                100"
        lines.append(line)
    lines.extend(["cal_force               1", "cal_stress              1", ""])
    (dst / "INPUT").write_text("\n".join(lines), encoding="utf-8")


def main():
    for tag, (src, functional) in CASES.items():
        base_stru = (ROOT / src / "STRU").read_text(encoding="utf-8").splitlines()
        for mode in ("zzp", "zzm", "zp", "zm"):
            name = f"pw_{tag}_soc_k4_40ry_fd_{mode}"
            dst = ROOT / name
            dst.mkdir(parents=True, exist_ok=True)
            (dst / "KPT").write_text("K_POINTS\n0\nGamma\n4 4 1 0 0 0\n", encoding="utf-8")
            write_input(dst, name, functional, "1e-9" if mode in ("zzp", "zzm") else "1e-8")
            stru = list(base_stru)
            if mode in ("zzp", "zzm"):
                sign = 1.0 if mode == "zzp" else -1.0
                block_start = stru.index("LATTICE_VECTORS")
                cz_index = block_start + 3
                parts = stru[cz_index].split()
                cz = float(parts[2]) * (1.0 + sign * STRAIN)
                stru[cz_index] = f"{parts[0]} {parts[1]} {cz:.10f}"
            else:
                sign = 1.0 if mode == "zp" else -1.0
                se_line_index = None
                for i, line in enumerate(stru):
                    if line.strip() == "Se":
                        se_line_index = i
                        break
                if se_line_index is None:
                    raise RuntimeError("Se block not found")
                atom_line = se_line_index + 3
                parts = stru[atom_line].split()
                z = float(parts[2]) + sign * DISP_DIRECT
                parts[2] = f"{z:.10f}"
                stru[atom_line] = " ".join(parts)
            (dst / "STRU").write_text("\n".join(stru) + "\n", encoding="utf-8")
            print(name)


if __name__ == "__main__":
    main()
