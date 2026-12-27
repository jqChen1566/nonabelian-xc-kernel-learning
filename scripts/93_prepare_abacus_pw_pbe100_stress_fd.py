from pathlib import Path

ROOT = Path("data/abacus_mose2")
SRC = ROOT / "pw_pbe_scalar_k4_100ry_fs"
STRAIN = 0.002


def main():
    base_stru = (SRC / "STRU").read_text(encoding="utf-8").splitlines()
    for mode in ("zzp", "zzm"):
        name = f"pw_pbe_scalar_k4_100ry_fd_{mode}"
        dst = ROOT / name
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "KPT").write_text("K_POINTS\n0\nGamma\n4 4 1 0 0 0\n", encoding="utf-8")
        stru = list(base_stru)
        sign = 1.0 if mode == "zzp" else -1.0
        block_start = stru.index("LATTICE_VECTORS")
        cz_index = block_start + 3
        parts = stru[cz_index].split()
        cz = float(parts[2]) * (1.0 + sign * STRAIN)
        stru[cz_index] = f"{parts[0]} {parts[1]} {cz:.10f}"
        (dst / "STRU").write_text("\n".join(stru) + "\n", encoding="utf-8")
        lines = []
        for line in (SRC / "INPUT").read_text(encoding="utf-8").splitlines():
            key = line.split()[0] if line.split() else ""
            if key in ("cal_force", "cal_stress", "test_stress"):
                continue
            if key == "suffix":
                line = f"suffix                  {name}"
            elif key == "scf_thr":
                line = "scf_thr                 1e-8"
            elif key == "scf_nmax":
                line = "scf_nmax                100"
            lines.append(line)
        lines.extend(["cal_force               0", "cal_stress              0", ""])
        (dst / "INPUT").write_text("\n".join(lines), encoding="utf-8")
        print(name)


if __name__ == "__main__":
    main()
