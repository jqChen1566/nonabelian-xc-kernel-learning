import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ring4_core import I2, build_ring


def scalar_onsite(vals):
    return [float(v) * I2 for v in vals]


CONFIGS = [
    {"name": "base", "lam": 0.3, "U": 2.0, "onsite": None},
    {"name": "lam02", "lam": 0.2, "U": 2.0, "onsite": None},
    {"name": "lam04", "lam": 0.4, "U": 2.0, "onsite": None},
    {"name": "U15", "lam": 0.3, "U": 1.5, "onsite": None},
    {"name": "U25", "lam": 0.3, "U": 2.5, "onsite": None},
    {"name": "alt03", "lam": 0.3, "U": 2.0, "onsite": scalar_onsite([0.3, -0.3, 0.3, -0.3])},
    {"name": "alt06", "lam": 0.3, "U": 2.0, "onsite": scalar_onsite([0.6, -0.6, 0.6, -0.6])},
    {"name": "single04", "lam": 0.3, "U": 2.0, "onsite": scalar_onsite([0.4, 0.0, 0.0, 0.0])},
    {"name": "dimer04", "lam": 0.3, "U": 2.0, "onsite": scalar_onsite([0.4, 0.4, -0.4, -0.4])},
    {"name": "combo_low", "lam": 0.2, "U": 1.5, "onsite": scalar_onsite([0.3, -0.3, 0.3, -0.3])},
    {"name": "combo_high", "lam": 0.4, "U": 2.5, "onsite": scalar_onsite([0.4, 0.0, 0.0, 0.0])},
]


def main():
    summary = []
    kernels = []
    for cfg in CONFIGS:
        d = build_ring(lam=cfg["lam"], U=cfg["U"], onsite=cfg["onsite"])
        F = d["f_xc_i"].real
        labels_i = [d["labels"][i] for i in d["inter_idx"]]
        parity_i = d["parity"][d["inter_idx"]]
        pp_i = [str(x) for x in d["pairpairs"][d["inter_idx"]]]
        normF = float(np.linalg.norm(F))
        even_norm = float(np.linalg.norm(F[np.ix_(np.where(parity_i == 1)[0], np.where(parity_i == 1)[0])]))
        odd_norm = float(np.linalg.norm(F[np.ix_(np.where(parity_i == -1)[0], np.where(parity_i == -1)[0])]))
        alpha = float(np.trace(F) / 48.0)
        scalar_res = float(np.linalg.norm(F - alpha * np.eye(48)) / normF)
        pp_norms = {}
        for pp in sorted(set(pp_i)):
            sel = [i for i, x in enumerate(pp_i) if x == pp]
            pp_norms[pp] = float(np.linalg.norm(F[np.ix_(sel, sel)]))
        chi_exact_i = d["chi_exact_i"].real
        chi_ks_i = d["chi_ks_i"].real
        rec = {
            "name": cfg["name"], "lam": cfg["lam"], "U": cfg["U"],
            "onsite": None if cfg["onsite"] is None else [float(np.real(x[0, 0])) for x in cfg["onsite"]],
            "occupancies": [float(x) for x in d["occ_pairs"]],
            "ground_energy": d["ground_energy"], "gap_to_third": d["gap_to_third"],
            "rank_exact_64": int(np.linalg.matrix_rank(d["chi_exact"].real, tol=1e-7)),
            "rank_ks_64": int(np.linalg.matrix_rank(d["chi_ks"].real, tol=1e-7)),
            "rank_exact_i": int(np.linalg.matrix_rank(chi_exact_i, tol=1e-7)),
            "rank_ks_i": int(np.linalg.matrix_rank(chi_ks_i, tol=1e-7)),
            "min_abs_exact_i_eig": float(np.min(np.abs(np.linalg.eigvalsh(chi_exact_i)))),
            "f_xc_norm": normF, "even_norm": even_norm, "odd_norm": odd_norm,
            "scalar_alpha": alpha, "scalar_residual": scalar_res, "pairpair_norms": pp_norms,
            "labels_inter": labels_i, "parity_inter": [int(x) for x in parity_i],
            "pairpairs_inter": pp_i,
        }
        summary.append(rec)
        kernels.append(F)
        print(cfg["name"], "occ", np.round(d["occ_pairs"], 5).tolist(),
              "ranks", rec["rank_exact_64"], rec["rank_ks_64"], rec["rank_exact_i"], rec["rank_ks_i"],
              "norm", round(normF, 3), "scalar", round(scalar_res, 3))
    Path("data").mkdir(exist_ok=True)
    Path("data/05_ring_kernel_dataset.json").write_text(
        json.dumps({"configs": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez("data/05_ring_kernel_dataset.npz", kernels=np.array(kernels))


if __name__ == "__main__":
    main()
