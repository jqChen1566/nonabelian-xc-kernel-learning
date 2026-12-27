import json
import runpy
import sys
import time
from pathlib import Path

from pyscf import gto

bench = runpy.run_path("scripts/35_pyscf_x2c_benchmark.py", run_name="bench35")

BASIS = bench["BASIS"]
UNIT = bench["UNIT"]
OUT = Path("data/77_multi_molecule_geometry_2c.json")

SYSTEMS = {
    "HBr_R2.8": {"molecule": "HBr", "atom": "H 0 0 0; Br 0 0 2.8", "bond_bohr": 2.8},
    "HBr_R3.0": {"molecule": "HBr", "atom": "H 0 0 0; Br 0 0 3.0", "bond_bohr": 3.0},
    "HI_R2.8": {"molecule": "HI", "atom": "H 0 0 0; I 0 0 2.8", "bond_bohr": 2.8},
    "HI_R3.0": {"molecule": "HI", "atom": "H 0 0 0; I 0 0 3.0", "bond_bohr": 3.0},
    "HI_R3.2": {"molecule": "HI", "atom": "H 0 0 0; I 0 0 3.2", "bond_bohr": 3.2},
    "FI_R3.6": {"molecule": "FI", "atom": "F 0 0 0; I 0 0 3.6", "bond_bohr": 3.6},
    "HAt_R3.0": {"molecule": "HAt", "atom": "H 0 0 0; At 0 0 3.0", "bond_bohr": 3.0},
    "HAt_R3.2": {"molecule": "HAt", "atom": "H 0 0 0; At 0 0 3.2", "bond_bohr": 3.2},
    "HAt_R3.4": {"molecule": "HAt", "atom": "H 0 0 0; At 0 0 3.4", "bond_bohr": 3.4},
}


def load_out():
    if OUT.exists():
        return json.loads(OUT.read_text(encoding="utf-8"))
    return {
        "program": "PySCF 2c X2C-GHF and X2C-GKS-LSDA static 8x8 response for HBr/HI/FI/HAt across bond lengths",
        "basis": BASIS,
        "unit": UNIT,
        "delta": bench["DELTA"],
        "conv_tol": bench["CONV_TOL"],
        "conv_tol_ghf_grad": bench["CONV_GRAD"],
        "conv_tol_lsda_grad": 1e-5,
        "systems": {},
    }


def run_system(out, name):
    spec = SYSTEMS[name]
    mol = gto.M(atom=spec["atom"], basis=BASIS, unit=UNIT, verbose=0)
    ops, labels = bench["make_perturbations"](mol)
    rec = {
        "molecule": spec["molecule"],
        "atom": spec["atom"],
        "bond_bohr": spec["bond_bohr"],
        "nao_spatial": mol.nao,
        "n_spin_orbitals": 2 * mol.nao,
        "nelectron": mol.nelectron,
        "perturbation_labels": labels,
        "methods": {},
    }
    chis = {}
    for method in ["x2c_ghf", "x2c_gks_lsda"]:
        mf, h0, base_mo, base_occ, tbase = bench["solve_base"](mol, method)
        t0 = time.time()
        if method == "x2c_ghf":
            chi, chi_raw, sym = bench["response_ghf_cphf"](mf, mol, ops)
        else:
            chi, chi_raw, sym = bench["response_from_basis"](mf, h0, base_mo, base_occ, ops)
        tauss = time.time() - t0
        chis[method] = chi
        rec["methods"][method] = {
            "converged": bool(mf.converged),
            "energy_ha": float(mf.e_tot),
            "base_time_s": float(tbase),
            "response_time_s": float(tauss),
            "symmetry_residual": sym,
            "response": chi.tolist(),
        }
        print(name, method, "E", mf.e_tot, "base", round(tbase, 2), "resp", round(tauss, 2),
              "sym", sym, flush=True)
    rec["metrics"] = bench["response_metrics"](chis["x2c_ghf"], chis["x2c_gks_lsda"])
    out["systems"][name] = rec
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("checkpoint saved", name, flush=True)


def main():
    names = sys.argv[1:] if len(sys.argv) > 1 else list(SYSTEMS)
    out = load_out()
    for name in names:
        if name not in SYSTEMS:
            raise ValueError(name)
        if name in out["systems"]:
            print("skip existing", name, flush=True)
            continue
        run_system(out, name)


if __name__ == "__main__":
    main()
