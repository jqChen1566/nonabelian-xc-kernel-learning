import json
import runpy
from pathlib import Path

M68 = runpy.run_path("scripts/68_dirac_ao_projector_inputs.py")
STAGE = Path("work/dirac_stage/fock_large")


def main():
    manifest = {"basis": "x2c-SVPAll uncontracted", "cartesian": True, "unit": "Bohr",
                "operator": "large-component-only AO indicator: weight 1 on large spatial AO shells centered at atom A, zero on small shells",
                "fockmat_slot": {"0": 1, "z": 2, "y": 3, "x": 4}, "molecules": {}}
    for name, rec in M68["MOLECULES"].items():
        n, nz, groups = M68["read_basis_metadata"](rec["checkpoint"])
        assert nz == 4
        outdir = STAGE / name
        outdir.mkdir(parents=True, exist_ok=True)
        mol = {"checkpoint": rec["checkpoint"], "aobasis_dim": n, "nz": nz, "operators": {}}
        for site, z_site in rec["sites"]:
            w = M68["weights_for_site"](groups, z_site, "large_only")
            site_code = "H" if site == "H" else ("I" if site == "I" else "A")
            mol[f"{site}_weight_count"] = int(w.sum())
            for comp in M68["COMP"]:
                prefix = "C" if comp == "0" else "S"
                label = M68["make_label"](prefix, site_code, comp, rec["suffix"])
                slot = M68["SPIN_SLOT"][comp]
                path = outdir / label
                info = M68["write_fockmat"](path, n, nz, w, slot, f"{name} {site} {comp} large-only AO indicator")
                mol["operators"][f"{site}_{comp}"] = {"label": label, "component": comp, **info}
        manifest["molecules"][name] = mol
        print(name, {k: mol[k] for k in mol if k.endswith("weight_count")})
    Path("data/70_dirac_ao_projector_large_only_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
