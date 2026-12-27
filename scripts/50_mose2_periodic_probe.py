import json
from pathlib import Path

import numpy as np
from pyscf.pbc import dft as pdft, gto as pgto

A_ANG = 3.288
Z_ANG = 1.65
VAC_ANG = 20.0


def make_cell(mesh=None, basis="x2c-svpall"):
    cell = pgto.Cell()
    cell.atom = [
        ["Mo", [0.0, 0.0, 0.0]],
        ["Se", [0.0, A_ANG * np.sqrt(3) / 3.0, Z_ANG]],
        ["Se", [0.0, A_ANG * np.sqrt(3) / 3.0, -Z_ANG]],
    ]
    cell.a = [[A_ANG, 0.0, 0.0],
              [-A_ANG / 2.0, A_ANG * np.sqrt(3) / 2.0, 0.0],
              [0.0, 0.0, VAC_ANG]]
    cell.basis = basis
    cell.unit = "Angstrom"
    cell.verbose = 0
    if mesh is not None:
        cell.mesh = mesh
    cell.build()
    return cell


def main():
    cell = make_cell()
    mesh = [int(x) for x in cell.mesh]
    ngrid = int(np.prod(mesh))
    rec = {
        "purpose": "2c X2C periodic MoSe2 monolayer feasibility probe",
        "structure": {
            "a_ang": A_ANG, "z_ang": Z_ANG, "vacuum_ang": VAC_ANG,
            "lattice": np.asarray(cell.a).tolist(),
            "atoms_ang": [[cell.atom_symbol(i), cell.atom_coords(unit="Angstrom")[i].tolist()]
                          for i in range(cell.natm)],
        },
        "basis": cell.basis,
        "nao_spatial": int(cell.nao),
        "n_spin_orbitals": int(2 * cell.nao),
        "nelectron": int(cell.nelectron),
        "rcut_bohr": float(cell.rcut),
        "default_mesh": mesh,
        "default_uniform_grid_points": ngrid,
        "uniform_grid_bytes_f64_per_component": int(ngrid * 8),
        "kgks_has_x2c1e": bool(hasattr(pdft.KGKS, "x2c1e")),
    }
    print(json.dumps(rec, ensure_ascii=False, indent=2)[:3000], flush=True)
    # test that a coarse uniform mesh can be instantiated without allocating the default grid
    coarse = make_cell(mesh=[48, 48, 48])
    from pyscf.pbc.dft import gen_grid
    grids = gen_grid.UniformGrids(coarse)
    grids.build()
    rec["coarse_mesh_48"] = {"ngrid": int(len(grids.weights)),
                             "weights_sum": float(np.sum(grids.weights)),
                             "coords_min": grids.coords.min(axis=0).tolist(),
                             "coords_max": grids.coords.max(axis=0).tolist()}
    print("coarse grid", rec["coarse_mesh_48"], flush=True)
    Path("data/50_mose2_periodic_probe.json").write_text(
        json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved data/50_mose2_periodic_probe.json")


if __name__ == "__main__":
    main()
