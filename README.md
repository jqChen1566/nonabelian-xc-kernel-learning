# Public code and data release

Repository: https://github.com/jqChen1566/nonabelian-xc-kernel-learning

Companion release for the manuscript *Structure-preserving local learning of non-Abelian exchange-correlation response kernels in relativistic spinor density-functional theory* (Jianqi Chen and Juan Li).

This package contains the computational/analysis scripts, processed numerical datasets, raw external-program inputs/outputs, and the ABACUS source patches needed to reproduce the numerical results and tables of the paper.

## Directory layout

- `scripts/` — Python computational/analysis scripts, parser scripts for external-program outputs, and the six incremental ABACUS source patches in `scripts/patches/`.
- `data/` — processed numerical datasets (`*.json`, `*.npz`), parsed benchmark summaries, and external-program input/output directories:
  - `data/abacus_mose2/` — ABACUS LCAO/PW inputs, logs, and eigenvalue files for 2H-MoSe2 and H2 validation runs.
  - `data/dirac_external/` — DIRAC 4c inputs/outputs, X2C picture-change matrices, and AO-projector response data.
  - `data/qe_external/` — Quantum ESPRESSO 7.6 inputs/outputs for 2H-MoSe2 and HAt.

## Environment

The scripts were developed with Python 3 and require NumPy, SciPy, scikit-learn, and h5py. Electronic-structure calculations used PySCF 2.15.1 (with libxc second derivatives), DIRAC 22.0, Quantum ESPRESSO 7.6, and ABACUS v3.11.0-beta15 with the six patches listed below. Individual JSON files in `data/` record the numerical settings used for each production run.

## Reproducing the results

Run scripts from the release root so that the relative `scripts/...` and `data/...` paths resolve. Representative commands:

```bash
# Minimal Kramers models and constrained four-site ring prototype
python scripts/01_two_site_kramers_kernel_audit.py
python scripts/02_ring4_kramers_kernel_audit.py
python scripts/03_constrained_kernel_learning.py

# Multi-configuration gauge-invariant-frame learning
python scripts/33_extra_training_frame_models.py

# Heavy-element 2c/4c analysis and multi-molecule learning
python scripts/75_learned_heavy_response_model.py
python scripts/78_multi_molecule_geometry_learning.py
python scripts/79_jscan_analytic_response_multi.py
```

Scripts that prepare DIRAC FOCKMAT files write to local staging directories under `work/dirac_stage/`; create these directories or adjust the `STAGE` variable as needed. The optional external-validation files expected under `data/external_validation/` are not required for the main calculations.

## ABACUS patches

The patches in `scripts/patches/` are incremental and are applied in the following order on the ABACUS v3.11.0-beta15 source tree:

1. `abacus_3.11.0-beta15_nspin4_mgga.patch`
2. `abacus_3.11.0-beta15_pw_spinor_mgga.patch`
3. `abacus_3.11.0-beta15_pw_jscan.patch`
4. `abacus_3.11.0-beta15_lcao_jscan.patch`
5. `abacus_3.11.0-beta15_lcao_jscan_fs.patch`
6. `abacus_3.11.0-beta15_pw_jscan_fs.patch`

Apply each with `patch -p1 < scripts/patches/<patch-file>` from the ABACUS source root.

## Data and code notes

- Numerical JSON files retain full precision; the manuscript reports rounded values while tables and SI retain the detailed values.
- Local machine paths, usernames, e-mail addresses, and internal identifiers in the release have been replaced by neutral relative paths/placeholders. The scientific content and numerical values are unchanged.
- `scripts/setup_qe_libxc.sh` is an environment-parameterized helper for building Quantum ESPRESSO 7.6 against libxc 7.0.0; set `QE_SOURCE`, `TOOLCHAIN_PREFIX`, and `LIBXC_ROOT` before running it.

## License and citation

The release is distributed under the MIT License (see `LICENSE`). When using the code or data, please cite the associated manuscript by Jianqi Chen and Juan Li.
