import json
import runpy
import time
from pathlib import Path

import numpy as np
from pyscf import dft, gto

ns = runpy.run_path("scripts/37_jscan_energy_potential.py", run_name="jscan_mod")
from importlib.machinery import SourceFileLoader
lc = SourceFileLoader("lc43", "scripts/43_jscan_linear_coupling.py").load_module()

mol = gto.M(atom="H 0 0 0; I 0 0 3.0", basis="x2c-svpall", unit="Bohr", verbose=0)
cache = ns["GridCache"](mol)
mf0 = dft.GKS(mol, xc="LDA,VWN").x2c1e()
mf0.conv_tol = 1e-8
mf0.kernel()
nocc = int(np.sum(mf0.mo_occ > 0))
ops, labels = lc.make_perturbations(mol)
B = ops[0]
delta = 1e-4
base_mf = ns["make_jscan_mf"](mol, cache, True, nocc)
base_mf.conv_tol = 1e-10
base_mf.conv_tol_grad = 1e-6
base_mf.mo_coeff = mf0.mo_coeff.copy()
base_mf.mo_occ = mf0.mo_occ.copy()
t0 = time.time()
base_mf.kernel()
print("base", base_mf.converged, base_mf.e_tot, "cycles", base_mf.cycles,
      "time", round(time.time() - t0, 2), flush=True)
h0 = base_mf.get_hcore().copy()
base_mo = base_mf.mo_coeff.copy()
base_occ = base_mf.mo_occ.copy()
vals = {}
for sign in [1.0, -1.0]:
    mf = ns["make_jscan_mf"](mol, cache, True, nocc)
    mf.conv_tol = 1e-10
    mf.conv_tol_grad = 1e-6
    mf.get_hcore = lambda *args, _h=h0, _B=B, _s=sign: _h + _s * delta * _B
    mf.mo_coeff = base_mo.copy()
    mf.mo_occ = base_occ.copy()
    t1 = time.time()
    mf.kernel()
    print("sign", sign, "conv", mf.converged, "cycles", mf.cycles, "time", round(time.time() - t1, 2),
          flush=True)
    dm = mf.make_rdm1()
    vals[sign] = np.array([np.trace(Bi @ dm).real for Bi in ops])
col_fd = (vals[1.0] - vals[-1.0]) / (2 * delta)
cphf = json.loads(Path("data/43_jscan_linear_coupling_HI.json").read_text(encoding="utf-8"))
col_cp = np.array(cphf["response_partial"])[:, 0]
print("tight FD", np.round(col_fd, 5))
print("CPHF", np.round(col_cp, 5))
print("diff", np.round(col_cp - col_fd, 5), "rel", np.linalg.norm(col_cp - col_fd) / np.linalg.norm(col_fd))
Path("data/44_validate_jscan_col0_tight.json").write_text(
    json.dumps({"col_fd_tight": col_fd.tolist(), "col_cphf": col_cp.tolist(),
                "base_cycles": int(base_mf.cycles), "base_time_s": time.time() - t0},
               ensure_ascii=False, indent=2), encoding="utf-8")
