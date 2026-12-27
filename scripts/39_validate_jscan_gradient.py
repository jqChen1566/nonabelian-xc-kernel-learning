import runpy

import numpy as np
from pyscf import dft, gto

ns = runpy.run_path("scripts/37_jscan_energy_potential.py", run_name="jscan_mod")
np.random.seed(20261236)
mol = gto.M(atom="H 0 0 0; I 0 0 3.0", basis="x2c-svpall", unit="Bohr", verbose=0)
cache = ns["GridCache"](mol)
mf = dft.GKS(mol, xc="LDA,VWN").x2c1e()
mf.conv_tol = 1e-8
mf.kernel()
nocc = int(np.sum(mf.mo_occ > 0))
dm = mf.make_rdm1()
Cocc = ns["occupied_from_dm"](mf, dm, nocc)
deltaC = 1e-6 * (np.random.randn(*Cocc.shape) + 1j * np.random.randn(*Cocc.shape))
for jscan in [False, True]:
    e0, V, diag = ns["build_vxc"](cache, Cocc, jscan=jscan)
    ep, _, _ = ns["build_vxc"](cache, Cocc + deltaC, jscan=jscan)
    em, _, _ = ns["build_vxc"](cache, Cocc - deltaC, jscan=jscan)
    dnum = (ep - em) / 2.0
    dana = 2.0 * np.real(np.sum(np.conj(deltaC) * (V @ Cocc)))
    print("jscan", jscan, "E0", e0, "dE_num", dnum, "dE_ana", dana,
          "rel diff", abs(dnum - dana) / max(abs(dana), 1e-14), diag)
