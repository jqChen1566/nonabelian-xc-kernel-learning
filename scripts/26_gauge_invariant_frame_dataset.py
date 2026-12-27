import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frame_core import (PAIRS, block_indices, canonicalize_full, frame_channels,
                        global_frame, invariant_target_and_orient, orientation_channels,
                        pack_complex_mats, relative_frames, rotation_blocks, site_blocks)
from ring4_core import I2, build_ring


def random_su2(rng):
    A = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.exp(-1j * np.angle(np.diag(R))))
    return Q / np.sqrt(np.linalg.det(Q))


def block_diag_sites(blocks):
    W = np.zeros((8, 8), dtype=complex)
    for s, U in enumerate(blocks):
        W[2 * s:2 * s + 2, 2 * s:2 * s + 2] = U
    return W


def frame_from_ori(H, K, YC):
    U = relative_frames(K)
    Khat = frame_channels(K, U)
    P, gap = global_frame(Khat)
    Khat_fin = np.zeros_like(Khat)
    for k, (p, q) in enumerate(PAIRS):
        Khat_fin[k] = P.conj().T @ Khat[k] @ P
    feats = pack_complex_mats(Khat_fin)
    Rblocks = rotation_blocks(U)
    YC4 = YC.reshape(6, 6, 2, 4, 4)
    Y_frame = np.zeros((6, 6, 32))
    for a in range(6):
        Rev_a, Rod_a = Rblocks[a]
        for b in range(6):
            Rev_b, Rod_b = Rblocks[b]
            E = Rev_a.T @ YC4[a, b, 0] @ Rev_b
            O = Rod_a.T @ YC4[a, b, 1] @ Rod_b
            Y_frame[a, b] = np.concatenate([E.ravel(), O.ravel()])
    Rev, Rod = rotation_blocks(np.array([P, P, P, P]))[0]
    Y_fin = np.zeros((6, 6, 32))
    for a in range(6):
        for b in range(6):
            E = Rev.T @ Y_frame[a, b, :16].reshape(4, 4) @ Rev
            O = Rod.T @ Y_frame[a, b, 16:].reshape(4, 4) @ Rod
            Y_fin[a, b] = np.concatenate([E.ravel(), O.ravel()])
    return feats, Y_frame, Y_fin, Khat_fin, P, gap


def main():
    z18 = np.load("data/18_tail_extra_dataset.npz", allow_pickle=True)
    z21 = np.load("data/21_orientation_features.npz", allow_pickle=True)
    meta = json.loads(Path("data/18_tail_extra_dataset.json").read_text(encoding="utf-8"))
    n = len(meta["configs"])
    H_all, K_all = z21["H"], z21["K"]
    YC_all = z18["YC"].reshape(n, 6, 6, 32)
    feats = np.zeros((n, 6, 12, 8))
    Y_frame_all = np.zeros((n, 6, 6, 32))
    Y_fin_all = np.zeros((n, 6, 6, 32))
    Khat_fin_all = np.zeros((n, 6, 12, 2, 2), dtype=complex)
    P_all = np.zeros((n, 2, 2), dtype=complex)
    gaps = []
    for cid in range(n):
        f, yf, yn, kf, P, gap = frame_from_ori(H_all[cid], K_all[cid], YC_all[cid])
        feats[cid], Y_frame_all[cid], Y_fin_all[cid] = f, yf, yn
        Khat_fin_all[cid], P_all[cid] = kf, P
        gaps.append(gap)
    print("frame data", feats.shape, Y_fin_all.shape, "gap1 min", min(gaps),
          "Khat offdiag max", np.abs(Khat_fin_all[:, :, :, 0, 1]).max())
    np.savez("data/26_gauge_invariant_frame_dataset.npz",
             features=feats, Y_final=Y_fin_all.reshape(n, 36, 32),
             Y_frame=Y_frame_all.reshape(n, 36, 32),
             Khat_final=Khat_fin_all, P=P_all, ref1_gap=np.array(gaps))
    # 规范副本检验
    rng = np.random.default_rng(20261231)
    tests = []
    for cid in [0, 5, 35, 113, 131, 185, 191, 195, 209]:
        c = meta["configs"][cid]
        onsite = None if all(v == 0.0 for v in c["onsite_vals"]) else [float(v) * I2 for v in c["onsite_vals"]]
        d = build_ring(lam=c["lam"], U=c["U"], onsite=onsite)
        chi, F, labels_i, pp_i, pairs_can = canonicalize_full(d)
        H, K = orientation_channels(site_blocks(pairs_can), d["h0"])
        W = block_diag_sites([random_su2(rng) for _ in range(4)])
        h0p = W @ d["h0"] @ W.conj().T
        dg = build_ring(h0=h0p, U=c["U"])
        chig, Fg, labels_g, pp_g, pairs_g = canonicalize_full(dg)
        Hg, Kg = orientation_channels(site_blocks(pairs_g), dg["h0"])
        orient_g, Yg, gap_g = invariant_target_and_orient(Hg, Kg, chig, labels_g, pp_g)
        orient_0 = feats[cid][..., [0, 1, 6, 7]].reshape(288)
        f_res = float(np.linalg.norm(orient_g - orient_0) / np.linalg.norm(orient_0))
        y_res = float(np.linalg.norm(Yg - Y_fin_all[cid]) / np.linalg.norm(Y_fin_all[cid]))
        tests.append({"cid": cid, "feature_rel": f_res, "target_rel": y_res, "gap1": gap_g})
        print("gauge cid", cid, "feature", f_res, "target", y_res)
    summary = {"n_configs": n, "feature_shape": list(feats.shape), "target_shape": list(Y_fin_all.shape),
               "gap1_min": float(min(gaps)), "khat_offdiag_max": float(np.abs(Khat_fin_all[:, :, :, 0, 1]).max()),
               "gauge_tests": tests,
               "max_feature_rel": max(t["feature_rel"] for t in tests),
               "max_target_rel": max(t["target_rel"] for t in tests)}
    Path("data/26_gauge_invariant_frame_dataset.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("max feature rel", summary["max_feature_rel"], "max target rel", summary["max_target_rel"])


if __name__ == "__main__":
    main()
