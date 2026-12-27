import json
from pathlib import Path

import numpy as np

CHANNELS = ("0", "x", "z")
PAIRS = ((0, 0), (0, 1), (1, 1))
IDX = {"0": (0, 4), "x": (1, 5), "z": (3, 7)}
UNIQ = [(c, a, b, IDX[c][a], IDX[c][b]) for c in CHANNELS for (a, b) in PAIRS]
NA_IDX = [1, 2, 5, 6]
H_IDX = [0, 1, 2, 3]
HEAVY_IDX = [4, 5, 6, 7]


def vec_sym(M):
    Ms = 0.5 * (M + M.T)
    return np.array([Ms[i, j] for _, _, _, i, j in UNIQ])


def mat_sym(v):
    M = np.zeros((8, 8))
    for k, (c, a, b, i, j) in enumerate(UNIQ):
        M[i, j] = v[k]
        M[j, i] = v[k]
        if c == "x":
            ii = 2 if a == 0 else 6
            jj = 2 if b == 0 else 6
            M[ii, jj] = v[k]
            M[jj, ii] = v[k]
    return M


def inv_vec(v):
    out = np.zeros(9)
    for k in range(3):
        a, b, c = v[3 * k:3 * k + 3]
        det = a * c - b * b
        out[3 * k] = c / det
        out[3 * k + 1] = -b / det
        out[3 * k + 2] = a / det
    return out


def rel_err(A, B):
    return float(np.linalg.norm(A - B) / max(float(np.linalg.norm(B)), 1e-300))


def max_abs(A, B):
    return float(np.max(np.abs(A - B)))


def metrics(ref_raw, pred_vals):
    ref = 0.5 * (ref_raw + ref_raw.T)
    pred = mat_sym(pred_vals)
    out = {
        "rel_response_error": rel_err(pred, ref),
        "max_abs_diff": max_abs(pred, ref),
        "H_site_block_rel": rel_err(pred[np.ix_(H_IDX, H_IDX)], ref[np.ix_(H_IDX, H_IDX)]),
        "heavy_site_block_rel": rel_err(pred[np.ix_(HEAVY_IDX, HEAVY_IDX)], ref[np.ix_(HEAVY_IDX, HEAVY_IDX)]),
        "na_transverse_block_rel": rel_err(pred[np.ix_(NA_IDX, NA_IDX)], ref[np.ix_(NA_IDX, NA_IDX)]),
        "charge_spin_cross_max": float(max(
            np.max(np.abs(pred[np.ix_([0, 4], [1, 2, 3, 5, 6, 7])])),
            np.max(np.abs(pred[np.ix_([1, 2, 3, 5, 6, 7], [0, 4])])),
        )),
        "x_minus_y_max": float(np.max(np.abs(pred[np.ix_([1, 5], [1, 5])] - pred[np.ix_([2, 6], [2, 6])]))),
        "asymmetry_rel": float(np.linalg.norm(pred - pred.T) / max(float(np.linalg.norm(pred)), 1e-300)),
    }
    return out


def sym_residual_raw(M):
    return {
        "raw_asymmetry_rel": float(np.linalg.norm(M - M.T) / max(float(np.linalg.norm(M)), 1e-300)),
        "raw_charge_spin_cross_max": float(max(
            np.max(np.abs(M[np.ix_([0, 4], [1, 2, 3, 5, 6, 7])])),
            np.max(np.abs(M[np.ix_([1, 2, 3, 5, 6, 7], [0, 4])])),
        )),
        "raw_x_minus_y_max": float(np.max(np.abs(M[np.ix_([1, 5], [1, 5])] - M[np.ix_([2, 6], [2, 6])]))),
    }


def fit_scaling(base_vals, ref_vals, mask=None):
    if mask is None:
        mask = np.ones(9)
    w = np.zeros(9)
    for k in range(9):
        if mask[k]:
            denom = float(np.dot(base_vals[k:k + 1], base_vals[k:k + 1]))
            w[k] = float(np.dot(base_vals[k:k + 1], ref_vals[k:k + 1]) / denom)
    return {"kind": "component_scaling", "weights": w.tolist(), "mask": mask.tolist()}


def apply_scaling(model, base_vals):
    return np.array(model["weights"]) * base_vals


def fit_scaling_global(base_vals, ref_vals):
    a = float(np.dot(base_vals, ref_vals) / np.dot(base_vals, base_vals))
    return {"kind": "global_scaling", "weight": a}


def apply_scaling_global(model, base_vals):
    return model["weight"] * base_vals


def fit_scaling_channel(base_vals, ref_vals):
    w = {}
    for k, c in enumerate(CHANNELS):
        sl = slice(3 * k, 3 * k + 3)
        w[c] = float(np.dot(base_vals[sl], ref_vals[sl]) / np.dot(base_vals[sl], base_vals[sl]))
    return {"kind": "channel_scaling", "weights": w}


def apply_scaling_channel(model, base_vals):
    out = np.zeros(9)
    for k, c in enumerate(CHANNELS):
        out[3 * k:3 * k + 3] = model["weights"][c] * base_vals[3 * k:3 * k + 3]
    return out


def fit_additive(base_vals, ref_vals):
    return {"kind": "additive_response", "delta": (ref_vals - base_vals).tolist()}


def apply_additive(model, base_vals):
    return base_vals + np.array(model["delta"])


def fit_kernel_delta(base_vals, ref_vals, mask=None):
    if mask is None:
        mask = np.ones(9)
    delta = (inv_vec(ref_vals) - inv_vec(base_vals)) * mask
    return {"kind": "dyson_kernel_delta", "delta_f": delta.tolist(), "mask": mask.tolist()}


def apply_kernel_delta(model, base_vals):
    delta = np.array(model["delta_f"])
    return inv_vec(inv_vec(base_vals) + delta)


def fit_models(base_vals, ref_vals):
    masks = {
        "kernel_delta_9": np.ones(9),
        "kernel_delta_no_cross_site_6": np.tile([1.0, 0.0, 1.0], 3),
        "kernel_delta_charge_only_3": np.array([1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=float),
        "kernel_delta_spin_only_6": np.array([0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=float),
    }
    models = {}
    for name, mask in masks.items():
        models[name] = fit_kernel_delta(base_vals, ref_vals, mask)
    models["response_scaling_9"] = fit_scaling(base_vals, ref_vals)
    models["response_additive_9"] = fit_additive(base_vals, ref_vals)
    models["response_scaling_global_1"] = fit_scaling_global(base_vals, ref_vals)
    models["response_scaling_channel_3"] = fit_scaling_channel(base_vals, ref_vals)
    return models


def apply_model(name, model, base_vals):
    if name.startswith("kernel_delta"):
        return apply_kernel_delta(model, base_vals)
    if name == "response_scaling_9":
        return apply_scaling(model, base_vals)
    if name == "response_additive_9":
        return apply_additive(model, base_vals)
    if name == "response_scaling_global_1":
        return apply_scaling_global(model, base_vals)
    if name == "response_scaling_channel_3":
        return apply_scaling_channel(model, base_vals)
    raise ValueError(name)


def main():
    d35 = json.loads(Path("data/35_pyscf_x2c_benchmark.json").read_text(encoding="utf-8"))
    d46 = {n: json.loads(Path(f"data/46_jscan_analytic_response_{n}.json").read_text(encoding="utf-8")) for n in ("HI", "HAt")}
    d74 = json.loads(Path("data/74_compare_4c_2c_ao_projector_orth.json").read_text(encoding="utf-8"))
    d66 = json.loads(Path("data/66_compare_4c_2c_local_nucpot.json").read_text(encoding="utf-8"))
    names = ("HI", "HAt")
    out = {
        "program": "symmetry-constrained learned non-Abelian response/kernel correction on HI/HAt 2c and 4c benchmarks",
        "symmetry_basis": {
            "components": [f"{c}_{a}{b}" for c, a, b, _, _ in UNIQ],
            "description": "channel 0,x,z (x=y) times site pairs (HH,H-heavy,heavy-heavy); charge-spin cross and forbidden components fixed to zero by construction",
            "dimension": 9,
        },
        "datasets": {},
    }

    G2 = {n: np.array(d35["molecules"][n]["methods"]["x2c_ghf"]["response"]) for n in names}
    B2 = {
        "JSCAN": {n: np.array(d46[n]["response"]) for n in names},
        "LSDA": {n: np.array(d35["molecules"][n]["methods"]["x2c_gks_lsda"]["response"]) for n in names},
    }
    ds2 = {"reference": "data/35_pyscf_x2c_benchmark.json x2c_ghf", "baselines": {}, "molecules": {}}
    for n in names:
        ds2["molecules"][n] = {
            "labels": d35["molecules"][n]["perturbation_labels"],
            "ghf_matrix": G2[n].tolist(),
            "symmetry_residual_ghf": sym_residual_raw(G2[n]),
            "baselines": {bn: B2[bn][n].tolist() for bn in B2},
        }
    for bn in ("JSCAN", "LSDA"):
        base_rec = {"single_molecule_baseline": {}, "leave_one_molecule_out": {}}
        for n in names:
            base_rec["single_molecule_baseline"][n] = metrics(G2[n], vec_sym(B2[bn][n]))
        for tr, te in (("HI", "HAt"), ("HAt", "HI")):
            models = fit_models(vec_sym(B2[bn][tr]), vec_sym(G2[tr]))
            rec = {"train": tr, "test": te, "models": {}}
            for mname, model in models.items():
                pred = apply_model(mname, model, vec_sym(B2[bn][te]))
                rec["models"][mname] = {
                    "metrics": metrics(G2[te], pred),
                    "model": model if not mname.startswith("kernel_delta") else {"kind": model["kind"], "mask": model["mask"], "delta_f": model["delta_f"]},
                }
            base_rec["leave_one_molecule_out"][f"{tr}->{te}"] = rec
        ds2["baselines"][bn] = base_rec
    out["datasets"]["two_component_jscan_lsda_to_ghf"] = ds2

    ds4 = {
        "reference": "data/74_compare_4c_2c_ao_projector_orth.json dirac_matrix (4c DIRAC orthonormalized AO projector)",
        "baseline": "data/74_compare_4c_2c_ao_projector_orth.json pyscf_2c_matrix (2c X2C-GHF)",
        "molecules": {},
        "leave_one_molecule_out": {},
        "transfer_and_boundary": {},
    }
    G4 = {n: np.array(d74["molecules"][n]["dirac_matrix"]) for n in names}
    B4 = {n: np.array(d74["molecules"][n]["pyscf_2c_matrix"]) for n in names}
    for n in names:
        ds4["molecules"][n] = {
            "baseline_metrics": metrics(G4[n], vec_sym(B4[n])),
            "dirac_matrix": G4[n].tolist(),
            "pyscf_2c_matrix": B4[n].tolist(),
            "symmetry_residual_dirac": sym_residual_raw(G4[n]),
            "symmetry_residual_2c": sym_residual_raw(B4[n]),
        }
    for tr, te in (("HI", "HAt"), ("HAt", "HI")):
        base_vals_tr = vec_sym(B4[tr])
        ref_vals_tr = vec_sym(G4[tr])
        base_vals_te = vec_sym(B4[te])
        models = {
            "response_scaling_9": fit_scaling(base_vals_tr, ref_vals_tr),
            "response_scaling_global_1": fit_scaling_global(base_vals_tr, ref_vals_tr),
            "response_scaling_channel_3": fit_scaling_channel(base_vals_tr, ref_vals_tr),
            "response_additive_9": fit_additive(base_vals_tr, ref_vals_tr),
        }
        rec = {"train": tr, "test": te, "models": {}}
        for mname, model in models.items():
            pred = apply_model(mname, model, base_vals_te)
            rec["models"][mname] = {"metrics": metrics(G4[te], pred), "model": model}
        ds4["leave_one_molecule_out"][f"{tr}->{te}"] = rec
        # kernel delta boundary: baseline charge block is singular to machine precision
        det_charge = np.linalg.det(mat_sym(base_vals_te)[np.ix_([0, 4], [0, 4])])
        rec["kernel_delta_boundary"] = {
            "baseline_charge_block_det": float(det_charge),
            "note": "charge response block is rank-deficient for the isotropic orthonormalized projector, so Dyson inverse kernel delta is ill-defined; response scaling is used instead",
        }
    # transfer boundary: orth-trained scaling applied to local 1/r
    for tr, te in (("HI", "HAt"), ("HAt", "HI")):
        r_rec = {}
        model = fit_scaling(vec_sym(B4[tr]), vec_sym(G4[tr]))
        for fam, Gfdict, Bfdict in (("orth", G4, B4), ("nucpot", {n: np.array(d66["molecules"][n]["dirac_matrix"]) for n in names}, {n: np.array(d66["molecules"][n]["pyscf_2c_matrix"]) for n in names})):
            rec = {"baseline_metrics": metrics(Gfdict[te], vec_sym(Bfdict[te]))}
            pred_transfer = apply_scaling(model, vec_sym(Bfdict[te]))
            rec["orth_model_transfer_metrics"] = metrics(Gfdict[te], pred_transfer)
            m_own = fit_scaling(vec_sym(Bfdict[tr]), vec_sym(Gfdict[tr]))
            pred_own = apply_scaling(m_own, vec_sym(Bfdict[te]))
            rec["own_family_loso_metrics"] = metrics(Gfdict[te], pred_own)
            r_rec[f"{fam}_{te}"] = rec
        ds4["transfer_and_boundary"][f"orth_train_{tr}_test_{te}"] = r_rec
    out["datasets"]["four_component_x2c_lift_orth"] = ds4

    Path("data/75_learned_heavy_response_model.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for bn in ("JSCAN", "LSDA"):
        print("=== 2c baseline", bn)
        for n in names:
            print(" baseline", n, round(out["datasets"]["two_component_jscan_lsda_to_ghf"]["baselines"][bn]["single_molecule_baseline"][n]["rel_response_error"], 6))
        for key, rec in out["datasets"]["two_component_jscan_lsda_to_ghf"]["baselines"][bn]["leave_one_molecule_out"].items():
            print(" ", key)
            for mname, mrec in rec["models"].items():
                mt = mrec["metrics"]
                print("   ", mname, "rel", round(mt["rel_response_error"], 6), "max", round(mt["max_abs_diff"], 4), "NA", round(mt["na_transverse_block_rel"], 6))
    print("=== 4c orth baseline / learned")
    for n in names:
        print(" baseline", n, out["datasets"]["four_component_x2c_lift_orth"]["molecules"][n]["baseline_metrics"])
    for key, rec in out["datasets"]["four_component_x2c_lift_orth"]["leave_one_molecule_out"].items():
        print(" ", key)
        for mname, mrec in rec["models"].items():
            mt = mrec["metrics"]
            print("   ", mname, "rel", round(mt["rel_response_error"], 6), "max", round(mt["max_abs_diff"], 4), "NA", round(mt["na_transverse_block_rel"], 6))
    print("=== transfer boundary")
    for k, rec in out["datasets"]["four_component_x2c_lift_orth"]["transfer_and_boundary"].items():
        print(k, {kk: (round(vv["baseline_metrics"]["rel_response_error"], 4), round(vv["orth_model_transfer_metrics"]["rel_response_error"], 4), round(vv["own_family_loso_metrics"]["rel_response_error"], 4)) for kk, vv in rec.items()})


if __name__ == "__main__":
    main()
