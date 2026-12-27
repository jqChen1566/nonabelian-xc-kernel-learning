import json
import runpy
from pathlib import Path

import numpy as np

m75 = runpy.run_path("scripts/75_learned_heavy_response_model.py", run_name="m75")
vec_sym = m75["vec_sym"]
inv_vec = m75["inv_vec"]
metrics = m75["metrics"]

PAIRS = ((0, 0), (0, 1), (1, 1))
CHANNELS = ("0", "x", "z")


def fit_mean_kernel_delta(train_deltas):
    return {"kind": "kernel_delta_mean", "delta_f": np.mean(train_deltas, axis=0).tolist()}


def apply_kernel_delta_vec(model, base_vals):
    delta = np.array(model["delta_f"])
    return inv_vec(inv_vec(base_vals) + delta)


def fit_channel_kernel_delta(train_deltas, train_bases=None):
    mean = np.mean(train_deltas, axis=0)
    out = np.zeros(9)
    for k in range(3):
        out[3 * k:3 * k + 3] = np.mean(mean[3 * k:3 * k + 3])
    return {"kind": "kernel_delta_channel", "delta_f": out.tolist()}


def fit_global_kernel_delta(train_deltas):
    return {"kind": "kernel_delta_global", "delta_f": [float(np.mean(np.mean(train_deltas, axis=0)))] * 9}


def fit_affine_kernel_delta(train_inv, train_deltas):
    coef = []
    for k in range(9):
        X = np.column_stack([np.ones(len(train_inv)), train_inv[:, k]])
        beta, _, _, _ = np.linalg.lstsq(X, train_deltas[:, k], rcond=None)
        coef.append(beta.tolist())
    return {"kind": "kernel_delta_affine", "coef": coef}


def apply_affine_kernel_delta(model, base_vals):
    base_inv = inv_vec(base_vals)
    delta = np.array([a + b * base_inv[k] for k, (a, b) in enumerate(model["coef"])])
    return inv_vec(base_inv + delta)


def fit_scaling_9(train_bases, train_refs):
    w = np.zeros(9)
    for k in range(9):
        w[k] = float(np.dot(train_bases[:, k], train_refs[:, k]) / np.dot(train_bases[:, k], train_bases[:, k]))
    return {"kind": "response_scaling_9", "weights": w.tolist()}


def apply_scaling_9(model, base_vals):
    return np.array(model["weights"]) * base_vals


def fit_scaling_channel_3(train_bases, train_refs):
    w = {}
    for k, c in enumerate(CHANNELS):
        sl = slice(3 * k, 3 * k + 3)
        b = train_bases[:, sl].reshape(-1)
        r = train_refs[:, sl].reshape(-1)
        w[c] = float(np.dot(b, r) / np.dot(b, b))
    return {"kind": "response_scaling_channel_3", "weights": w}


def apply_scaling_channel_3(model, base_vals):
    out = np.zeros(9)
    for k, c in enumerate(CHANNELS):
        out[3 * k:3 * k + 3] = model["weights"][c] * base_vals[3 * k:3 * k + 3]
    return out


def fit_scaling_global_1(train_bases, train_refs):
    b = train_bases.reshape(-1)
    r = train_refs.reshape(-1)
    return {"kind": "response_scaling_global_1", "weight": float(np.dot(b, r) / np.dot(b, b))}


def apply_scaling_global_1(model, base_vals):
    return model["weight"] * base_vals


def fit_additive_mean(train_bases, train_refs):
    return {"kind": "response_additive_mean", "delta": np.mean(train_refs - train_bases, axis=0).tolist()}


def apply_additive_mean(model, base_vals):
    return base_vals + np.array(model["delta"])


def fit_all_models(train_bases, train_refs):
    train_inv = np.array([inv_vec(v) for v in train_bases])
    train_deltas = np.array([inv_vec(r) - inv_vec(b) for b, r in zip(train_bases, train_refs)])
    return {
        "kernel_delta_mean_9": fit_mean_kernel_delta(train_deltas),
        "kernel_delta_affine_9": fit_affine_kernel_delta(train_inv, train_deltas),
        "kernel_delta_channel_3": fit_channel_kernel_delta(train_deltas),
        "kernel_delta_global_1": fit_global_kernel_delta(train_deltas),
        "response_scaling_9": fit_scaling_9(train_bases, train_refs),
        "response_scaling_channel_3": fit_scaling_channel_3(train_bases, train_refs),
        "response_scaling_global_1": fit_scaling_global_1(train_bases, train_refs),
        "response_additive_mean_9": fit_additive_mean(train_bases, train_refs),
    }


def apply_model(name, model, base_vals):
    if name.startswith("kernel_delta_mean"):
        return apply_kernel_delta_vec(model, base_vals)
    if name.startswith("kernel_delta_affine"):
        return apply_affine_kernel_delta(model, base_vals)
    if name.startswith("kernel_delta_channel") or name.startswith("kernel_delta_global"):
        return apply_kernel_delta_vec(model, base_vals)
    if name == "response_scaling_9":
        return apply_scaling_9(model, base_vals)
    if name == "response_scaling_channel_3":
        return apply_scaling_channel_3(model, base_vals)
    if name == "response_scaling_global_1":
        return apply_scaling_global_1(model, base_vals)
    if name == "response_additive_mean_9":
        return apply_additive_mean(model, base_vals)
    raise ValueError(name)


def evaluate_fold(train_names, test_names, data, baseline):
    train_bases = np.array([vec_sym(np.array(data[n]["base"][baseline])) for n in train_names])
    train_refs = np.array([vec_sym(np.array(data[n]["ref"])) for n in train_names])
    models = fit_all_models(train_bases, train_refs)
    rec = {"train": list(train_names), "test": list(test_names), "models": {}}
    for mname, model in models.items():
        per = {}
        for n in test_names:
            pred = apply_model(mname, model, vec_sym(np.array(data[n]["base"][baseline])))
            per[n] = metrics(np.array(data[n]["ref"]), pred)
        errs = np.array([per[n]["rel_response_error"] for n in test_names])
        maxabs = np.array([per[n]["max_abs_diff"] for n in test_names])
        rec["models"][mname] = {
            "model": model,
            "mean_rel_response_error": float(np.mean(errs)),
            "max_rel_response_error": float(np.max(errs)),
            "mean_max_abs_diff": float(np.mean(maxabs)),
            "per_system": per,
        }
    return rec


def aggregate(runs):
    out = {}
    for mname in runs[0]["models"]:
        errs = []
        maxabs = []
        for rec in runs:
            errs.extend([v["rel_response_error"] for v in rec["models"][mname]["per_system"].values()])
            maxabs.extend([v["max_abs_diff"] for v in rec["models"][mname]["per_system"].values()])
        errs = np.array(errs)
        out[mname] = {
            "mean_rel_response_error": float(np.mean(errs)),
            "max_rel_response_error": float(np.max(errs)),
            "fraction_le_0.2": float(np.mean(errs <= 0.2)),
            "mean_max_abs_diff": float(np.mean(maxabs)),
        }
    return out


def build_dataset():
    d77 = json.loads(Path("data/77_multi_molecule_geometry_2c.json").read_text(encoding="utf-8"))
    systems = sorted(d77["systems"])
    desc = {n: {"molecule": d77["systems"][n]["molecule"], "bond_bohr": d77["systems"][n]["bond_bohr"]} for n in systems}
    data_lsda = {
        n: {"ref": d77["systems"][n]["methods"]["x2c_ghf"]["response"],
            "base": {"LSDA": d77["systems"][n]["methods"]["x2c_gks_lsda"]["response"]},
            "descriptor": desc[n]}
        for n in systems
    }
    jscan_names = []
    for n in systems:
        if n == "HI_R3.0":
            p = Path("data/46_jscan_analytic_response_HI.json")
        elif n == "HAt_R3.2":
            p = Path("data/46_jscan_analytic_response_HAt.json")
        else:
            p = Path(f"data/79_jscan_analytic_response_multi_{n}.json")
        if p.exists():
            rec = json.loads(p.read_text(encoding="utf-8"))
            if rec.get("response") is None:
                continue
            data_lsda[n]["base"]["JSCAN"] = rec["response"]
            jscan_names.append(n)
    return d77, desc, data_lsda, systems, jscan_names


def run_baseline(data, desc, names, baseline):
    molecules = sorted({desc[n]["molecule"] for n in names})
    out = {
        "systems": names,
        "baseline_single_system": {},
        "leave_one_system_out": {},
        "leave_one_molecule_out": {},
    }
    for n in names:
        out["baseline_single_system"][n] = metrics(
            np.array(data[n]["ref"]), vec_sym(np.array(data[n]["base"][baseline])))
    loso_runs = []
    for n in names:
        train = [m for m in names if m != n]
        rec = evaluate_fold(train, [n], data, baseline)
        out["leave_one_system_out"][n] = rec
        loso_runs.append(rec)
    out["leave_one_system_out_aggregate"] = aggregate(loso_runs)
    lomo_runs = []
    for mol in molecules:
        train = [n for n in names if desc[n]["molecule"] != mol]
        test = [n for n in names if desc[n]["molecule"] == mol]
        if not train:
            continue
        rec = evaluate_fold(train, test, data, baseline)
        out["leave_one_molecule_out"][mol] = rec
        lomo_runs.append(rec)
    out["leave_one_molecule_out_aggregate"] = aggregate(lomo_runs) if lomo_runs else {}
    return out


def main():
    d77, desc, data, lsda_names, jscan_names = build_dataset()
    out = {
        "program": "multi-molecule and multi-geometry symmetry-constrained learning of 2c non-Abelian response",
        "symmetry_basis": "9 components: channel 0,x,z times site pairs (site0-site0, site0-site1, site1-site1)",
        "dataset": "data/77_multi_molecule_geometry_2c.json",
        "descriptors": desc,
        "baselines": {},
    }
    out["baselines"]["LSDA"] = run_baseline(data, desc, lsda_names, "LSDA")
    if len(jscan_names) >= 2:
        out["baselines"]["JSCAN"] = run_baseline(data, desc, jscan_names, "JSCAN")
    Path("data/78_multi_molecule_geometry_learning.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for bn, rec in out["baselines"].items():
        print("===", bn, "systems", len(rec["systems"]))
        for tag in ["leave_one_system_out_aggregate", "leave_one_molecule_out_aggregate"]:
            print(" ", tag)
            for mname, mt in rec[tag].items():
                print("   ", mname, "mean", round(mt["mean_rel_response_error"], 6),
                      "max", round(mt["max_rel_response_error"], 6),
                      "le0.2", round(mt["fraction_le_0.2"], 3))


if __name__ == "__main__":
    main()
