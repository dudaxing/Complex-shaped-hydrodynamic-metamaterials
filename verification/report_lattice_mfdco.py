"""Audit all 54 completed MF-DCO cases and retain both iterations' layouts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np

from .check_mfdco_clearance import check_all
from .lattice_coupling import distance, matrices
from .study_lattice_mfdco import DATA, DEVICES, FULL_MODELS, MODELS, REV, archived_workflow, dump

ALL = (*MODELS, *FULL_MODELS)
COLUMNS = ("L_comb", "E_worst", "J_core_spectral", "polar_iso_gain", "polar_rot_deg",
           "core_vel_cv", "Ep_worst_mPa", "h_eff_min_um", "min_clearance_um", "rel_res")


def read_reference():
    def read(name):
        key = f"{REV}:verification/data/{name}_results.json"
        try:
            raw = subprocess.check_output(["git", "show", key], cwd=DATA)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(
                f"Historical V6 reference '{name}_results.json' at Git commit {REV[:7]} is not available locally. "
                "Run 'git fetch origin v6-tomas-supershapes' before re-running this audit."
            ) from exc
        return json.loads(raw)
    old = read("capstone_paper_vs_current")["devices"]
    refined = read("reviewer_defense")["r1_m25_grid_convergence"]["devices"]
    out = {}
    for dev in DEVICES:
        r = old[dev]["Current_Full_CoDesign"]
        assert r["selected_pass"] == "pass2"
        out[dev] = dict(M20={k: r[k] for k in COLUMNS},
                        M25={k: v for k, v in refined[dev]["M25"].items() if k in COLUMNS})
    return out


def sector_groups(sid, params):
    t = np.round(np.abs((params[:, 2]+np.pi/4) % (np.pi/2)-np.pi/4), 10)
    keys = np.column_stack((sid, np.delete(params, 2, 1), t))
    return np.unique(keys, axis=0, return_inverse=True)[1].ravel()


def masked_replay(folder, full):
    """Erase every unused angular label, then reproduce the inputs of the optimizer."""
    from .study_lattice_mfdco import deployed_surrogate, predict_panel, expand
    coefficients = {float(k): v for k, v in json.loads(
        (folder/"beta.json").read_text())["coefficients"].items()}
    if full:
        with np.load(folder/"geometry.npz") as g:
            seen, sid, p = g["seen"], g["shape_id"], g["params"]
        group = sector_groups(sid, p)
        groups_seen = np.unique(group[seen])
        truth = np.load(folder/"direct.npy")
        truth[~seen] = np.nan
        def saved_beta(n, fraction, level):
            assert n == 4 and level == 16
            return coefficients[fraction]
        replay, _, observed, _ = deployed_surrogate(sid, p, truth, saved_beta)
        np.testing.assert_array_equal(observed, seen)
        np.testing.assert_allclose(replay, np.load(folder/"deployed.npy"), rtol=1e-11, atol=1e-12)
        effective = ~np.isin(group.ravel(), groups_seen)
        dt = distance(replay[effective], np.load(folder/"direct.npy")[effective])
        group_err = np.bincount(group.ravel()[effective], dt) / np.maximum(
            1, np.bincount(group.ravel()[effective]))
        unique_err = group_err[np.unique(group.ravel()[effective])]
        total = int(group.max()+1)
        return dict(unique_angles=total, used_angles=len(groups_seen),
                    unseen_angles=total-len(groups_seen), unseen_rows=int(effective.sum()),
                    mean_unseen=float(dt.mean()), p95_unseen=float(np.percentile(dt, 95)),
                    mean_unseen_per_group=float(unique_err.mean()), passed=True)
    with np.load(folder/"canonical.npz") as g:
        k, w, sid, safe = g["truth"], g["wh"], g["sid"], g["safe"]
    phi = np.pi*w[:, 0]*w[:, 1]/4
    s = .5*np.log(w[:, 0]/w[:, 1])
    near = (sid == 1) & (s <= .16) & (phi <= .45)
    corr = np.full(len(k), np.nan)
    for i in np.flatnonzero(near):
        corr[i] = coefficients[round(float(phi[i]), 12)]*s[i]
    counts = {"direct": int(np.prod(k.shape[:2]))}
    for mode, slots in dict(rigid=[0], two=[0, 9], three=[0, 4, 9], five=[0, 2, 4, 7, 9],
                            hybrid=[0, 4, 9], zero_beta=[0, 4, 9]).items():
        censored = np.full_like(k, np.nan)
        censored[:, slots] = k[:, slots]
        if mode in ("hybrid", "zero_beta"):
            censored[near, 1:] = np.nan
        replay = expand(predict_panel(mode, censored, corr)).reshape(-1, 2, 2)[safe]
        np.testing.assert_allclose(replay, np.load(folder/f"{mode}.npy"), rtol=1e-11, atol=1e-12)
        counts[mode] = int(np.isfinite(censored[..., 0, 0]).sum())
    return dict(used_angles=counts, passed=True)


def catalog_metrics(folder, full):
    with np.load(folder/"geometry.npz") as f:
        g = dict(f)
    near = np.load(folder/"beta_site.npy")
    true = np.load(folder/"direct.npy")
    meta = dict(rows=len(near), beta_rows=int(near.sum()),
                geometry_counts=np.bincount(g["shape_id"]).tolist(),
                beta=json.loads((folder/"beta.json").read_text()))
    def errors(v):
        return dict(mean=float(v.mean()), p95=float(np.percentile(v, 95)), maximum=float(v.max()),
                    above_012=int(np.sum(v > .12)))
    if full:
        meta["source_rows"] = {str(i): int((g["stencil"] == i).sum()) for i in [0, 1, 3, 5]}
        meta["withheld"] = int((~g["seen"]).sum())
        meta["withheld_errors"] = errors(distance(true, np.load(folder/"deployed.npy"))[~g["seen"]])
        meta["withheld_by_stencil"] = {
            str(i): int(((g["stencil"] == i) & ~g["seen"]).sum()) for i in (1, 3, 5)}
    else:
        meta["represented_groups"] = len(np.unique(g["panel_id"]//36))
        meta["errors"] = {}
        for mode in MODELS:
            d = distance(true, np.load(folder/f"{mode}.npy"))
            angle = np.abs(g["params"][:, 2])
            nonzero = np.minimum(angle, np.pi/2-angle) > 1e-9
            meta["errors"][mode] = dict(all_rows=errors(d), beta_rows=errors(d[near]),
                                        beta_nonzero=errors(d[near & nonzero]))
    meta["masked_replay"] = masked_replay(folder, full)
    return meta


def verify_case(cap, folder, case, layout, geom):
    """Independently recompute local results, the selected index and feedback."""
    key = case["device"]
    beta = np.load(folder/"beta_site.npy")
    true = np.load(folder/"direct.npy")
    model = "direct" if case["model"] == "full_direct" else case["model"]
    approx = np.load(folder/(model+".npy"))
    x, y = cap.unit_centroids_mm()
    sh = cap.device_region_masks(x, y, key)[1]
    assert layout.shape == (2, int(sh.sum()))
    delta = np.zeros((2, 2))
    for j, record in enumerate(case["passes"]):
        idx = layout[j]
        assert hashlib.sha256(idx.tobytes()).hexdigest() == record["layout_sha256"]
        assert (idx >= 0).all() and idx.max() < len(approx)
        target = matrices(*cap._make_codesign_kfunc(key, record["x"])(x, y))[sh]
        local = record["local"]
        np.testing.assert_allclose(local["true_d"], distance(true[idx], target).mean(), atol=1e-10)
        np.testing.assert_allclose(local["model_d"], distance(approx[idx], target).mean(), atol=1e-10)
        np.testing.assert_allclose(local["prediction_error"], distance(approx[idx], true[idx]).mean(),
                                   atol=1e-10)
        assert local["beta_eligible"] == int(beta[idx].sum())
        if case["model"] == "deployed":
            local["rows_by_stencil"] = {str(i): int(np.sum(geom["stencil"][idx] == i))
                                        for i in (0, 1, 3, 5)}
            local["withheld_selected"] = int(np.sum(~geom["seen"][idx]))
            local["unseen_selected"] = int(np.sum(geom["unseen"][idx]))
        # Check the objective evaluated on the repaired design, after feedback.
        np.testing.assert_allclose(delta, record["correction"], atol=1e-13)
        d = record["darcy"]
        e = record["M20"]
        t = np.radians(e["target_rot_deg"])
        goal = e["target_gain"]*np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        cost = np.hypot(1.02*d["E_worst"], np.linalg.norm(np.array(d["C_matrix"])+delta-goal, 2))
        np.testing.assert_allclose(cost, record["optimizer"]["objective"], atol=1e-10)
        delta = np.array(e["C_matrix"])-np.array(d["C_matrix"])
    one, two = (r["M20"]["L_comb"] for r in case["passes"])
    assert case["selected"] == (2 if two <= one else 1)
    chosen = case["passes"][case["selected"]-1]["M20"]
    assert chosen["shape_counts"] == case["M25"]["shape_counts"]
    for ev in (chosen, case["M25"]):
        np.testing.assert_allclose(ev["L_comb"], np.hypot(ev["E_worst"], ev["J_core_spectral"]))
        assert ev["dual_8um_pass"] and ev["rel_res"] < 1e-8
    return sh


def table_row(case, gap):
    first, second = case["passes"]
    best = case["passes"][case["selected"]-1]
    local = best["local"]
    stencil = local.get("rows_by_stencil", {})
    return dict(device=case["device"], model=case["model"], selected=case["selected"],
                n1=first["optimizer"]["nfev"], n2=second["optimizer"]["nfev"],
                L20_1=first["M20"]["L_comb"], L20_2=second["M20"]["L_comb"],
                L20=best["M20"]["L_comb"], local_true=local["true_d"],
                local_predicted=local["model_d"], prediction_error=local["prediction_error"],
                shell_count=local["shell_count"], beta_eligible=local["beta_eligible"],
                beta_applied=(local["beta_eligible"] if case["model"] in ("hybrid", "deployed") else 0),
                deploy_direct=stencil.get("0"), deploy_three=stencil.get("3"),
                deploy_five=stencil.get("5"), deploy_unseen=local.get("unseen_selected"),
                min_gap_320=gap["min_gap_um"], **{k: case["M25"][k] for k in COLUMNS})


def ellipse_example(work):
    """Post hoc example from the rigid-rotation matches. No optimization input."""
    with np.load(work/"geometry.npz") as g:
        p = g["params"]
        mask = ((g["shape_id"] == 1) & np.isclose(p[:, 0], .74)
                & np.isclose(p[:, 1], .54) & (p[:, 2] >= 0) & (p[:, 2] <= np.pi/4))
    angles = np.degrees(p[mask, 2])
    np.testing.assert_allclose(angles, np.arange(0, 46, 5))
    return dict(angles=angles.tolist(), width=.74, height=.54,
        tensors={m: np.load(work/f"{m}.npy")[mask].tolist()
                 for m in ("direct", "hybrid", "zero_beta", "three")})


def fixed_targets(cap, work):
    """Isolate matching at the common starting field before either optimization."""
    from .study_lattice_mfdco import identify, load_panel, lookup_key, TENSOR_KEYS
    near = np.load(work/"beta_site.npy")
    true = np.load(work/"direct.npy")
    output = {dev: {} for dev in DEVICES}
    x, y = cap.unit_centroids_mm()
    for model in ("zero_beta", "hybrid", "three", "direct"):
        db = load_panel(work, model)
        predicted = np.load(work/f"{model}.npy")
        lookup = {lookup_key(*args): i for i, args in enumerate(
            zip(db["shape_id"], db["params"], *(db[k] for k in TENSOR_KEYS)))}
        for dev in DEVICES:
            func = cap._make_codesign_kfunc(dev, cap._initial_codesign_vec(dev))
            design = cap.design_tomas_clearance_safe(dev, func, db, enforce_gmin_um=8.15)
            idx = identify(design, db, lookup)
            target = matrices(*func(x, y))[design["shell_mask"]]
            near_rows = near[idx]
            real = distance(true[idx], target)
            proxy = distance(predicted[idx], target)
            output[dev][model] = dict(shell=len(idx), eligible=int(near_rows.sum()),
                mean_actual=float(real.mean()), mean_estimated=float(proxy.mean()),
                sum_actual_eligible=float(real[near_rows].sum()),
                sum_estimated_eligible=float(proxy[near_rows].sum()))
    return output


def collect(work):
    _, _, cap = archived_workflow(work)
    gaps = check_all(work)
    assert len(gaps) == len(DEVICES)*len(ALL), "finish both protocols first"
    table, layouts, cases = [], {}, {}
    meta = {name: catalog_metrics(work/name, name == "full") for name in (".", "full")}
    for folder, modes, prefix in [(work, MODELS, "panel"), (work/"full", FULL_MODELS, "full")]:
        with np.load(folder/"geometry.npz") as f:
            geom = dict(f)
        if prefix == "full":
            groups = sector_groups(geom["shape_id"], geom["params"])
            geom["unseen"] = ~np.isin(groups, np.unique(groups[geom["seen"]]))
        used = []
        for mode in modes:
            for dev in DEVICES:
                tag = f"{dev}_{mode}"
                case = json.loads((folder/f"{tag}_final.json").read_text())
                idx = np.load(folder/f"{tag}_layout.npy")
                sh = verify_case(cap, folder, case, idx, geom)
                case["geometry_check"] = gaps[tag]
                cases[tag] = case
                table.append(table_row(case, gaps[tag]))
                layouts[tag] = idx
                layouts[f"{dev}_shell"] = sh
                used.append(idx)
        # Only the referenced rows are required to exactly reproduce each layout.
        sel = np.unique(np.concatenate(used, axis=1))
        layouts[f"{prefix}_ids"] = sel
        for key in ("shape_id", "params", "h_eff_um"):
            layouts[f"{prefix}_{key}"] = geom[key][sel]
        if prefix == "full":
            layouts["full_stencil"] = geom["stencil"][sel]
            layouts["full_unseen"] = geom["unseen"][sel]
        layouts[f"{prefix}_direct_K"] = np.load(folder/"direct.npy")[sel]
        layouts[f"{prefix}_beta_site"] = np.load(folder/"beta_site.npy")[sel]
    report = {}
    for mode in ALL:
        rows = [r for r in table if r["model"] == mode]
        report[mode] = {key: float(np.mean([r[key] for r in rows]))
                        for key in ("L20_1", "L20_2", "L20", "local_true", "L_comb", "E_worst",
                                    "J_core_spectral", "Ep_worst_mPa", "core_vel_cv")}
        report[mode].update(pass2_strict_wins=sum(r["L20_2"] < r["L20_1"] for r in rows),
                            ties=sum(r["L20_2"] == r["L20_1"] for r in rows),
                            beta_eligible=sum(r["beta_eligible"] for r in rows),
                            min_gap=min(r["min_gap_320"] for r in rows))
    report["three_hybrid_changes"] = {}
    report["zero_hybrid_changes"] = {}
    for dev in DEVICES:
        def selected(mode):
            tag = f"{dev}_{mode}"
            return layouts[tag][cases[tag]["selected"]-1]
        report["three_hybrid_changes"][dev] = int(np.sum(selected("three") != selected("hybrid")))
        report["zero_hybrid_changes"][dev] = int(np.sum(selected("zero_beta") != selected("hybrid")))
    print(json.dumps(report, indent=2))
    with (DATA/"lattice_mfdco_summary.csv").open("w", newline="", encoding="utf8") as f:
        csv_out = csv.DictWriter(f, fieldnames=table[0], lineterminator="\n")
        csv_out.writeheader()
        csv_out.writerows(table)
    np.savez_compressed(DATA/"lattice_mfdco_layouts.npz", **layouts)
    dump(DATA/"lattice_mfdco_results.json", dict(v6_commit=REV, panel=meta["."], full=meta["full"],
         reference_v6=read_reference(), initial_targets=fixed_targets(cap, work),
         example=ellipse_example(work), averages=report, cases=cases))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    collect(parser.parse_args().workspace.resolve())
