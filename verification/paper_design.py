"""Recommended paper-mainline design pipeline and offline reviewer inspector.

Paper mainline (lightweight, high return per solve):
  1. Unified unit-pitch wall sampling (`limit_wall.Wall`, |phi| <= 1e-12 -> 0)
  2. Three-start conservative MF-DCO (`plain` generation: 288 Darcy evals + 1 M20 MAC anchor)
  3. Cross-grid R6 minimax-regret selection:
     - `common` (default, 12 R6 solves): shared anchor-drift transfer across M20/M25/M30
     - `screen` (~16 R6 solves): adaptive interval-enclosure screening
     - `secant` (22 R6 solves): path-integrated projection on the 3-pilot `plain` menu
  4. Single trial M20 MAC observation (total 2 device MAC solves + 1 uniform background)
  5. Optional `--certify`: 6-step local-relaxation CG + Sylvester residual-bound certificate

Subcommands:
  inspect   Pure-offline benchmark table and SHA-256-verified 50x50 layout export (no PDE solves)
  run       Execute the single-device paper-mainline design workflow (requires solver environment)
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .grid_forecast import digest
from .limit_bound import bound as residual_bound
from .limit_design import locked
from .limit_export import design as export_limit_design
from .limit_policy import adapt, propose, update
from .limit_ports import Responses
from .limit_search import generate as generate_plain, menu as load_plain_menu, source_signature
from .limit_wall import MESH, measure as measure_mac
from .limit_work import DATA
from .neighbor_fields import DEVICES, archived_workflow, geometry_id, persist, target
from .port_search import ARMS, label
from .tangent_design import decision as tangent_decision
from .tangent_export import design as export_tangent_design, save as save_npz_exclusive
from .tangent_search import (
    bind as bind_tangent,
    generate as generate_tangent,
    load as load_tangent,
)

INSPECT_POLICIES = ("common", "screen", "certified", "legacy")
RUN_POLICIES = ("common", "screen", "secant")
_LIMIT_METHOD = {
    "common": "shared",
    "screen": "screen",
    "certified": "adaptive",
    "legacy": "legacy",
}
ARM_NAMES = tuple(label(dev, matched) for dev, matched in ARMS)


def _read_csv(path):
    with Path(path).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def summarize_benchmark(data_dir=DATA):
    """Aggregate archived 12-arm paper-mainline and SI reference metrics offline."""
    data_dir = Path(data_dir)
    lim_dec = _read_csv(data_dir / "limit_decisions.csv")
    lim_work = _read_csv(data_dir / "limit_work.csv")
    tan_dec = _read_csv(data_dir / "tangent_decisions.csv")
    tan_work = _read_csv(data_dir / "tangent_work.csv")

    rows = []

    # 1. Paper mainline (limit track, plain stage)
    mainline_specs = [
        ("plain / legacy (M20-only baseline)", "plain", "legacy"),
        ("plain / common (recommended, 12 R6)", "plain", "shared"),
        ("plain / screen (adaptive, ~16 R6)", "plain", "screen"),
        ("plain / certified (screen + 6-step)", "plain", "adaptive"),
    ]
    for title, stage, method in mainline_specs:
        by_mesh = {m: [] for m in (20, 25, 30, 35)}
        for r in lim_dec:
            if r["stage"] == stage and r["method"] == method:
                by_mesh[int(r["mesh"])].append(r)
        work_rows = [r for r in lim_work if r["stage"] == stage and r["method"] == method]
        if len(by_mesh[30]) != 12 or len(work_rows) != 12:
            raise ValueError(f"incomplete archive rows for {stage}/{method}")
        regrets = [float(r["R"]) for r in by_mesh[30]]
        rows.append(
            dict(
                track="mainline",
                label=title,
                stage=stage,
                method=method,
                arms=12,
                mean_R=float(np.mean(regrets)),
                max_R=float(np.max(regrets)),
                mean_L20=float(np.mean([float(r["L"]) for r in by_mesh[20]])),
                mean_L25=float(np.mean([float(r["L"]) for r in by_mesh[25]])),
                mean_L30=float(np.mean([float(r["L"]) for r in by_mesh[30]])),
                mean_L35=float(np.mean([float(r["L"]) for r in by_mesh[35]])),
                mean_L40=None,
                mean_r6_calls=float(np.mean([float(r["port_calls"]) for r in work_rows])),
                mean_lift_calls=float(np.mean([float(r["lift_calls"]) for r in work_rows])),
                mean_proxy_sec=float(np.mean([float(r["total_proxy_sec"]) for r in work_rows])),
            )
        )

    # 2. Supplementary Information reference rows (tangent track, 22 R6 + 6-step lift)
    si_specs = [
        ("SI: plain / flat (22 R6 + lift)", "plain", "flat"),
        ("SI: mixed / active (best 3-grid R)", "mixed", "active"),
        ("SI: integral / active (best M35/M40)", "integral", "active"),
    ]
    for title, stage, policy in si_specs:
        dec_rows = [r for r in tan_dec if r["stage"] == stage and r["policy"] == policy]
        work_rows = [r for r in tan_work if r["stage"] == stage and r["policy"] == policy]
        if len(dec_rows) != 12 or len(work_rows) != 12:
            raise ValueError(f"incomplete tangent archive rows for {stage}/{policy}")
        regrets = [float(r["R"]) for r in dec_rows]
        rows.append(
            dict(
                track="SI",
                label=title,
                stage=stage,
                method=policy,
                arms=12,
                mean_R=float(np.mean(regrets)),
                max_R=float(np.max(regrets)),
                mean_L20=float(np.mean([float(r["L20"]) for r in dec_rows])),
                mean_L25=float(np.mean([float(r["L25"]) for r in dec_rows])),
                mean_L30=float(np.mean([float(r["L30"]) for r in dec_rows])),
                mean_L35=float(np.mean([float(r["L35"]) for r in dec_rows])),
                mean_L40=float(np.mean([float(r["L40"]) for r in dec_rows])),
                mean_r6_calls=float(np.mean([float(r["port_calls"]) for r in work_rows])),
                mean_lift_calls=float(np.mean([float(r["lift_calls"]) for r in work_rows])),
                mean_proxy_sec=float(np.mean([float(r["total_proxy_sec"]) for r in work_rows])),
            )
        )

    return rows


def format_benchmark_table(rows):
    """Render a compact ASCII comparison table for terminal inspection."""
    header = (
        f"{'Method':<38} {'mean R':>8} {'max R':>8} {'L30':>8} {'L35':>8} "
        f"{'L40':>8} {'R6':>5} {'Lift':>5} {'sec':>7}"
    )
    sep = "-" * len(header)
    lines = [
        "12-Arm Hydrodynamic Metamaterial Benchmark (Unified Unit-Pitch Wall)",
        sep,
        header,
        sep,
    ]
    prev_track = None
    for row in rows:
        if prev_track is not None and row["track"] != prev_track:
            lines.append(sep)
        prev_track = row["track"]
        l40 = f"{row['mean_L40']:.5f}" if row["mean_L40"] is not None else "    n/a"
        lines.append(
            f"{row['label']:<38} {row['mean_R']:8.5f} {row['max_R']:8.5f} "
            f"{row['mean_L30']:8.5f} {row['mean_L35']:8.5f} {l40:>8} "
            f"{row['mean_r6_calls']:5.1f} {row['mean_lift_calls']:5.1f} {row['mean_proxy_sec']:7.1f}"
        )
    lines.append(sep)
    return "\n".join(lines)


def inspect_arm(arm, policy="common", *, si_stage=None, si_policy="active"):
    """Reconstruct and SHA-256-verify one archived 50x50 layout without PDE solves."""
    if arm not in ARM_NAMES:
        raise ValueError(f"unknown arm {arm!r}; expected one of {', '.join(ARM_NAMES)}")
    if si_stage is not None:
        arrays, metrics = export_tangent_design(arm, stage=si_stage, policy=si_policy)
        meta = dict(track="SI", arm=arm, stage=si_stage, policy=si_policy, key=arrays["key"])
        return arrays, metrics, meta
    if policy not in _LIMIT_METHOD:
        raise ValueError(f"unknown inspect policy {policy!r}; choose from {INSPECT_POLICIES}")
    method = _LIMIT_METHOD[policy]
    arrays, metrics = export_limit_design(arm, "plain", method)
    arrays.update(arm=arm, stage="plain", policy=policy, limit_method=method)
    meta = dict(track="mainline", arm=arm, stage="plain", policy=policy,
                limit_method=method, key=arrays["key"])
    return arrays, metrics, meta


def run_mainline(work, device, matched=False, policy="common", certify=False):
    """Execute the recommended single-device paper-mainline workflow.

    Args:
        work: Workspace directory for cached search menus, R6 solves, MAC snapshots, and outputs.
        device: One of the 6 benchmark device names in `neighbor_fields.DEVICES`.
        matched: Whether to enforce matched-velocity boundary projection.
        policy: Selection policy: 'common' (12 R6), 'screen' (~16 R6), or 'secant' (22 R6).
        certify: If True, run 6-step local-relaxation residual-bound certification on (anchor, proposal).

    Returns:
        Decision dictionary containing selected index, SHA-256 key, call counts, and output paths.
    """
    if device not in DEVICES:
        raise ValueError(f"unknown device {device!r}; choose from {DEVICES}")
    if policy not in RUN_POLICIES:
        raise ValueError(f"unknown run policy {policy!r}; choose from {RUN_POLICIES}")

    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    arm = label(device, matched)
    tag = f"paper_{arm}_{policy}" + ("_cert" if certify else "")

    if policy == "secant":
        bind_tangent(work)
        generate_tangent((work, device, matched, "plain"))
        bundle = load_tangent(work, device, matched, "plain")
        rec = tangent_decision(work, device, matched, "plain", "secant", bundle, {}, lift=certify)
        selected = rec["selected"] if certify else rec["unlifted"]
        keys, layouts = bundle[3], bundle[4]
        key = keys[selected]
        sid, params = layouts[selected]
        if geometry_id(sid, params) != key:
            raise ValueError("geometry hash mismatch")
        layout_path = work / f"{tag}_layout.npz"
        decision_path = work / f"{tag}_decision.json"
        persist(layout_path, unit_shape_id=sid, unit_params=params, idx=bundle[1]["idx"][selected], key=key)
        summary = dict(
            arm=arm,
            device=device,
            matched=matched,
            stage="plain",
            policy=policy,
            certified=certify,
            proposal=rec["proposal"],
            selected=selected,
            key=key,
            r6_calls=len(rec["calls"]),
            mac_calls=2,
            lifted_calls=len(rec.get("corrections", {})),
            layout_path=str(layout_path),
            decision_path=str(decision_path),
            record=rec,
        )
        locked(decision_path, summary)
        return summary

    # Lightweight mainline: common (shared, 12 R6) or screen (~16 R6)
    internal = _LIMIT_METHOD[policy]
    source_signature(work)
    generate_plain((work, device, matched, "plain"))
    meta, arrays, layouts = load_plain_menu(work, device, matched, "plain")
    h0 = arrays["H0"]
    goal = target(archived_workflow(work)[2], device)
    keys = [row["key"] for row in meta["rows"]]

    z = Responses(work, device)

    def lookup(g, i):
        return z.at(layouts[i], MESH[g])

    j, fields, lock = propose(h0, goal, lookup, internal)
    lock.update(keys=keys, digest=digest(h0, goal, fields), stage="plain", policy=policy, mode=internal)
    locked(work / f"{tag}_proposal.json", lock)
    if j == 0:
        raise ValueError("a non-anchor proposal is required")

    trial, stats = measure_mac(work, device, layouts[j], 20)
    selected, y, post = update(h0, trial, goal, fields, j, internal)
    entry = dict(
        arm=arm,
        device=device,
        matched=matched,
        stage="plain",
        policy=policy,
        certified=certify,
        queries=[[20, 0], [20, j]],
        proposal=j,
        lock=lock,
        trial_digest=digest(trial),
        trial=stats,
        calls=z.calls(),
        post=post.tolist(),
    )

    lifted_details = []
    if certify:
        lift_fields, blocks = {}, {}

        def lift(g, k):
            h, eps, info = residual_bound(work, device, layouts[k], MESH[g], blocks.setdefault(g, {}))
            lifted_details.append(dict(g=g, i=k, radii=eps.tolist(), info=info))
            lift_fields[f"z{g}_{k}"] = h
            return h, float(np.linalg.norm(eps))

        selected, history, pair, error = adapt(y, j, lock["scale"], goal, lift)
        entry.update(**history, lifted=lifted_details)
        persist(work / f"{tag}_upgrade.npz", pair=pair, error=error, **lift_fields)

    key = keys[selected]
    sid, params = layouts[selected]
    if geometry_id(sid, params) != key:
        raise ValueError("geometry hash mismatch")

    layout_path = work / f"{tag}_layout.npz"
    decision_path = work / f"{tag}_decision.json"
    persist(layout_path, unit_shape_id=sid, unit_params=params, idx=arrays["idx"][selected], key=key)
    entry.update(
        selected=selected,
        key=key,
        r6_calls=len(entry["calls"]),
        mac_calls=2,
        lifted_calls=len(lifted_details),
        layout_path=str(layout_path),
        decision_path=str(decision_path),
    )
    locked(decision_path, entry)
    return entry


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m verification.paper_design",
        description="Paper-mainline hydrodynamic metamaterial design CLI and offline inspector.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser(
        "inspect",
        help="Offline benchmark summary or verified 50x50 layout inspection/export (no PDE solves).",
    )
    p_inspect.add_argument("--arm", choices=ARM_NAMES, help="Inspect one specific arm (e.g. circ_cloak_free).")
    p_inspect.add_argument(
        "--policy",
        choices=INSPECT_POLICIES,
        default="common",
        help="Mainline policy to inspect when --arm is set (default: common).",
    )
    p_inspect.add_argument(
        "--si-stage",
        choices=("plain", "early", "split", "integral", "mixed"),
        help="Inspect a Supplementary Information (tangent) stage instead of mainline.",
    )
    p_inspect.add_argument(
        "--si-policy",
        choices=("flat", "secant", "active"),
        default="active",
        help="Selector for --si-stage (default: active).",
    )
    p_inspect.add_argument("--output", type=Path, help="Export reconstructed 50x50 layout to a new .npz file.")
    p_inspect.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary.")

    p_run = sub.add_parser(
        "run",
        help="Run the recommended paper-mainline pipeline for one device (requires solver environment).",
    )
    p_run.add_argument("work", type=Path, help="Workspace directory for caches and outputs.")
    p_run.add_argument("--device", required=True, choices=DEVICES, help="Target device geometry/function.")
    p_run.add_argument("--matched", action="store_true", help="Use matched-velocity boundary projection.")
    p_run.add_argument(
        "--policy",
        choices=RUN_POLICIES,
        default="common",
        help="Cross-grid R6 selector: common (12 R6, default), screen (~16 R6), or secant (22 R6).",
    )
    p_run.add_argument(
        "--certify",
        action="store_true",
        help="Run optional 6-step local-relaxation residual certification on the final pair.",
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "inspect":
        if args.output and not args.arm:
            parser.error("--output requires --arm")
        if args.arm:
            arrays, metrics, meta = inspect_arm(
                args.arm,
                args.policy,
                si_stage=args.si_stage,
                si_policy=args.si_policy,
            )
            if args.output:
                save_npz_exclusive(args.output, arrays)
            if args.json:
                print(json.dumps(dict(meta=meta, metrics=metrics), indent=2))
            else:
                print(f"{meta['arm']}  track={meta['track']}  stage={meta['stage']}  "
                      f"policy={meta['policy']}  key={meta['key']}")
                for row in metrics:
                    print(
                        f"  M{row['mesh']:<2}  E={row['E']:.7f}  J={row['J']:.7f}  "
                        f"L={row['L']:.7f}  cv={row['cv']:.6f}"
                    )
                if args.output:
                    print(f"Saved verified 50x50 layout to {args.output}")
        else:
            rows = summarize_benchmark()
            if args.json:
                print(json.dumps(rows, indent=2))
            else:
                print(format_benchmark_table(rows))
        return 0

    result = run_mainline(
        args.work,
        args.device,
        matched=args.matched,
        policy=args.policy,
        certify=args.certify,
    )
    print(
        f"{result['arm']}  policy={result['policy']}  certified={result['certified']}  "
        f"proposal={result['proposal']}  selected={result['selected']}  "
        f"r6_calls={result['r6_calls']}  lifted={result['lifted_calls']}  "
        f"key={result['key'][:12]}..."
    )
    print(f"Layout saved:   {result['layout_path']}")
    print(f"Decision saved: {result['decision_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
