"""Archive geometry, scores, direct front and cost from the six joint searches."""
import argparse
from pathlib import Path
import numpy as np
from .joint_select import records, measure, TAGS, SOURCES, EXTRA, short_ids
from .joint_search import limits
from .joint_catalog import ORDER, MESHES, TRAIN
from .joint_front import pareto
from .fab_archive import write_npz, mac_controls
from .fab_catalog import library, blockfile, signature
from .fab_generate import load
from .neighbor_fields import DATA, geometry_id
from .tol_response import write_table


def menu(root, devices, out):
    layouts, logs, factors, steps, domains = {}, [], [], [], []
    for d in devices:
        pairs, rows, charges, actions = records(root, d)
        pts = np.array([[q["nominal"], q["worst"]] for q in rows])
        screen = dict(zip(short_ids(rows, limits(d)[0]), TAGS, strict=True))
        for i, (r, flag) in enumerate(zip(rows, pareto(pts), strict=True)):
            r.update(screen=screen.get(i, ""), efficient=int(flag))
        if (len(rows) != 45 or len(charges) != 276 or max(q["residual"] for q in charges) >= 1.e-7
                or len(pairs) != len(rows)):
            raise ArithmeticError(f"Incomplete design {d}")
        layouts.update(pairs)
        logs.extend(rows)
        factors.extend(charges)
        steps.extend(actions)
        with np.load(library(root, d)) as f:
            sig = signature(f["sid"], f["params"])
            item = dict(device=d, prior=int(f["base_count"]), new=len(f["sid"]),
                        kernel_um=float(f["margin"]), radius_um=float(f["radius"]),
                        extent_um=float(f["extent"]), width_um=float(f["width"].min()),
                        prior_digest=f["old_signature"].item(), digest=sig, domain_s=float(f["seconds"]))
        times = []
        for m in MESHES:
            for s in TRAIN:
                with np.load(blockfile(root, d, m, s)) as f:
                    if (f["key"].item() != sig or f["state"].item() != s
                            or int(f["m"]) != m or np.any(f["flags"][:, :2])):
                        raise ValueError("Bad catalogue")
                    times.append(float(f["seconds"]))
        domains.append(dict(**item, blocks=6*item["new"], block_s=sum(times)))
    write_npz(out/"joint_candidates.npz", layouts)
    for key, table in (("search", logs), ("factors", factors), ("steps", steps), ("domains", domains)):
        write_table(out/f"joint_{key}.csv", table)


def decisions(root, devices, out, checks):
    winners, direct, front, runs = {}, [], [], []
    for d in devices:
        short, samples, info = measure(root, d)
        _, rows, _, _ = records(root, d)
        ids = short_ids(rows, limits(d)[0])
        for tag, i in zip(TAGS, ids, strict=True):
            if geometry_id(*short[d, tag]) != rows[i]["key"]:
                raise ValueError("Incorrect shortlist")
        winner = load(root/f"best_{d}.npz")
        selected, = [q["key"] for q in info if q["chosen"]]
        if selected != geometry_id(*winner[d, "robust"]):
            raise ValueError("Winner mismatch")
        winners.update(winner)
        direct.extend(samples)
        front.extend(info)
        runs.extend(mac_controls(root, "trials", {k: v for k, v in short.items() if k[1] in TAGS}, SOURCES))
        if checks:
            runs.extend(mac_controls(root, "checks", winner, EXTRA))
    write_npz(out/"joint_winners.npz", winners)
    for k, rows in (("direct", direct), ("front", front), ("mac", runs)):
        write_table(out/f"joint_{k}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--devices", nargs="+", choices=ORDER, default=ORDER)
    p.add_argument("--phase", choices=("menu", "rank", "checks", "all"), default="all")
    p.add_argument("--out", type=Path, default=DATA)
    args = p.parse_args()
    root = args.root.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase in ("menu", "all"):
        menu(root, args.devices, args.out)
    if args.phase != "menu":
        decisions(root, args.devices, args.out, args.phase != "rank")
