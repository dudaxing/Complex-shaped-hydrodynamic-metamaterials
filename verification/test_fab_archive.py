"""Check branch decisions, geometry digests and cost counts from the published CSV files."""
import unittest

import numpy as np
from . import fab_archive as arc
from .fab_qa import load_layouts


def compare_tags(fields, key):
    return [float(fields[key+"_"+label.replace("/", "_")]) for label in arc.LABELS_ALL]


def same_sites(left, right):
    return (left[0] == right[0]) & (left[1] == right[1]).all(axis=-1)


def check_full(out, devices):
    """Validate the archived full phase without CAD, MKL or optimization caches."""
    starts = arc.load_layouts()
    candidates = load_layouts(out/"fab_candidates.npz")
    winners = load_layouts(out/"fab_winners.npz")
    files = {k: arc.table(out/f"fab_{k}.csv")
             for k in ("projection", "factors", "search", "rank", "cost", "mac")}
    n = len(devices)
    arc.require(len(candidates) == 27*n and len(winners) == n, "candidate count")
    for name, rows in files.items():
        arc.require(set(r["device"] for r in rows) == set(devices), name)
    for dev in devices:
        def records(name, v=None):
            return [x for x in files[name] if x["device"] == dev and (v is None or x["variant"] == v)]

        info = {}
        for v in arc.VARIANTS:
            project, = records("projection", v)
            orig = starts[dev, v]
            base = candidates[dev, f"{v}_s0r0"]
            arc.require(arc.geometry_id(*orig) == project["before"]
                        and arc.geometry_id(*base) == project["after"]
                        and np.count_nonzero(~same_sites(orig, base)) == int(project["modified"])
                        and float(project["width"]) >= arc.WIDTH, "projection")
            rows = records("search", v)
            arc.require(len(rows) == 10, "trial count")
            history = []
            current = base
            seen = set()
            for stage in (0, 1):
                options = rows[stage*5:stage*5+5]
                choose = min(options, key=lambda x: (float(x["worst"]), int(x["radius"])))
                previous = current
                for q, r in zip(options, arc.RAD, strict=True):
                    trial = candidates[dev, q["tag"]]
                    is_export = stage == 0 or r != 0
                    if is_export:
                        arc.require(q["tag"] == f"{v}_s{stage}r{r}", "candidate tag")
                        seen.add(q["tag"])
                    else:
                        arc.require(q["tag"] in seen, "repeated centre")
                    arc.require((int(q["stage"]), int(q["radius"]), int(q["chosen"]), int(q["exported"]))
                                == (stage, r, int(q is choose), int(is_export))
                                and q["key"] == arc.geometry_id(*trial), "search step")
                    changed = ~same_sites(current, previous)
                    arc.require(np.count_nonzero(~same_sites(current, trial)) == r
                                and same_sites(trial, previous)[changed].all(), "nested radius")
                    previous = trial
                    actual, tangent = compare_tags(q, "L"), compare_tags(q, "tangent")
                    arc.require(np.isfinite(actual+tangent).all() and min(actual+tangent) >= 0
                                and max(actual) == float(q["worst"])
                                and max(tangent) == float(q["tangent_worst"]), "scenario score")
                    history.append(dict(chosen=q is choose, L=actual))
                current = candidates[dev, choose["tag"]]
            factors = records("factors", v)
            solves = [(int(t["mesh"]), t["state"], t["role"], float(t["residual"]), float(t["seconds"]))
                      for t in factors]
            expected = arc.check_factors(dict(device=dev, variant=v, solves=solves))
            for x, y in zip(factors, expected, strict=True):
                for field in ("factor", "radius", "stage", "primal_rhs", "adjoint_rhs"):
                    arc.require(int(x[field]) == y[field], f"R6 charge {field}")
            info[v] = dict(start=project["after"], final=arc.geometry_id(*current), rows=history)
        rank, mac = records("rank"), records("mac")
        (phase, variant), pool = arc.select_rows(rank, info, dev)
        key = info[variant]["start" if phase == "project" else "final"]
        cost, = records("cost")
        arc.require(cost["phase"] == "full" and cost["winner_phase"] == phase
                    and cost["winner_variant"] == variant and float(cost["winning_score"]) == min(pool.values())
                    and cost["winner_key"] == key == arc.geometry_id(*winners[dev, "robust"]),
                    "winner digest")
        expected = {}
        for m in arc.MESHES:
            for v in arc.VARIANTS:
                expected["anchors", v, m, "nominal"] = info[v]["start"]
                expected["trials", v, m, "nominal"] = info[v]["final"]
            for s in arc.STATES[1:]:
                expected["checks", "robust", m, s] = key
        actual = {(q["role"], q["tag"], int(q["mesh"]), q["state"]): q["key"] for q in mac}
        arc.require(len(mac) == len(actual) == 20 and actual == expected, "MAC case set")
        for row in mac:
            arc.require(all(0 <= float(row["residual_"+a]) < 1.e-7 for a in "xy")
                        and 0 < float(row["seconds"]) < np.inf and int(row["ndof"]) > 0
                        and len(row["field_sha256"]) == 64, "MAC diagnostic")
        entries = arc.charges(dev, "full", records("projection"), records("search"),
                              records("factors"), rank, mac)
        for field, value in entries.items():
            if isinstance(value, str):
                arc.require(cost[field] == value, field)
            else:
                arc.require(np.isclose(float(cost[field]), value, atol=1.e-10, rtol=1.e-12), field)


class TestFabricationArchive(unittest.TestCase):
    def test_ranking_ties_duplicate_counts_and_stale_keys(self):
        info, rows = {}, []
        for v in arc.VARIANTS:
            info[v] = dict(start="init_"+v, final="end_"+v, rows=[dict(chosen=True, L=[.05]*10)])
            for m, s in arc.SYSTEMS:
                for i, scenario in enumerate(arc.LABELS[s]):
                    rows.append(dict(device="circ_rot", variant=v, initial_key="init_"+v, key="end_"+v,
                                     mesh=m, scenario=scenario, project=.05, predicted=.05, refreshed=.05,
                                     selected_phase="project", selected_variant="free",
                                     seconds=1. if i == 0 else 0., residual=1.e-10))
        winner, _ = arc.select_rows(rows, info, "circ_rot")
        self.assertEqual(winner, ("project", "free"))
        for invalid in (dict(key="stale"), dict(selected_phase="trial"), dict(seconds=0.),
                        dict(residual=1.e-5), dict(project=.1)):
            with self.assertRaises(ValueError):
                arc.select_rows([{**rows[0], **invalid}, *rows[1:]], info, "circ_rot")
        with self.assertRaises(ValueError):
            arc.select_rows(rows+[rows[0]], info, "circ_rot")

    def test_search_charges(self):
        controls = [(m, "nominal", "anchor", 0., 1.) for m in arc.MESHES]
        controls += [(m, s, "adjoint" if r == 0 else "trial", 1.e-10, 3.)
                     for _ in range(2) for r in (0, 8, 24, 64, 128)
                     for m in (30, 40) for s in ("nominal", "mix_minus_1640", "plus5")]
        info = dict(device="circ_rot", variant="free", solves=controls)
        factors = arc.check_factors(info)
        self.assertEqual(len(factors), 62)
        self.assertEqual(sum(x["adjoint_rhs"] for x in factors), 280)
        self.assertEqual(sum(x["primal_rhs"] for x in factors), 124)
        for malformed in (controls[1:], list(reversed(controls)), controls+[controls[-1]],
                          [(*controls[0][:3], 1.e-5, 1.), *controls[1:]]):
            with self.assertRaises(ValueError):
                arc.check_factors(dict(info, solves=malformed))

    def test_complete_budget_and_layouts(self):
        check_full(arc.DATA, arc.ORDER)

    def test_tangent_only_counterfactual_on_the_observed_paths(self):
        records = arc.table(arc.DATA/"fab_search.csv")
        self.assertEqual(len(records), 180)
        groups = [records[j:j+5] for j in range(0, len(records), 5)]
        def choices(field):
            return [min(g, key=lambda q: (float(q[field]), int(q["radius"]))) for g in groups]

        linear, actual = choices("tangent_worst"), choices("worst")
        self.assertEqual([sum(int(r["radius"]) == i for r in actual) for i in arc.RAD], [2, 17, 13, 3, 1])
        self.assertEqual([sum(int(r["radius"]) == i for r in linear) for i in arc.RAD], [2, 4, 5, 7, 18])
        self.assertEqual(sum(a is b for a, b in zip(linear, actual)), 6)
        self.assertEqual(sum(float(r["worst"]) > float(g[0]["worst"]) for r, g in zip(linear, groups)), 21)
        gaps = [float(a["worst"])-float(b["worst"]) for a, b in zip(linear, actual)]
        self.assertGreaterEqual(min(gaps), 0)
        self.assertAlmostEqual(np.mean(gaps), .008070359, places=8)
        self.assertAlmostEqual(max(gaps), .029064132, places=8)
        self.assertEqual(sum(int(g[0]["moves"]) for g in groups), 174870)
        self.assertEqual(sum(int(g[-1]["conflicts"]) for g in groups), 220)


if __name__ == "__main__":
    unittest.main()
