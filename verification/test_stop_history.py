"""Independent checks of the historical paths, finite stopping rules and budget minima."""
from collections import defaultdict
import unittest
import numpy as np
from .active_model import DATA, ALL, ORDER, LEVELS, TOL, EPS, rows, read, process
from .active_mac import siblings
from .stop_history import signed_risk, check_files


def table(tag):
    return read(DATA/f"stop_history_{tag}.csv")


def grids(d):
    """Enumerate legal packet masks, then calculate each objective in parallel.

    Each panel source can have at most two actions. Truth, anchored predictions
    and the initial panel are loaded directly from the old observation tables.
    No production ranking, eligibility, action-update or minimization is used.
    """
    offers = [q for q in rows("actions") if q["strategy"] == "active" and q["device"] == d]
    order = [(int(x["wave"]), int(x["mesh"])) for x in offers]
    masks = ((np.arange(2**len(order))[:, None] >> np.arange(len(order))) & 1).astype(bool)
    seen = {}
    for k, q in enumerate(offers):
        block = q["mesh"], q["source"]
        if q["kind"] == "complete":
            masks = masks[~masks[:, k] | masks[:, seen[block]]]
        else:
            seen[block] = k
    grid = LEVELS["panel"]
    panel = {(q["variant"], int(q["mesh"]), q["scenario"]): q for q in rows("panel") if q["device"] == d}
    acq = {(q["variant"], int(q["mesh"]), q["scenario"]): q for q in rows("acquired") if q["device"] == d}
    radii = {(q["variant"], int(q["mesh"]), q["metric"]): q for q in rows("radii") if q["device"] == d}
    sealed = {q["variant"]: q for q in rows("profiles") if q["device"] == d and q["stage"] == "direct17"}
    cap = {q["variant"]: q for q in rows("profiles")
           if q["device"] == d and q["strategy"] == "active" and q["stage"] == "locked"}

    def field(metric, variant):
        values = np.zeros((len(masks), len(grid)))
        upper = np.zeros_like(values)
        for j, (m, s) in enumerate(grid):
            q = panel[variant, m, s]
            values[:, j] = float(q[metric])
            if variant != "inc" and q["method"] != "direct":
                upper[:, j] = float(radii[variant, m, metric]["high"])
        for k, q in enumerate(offers):
            m = int(q["mesh"])
            for s in siblings(q["source"]):
                j = grid.index((m, s))
                obs = acq[variant, m, s]
                if variant in q["buy"].split():
                    values[masks[:, k], j] = float(obs[metric])
                    upper[masks[:, k], j] = 0.
                elif q["kind"] == "anchor":
                    values[masks[:, k], j] = float(obs["anchor_"+metric])
                    upper[masks[:, k], j] = float(radii[variant, m, metric]["anchored"])
        return values, upper

    speeds = np.array([1.624e6/60./.04/sum(process(s)[2:4]) for m, s in grid])
    base_l = field("L", "inc")[0]
    base_f = field("F", "inc")[0]
    def theta(f):
        return 2*np.sin(f*np.pi/360) if d.endswith("rot") else f
    score, feasible, dimensions = [], [], []
    for v in ALL:
        loss, up_l = field("L", v)
        func, up_f = field("F", v)
        dl = (loss-base_l)*speeds
        df = (theta(func)-theta(base_f))*speeds
        w, k = loss.max(axis=1), func.max(axis=1)/base_f.max(axis=1)
        n, s, x, hard = [float(sealed[v][name]) for name in ("N", "S", "X", "hard")]
        ratio = n/float(sealed["inc"]["N"])
        worst = w/base_l.max(axis=1)
        a = (loss/base_l).mean(axis=1)
        ok = (hard <= 1+TOL) & (np.maximum(worst, k) <= 1+TOL)
        safe = np.maximum(dl+up_l, df+up_f).max(axis=1) <= EPS+10*TOL
        feasible.append(ok & safe)
        dn, fn = dl.max(axis=1), df.max(axis=1)
        score.append(np.maximum(np.maximum(worst, k), max(ratio, s, x)) +
                     .30*ratio+.45*worst+.50*s+.19*x+.24*a+.25*k+.012*(dn+fn))
        dimensions.append(np.stack(np.broadcast_arrays(n, w, s, x, a, k, dn, fn), axis=-1))
    feasible = np.asarray(feasible)
    score = np.asarray(score)
    dims = np.asarray(dimensions)
    choices = np.argmin(np.where(feasible, score, np.inf), axis=0)
    match = choices == ALL.index(next(x for x in ALL if int(cap[x]["chosen"])))
    targets = {"winner": match}
    def same(name, matrix):
        target = np.array([int(cap[x][name]) for x in ALL], dtype=bool)[:, None]
        return (matrix == target).all(axis=0)
    for name, cols in (("front", 8), ("nw", 2)):
        front = feasible.copy()
        for i in range(len(ALL)):
            x = dims[i, :, :cols]
            dominates = ((dims[:, :, :cols] <= x).all(axis=2)
                         & (dims[:, :, :cols] < x).any(axis=2) & feasible)
            front[i] &= ~dominates.any(axis=0)
        match = match & same(name, front)
        if name == "front":
            targets["winner_and_front"] = match
    targets["all"] = match & same("feasible", feasible)
    return masks, order, targets


class History(unittest.TestCase):
    def test_cost_floor(self):
        report = table("witness")
        stats = defaultdict(lambda: np.zeros(4, dtype=int))
        self.assertEqual(len(report), 36)
        for d in ORDER:
            mask, order, targets = grids(d)
            n30 = mask[:, [m == 30 for t, m in order]].sum(axis=1)*4
            n40 = mask.sum(axis=1)*4-n30
            for q in report:
                if q["device"] != d:
                    continue
                target = targets[q["objective"]]
                subset = np.array([f"{i}@{m}" in q["witness"].split() for i, m in order])
                idx, = np.flatnonzero((mask == subset).all(axis=1))
                self.assertTrue(target[idx])
                self.assertEqual((n30[idx], n40[idx]), (int(q["n30"]), int(q["n40"])))
                first, second = (n30+n40)[target].min(), n30[target].min()
                self.assertEqual((first, second), (int(q["min_total"]), int(q["min30"])))
                self.assertEqual(int(q["cheaper"]), (n30+n40 < first).sum())
                self.assertEqual(int(q["fewer30"]), (n30 < second).sum())
                stats[q["constraint"], q["objective"]] += (n30[idx], n40[idx], first, second)
        for (constraint, objective), (a, b, lo, grid) in stats.items():
            if constraint == "free":
                self.assertEqual(a+b, lo)
            else:
                self.assertEqual(a, b)
                self.assertEqual(a, max(4*((lo//4+1)//2), grid))

    def test_prefixes(self):
        check_files()
        values = table("devices")
        ref = {(q["strategy"], int(q["wave"]), q["device"]): q
               for q in rows("curves") if q["reference"] == "common"}
        counts = {(q["strategy"], int(q["wave"]), q["device"]): q for q in rows("sequence")}
        self.assertEqual(len(values), 126)
        for q in values:
            wave = int(q["wave"])
            p = q["strategy"] if wave >= 0 else "shared"
            key = p, wave, q["device"]
            r = ref[key]
            for k in ("variant", "optimum", "admitted", "hit", "n30", "n40"):
                self.assertEqual(r[k], q[k])
            self.assertAlmostEqual(float(r["regret"]), float(q["regret"]), 12)
            self.assertEqual(r["total"], q["spent"])
            if wave >= 0:
                for f, s in (("elig", "feasible_n"), ("front", "front_n"), ("nw", "nw_n"),
                             ("possible", "possible_n")):
                    self.assertEqual(q[f], counts[key][s])
        for q in rows("comparison"):
            if q["reference"] == "common" and q["stage"] == "locked":
                x, = [r for r in values if (r["strategy"], r["spent"], r["device"]) ==
                      (q["strategy"], "192", q["device"])]
                for a, b in (("elig", "accept"), ("front", "pareto"), ("nw", "nw")):
                    for side in ("_fp", "_fn"):
                        self.assertEqual(q[b+side], x[a+side])

    def test_risk_and_credit(self):
        def loss(t):
            return max(t/EPS-1, 0.) + int(t > EPS+10*TOL) + .02*t/EPS
        for lo in (-.2, .08, .10, .11):
            for hi in (.11, .23, .5):
                self.assertAlmostEqual(.5*(loss(hi)-loss(lo)), sum(signed_risk(lo, hi)), 13)
        old = {(r["strategy"], r["wave"], r["device"], r["mesh"]): r for r in rows("actions")}
        quotes = table("quotes")
        self.assertEqual(len(quotes), 168)
        for q in quotes:
            r = old[q["strategy"], q["wave"], q["device"], q["mesh"]]
            self.assertEqual(q["source"], r["source"])
            if q["strategy"] in ("active", "full", "balanced"):
                self.assertAlmostEqual(float(r["weight"])*int(r["cost"]), float(q["proxy"]), 10)
            self.assertAlmostEqual(sum(float(q[name]) for name in ("threshold", "excess", "spread")),
                                   float(q["proxy"]), 11)
        credit = table("credit")
        self.assertEqual(len(credit), 48)
        steps = [r for r in table("waves") if r["strategy"] == "active"]
        for prev, nxt in zip(steps, steps[1:]):
            group = [r for r in credit if r["wave"] == nxt["wave"]]
            for k in ("regret", "hit", "elig_fn", "front_fn", "nw_fn"):
                sign = 1 if k == "hit" else -1
                self.assertAlmostEqual(sum(float(q[k+"_share"]) for q in group),
                                       sign*(float(nxt[k])-float(prev[k])), 11)

    def test_stress(self):
        groups = defaultdict(list)
        for r in table("stress"):
            groups[r["strategy"], r["mode"], r["rule"]].append(r)
        self.assertEqual(len(groups), 45)
        old = rows("sensitivity")
        for (p, mode, rule), items in groups.items():
            self.assertAlmostEqual(sum(float(r["mass"]) for r in items), 1., 10)
            self.assertEqual(float(items[0]["left"]), 0.)
            self.assertEqual(float(items[-1]["right"]), .20)
            self.assertTrue(all(x["right"] == y["left"] for x, y in zip(items, items[1:])))
            self.assertTrue(all(float(x["mass"]) > 0 for x in items))
            cap = groups[p, mode, "cap"]
            for r, last in zip(items, cap, strict=True):
                self.assertEqual(r["left"], last["left"])
                v, w, y = (t.split() for t in (r["chosen"], last["chosen"], r["target"]))
                self.assertEqual(int(r["early_miss"]), int(any(
                    a != c and b == c for a, b, c in zip(v, w, y, strict=True))))
                if rule in ("cap", "start"):
                    step = p if rule == "cap" else "shared"
                    t = (float(r["left"])+float(r["right"]))/2
                    found = {q["device"]: q for q in old if (q["strategy"], q["mode"]) == (step, mode)
                             and float(q["left"]) <= t < float(q["right"])}
                    self.assertEqual(v, [found[d]["variant"] for d in ORDER])
                    self.assertEqual(y, [found[d]["optimum"] for d in ORDER])
            base, = [x for x in items if float(x["left"]) == EPS]
            if rule == "frozen" and int(base["spent"]) < 192:
                self.assertEqual(base["challengers"], "0")
