"""Independent checks of the historical tolerance audit and the optimization interface."""
import cmath
import math
import unittest
from itertools import product

from . import bridge_model as opt
from . import bridge_tol as audit


def physical(q, r, prefix=""):
    """Reference implementation in mm, mL and degrees, with a complex rotation phasor."""
    d = q["device"]
    area_mm2 = .04*(int(r["height_um"])+int(r["gap_um"]))
    speed = (1.624*1000/60)/area_mm2*1000
    e, j, gain, theta = (float(q[prefix+k]) for k in ("E", "J", "gain", "angle_deg"))
    if d.endswith("rot"):
        target = 60 if d == "circ_rot" else 22.5
        f = abs(cmath.exp(math.radians(theta)*1j)-cmath.exp(math.radians(target)*1j))
    elif d.endswith("conc"):
        f = abs(gain-(1.5 if d == "circ_conc" else math.sqrt(math.e)))
    else:
        f = e
    return {"L": speed*math.sqrt(e**2+j**2), "F": speed*f}


class HistoricalTolerance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.replay = audit.compute()
        cls.rows = cls.replay["thresholds"]

    def test_archive(self):
        self.assertEqual({k: len(v) for k, v in self.replay.items()},
                         dict(units=57, thresholds=54, bounds=216, error=1080, path=143))
        for k, rows in self.replay.items():
            for row, stored in zip(rows, audit.read(audit.DATA/f"bridge_tol_{k}.csv"), strict=True):
                self.assertEqual(row.keys(), stored.keys())
                for name, value in row.items():
                    if isinstance(value, float):
                        self.assertAlmostEqual(value, float(stored[name]), delta=1.e-10)
                    else:
                        self.assertEqual(str(value), stored[name])

    def test_anchor_and_optimizer(self):
        prior = audit.records("adjudication")
        history = opt.prior()
        for d in audit.ORDER:
            group = [r for r in prior if r["device"] == d and r["stage"] == "panel" and r["mode"] == "strict"]
            self.assertEqual(len(group), 3)
            best = min(group, key=lambda r: float(r["score"]))
            self.assertEqual(best["name"], opt.origin(d, "inc"))
            for r in self.rows:
                if r["device"] != d:
                    continue
                self.assertEqual((r["reference"], r["reference_key"]), (best["name"], best["key"]))
                bank = [history[d, r["variant"], m, s] for m, s in opt.LEVELS["panel"]]
                stats, *_ = opt.criterion(d, *opt.values(d, bank), stage="panel")
                for key, value in zip(("max_L", "max_F"), stats[-2:], strict=True):
                    self.assertAlmostEqual(r[key], value, delta=1.e-10)
        self.assertEqual(opt.EPS, audit.LIMIT)
        self.assertEqual(tuple(opt.COSTS), audit.GRID)

    def test_physical_reconstruction(self):
        def key(q):
            return q["device"], q["variant"], int(q["mesh"]), q["scenario"]

        raw = {key(r): r for stem in ("floor", "coop") for r in audit.read(audit.DATA/f"{stem}_panel.csv")}
        obs = {key(q): physical(q, raw[key(q)]) for q in audit.records("matched")}
        pred = {idx: physical(q, q, "estimate_") for idx, q in raw.items()}
        self.assertEqual(len(obs), 6156)
        for r in self.rows:
            d, v, h = r["device"], r["variant"], r["reference"]
            excess = {(m, s, k): obs[d, v, m, s][k]-obs[d, h, m, s][k]
                      for m, s, k in product((30, 40), {i[-1] for i in obs}, ("L", "F"))}
            self.assertEqual(len(excess), 228)
            self.assertAlmostEqual(max(0, *excess.values()), r["tau"], delta=1.e-10)
            self.assertAlmostEqual(excess[r["mesh"], r["active"], r["metric"]], max(excess.values()),
                                   delta=1.e-10)
            self.assertEqual(sum(x > .1 for x in excess.values()), r["n_exceed"])
            for m in (30, 40):
                cap = max(0, *(x for idx, x in excess.items() if idx[0] == m))
                self.assertAlmostEqual(r[f"tau{m}"], cap, delta=1.e-10)
        for r in self.replay["error"]:
            d, m, s, k = (r[name] for name in ("device", "mesh", "scenario", "metric"))
            for name, bank in (("direct_delta", obs), ("prediction_delta", pred)):
                delta = bank[d, r["variant"], m, s][k]-bank[d, r["reference"], m, s][k]
                self.assertAlmostEqual(delta, r[name], delta=1.e-10)

    def test_stress(self):
        for r in self.rows:
            parts = [p for p in self.replay["bounds"]
                     if p["device"] == r["device"] and p["variant"] == r["variant"]]
            self.assertEqual(len(parts), 4)

            def limit(signs, gamma=1.):
                return max(0., *(max(p["direct_max"], p["forecast_max"]+gamma*t*p["scale"])
                                 for p, t in zip(parts, signs, strict=True)))

            corners = [limit(t) for t in product((-1, 1), repeat=4)]
            self.assertAlmostEqual(min(corners), r["tau_lower"], delta=1.e-10)
            self.assertAlmostEqual(max(corners), r["tau_upper"], delta=1.e-10)
            self.assertLessEqual(min(corners), r["tau"])
            self.assertLessEqual(r["tau"], max(corners))
            if r["budget_ratio"] != "":
                self.assertAlmostEqual(limit([1]*4, r["budget_ratio"]), .1, delta=1.e-10)
                self.assertGreater(limit([1]*4, r["budget_ratio"]+1.e-6), .1)
        grid = [r for r in self.replay["path"] if r["device"] == "all" and r["fixed"]]
        self.assertEqual([r["pass_both"] for r in grid], [6, 7, 10, 26, 34, 47, 51])
        self.assertEqual([r["pass_upper"] for r in grid], [6, 6, 8, 17, 28, 44, 50])
        self.assertEqual(len({r["key"] for r in self.rows}), 53)

    def test_rotation(self):
        def chord(x):
            return abs(1.-cmath.exp(1j*math.radians(x)))

        for theta, eps in product((0., 5., 27., 159., 179.9, 180.), (0., .0003, .04, 2.2)):
            cap = audit.angle_limit(theta, eps)
            self.assertAlmostEqual(chord(cap), min(2., chord(theta)+eps), delta=1.e-12)
            self.assertAlmostEqual(audit.equivalent("comp_rot", "F", cap), chord(cap), delta=1.e-12)
        for invalid in (-1., 181., math.inf, math.nan):
            with self.assertRaises(ValueError):
                audit.equivalent("circ_rot", "F", invalid)
