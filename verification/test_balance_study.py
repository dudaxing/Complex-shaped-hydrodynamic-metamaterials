"""Independent numerical invariants for crossed channels, intervals and replay."""
import json
import unittest
from itertools import product
import numpy as np
from .balance_analysis import (DATA, PRIORITY, MESHES, REFERENCES, CROSS,
                               panels, generate, evidence, read, SETS)
from .balance_model import CASES, limits
from .balance_comp import Family, experiments
from .balance_probe import STEPS, FINE
from .balance_pipeline import plan


def table(name):
    return read(DATA/f"balance_{name}.csv")


class CoupledDerivatives(unittest.TestCase):
    def test_block_path(self):
        for suffix, steps in [("", STEPS), ("_fine", FINE)]:
            name = "probe"+suffix
            records = table(name)
            costs = table(name+"_cost")
            self.assertEqual(len(records), 96)
            self.assertEqual(len(costs), 108)
            self.assertLess(max(float(q["residual"]) for q in costs), 1.e-7)
            self.assertTrue(all(float(q["seconds"]) > 0 for q in costs))
            with np.load(DATA/f"balance_{name}.npz", allow_pickle=False) as f:
                for dev, m in product(PRIORITY, MESHES):
                    prefix = f"{dev}__M{m}__"
                    self.assertEqual(len(set(f[prefix+"cells"])), 2)
                    z, dz = (f[prefix+k] for k in ("z", "dz"))
                    np.testing.assert_equal(z.shape, (2, 7))
                    def at(rows):
                        G = rows[:, [0, 1, 1, 2]].reshape(-1, 2, 2)
                        C = rows[:, 3:].reshape(-1, 2, 2)
                        return np.sqrt(np.linalg.eigvalsh(G)[:, 1]+np.linalg.svd(C, compute_uv=False)[:, 0]**2)
                    drift = np.array([float(r["t"]) for r in costs if r["device"] == dev and int(r["mesh"]) == m])
                    np.testing.assert_equal(drift, [0., *(v for h in steps for v in (h, -h))])
                    for j, h in enumerate(steps):
                        a, b = f[prefix+"corners"+str(j)]
                        err = np.max(abs((a-b)/(2*h)-dz), axis=1)
                        approx = (at(a)-at(b))/(2*h)
                        for i, s in enumerate(("plus5", "plus5_short160")):
                            q, = [r for r in records if (r["device"], int(r["mesh"]), r["scenario"],
                                  float(r["step"])) == (dev, m, s, h)]
                            self.assertAlmostEqual(err[i], float(q["err_z"]), places=11)
                            self.assertAlmostEqual(abs(approx[i]-float(q["dL"])), float(q["err_L"]), places=10)
            if suffix:
                for k in ("err_L", "err_z"):
                    e = [max(float(r[k]) for r in records if float(r["step"]) == h) for h in steps]
                    self.assertLess(e[-1], 1.e-7)
                    self.assertTrue(1.8 < np.log2(e[0]/e[-1])/3 < 2.2)

    def test_probe_uses_actual_trajectory(self):
        with np.load(DATA/"balance_observations.npz") as obs, np.load(DATA/"balance_probe_fine.npz") as f:
            for d, m in product(PRIORITY, MESHES):
                p = f"{d}__M{m}__"
                idx = [i for i, (mesh, s) in enumerate(CASES) if mesh == m and s.startswith("plus5")]
                start = obs[d+"__guard_00__z"][idx]
                np.testing.assert_equal(start, f[p+"z"])
                np.testing.assert_equal(obs[d+"__guard_01__tangent"][idx]-start, f[p+"dz"])


class Study(unittest.TestCase):
    def test_continuous_replay(self):
        with np.load(DATA/"balance_comp_qr.npz") as h, np.load(DATA/"balance_switch_qr.npz") as w:
            matches = experiments({**dict(h), **dict(w)}, ("balance",))
            checks = table("switch_checks")
            self.assertEqual(len(checks), 24)
            self.assertLess(max(float(q["error"]) for q in checks), 1.e-10)
            for k, rows in matches.items():
                stored = table("switch_"+k)
                self.assertEqual(len(rows), len(stored))
                for a, b in zip(rows, stored, strict=True):
                    for key, val in a.items():
                        if key == "calls":
                            continue
                        if isinstance(val, str):
                            self.assertEqual(val, b[key])
                        else:
                            self.assertAlmostEqual(val, float(b[key]), delta=2.e-7)
            for q in matches["peaks"]:
                f = Family(w[f'balance_{q["mesh"]}_{q["wall"]}'])
                self.assertLessEqual(q["upper"]-q["lower"], 1.0001e-8)
                self.assertLessEqual(max(f.evaluate(t)["L"] for t in np.linspace(0, 1, 101)), q["upper"]+1.e-12)

    def test_replay_sources(self):
        data = panels()
        self.assertEqual(len(data), 3420)
        self.assertEqual(len(table("cross")), 240)
        self.assertEqual(len(SETS["holdout"]), 51)
        replay = table("replay")
        self.assertEqual(len(replay), 528)
        self.assertEqual(len(set((r["device"], r["mesh"], r["source"]) for r in replay)), 528)
        for q in replay:
            key = data[q["device"], "balance", int(q["mesh"]), "nominal"]["key"]
            self.assertEqual(q["key"], key)
            self.assertEqual(len(bytes.fromhex(q["checksum"])), 32)
            self.assertLess(float(q["residual"]), 1.e-7)
            self.assertEqual(int(q["reused_whole"])+int(q["fresh_solves"]), 1)
        for d, m, v in product(PRIORITY, MESHES, REFERENCES):
            key = data[d, v, m, "plus5"]["key"]
            sig = set()
            for g, case in zip((20, 40, 80, 160), CROSS, strict=True):
                q = data[d, v, m, case]
                self.assertEqual((q["key"], int(q["height_um"]), int(q["gap_um"])), (key, 1600-g, g))
                sig.add(q["field_sha256"])
                self.assertEqual(len(bytes.fromhex(q["field_sha256"])), 32)
            self.assertEqual(len(sig), 1)
            s = [r for r in table("direct") if r["device"] == d and r["key"] == key
                 and int(r["mesh"]) == m and r["scenario"] == CROSS[-1]]
            self.assertEqual(len(s), 1)
            self.assertAlmostEqual(float(s[0]["L"]), float(q["L"]), places=10)

    def test_interval_and_support(self):
        front = table("front")
        bank = {(r["device"],r["tag"]): r for r in front}
        scores = table("envelope")
        self.assertEqual(len(scores), 72)
        for q in scores:
            r = bank[q["device"],q["tag"]]
            self.assertLessEqual(int(q["certain"]), int(r["feasible"]))
            self.assertLessEqual(int(r["feasible"]), int(q["possible"]))
            for k in ("N", "W", "R", "score"):
                self.assertLessEqual(float(q[k+"_lower"]), float(r[k])+1.e-9)
                self.assertLessEqual(float(r[k]), float(q[k+"_upper"])+1.e-9)
        for r in table("paths"):
            pool = [q for q in front if q["device"] == r["device"] and int(q["functional"])
                    and float(q["N"]) <= float(r["nominal_limit"]) and float(q["R"]) <= float(r["regret_limit"])]
            self.assertEqual(len(pool), int(r["count"]))
            self.assertAlmostEqual(min(float(q["W"]) for q in pool), float(r["W"]), places=12)
        for r in table("errors"):
            for k, field in (("L", "L"), ("F", "F"), ("J", "C"), ("b", "C")):
                self.assertLessEqual(float(r["err_"+k]), float(r["bound_"+field])+1.e-10)

    def test_continuous_functions(self):
        from .balance_continuous import Branch, TOL_L, TOL_F
        from .balance_model import anchor
        front = table("front")
        direct = table("direct")
        branches = table("continuous")
        self.assertEqual(len(branches), 48)
        with np.load(DATA/"balance_observations.npz", allow_pickle=False) as obs, \
                np.load(DATA/"balance_continuous.npz", allow_pickle=False) as cache:
            self.assertEqual(set(cache), {q["code"] for q in branches})
            for d, m, v, channel in product(PRIORITY, MESHES, ("guard", "balance"), ("nominal", "plus5")):
                code = f"{d}_{v}_{m}_{channel}"
                q, = [r for r in branches if r["code"] == code]
                self.assertLess(float(q["error"]), 1.e-10)
                self.assertEqual(len(bytes.fromhex(q["field_sha256"])), 32)
                f = Branch(cache[code], d, obs[d+"__goal"])
                tag = anchor(d, v) if v == "guard" else next(
                    r["tag"] for r in front if r["device"] == d and int(r["chosen"]))
                rows = [r for r in direct if r["device"] == d and int(r["mesh"]) == m]
                cap = max(float(r["F"]) for r in rows if r["tag"] == "fab")
                self.assertAlmostEqual(cap, float(q["cap"]), places=10)
                end = "short160" if channel == "nominal" else "plus5_short160"
                for i, name in enumerate((channel, end)):
                    r, = [x for x in rows if x["tag"] == tag and x["scenario"] == name]
                    self.assertEqual(q["key"], r["key"])
                    for k, y in zip(("L", "F"), f.point(i)[:2]):
                        self.assertAlmostEqual(y, float(r[k]), delta=1.e-10)
                        self.assertAlmostEqual(y, float(q[k+str(i)]), delta=1.e-10)
                sampled = np.array([f.point(t)[:2] for t in np.linspace(0, 1, 33)])
                for i, (k, tol) in enumerate((("L", TOL_L), ("F", cap*TOL_F))):
                    lo, hi = float(q[k+"_lower"]), float(q[k+"_upper"])
                    self.assertGreaterEqual(hi, lo)
                    self.assertLessEqual(hi-lo, tol+1.e-12)
                    self.assertLessEqual(np.max(sampled[:, i]), hi+1.e-12)
                    self.assertAlmostEqual(f.point((float(q[k+"_gap"])/160.)**3)[i], lo, delta=1.e-10)

    def test_transfer_and_choices(self):
        effects = table("effects")
        self.assertEqual(len(effects), 144)
        for r in effects:
            gain = float(r["delta_L2"])
            self.assertAlmostEqual(gain, sum(float(r[k]) for k in ("exterior", "scale", "angle", "skew")),
                                   delta=1.e-11)
        checks = table("transfer")
        self.assertEqual(len(checks), 24)
        self.assertEqual({(q["device"], int(q["mesh"]), q["scenario"]) for q in checks},
                         set(product(PRIORITY, MESHES, ("minus5", "mix_minus_1560_0"))))
        for q in checks:
            for k in ("L", "F"):
                self.assertAlmostEqual(float(q["delta_"+k]), float(q["predicted_"+k])-float(q["direct_"+k]))
        grid = table("toggles")
        self.assertEqual(len(grid), 48)
        self.assertEqual({(q["device"], int(q["cross"]), int(q["nominal"]), int(q["regret"])) for q in grid},
                         set(product(PRIORITY, (0, 1), (0, 1), (0, 1))))
        for d in PRIORITY:
            entries = [q for q in grid if q["device"] == d]
            for r in entries:
                if r["cross"] == r["nominal"] == r["regret"] == "1":
                    self.assertEqual(r["chosen"], "1")
                if r["cross"] == r["nominal"] == "1" and r["tag"]:
                    self.assertEqual(r["feasible"], "1")
                for q in entries:
                    if q["cross"] >= r["cross"] and q["nominal"] >= r["nominal"]:
                        self.assertLessEqual(int(q["valid"]), int(r["valid"]))

    def test_weight_regions(self):
        from .balance_weights import audit
        from fractions import Fraction
        front = table("front")
        parts, summary = audit(front)
        self.assertEqual(len(summary), 6)
        self.assertEqual(len(parts), len(table("weight_intervals")))
        for a, b in zip(parts, table("weight_intervals"), strict=True):
            self.assertEqual(a, b)
        for d in PRIORITY:
            group = [q for q in parts if q["device"] == d]
            self.assertEqual(group[0]["lo"], "0")
            self.assertEqual(group[-1]["hi"], "1")
            for a, b in zip(group, group[1:]):
                self.assertEqual(a["hi"], b["lo"])
                self.assertEqual(a["right"], b["left"])
            valid = [r for r in front if r["device"] == d and int(r["feasible"])]
            protected = [r for r in valid if int(r["protected"])]
            cap, n, _, w, ref = limits(d)
            for r in group:
                t = float((Fraction(r["lo"])+Fraction(r["hi"]))/2)
                def objective(q):
                    x, y, z = float(q["N"])/n, float(q["W"])/w, float(q["R"])
                    return max(x, y, 1+t*(z-1))+.12*(x+y+z)
                pool = protected or valid
                best = min(objective(q) for q in pool)
                chosen, = [v for v in pool if v["tag"] == r["middle"]]
                self.assertAlmostEqual(objective(chosen), best, delta=1.e-12)

    def test_evidence_and_arithmetic(self):
        self.assertEqual(evidence(), json.loads((DATA/"balance_evidence.json").read_bytes()))
        for k, outputs in generate().items():
            saved = table(k)
            self.assertEqual(len(outputs), len(saved))
            for a, b in zip(outputs, saved, strict=True):
                for name, v in a.items():
                    if isinstance(v, str):
                        self.assertEqual(b[name], v)
                    else:
                        self.assertAlmostEqual(float(b[name]), v, delta=1.e-9*max(1., abs(v)))
        commands = list(plan(DATA.parent, 3, 2))
        self.assertEqual([q[2] for q in commands if q[0] == "balance_batch"], ["front", "local", "checks"])


if __name__ == "__main__":
    unittest.main()
