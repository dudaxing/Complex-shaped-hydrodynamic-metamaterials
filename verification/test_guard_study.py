"""Functional identities and independent checks of matched manufacturing data."""
import json
import unittest
import numpy as np

from .guard_model import (from_logs, history, function, polar_b, assessment, reduce_cases, reference,
                          STARTS, SLOTS, PRIORITY, TOL)
from .guard_error import compare, polar
from .guard_analysis import generate, evidence, panels, subset, ARMS, SETS
from .guard_pipeline import plan
from .guard_search import protected
from .guard_refine import reserve
from .fab_panel import read, DATA, STRESS
from .joint_search import MESHES


class FunctionalIdentities(unittest.TestCase):
    def test_polar_and_wrap(self):
        rng = np.random.default_rng(1836)
        for d, degree in (("circ_rot", 60.), ("comp_rot", 22.5)):
            self.assertAlmostEqual(function(d, None, degree+359.9, None), .1)
            t = np.radians(degree)
            goal = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
            for _ in range(60):
                C = goal+.16*rng.normal(size=(2, 2))
                self.assertGreater(np.linalg.det(C), 0)
                u, v = polar(C)
                b = np.linalg.norm(v)
                gain = np.sqrt(np.linalg.det(C))
                theta = np.degrees(np.arctan2(*u[::-1]))
                J = np.linalg.norm(C-goal, 2)
                self.assertAlmostEqual(polar_b(d, theta+360., gain, J), b, places=11)
                self.assertAlmostEqual(np.linalg.norm(C, 2), np.linalg.norm(u)+b, places=12)
                self.assertAlmostEqual(np.linalg.norm(u-goal[:, 0])+b, J, places=12)

    def test_source_failure(self):
        d = "circ_rot"
        base = history(d, "fab")
        for change in (dict(L=np.nan), dict(E=-.1), dict(gain=0), dict(angle_deg=np.inf),
                       dict(J=1), dict(scenario="missing")):
            with self.assertRaises((ArithmeticError, ValueError)):
                from_logs(d, [{**base[0], **change}]+base[1:])
        for d in PRIORITY:
            measured = reduce_cases(*from_logs(d, history(d, "fab")))
            self.assertEqual(assessment(d, measured)["feasible"], 1)
            n, w, bounds = measured
            for k in range(len(bounds)):
                b = bounds.copy()
                b[k] *= 1+1.e-8
                self.assertFalse(assessment(d, (n, w, b))["feasible"])

    def test_synthetic_envelope(self):
        rng = np.random.default_rng(43)
        for d in ("circ_cloak", "circ_conc", "circ_rot"):
            theta = np.pi/3 if d == "circ_rot" else 0.
            g = 1.5 if d == "circ_conc" else 1.
            target = g*np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
            for _ in range(60):
                z = np.r_[.01, .002, .005, rng.normal(size=4)*.1]
                real = target+z[3:].reshape(2, 2)+rng.normal(size=(2, 2))*.05
                E, J = .08, np.linalg.norm(real-target, 2)
                u, v = polar(real)
                f = function(d, E, np.degrees(np.arctan2(*u[::-1])), np.sqrt(np.linalg.det(real)))
                report = compare(d, z, target, dict(E=E, J=J, F=f, L=np.hypot(E, J), b=np.linalg.norm(v),
                                                  **dict(zip(("Cxx", "Cxy", "Cyx", "Cyy"), real.flat))))
                self.assertLessEqual(report["err_F"], report["bound_F"]+1.e-11)

    def test_menu_protection_and_margin(self):
        cur = np.zeros(2500, int)
        moves = np.array([[50*32+25, 1], [50*37+25, 1], [50*32+24, 2]])
        params = np.array([[1., 0.], [.9, 0.], [1.1, 0.]])
        valid = protected(cur, moves, [(0,), (1,), (0, 2), (2,)], params)
        self.assertEqual(valid.tolist(), [False, True, False, True])
        rows = [dict(key=str(i), N=.1, W=w, max_ratio=u)
                for i, (u, w) in enumerate(((.998, .11), (.996, .12), (1., .1), (.80, .14)))]
        self.assertEqual(reserve(rows, set()), 1)
        self.assertEqual(reserve(rows, {"1"}), 3)
        with self.assertRaises(ValueError):
            reserve(rows, {str(i) for i in range(4)})

    def test_pipeline_order(self):
        phases = list(plan(DATA.parent/"sample", 3, 2))
        self.assertEqual(sum(p[0] == "guard_refine" for p in phases), 2)
        self.assertEqual(sum(p[0] == "guard_replay" and "--devices" in p for p in phases), 7)
        self.assertEqual([p[0] for p in phases[-2:]], ["guard_analysis", "plot_guard"])


class PublishedStudy(unittest.TestCase):
    def test_checksum_and_tables(self):
        self.assertEqual(evidence(), json.loads((DATA/"guard_evidence.json").read_bytes()))
        for name, records in generate().items():
            saved = read(DATA/f"guard_{name}.csv")
            self.assertEqual(len(records), len(saved), name)
            for r, item in zip(records, saved, strict=True):
                self.assertEqual(set(r), set(item), name)
                for k, v in r.items():
                    if isinstance(v, str):
                        self.assertEqual(item[k], v)
                    else:
                        self.assertAlmostEqual(float(item[k]), float(v), delta=1.e-9)

    def test_matched_direct_guards(self):
        data = panels()
        self.assertEqual(len(data), 4*6*106)
        direct = read(DATA/"guard_front.csv")
        summary = read(DATA/"guard_summary.csv")
        for d in PRIORITY:
            pool = subset(direct, d)
            self.assertEqual([r["tag"] for r in pool], [*STARTS, *SLOTS, "update"])
            winner, = [r for r in pool if int(r["chosen"])]
            for v in ARMS:
                ref, = [r for r in subset(summary, d) if r["variant"] == v]
                self.assertEqual(ref["key"], (winner if v == "guard" else next(r for r in pool if r["tag"] == v))["key"])
                cases = [data[d, v, m, s] for m in MESHES for s in STRESS]
                self.assertEqual(max(float(q["L"]) for q in cases), float(ref["W"]))
                for metric, state in SETS.items():
                    field = "L10" if metric in ("ten", "train", "enhanced") else "L"
                    self.assertAlmostEqual(max(float(q[field]) for q in cases if q["scenario"] in state),
                                           float(ref[metric]), places=11)
            self.assertLessEqual(float(winner["W"]), reference(d)[1]+1.e-11)
            for m in MESHES:
                for s, k in (("nominal", "F"), ("nominal", "L"), ("plus5", "L")):
                    self.assertLessEqual(float(data[d, "guard", m, s][k]),
                                         float(data[d, "fab", m, s][k])*(1+TOL)+1.e-12)
                peak = lambda v: max(data[d, v, m, s]["F10"] for s in SETS["train"])
                self.assertLessEqual(peak("guard"), peak("fab")*(1+TOL)+1.e-12)

    def test_equal_m40_repeats(self):
        extra = read(DATA/"guard_repeat.csv")
        self.assertEqual(len(extra), 6)
        ref = {r["device"]: r for r in read(DATA/"guard_mac.csv")
               if r["role"] == "checks" and r["mesh"] == "40" and r["state"] == "mix_minus_1560_0"}
        self.assertEqual(set(ref), set(PRIORITY))
        self.assertEqual({q["device"] for q in extra}, set(PRIORITY))
        for q in extra:
            p = ref[q["device"]]
            for k in ("field_sha256", "key", "mesh", "state", "nnz", "ndof"):
                self.assertEqual(p[k], q[k])
            self.assertEqual(q["initial_seconds"], p["seconds"])
            self.assertNotEqual(q["seconds"], p["seconds"])
            for k in ("residual_x", "residual_y"):
                self.assertLess(float(q[k]), 1.e-7)

    def test_differentials_and_intervals(self):
        records = read(DATA/"guard_derivative.csv")
        self.assertEqual(len(records), 300)
        for col in ("error_E", "error_theta", "error_gain", "error_b"):
            curve = np.array([float(r[col]) for r in records]).reshape(60, 5).max(axis=0)
            self.assertLess(curve[-1], 1.e-8)
            self.assertLess(curve[-1], max(1.e-12, curve[0]/100.))
        front = read(DATA/"guard_front.csv")
        errors = read(DATA/"guard_errors.csv")
        self.assertEqual(len(errors), 720)
        for q in read(DATA/"guard_envelope.csv"):
            true, = [r for r in front if (r["device"], r["tag"]) == (q["device"], q["tag"])]
            self.assertLessEqual(int(q["certain"]), int(true["feasible"]))
            self.assertLessEqual(int(true["feasible"]), int(q["possible"]))
            for metric in ("N", "W"):
                actual = float(true[metric])
                self.assertLessEqual(float(q[metric+"_lower"]), actual+1.e-10)
                self.assertLessEqual(actual, float(q[metric+"_upper"])+1.e-10)
            if q["method"] == "z":
                self.assertAlmostEqual(float(true["pred_max_ratio"]), float(q["ratio"]), places=9)
                self.assertEqual(true["pred_feasible"], q["point"])


if __name__ == "__main__":
    unittest.main()
