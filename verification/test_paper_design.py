"""Unit tests for the recommended paper-mainline design CLI and offline inspector."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from . import paper_design as pd
from .neighbor_fields import geometry_id


def _synthetic_layout(seed):
    sid = np.zeros((50, 50), dtype=np.int32)
    params = np.zeros((50, 50, 9), dtype=np.float64)
    params[..., :2] = 0.56
    sid[10 + seed, 10 + seed] = 1
    params[10 + seed, 10 + seed, 0] = 0.45 + 0.01 * seed
    params[10 + seed, 10 + seed, 1] = 0.45 + 0.01 * seed
    return sid, params


class TestPaperDesignOffline(unittest.TestCase):
    def test_benchmark_summary_structure_and_ordering(self):
        rows = pd.summarize_benchmark()
        self.assertEqual(len(rows), 7)
        by_key = {(r["track"], r["stage"], r["method"]): r for r in rows}

        legacy = by_key[("mainline", "plain", "legacy")]
        common = by_key[("mainline", "plain", "shared")]
        screen = by_key[("mainline", "plain", "screen")]
        cert = by_key[("mainline", "plain", "adaptive")]
        si_int = by_key[("SI", "integral", "active")]

        # Recommended lightweight mainline beats M20-only baseline on regret & fine-grid L.
        self.assertLess(common["mean_R"], legacy["mean_R"])
        self.assertLess(common["max_R"], legacy["max_R"])
        self.assertLess(common["mean_L35"], legacy["mean_L35"])
        self.assertAlmostEqual(common["mean_r6_calls"], 12.0, places=6)
        self.assertAlmostEqual(common["mean_lift_calls"], 0.0, places=6)
        self.assertAlmostEqual(screen["mean_lift_calls"], 0.0, places=6)
        self.assertGreater(cert["mean_lift_calls"], 0.0)

        # SI integral/active includes held-out M40 and is significantly heavier than common.
        self.assertIsNotNone(si_int["mean_L40"])
        self.assertGreater(si_int["mean_proxy_sec"], 1.5 * common["mean_proxy_sec"])

        table = pd.format_benchmark_table(rows)
        self.assertIn("plain / common", table)
        self.assertIn("SI: integral / active", table)

    def test_inspect_arm_and_exclusive_export(self):
        arrays, metrics, meta = pd.inspect_arm("circ_cloak_free", policy="common")
        self.assertEqual(meta["track"], "mainline")
        self.assertEqual(meta["limit_method"], "shared")
        self.assertEqual(arrays["unit_shape_id"].shape, (50, 50))
        self.assertEqual(arrays["unit_params"].shape, (50, 50, 9))
        self.assertEqual(
            geometry_id(arrays["unit_shape_id"], arrays["unit_params"]),
            meta["key"],
        )
        self.assertEqual([m["mesh"] for m in metrics], [20, 25, 30, 33, 35, 40])

        # SI inspection path
        si_arrays, si_metrics, si_meta = pd.inspect_arm(
            "circ_cloak_free", si_stage="mixed", si_policy="active"
        )
        self.assertEqual(si_meta["track"], "SI")
        self.assertEqual([m["mesh"] for m in si_metrics], [20, 25, 30, 35, 40])
        self.assertEqual(
            geometry_id(si_arrays["unit_shape_id"], si_arrays["unit_params"]),
            si_meta["key"],
        )

        # CLI inspect + exclusive export
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "layout.npz"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = pd.main(["inspect", "--arm", "circ_cloak_free", "--output", str(out)])
            self.assertEqual(rc, 0)
            self.assertTrue(out.is_file())
            with np.load(out, allow_pickle=False) as loaded:
                self.assertEqual(loaded["key"].item(), meta["key"])
                self.assertEqual(loaded["unit_shape_id"].shape, (50, 50))
            # Exclusive write refuses overwriting an existing file.
            with self.assertRaises(FileExistsError):
                pd.save_npz_exclusive(out, arrays)

    def test_cli_inspect_json_and_validation(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = pd.main(["inspect", "--json"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(len(parsed), 7)

        with self.assertRaises(ValueError):
            pd.inspect_arm("nonexistent_arm")
        with self.assertRaises(ValueError):
            pd.inspect_arm("circ_cloak_free", policy="bad_policy")


class TestPaperDesignRunMocked(unittest.TestCase):
    def _build_mock_menu(self):
        layouts = [_synthetic_layout(i) for i in range(7)]
        keys = [geometry_id(*l) for l in layouts]
        meta = {"rows": [{"key": k} for k in keys], "generation": {"stage": "plain"}}
        h0 = np.zeros((10, 2), dtype=float)
        h0[0, 0] = 0.015
        h0[-2:] = np.array([[0.36787944, 0.0], [0.0, 0.36787944]])
        idx = np.arange(7 * 4, dtype=np.int32).reshape(7, 4)
        arrays = {"H0": h0, "idx": idx}
        goal = np.array([[0.36787944, 0.0], [0.0, 0.36787944]])
        return meta, arrays, layouts, keys, goal

    def test_run_common_and_screen_certified(self):
        meta, arrays, layouts, keys, goal = self._build_mock_menu()

        class FakeResponses:
            def __init__(self, work, dev):
                self._log = {}

            def at(self, layout, m, r=6):
                key = geometry_id(*layout)
                i = keys.index(key)
                self._log[(m, r, key)] = {"mesh": m, "order": r, "key": key, "sec": 0.01}
                self._log[(m, r, "uniform_bg")] = {"mesh": m, "order": r, "key": "uniform_bg", "sec": 0.005}
                # Candidate 3 is strictly best across M20/M25/M30.
                f = np.zeros((10, 2), dtype=float)
                err = 0.002 if i == 3 else (0.015 + 0.003 * i)
                drift = 0.001 * (m - 20) * (1.0 if i != 3 else 0.2)
                f[0, 0] = err + drift
                f[-2:] = goal + np.eye(2) * (0.001 * i)
                return f

            def calls(self):
                return list(self._log.values())

        def fake_measure(work, dev, layout, m):
            key = geometry_id(*layout)
            i = keys.index(key)
            f = np.zeros((10, 2), dtype=float)
            f[0, 0] = 0.002 if i == 3 else 0.02
            f[-2:] = goal
            return f, {"key": key, "mesh": m, "L": float(f[0, 0])}

        def fake_bound(work, dev, layout, m, cache=None):
            key = geometry_id(*layout)
            i = keys.index(key)
            f = np.zeros((10, 2), dtype=float)
            f[0, 0] = 0.002 if i == 3 else 0.02
            f[-2:] = goal
            return f, np.array([1e-4, 1e-4]), [{"key": key, "mesh": m}]

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            with (
                mock.patch.object(pd, "source_signature"),
                mock.patch.object(pd, "generate_plain"),
                mock.patch.object(pd, "load_plain_menu", return_value=(meta, arrays, layouts)),
                mock.patch.object(pd, "archived_workflow", return_value=(None, None, object())),
                mock.patch.object(pd, "target", return_value=goal),
                mock.patch.object(pd, "Responses", FakeResponses),
                mock.patch.object(pd, "measure_mac", side_effect=fake_measure),
                mock.patch.object(pd, "residual_bound", side_effect=fake_bound),
            ):
                res_common = pd.run_mainline(work, "circ_cloak", matched=False, policy="common", certify=False)
                self.assertEqual(res_common["proposal"], 3)
                self.assertEqual(res_common["selected"], 3)
                self.assertEqual(res_common["key"], keys[3])
                # 7 layouts at M20 + anchor at M25, M30 + 3 uniform backgrounds = 12 R6 solves
                self.assertEqual(res_common["r6_calls"], 12)
                self.assertEqual(res_common["mac_calls"], 2)
                self.assertEqual(res_common["lifted_calls"], 0)
                self.assertTrue(Path(res_common["layout_path"]).is_file())
                self.assertTrue(Path(res_common["decision_path"]).is_file())

                # Screen + optional certification: huge gap separates immediately (0 lifts needed).
                res_early_sep = pd.run_mainline(work, "circ_cloak", matched=False, policy="screen", certify=True)
                self.assertEqual(res_early_sep["selected"], 3)
                self.assertEqual(res_early_sep["lifted_calls"], 0)
                self.assertTrue((work / "paper_circ_cloak_free_screen_cert_upgrade.npz").is_file())

                # Re-running with identical state respects the decision lock.
                res_replay = pd.run_mainline(work, "circ_cloak", matched=False, policy="common", certify=False)
                self.assertEqual(res_replay["key"], res_common["key"])

    def test_run_certify_triggers_lift_on_tight_pair(self):
        meta, arrays, layouts, keys, goal = self._build_mock_menu()
        # Tight margin between anchor (0.015) and candidate 3 (0.0145) forces fine-grid lift.

        class TightResponses:
            def __init__(self, work, dev):
                self._log = {}

            def at(self, layout, m, r=6):
                key = geometry_id(*layout)
                i = keys.index(key)
                self._log[(m, r, key)] = {"mesh": m, "order": r, "key": key, "sec": 0.01}
                self._log[(m, r, "uniform_bg")] = {"mesh": m, "order": r, "key": "uniform_bg", "sec": 0.005}
                f = np.zeros((10, 2), dtype=float)
                err = 0.0145 if i == 3 else (0.015 + 0.005 * i)
                f[0, 0] = err + 0.0005 * (m - 20)
                f[-2:] = goal
                return f

            def calls(self):
                return list(self._log.values())

        def fake_measure(work, dev, layout, m):
            key = geometry_id(*layout)
            i = keys.index(key)
            f = np.zeros((10, 2), dtype=float)
            f[0, 0] = 0.0145 if i == 3 else 0.015
            f[-2:] = goal
            return f, {"key": key, "mesh": m, "L": float(f[0, 0])}

        def fake_bound(work, dev, layout, m, cache=None):
            key = geometry_id(*layout)
            i = keys.index(key)
            f = np.zeros((10, 2), dtype=float)
            f[0, 0] = 0.0140 if i == 3 else 0.0160
            f[-2:] = goal
            return f, np.array([1e-4, 1e-4]), [{"key": key, "mesh": m}]

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            with (
                mock.patch.object(pd, "source_signature"),
                mock.patch.object(pd, "generate_plain"),
                mock.patch.object(pd, "load_plain_menu", return_value=(meta, arrays, layouts)),
                mock.patch.object(pd, "archived_workflow", return_value=(None, None, object())),
                mock.patch.object(pd, "target", return_value=goal),
                mock.patch.object(pd, "Responses", TightResponses),
                mock.patch.object(pd, "measure_mac", side_effect=fake_measure),
                mock.patch.object(pd, "residual_bound", side_effect=fake_bound),
            ):
                res = pd.run_mainline(work, "circ_cloak", matched=False, policy="common", certify=True)
                self.assertEqual(res["proposal"], 3)
                self.assertEqual(res["selected"], 3)
                self.assertGreater(res["lifted_calls"], 0)
                self.assertTrue((work / "paper_circ_cloak_free_common_cert_upgrade.npz").is_file())

    def test_run_secant_delegation(self):
        meta, arrays, layouts, keys, _ = self._build_mock_menu()
        bundle = (meta, arrays, [0, 1, 2], keys, layouts)
        fake_rec = {
            "proposal": 2,
            "unlifted": 2,
            "selected": 2,
            "key": keys[2],
            "calls": [{"mesh": 20}] * 22,
            "corrections": {"1_0": {}, "1_1": {}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            with (
                mock.patch.object(pd, "bind_tangent"),
                mock.patch.object(pd, "generate_tangent"),
                mock.patch.object(pd, "load_tangent", return_value=bundle),
                mock.patch.object(pd, "tangent_decision", return_value=fake_rec) as m_dec,
            ):
                res = pd.run_mainline(work, "circ_cloak", matched=True, policy="secant", certify=False)
                self.assertEqual(res["selected"], 2)
                self.assertEqual(res["r6_calls"], 22)
                self.assertFalse(res["certified"])
                self.assertEqual(m_dec.call_args.kwargs["lift"], False)
                self.assertTrue(Path(res["layout_path"]).is_file())


if __name__ == "__main__":
    unittest.main()
