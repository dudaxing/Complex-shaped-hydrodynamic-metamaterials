"""Synthetic compact archives only. No tangent production results required."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_array_equal

from . import tangent_export as export


ARM = "comp_cloak_matched"


class ExportTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        override = patch.object(export, "DATA", self.root)
        override.start()
        self.addCleanup(override.stop)
        shell = np.zeros((50, 50), dtype=bool)
        positions = [(1, 19), (6, 14), (8, 42), (41, 9)]
        shell[tuple(zip(*positions))] = True
        ids = np.array([3, 140, 971], dtype=np.int32)
        kind = np.array([4, 1, 5], dtype=np.int16)
        params = np.arange(27.).reshape(3, 9)/50
        params[:, :2] += .2
        catalog_rows = np.array([[i % 3, (i//3) % 3, i//9, 1] for i in range(11)])
        self.arrays = dict(ids=ids, shape_id=kind, params=params,
                           **{ARM: ids[catalog_rows], ARM+"_shell": shell})
        self.expected, keys = [], []
        for rows in catalog_rows:
            sid = np.zeros((50, 50), dtype="<i4")
            p = np.zeros((50, 50, 9), dtype="<f8")
            p[:, :, 0:2] = .56
            for pos, k in zip(positions, rows):
                sid[pos], p[pos] = kind[k], params[k]
            keys.append(hashlib.sha256(sid.tobytes()+p.tobytes()).hexdigest())
            self.expected.append((sid, p))
        # A pilot appended after the regular seven slots can be proposed.
        index = [0, 7, 9, 8, 4, 2, 5, 3, 1]
        decisions = {}
        for policy, j, win in (("active", 7, 0), ("flat", 1, 1), ("secant", 8, 8)):
            lock = dict(name=ARM, selector=policy, stage="mixed", proposal=j,
                        keys=[keys[i] for i in index])
            decisions[policy] = dict(pre=lock, proposal=j, selected=win, key=keys[index[win]],
                                     queries=[keys[0], keys[index[j]]])
        self.stage = dict(index=index, decisions=decisions)
        self.metrics = {}
        for m in (40, 25, 30, 35, 20):
            rows = [7, 1, 0, 3] if m > 30 else range(len(keys))
            self.metrics[str(m)] = [dict(i=i, mesh=m, key=keys[i], E=.3, J=.4, L=.5) for i in rows]
        self.case = dict(keys=keys, metrics=self.metrics, stages={"mixed": self.stage})
        self.write_archive()

    def write_archive(self):
        record = dict(V6="test-revision", cases={ARM: self.case})
        (self.root/"tangent_results.json").write_text(json.dumps(record), encoding="utf8")
        np.savez_compressed(self.root/"tangent_layouts.npz", **self.arrays)

    def test_roles_and_compact_indices(self):
        for policy, which, menu, union in (("active", "selected", 0, 0), ("active", "proposal", 7, 3),
                                           ("flat", "selected", 1, 7), ("secant", "selected", 8, 1),
                                           ("secant", "anchor", 0, 0)):
            with self.subTest(policy=policy, which=which):
                out, metrics = export.design(ARM, "mixed", policy, which)
                self.assertEqual((out["menu_index"], out["union_index"]), (menu, union))
                self.assertEqual(out["key"], self.case["keys"][union])
                assert_array_equal(out["unit_shape_id"], self.expected[union][0])
                assert_array_equal(out["unit_params"], self.expected[union][1])
                assert_array_equal(out["shell"], self.arrays[ARM+"_shell"])
                assert_array_equal(out["idx"], self.arrays[ARM][union])
                self.assertEqual([v["mesh"] for v in metrics], [20, 25, 30, 35, 40])
                self.assertTrue(all(v["i"] == union for v in metrics))

    def test_locks_and_measured_layouts(self):
        decision = self.stage["decisions"]["active"]
        for obj, field, replacement in ((decision, "selected", 7), (decision, "proposal", -1),
                                        (decision["pre"], "selector", "flat"),
                                        (self.stage, "index", [0, 99]),
                                        (self.metrics["35"][2], "key", "other")):
            original = obj[field]
            obj[field] = replacement
            self.write_archive()
            with self.assertRaises(ValueError):
                export.design(ARM)
            obj[field] = original

    def test_bad_catalog_or_geometry(self):
        self.arrays["params"][1, 8] += .01
        self.write_archive()
        with self.assertRaisesRegex(ValueError, "geometry hash"):
            export.design(ARM)
        for missing in (12, 1000):
            self.arrays[ARM][0, 0] = missing
            self.write_archive()
            with self.assertRaisesRegex(ValueError, "catalog ID"):
                export.design(ARM)

    def test_cli_inspect_then_export_once(self):
        out = self.root/"trial.npz"
        cmd = [ARM, "--stage", "mixed", "--policy", "active", "--which", "proposal"]
        stream = io.StringIO()
        with redirect_stdout(stream):
            export.main(cmd)
            self.assertEqual(len(list(self.root.iterdir())), 2)
            export.main(cmd+["--output", str(out)])
        self.assertIn("menu=7 union=3", stream.getvalue())
        self.assertIn("M40", stream.getvalue())
        with np.load(out, allow_pickle=False) as result:
            assert_array_equal(result["unit_params"], self.expected[3][1])
            self.assertEqual(result["key"].item(), self.case["keys"][3])
            self.assertEqual(result["which"].item(), "proposal")
        previous = out.read_bytes()
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            export.main([ARM, "--output", str(out)])
        self.assertNotEqual(error.exception.code, 0)
        self.assertEqual(out.read_bytes(), previous)
        with self.assertRaises(ValueError):
            export.save(self.root/"invalid.csv", {})
        self.assertFalse((self.root/"invalid.csv").exists())


if __name__ == "__main__":
    unittest.main()
