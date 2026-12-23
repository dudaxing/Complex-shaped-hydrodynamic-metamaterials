"""Offline checks for the 18 frozen tolerance-study layouts."""
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import tol_layouts as tl


class TestToleranceLayouts(unittest.TestCase):
    def test_published_layouts_and_order(self):
        layouts = tl.load_layouts()
        cases = [(d, v) for d in tl.DEVICES for v in ("free", "matched", "v6")]
        self.assertEqual(list(layouts), cases)
        keys = {k: tl.geometry_id(*arrays) for k, arrays in layouts.items()}
        self.assertEqual(len(set(keys.values())), 18)
        with (tl.DATA / "cad_matrix.csv").open(encoding="utf8", newline="") as stream:
            rows = [r for r in csv.DictReader(stream) if r["variant"] != "rect"]
        self.assertEqual(len(rows), 36)
        for version in ("4.15.2", "5.0.0"):
            self.assertEqual(keys, {(r["device"], r["variant"]): r["key"] for r in rows
                                    if r["gmsh"] == version})
        with np.load(tl.ARCHIVE, allow_pickle=False) as a:
            self.assertCountEqual(a.files, [f"{d}_{f}" for d in tl.DEVICES for f in ("sid", "params")])

    def test_archive_mismatch(self):
        with np.load(tl.ARCHIVE, allow_pickle=False) as a:
            arrays = dict(a)
        params = arrays["circ_cloak_params"].copy()
        params[10:40, 10:40, 2] += .001
        for change in (dict(circ_cloak_params=params), dict(extra=np.array([1]))):
            raw = io.BytesIO()
            np.savez_compressed(raw, **(arrays | change))
            raw.seek(0)
            with self.assertRaises(ValueError):
                tl.load_layouts(raw)

    def test_bad_arrays_even_with_recomputed_key(self):
        device = "circ_cloak"
        a, _, _ = tl.inspect_arm(device + "_free", policy="common")
        sid, params, shell = a["unit_shape_id"], a["unit_params"], a["shell"]
        bad = params.copy()
        bad[~shell, 0] = .6
        corrupt = params.copy()
        corrupt[shell, 0] = np.nan
        for s, p, m in ((sid + .1, params, shell), (sid, params, ~shell), (sid, params, shell.astype(int)),
                        (sid, bad, shell), (sid, corrupt, shell), (sid + 6, params, shell)):
            with self.assertRaises(ValueError):
                tl._validate(device, s, p, m, tl.geometry_id(s, p))

    def test_rebuild_rejects_unverified_or_mismatched_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "delivery_manifest.json").write_text(json.dumps({}), encoding="utf8")
            output = root / "v6.npz"
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                tl.rebuild_archive(root, root, output)
            records = {k: ("same", *v) for k, v in tl.load_layouts().items()}
            case = ("circ_rot", "matched")
            _, sid, params = records[case]
            for wrong in (("different", sid, params), ("same", sid, params + .001)):
                with patch.object(tl, "_delivery", side_effect=[records, records | {case: wrong}]):
                    with self.assertRaisesRegex(ValueError, "Different CAD"):
                        tl.rebuild_archive(root, root, output)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
