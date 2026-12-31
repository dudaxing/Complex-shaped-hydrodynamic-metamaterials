"""Compact provenance tests. No external ZIPs, Git objects or solvers required."""
import json
import unittest

import numpy as np

from . import conc_inputs as ci
from .neighbor_fields import geometry_id


class TestConcentratorInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audit = json.loads(ci.STORE.with_suffix(".json").read_bytes())

    def test_pinned_arrays(self):
        self.assertEqual(self.audit["inputs_sha256"], ci.digest(ci.STORE.read_bytes()))
        self.assertEqual(set(self.audit["cases"]), {f"{d}__{v}" for d, v in ci.KEYS})
        for (device, tag), expected in ci.KEYS.items():
            sid, params = ci.case(device, tag)
            self.assertEqual(geometry_id(sid, params), expected)
            row = self.audit["cases"][device + "__" + tag]
            self.assertEqual(row["key"], expected)
            self.assertEqual(row["pillars"], 2500)
            self.assertEqual(row["sdf_probes"], 20000)
            self.assertLessEqual(row["threshold_um"], 1.e-7)
        self.assertEqual(sum(r["vertices"] for r in self.audit["cases"].values()), 8114304)

    def test_cad_fab_blank_distinct(self):
        with np.load(ci.DATA / "robust_40mm_layouts.npz", allow_pickle=False) as cad:
            for d, count in zip(ci.DEVICES, (376, 173), strict=True):
                sid, params = ci.case(d, "cad")
                np.testing.assert_array_equal(cad[d + "__sid"], sid)
                np.testing.assert_array_equal(cad[d + "__params"], params)
                self.assertEqual(cad[d + "__key"].item(), ci.KEYS[d, "cad"])
                fs, fp = ci.case(d, "fab")
                changed = (sid != fs) | np.any(params != fp, axis=2)
                self.assertEqual(np.count_nonzero(changed), count)
                self.assertEqual(self.audit["cases"][d + "__cad"]["changed_from_fab"], count)
                bg, bp = ci.case(d, "bg")
                np.testing.assert_array_equal(bg, 0)
                np.testing.assert_array_equal(bp[..., :2], .56)
                np.testing.assert_array_equal(bp[..., 2:], 0.)
                for a, b in ((sid, bg), (params, bp), (fs, bg), (fp, bp)):
                    np.testing.assert_array_equal(a[~cad[d + "__shell"]], b[~cad[d + "__shell"]])

    def test_reject_unknown_or_altered_inputs(self):
        for args in (("circ_rot", "cad"), ("comp_conc", "adaptive"), ("circ_conc", "cad", "live")):
            with self.assertRaises(ValueError):
                ci.case(*args)
        sid, params = ci.case("comp_conc", "cad")
        for a, b in ((sid.T, params.transpose(1, 0, 2)), (sid, params[::-1]),
                     (sid, params.astype("f4")), ci.case("comp_conc", "fab")):
            with self.assertRaises(ValueError):
                ci._pair({"comp_conc__cad__sid": a, "comp_conc__cad__params": b}, "comp_conc", "cad")
        params[0, 0, 0] = np.nextafter(params[0, 0, 0], np.inf)
        with self.assertRaises(ValueError):
            ci._pair({"comp_conc__cad__sid": sid, "comp_conc__cad__params": params}, "comp_conc", "cad")

    def test_both_full_packages(self):
        proof = ci.receipt()
        self.assertEqual(self.audit["archive"], ci.ARCHIVE)
        self.assertEqual(self.audit["production"], ci.PRODUCTION)
        self.assertEqual(self.audit["parameters"], ci.DIMS)
        self.assertEqual(self.audit["receipt_sha256"], ci.RECEIPT)
        self.assertEqual(self.audit["archive_blobs"]["tol_geometry.py"], ci.WALL)
        self.assertEqual(set(self.audit["deliveries"]), set(ci.VERSIONS))
        for version in ci.VERSIONS:
            record = proof["versions"][version]["robust_delivery"]
            local = self.audit["deliveries"][version]
            self.assertEqual(local["sha256"], record["full"]["sha256"])
            for d in ci.DEVICES:
                specimen = local["devices"][d]
                self.assertEqual(specimen["key"], ci.KEYS[d, "cad"])
                for role in ("insert", "pillars"):
                    step = specimen["step"][role]
                    self.assertEqual(step["sha256"], record["step_sha256"][f"{d}/robust/{role}"])
                    self.assertLessEqual(step["max_profile_error_um"], .5)
