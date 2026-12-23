"""Analytic offset limits and a locked Gielis near-tangent regression."""
import importlib.util
import json
import math
import unittest

import numpy as np


class _Profiles:
    @staticmethod
    def shape_local_polygon(sid, p, n_pts):
        w, h = p[:2]
        if sid == 0:
            return np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [w/2, h/2]
        if sid == 2:
            # A capsule with nonnegative straight length.
            t = np.linspace(-np.pi/2, 3*np.pi/2, n_pts, endpoint=False)
            end = np.repeat([(w-h)/2, -(w-h)/2], n_pts//2)
            return np.column_stack([end + h/2*np.cos(t), h/2*np.sin(t)])
        if sid == 3:
            # Two blocks separated by a 0.06 pitch neck.
            return np.array([[-.4,-.2], [-.1,-.2], [-.1,-.03], [.1,-.03], [.1,-.2], [.4,-.2],
                             [.4,.2], [.1,.2], [.1,.03], [-.1,.03], [-.1,.2], [-.4,.2]])
        if sid == 4:
            # A deep notch whose narrow mouth closes under dilation.
            return np.array([[-.38,-.38], [.38,-.38], [.38,-.03], [.2,-.03], [.2,-.2], [-.2,-.2],
                             [-.2,.2], [.2,.2], [.2,.03], [.38,.03], [.38,.38], [-.38,.38]])
        assert sid == 5
        # Compute the polar profile independently of archived module imports.
        a, b, m, n1, n2, n3 = p[3:]
        t = np.arange(n_pts) * (2*np.pi/n_pts)
        r = (abs(np.cos(m*t/4)/a)**n2 + abs(np.sin(m*t/4)/b)**n3)**(-1/n1)
        xy = np.stack([r*np.cos(t), r*np.sin(t)], axis=1)
        return ((xy - xy.min(axis=0))/np.ptp(xy, axis=0) - .5)*[w, h]


@unittest.skipUnless(importlib.util.find_spec("shapely"), "Requires optional CAD polygon operations")
class ManufacturingTests(unittest.TestCase):
    def screen(self, sid, p, *, a=.8, gap=100.):
        from .cad_manufacturing import audit_manufacturing
        des = dict(unit_shape_id=np.array([[sid]]), unit_params=np.asarray(p)[None, None, :])
        out = audit_manufacturing(des, _Profiles, a, gap)
        json.dumps(out, allow_nan=False)
        return out

    def test_rectangle_and_capsule_closed_probe_limit(self):
        for sid in (0, 2):
            result = self.screen(sid, [.4, .1, .3])
            small, large = result["probes"]
            self.assertTrue(result["probe_topology_ok"])
            self.assertTrue(small["positive_area_core_ok"])
            self.assertFalse(large["positive_area_core_ok"])
            self.assertEqual(large["eroded_degenerate_cells"], [[0, 0]])
            self.assertEqual(large["eroded_empty_count"], 0)
            expected = 0 if sid == 2 else 100*(4-math.pi)*.05**2/(.4*.1)
            self.assertAlmostEqual(large["max_opening_loss_pct"], expected)
            self.assertAlmostEqual(large["max_opening_deviation_um"], 0 if sid == 2 else 40*(math.sqrt(2)-1))
            self.assertEqual(large["pair_gap_remaining_um"], 20.)
            self.assertEqual(result["bilateral_gap_margin_um"], 10.)
        empty = self.screen(2, [.4, .09, 0.])["probes"][-1]
        self.assertEqual(empty["eroded_empty_count"], 1)
        self.assertIsNone(empty["max_opening_deviation_um"])
        self.assertFalse(empty["topology_ok"])

    def test_neck_breakage_and_cavity(self):
        small, large = self.screen(3, [.8, .4, 0.])["probes"]
        self.assertTrue(small["topology_ok"])
        self.assertEqual(large["eroded_split_cells"], [[0, 0]])
        self.assertFalse(large["topology_ok"])
        small, large = self.screen(4, [.76, .76, 0.])["probes"]
        self.assertTrue(small["fluid_connected"])
        self.assertIs(large["fluid_connected"], False)
        self.assertEqual(large["dilated_cavity_cells"], [[0, 0]])

    def test_contact_is_not_a_connectivity_certificate(self):
        gap_case = self.screen(0, [.5, .5, 0.], gap=80.)
        self.assertTrue(gap_case["probes"][0]["fluid_connected"])
        self.assertIsNone(gap_case["probes"][1]["fluid_connected"])
        wall_case = self.screen(0, [.7, .6, np.pi/4])
        self.assertLess(wall_case["wall_clearance_um"], 40.)
        self.assertFalse(wall_case["probe_topology_ok"])

    def test_real_gielis_chords_rotation_and_scaling(self):
        from .cad_manufacturing import audit_manufacturing, gielis_chord_um
        from .paper_design import inspect_arm
        arrays, _, _ = inspect_arm("comp_rot_free", policy="common")
        p = arrays["unit_params"][12, 37]
        self.assertEqual(arrays["unit_shape_id"][12, 37], 5)
        p2 = p.copy()
        p2[2] = 0.
        des = dict(unit_shape_id=np.array([[5, 5]]), unit_params=np.array([[p, p2]]))
        result = audit_manufacturing(des, _Profiles, .8, 81.8)
        self.assertEqual(result["unique_profiles"], 1)
        self.assertEqual(result["gielis_short_count"], 2)
        short = result["gielis_short_cells"][0]
        self.assertEqual(short["station_axis"], "y")
        self.assertEqual(short["crossings"], 4)
        self.assertAlmostEqual(short["prescribed_um"], 120.024935, places=5)
        self.assertAlmostEqual(short["chord_um"], 66.892278, places=5)
        self.assertAlmostEqual(gielis_chord_um(.8*_Profiles.shape_local_polygon(5, p, 11520)),
                               short["chord_um"], delta=.001)
        small = self.screen(5, p, a=.4)
        self.assertAlmostEqual(small["gielis_min_chord_um"], short["chord_um"]/2)
        self.assertAlmostEqual(small["probes"][1]["max_opening_loss_pct"],
                               result["probes"][1]["max_opening_loss_pct"], places=6)
        self.assertTrue(result["probe_topology_ok"])
