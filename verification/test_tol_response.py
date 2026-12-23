"""Independent identities and offline acceptance of the manufacturing panel."""
import hashlib
import json
import unittest

import numpy as np

from . import port_operator as op
from .neighbor_schur import mac, _means, _solve
from .tol_response import (couple, metrics, MESHES, SCENARIOS,
                           PITCH, MU, Q, DATA)
from .tol_compare import STRESS, compare, decisions, index, rows, audit, interactions
from .tol_layouts import load_layouts
from .limit_work import geometry_id


class ChannelTests(unittest.TestCase):
    def test_empty_blocked_and_no_gap(self):
        eye = np.eye(2)[None, None, :, :]
        for d in (1., 2., 2.2):
            for g in (0., .025, .2, .8):
                free = eye*d**2/12
                np.testing.assert_allclose(couple(free, d, g), free*d, atol=1e-15)
                np.testing.assert_allclose(couple(free*0, d, g), g**3*eye/12, atol=1e-15)
                np.testing.assert_allclose(couple(free/4, d, 0.), d*free/4)
        for d, g in ((0., 0.), (2., 2.), (2., -1.)):
            with self.assertRaises(ValueError):
                couple(eye, d, g)
        with self.assertRaises(ArithmeticError):
            couple(eye, 2, .1)

    def test_schur_elimination_against_four_by_four_system(self):
        mean = np.array([[.03, .006], [.006, .07]])
        perturb = np.array([[.011, -.004], [.003, .021]])
        fields = np.array([[mean+perturb, mean-perturb]])
        eye = np.eye(2)
        d, g = 2.1, .26
        lam = 12/d**2
        matrix = np.block([[d*np.linalg.inv(mean), lam*g*eye], [lam*g*eye, (12/g)*eye]])
        u, w = np.split(np.linalg.solve(matrix, np.vstack([d*eye, g*eye])), 2)
        response = couple(fields, d, g)
        np.testing.assert_allclose(response.mean(axis=(0, 1)), d*u+g*w, atol=1e-14)
        np.testing.assert_allclose(response, d*fields@np.linalg.solve(mean, u)+g*w, atol=1e-14)
        k, R = np.linalg.eigh(mean)
        x = lam*k
        alpha = (g/d)**3
        t = d**3/12*(x+alpha*(1-x)**2/(1-alpha*x))
        np.testing.assert_allclose(response.mean(axis=(0, 1)), (R*t)@R.T, atol=1e-14)
        self.assertTrue(np.all(np.diff(np.linalg.eigvalsh(np.stack(
            [couple(fields, d, g).mean(axis=(0, 1)) for g in (.0, .1, .2)])), axis=0) > 0))

    def test_full_trace_with_plates(self):
        from .neighbor_schur import distances, assembled_distances
        a = (0, .41, .44, 0.)
        b = (1, .46, .31, .34)
        tiles = [[a, b], [b, a]]
        m = 10
        for drag in (0., 3., 8.):
            blocks = [op.condense_tile(distances(z, m), (0, 0, 0), m, m, drag)
                      for line in tiles for z in line]
            projected, _ = op._global(blocks, 2, m)
            system = mac(assembled_distances(tiles, m), 1./m, False)
            A = system.A.copy()
            A.setdiag(A.diagonal()+drag*system.F.sum(axis=1))
            direct = _means(system.fields(_solve(A, system.F)), m)
            np.testing.assert_allclose(direct, projected, rtol=1e-10, atol=1e-12)

    def test_response_scaling(self):
        u = np.broadcast_to(np.eye(2)*.014, (2, 2, 2, 2))
        core = np.eye(2, dtype=bool)
        goal = np.eye(2)
        for scale in (.995, 1., 1.04):
            out = metrics(u*scale**3, u*scale**3, u, core, ~core, goal)
            self.assertAlmostEqual(out["L"], 0., places=13)
            self.assertAlmostEqual(out["L_fixed"], np.sqrt(2.)*abs(1-scale**3))
            self.assertAlmostEqual(out["dP_Pa"], MU*Q/PITCH**3/.014/scale**3)


class StudyTests(unittest.TestCase):
    def test_digests_and_work(self):
        proof = json.loads((DATA/"tol_study.json").read_bytes())
        self.assertEqual(set(proof["data_sha256"]),
                         {p.name for p in DATA.glob("tol_*") if p.suffix in (".csv", ".npz")})
        for name, digest in proof["data_sha256"].items():
            self.assertEqual(hashlib.sha256((DATA/name).read_bytes()).hexdigest(), digest, name)
        self.assertEqual(proof["computation"], audit()["computation"])
        for name, data in audit().items():
            if name in ("held_out", "held_out40", "joint30", "joint40", "contact30", "contact40"):
                for k, value in data.items():
                    if isinstance(value, dict):
                        for field, v in value.items():
                            self.assertAlmostEqual(proof[name][k][field], v, places=11)
                    else:
                        self.assertEqual(proof[name][k], value)
        self.assertEqual(len(rows("solves")), 92)
        self.assertEqual(proof["computation"]["clipped"], 0)
        self.assertLess(proof["computation"]["max_residual"], 1e-7)
        self.assertEqual(proof["computation"]["blocks"], 2106*60)

    def test_entire_matrix(self):
        samples = index("panel", ("mesh", "device", "variant", "scenario"))
        self.assertEqual(len(samples), len(MESHES)*18*len(SCENARIOS))
        self.assertEqual(len(STRESS), 53)
        for k, layout in load_layouts().items():
            digest = geometry_id(*layout)
            for mesh in MESHES:
                baseline = samples[str(mesh), k[0], k[1], "nominal"]
                for s, (group, _, h, g, scale) in SCENARIOS.items():
                    r = samples[str(mesh), k[0], k[1], s]
                    self.assertEqual(r["layout_sha256"], digest)
                    self.assertEqual(r["group"], group)
                    self.assertEqual(float(r["gap_um"]), g*scale)
                    self.assertEqual(float(r["height_um"]), h*scale)
                    self.assertAlmostEqual(float(r["L"]), np.hypot(float(r["E"]), float(r["J"])))
                    self.assertAlmostEqual(float(r["dP_Pa"])*float(r["Txx"]), MU*Q/PITCH**3)
                    self.assertAlmostEqual(float(r["Txy"]), float(r["Tyx"]), delta=1e-9)
                    self.assertAlmostEqual(float(r["delta_L"]), float(r["L"])-float(baseline["L"]))
                    self.assertGreaterEqual(float(r["regret"]), 0.)
                    if group == "similarity":
                        self.assertAlmostEqual(float(r["dP_change_pct"]), 100*(scale**-3-1))
                        self.assertAlmostEqual(float(r["delta_L"]), 0.)
                for prefix in ("short", "raised"):
                    values = [float(samples[str(mesh), k[0], k[1], prefix+str(g)]["Txx"]) for g in (20, 40, 80, 160)]
                    self.assertTrue(np.all(np.diff([float(baseline["Txx"]), *values]) > 0))

    def test_replay_decisions_and_direct_controls(self):
        envelope, scenarios = compare()
        for name, actual in (("envelope", envelope), ("scenarios", scenarios), ("decision", decisions()),
                             ("interaction", interactions())):
            expected = rows(name)
            self.assertEqual(len(actual), len(expected))
            for a, b in zip(actual, expected, strict=True):
                for key, v in a.items():
                    if isinstance(v, str):
                        self.assertEqual(v, b[key])
                    else:
                        self.assertAlmostEqual(v, float(b[key]), delta=1e-10)
        cases = index("transfer", ("device", "variant", "scenario"))
        self.assertEqual(len(cases), 36)
        panel = index("panel", ("device", "variant", "scenario", "mesh"))
        for k, q in cases.items():
            self.assertAlmostEqual(float(panel[k+("30",)]["L"]), float(q["L_r6"]))
            self.assertAlmostEqual(float(q["delta_L_mac"]), float(q["L_mac"])-float(q["L0_mac"]))
            self.assertAlmostEqual(float(q["dp_mac_pct"]), 100*(float(q["dP_mac_Pa"])/float(q["dP0_mac_Pa"])-1))

    def test_direct_cross_grid_and_joint_holdout(self):
        anchored = index("anchor", ("device", "variant", "mesh", "scenario"))
        self.assertEqual(len(anchored), 18*2*len(STRESS))
        for m, suffix in (("30", ""), ("40", "40")):
            controls = index("direct"+suffix, ("device", "variant", "state"))
            self.assertEqual(len(controls), 57)
            transfer = index("transfer"+suffix, ("device", "variant", "scenario"))
            self.assertEqual(len(transfer), 36)
            held = [index(group+m, ("device", "variant")) for group in ("joint", "contact")]
            for joint in held:
                self.assertEqual(len(joint), 18)
            for k, layout in load_layouts().items():
                key = geometry_id(*layout)
                for s in STRESS:
                    x = anchored[k+(m, s)]
                    self.assertEqual(x["key"], key)
                    self.assertAlmostEqual(float(x["dP_Pa"])*float(x["Txx"]), MU*Q/PITCH**3)
                    self.assertAlmostEqual(float(x["L"]), np.hypot(float(x["E"]), float(x["J"])))
                for s in ("nominal", "minus5", "plus5"):
                    d = controls[k+(s,)]
                    self.assertEqual((d["mesh"], d["layout_sha256"]), (m, key))
                    self.assertLess(max(float(d["residual_"+a]) for a in "xy"), 1e-7)
                    self.assertGreaterEqual(float(d["mobility_drop_min"]), -1e-10)
                    a = anchored[k+(m, s)]
                    if s == "nominal":
                        self.assertAlmostEqual(float(a["L"]), float(d["L"]))
                        continue
                    t = transfer[k+(s,)]
                    self.assertAlmostEqual(float(t["L_corrected"]), float(a["L"]))
                    self.assertAlmostEqual(float(t["L_mac"]), float(d["L"]))
                    self.assertAlmostEqual(float(t["L_r6"]), float(d["r6_L"]))
                    self.assertGreater(float(t["dp_mac_pct"])*(1 if s == "plus5" else -1), 0.)
                for joint in held:
                    y = joint[k]
                    self.assertEqual((y["mesh"], y["key"]), (m, key))
                    self.assertLess(float(y["residual"]), 1e-7)
                    self.assertGreaterEqual(float(y["mobility_drop_min"]), -1e-10)
                    self.assertAlmostEqual(float(y["L_corrected"]), float(anchored[k+(m, y["scenario"])]["L"]))
        for q in rows("decision"):
            self.assertLessEqual(float(q["direct_L"]), float(q["checked_L"]))
            self.assertLessEqual(float(q["checked_L"]), float(q["full_L"]))
            self.assertLessEqual(float(q["mild_L"]), float(q["full_L"]))
            self.assertLess(int(q["qa_mild_pass_count"]), 11)
