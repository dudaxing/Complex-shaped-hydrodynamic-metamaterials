"""The periodic witness uses no full-device fields or historical solver at test time."""
import unittest

from . import conc_periodic as p


class Periodic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = p.verify()
        cls.lookup = {(q["mesh"], q["gap_um"], q["method"]): q for q in p.rows(cls.raw)}

    def test_coverage_and_units(self):
        self.assertEqual(len(self.lookup), 90)
        for m in p.MESHES:
            self.assertEqual(self.lookup[m, 0, "2.5D"]["flux"], 2*self.raw["plane"][str(m)])
            self.assertEqual(self.lookup[m, 0, "anchor"]["flux"], self.lookup[m, 0, "MAC"]["flux"])

    def test_scalar_transfer(self):
        for m in p.MESHES:
            for name in ("2.5D", "anchor"):
                k = self.lookup[m, 0, name]["flux"]/2
                for g in p.GAPS:
                    a = (g/1600)**3
                    response = (1-a)/(1-3*a*k)
                    direct = 2*k*response + (g/800)**3/12*(1-3*k*response)
                    self.assertAlmostEqual(direct, self.lookup[m, g, name]["flux"], places=14)

    def test_step_is_not_a_bound(self):
        for field, count in (("flux", 13), ("rel_increment", 10)):
            z12 = z23 = 0
            for m in p.MESHES:
                for g in p.GAPS:
                    ref, a, b, c = [self.lookup[m, g, k][field] for k in p.METHODS[:4]]
                    z12 += abs(b-ref) > abs(b-a)
                    z23 += abs(c-ref) > abs(c-b)
            self.assertEqual(z12, count)
            self.assertEqual(z23, 15 if field == "flux" else 10)

    def test_reject_planar_as_mac(self):
        wrong = dict(self.raw, mac={**self.raw["mac"], "80/0": self.raw["plane"]["80"]})
        with self.assertRaises(ValueError):
            list(p.rows(wrong))
