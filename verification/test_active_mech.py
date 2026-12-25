"""Cross-check the previous paired errors without loading a full MAC or R6 cache."""

from itertools import product
import unittest

import numpy as np

from . import active_mech as mech
from .active_mech_fields import A2, CAL, CLOAK, DATA, LOCK, ROTOR, compress, frozen, load, masks, name, read
from .neighbor_fields import geometry_id
from .reserve_model import calibration, process, scale


def data(stem):
    return read(DATA / ("active_mech_" + stem + ".csv"))


def cloak_ref(qr, b, h, x):
    B, H, D = [qr[:, :, 2 * i : 2 * i + 2].reshape(-1, 2) for i in (b, h + 2, x + 4)]
    # Independent right division by Cholesky whitening.
    factor = np.linalg.cholesky(B.T @ B)

    def peak(M):
        return np.linalg.svd(np.linalg.solve(factor, M.T), compute_uv=False)[0]

    return peak(H + D) - peak(H)


def rotator_fields(averages, scenario):
    """Original scalar bypass and core flow, without using the production condensation."""
    _, _, h, g, _ = process(scenario)
    H, G = (h + g) / 800.0, g / 800.0
    alpha = (G / H) ** 3
    eye = np.eye(2)
    rows = []
    for K, A in zip(averages[0], averages[1], strict=True):
        p = np.linalg.solve(eye - 12 * alpha / H**2 * K, (1 - alpha) * eye)
        w = (eye - 12 / H**2 * K @ p) * G**2 / 12
        rows.append(H * A @ p + G * w)
    return rows


def rotor_ref(fields, b, h, x):
    def arc(u):
        c = np.linalg.solve(fields[b].T, u.T).T
        a = np.arctan2(c[1, 0] - c[0, 1], c.trace())
        return np.hypot(np.sin(a) - np.sqrt(3.0) / 2, np.cos(a) - 0.5)

    inc = fields[2 + h]
    return arc(inc + fields[4 + x] - fields[2 + x]) - arc(inc)


class MechanismTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(DATA / "active_mech_witness.npz", allow_pickle=False) as src:
            cls.bank = dict(src)
        cls.ef = {(r["device"], r["variant"], int(r["mesh"]), r["scenario"]): r for r in data("effects")}

    def test_masks_and_compression(self):
        self.assertEqual([x.sum() for x in masks(CLOAK)], [101, 220, 1018])
        self.assertEqual([x.sum() for x in masks(ROTOR)], [60, 76, 112])
        gen = np.random.default_rng(98121)
        fields = gen.normal(size=(6, 50, 50, 2, 2))
        _, qr = compress(CLOAK, fields)
        for j, mask in enumerate(masks(CLOAK)):
            m = np.concatenate(
                [
                    fields[0],
                    fields[1],
                    fields[2] - fields[0],
                    fields[3] - fields[1],
                    fields[4] - fields[2],
                    fields[5] - fields[3],
                ],
                axis=-1,
            )[mask].reshape(-1, 12)
            np.testing.assert_allclose(m.T @ m, qr[j].T @ qr[j], rtol=1.0e-12, atol=1.0e-11)
        with self.assertRaises(ValueError):
            compress(ROTOR, fields[:5])

    def test_archived_inputs_and_marginal_corrections(self):
        original = {**frozen(), **load(DATA / "reserve_shortlist.npz")}
        self.assertEqual(len(self.ef), 216)
        self.assertEqual(len(self.bank), 216 * 2 + 88)
        for (d, v, m, s), row in self.ef.items():
            z, qr, keys = mech.inputs(self.bank, d, v, m, s)
            self.assertEqual(list(keys), [row["ref"], row["key"]])
            self.assertEqual(list(keys), [geometry_id(*original[d, t]) for t in ("inc", v)])
            if d == CLOAK:
                Y = qr
                fn = cloak_ref
            else:
                Y = rotator_fields(z, s)
                fn = rotor_ref
            values = {k: scale(s) * fn(Y, *k) for k in product((0, 1), repeat=3)}
            for k, c in [((1, 1, 0), "controls"), ((1, 1, 1), "direct"), ((0, 0, 0), "pred")]:
                self.assertAlmostEqual(values[k], float(row[c]), 10)
            for j, c in enumerate(("background", "common", "increment")):
                result = 0.0
                for k, y in values.items():
                    if not k[j]:
                        q = (*k[:j], 1, *k[j + 1 :])
                        result += (values[q] - y) * (1 / 6 if sum(k) == 1 else 1 / 3)
                self.assertAlmostEqual(result, float(row[c]), 10)
            self.assertLess(float(row["source_error"]), 1.0e-10)
            self.assertLessEqual(
                abs(values[1, 1, 1] - values[1, 1, 0]), float(row["controls_bound"]) + 1.0e-10
            )

    def test_residual_identity_and_sign(self):
        for d, key in ((CLOAK, "cloak"), (ROTOR, "rotor")):
            for q in data(key):
                m, s, v = int(q["mesh"]), q["scenario"], q["variant"]
                r = self.ef[d, v, m, s]
                err = float(r["residual"])
                self.assertAlmostEqual(float(r["direct"]) - float(r["pred"]), err, 11)
                band = sum(float(r[k]) for k in mech.BANDS)
                if d == CLOAK:

                    def delta(k):
                        return scale(s) * (float(q["m_" + k]) - float(q["p_" + k]))

                    self.assertAlmostEqual(band + delta("switch"), err, 10)
                    self.assertAlmostEqual(band, delta("cross") + delta("quad"), 10)
                else:
                    self.assertAlmostEqual(band, err, 10)
                    self.assertAlmostEqual(
                        sum(float(q[k]) for k in ("trace", "skew", "denominator", "secant")), err, 10
                    )
                    if s in (*mech.CHECKS, mech.TRAIN, "mix_minus_1640_0"):
                        self.assertEqual(err > 0.0, m == 30)
                    if s == LOCK[d]:
                        self.assertEqual(float(q["trace"]) > 0.0, m == 30)
                if s == LOCK[d]:
                    self.assertEqual(int(r["passed"]), 1)
        self.assertEqual(
            sum(
                int(v["covered"])
                for (d, _, m, s), v in self.ef.items()
                if d == ROTOR and m == 30 and s == LOCK[d]
            ),
            1,
        )

    def test_critical_control_substitution(self):
        w = self.ef[CLOAK, A2, 30, "expand50"]
        b = calibration(CLOAK)[0][1]
        self.assertGreater(float(w["controls"]) + b, mech.EPS)
        self.assertLess(float(w["controls"]) + b, mech.EPS + 0.00003)
        for s in ("expand50", "plus2_random3"):
            q = self.ef[CLOAK, A2, 30, s]
            self.assertLess(float(q["pred"]), mech.EPS)
            self.assertLess(float(q["direct"]), mech.EPS)
            self.assertGreater(float(q["pred"]) + b, mech.EPS)
            self.assertLess(float(q["controls"]) + float(q["controls_bound"]), mech.EPS)
        trial = [q for q in data("controls") if q["device"] == CLOAK]
        self.assertTrue(all(int(q["n"]) == 44 and int(q["passes"]) == 44 for q in trial))
        for q in trial:
            if q["radius"] == "two_layouts":
                expected = max(
                    [0.0]
                    + [
                        float(y["direct"]) - float(y[q["estimate"]])
                        for (d, v, m, s), y in self.ef.items()
                        if d == CLOAK and v in ("elite", "buffer") and s in CAL
                    ]
                )
                self.assertAlmostEqual(expected, float(q["b"]), 11)
                if q["estimate"] == "controls":
                    self.assertEqual(int(q["covered"]), 34)

    def test_same_layout_transfer(self):
        rows = data("transfer")
        self.assertEqual(len(rows), 80)
        for q in rows:
            s, m, v = q["scenario"], int(q["mesh"]), q["variant"]
            self.assertNotEqual(process(s)[1], process(mech.TRAIN)[1])
            t = self.ef[ROTOR, v, m, mech.TRAIN]
            self.assertEqual(q["key"], t["key"])
            self.assertAlmostEqual(
                float(q["normalized"]),
                float(q["pred"]) + scale(s) * float(t["residual"]) / scale(mech.TRAIN),
                10,
            )
            goal = self.bank[name(ROTOR, v, m, s) + "_mean"].copy()
            anchor = self.bank[name(ROTOR, v, m, mech.TRAIN) + "_mean"]
            # Drop all target MAC columns before forecasting.
            goal[:, 1::2] = 0.0
            goal[:, ::2] += anchor[:, 1::2] - anchor[:, ::2]
            raw = rotator_fields(goal, s)
            self.assertAlmostEqual(float(q["field"]), scale(s) * rotor_ref(raw, 0, 0, 0), 10)
        for flag in (0, 1):
            part = [q for q in rows if int(q["same_plan"]) == flag]
            self.assertEqual(len(part), 48 if flag else 32)
            avg = lambda k: np.mean([float(q[k + "_ae"]) for q in part])
            self.assertEqual(avg("field") < avg("pred"), bool(flag))

    def test_offline_replay(self):
        for kind, rows in mech.summary_tables(self.bank).items():
            for x, y in zip(data(kind), rows, strict=True):
                self.assertEqual(set(x), set(y))
                for k, value in y.items():
                    if isinstance(value, str):
                        self.assertEqual(x[k], value)
                    else:
                        self.assertAlmostEqual(float(x[k]), float(value), 8)


if __name__ == "__main__":
    unittest.main()
