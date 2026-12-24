"""Independent readback of the six-cell replacement menus and exact cloak checks."""
import unittest
import numpy as np
from .reserve_model import ORDER, STARTS, TRAIN, DATA, read, merit, grade
from .reserve_block_trace import GROUPS, D, SYSTEMS, batches, tables
from .test_reserve_block import loss


def read_trace(name):
    return read(DATA/f"reserve_block_trace_{name}.csv")


class TestMenu(unittest.TestCase):
    def test_full_reference(self):
        cost = read(DATA/"reserve_block_menu.csv")
        self.assertEqual(len(cost), 30)
        for v in STARTS:
            rows = [q for q in cost if q["start"] == v]
            self.assertEqual([(int(r["mesh"]), r["wall"]) for r in rows], list(SYSTEMS))
            self.assertTrue(all(0 <= float(r["joint_residual"]) < 1.e-7 and 0 <= float(r["residual"]) < 1.e-7
                                and float(r["seconds"]) > 0. and int(r["columns"]) == 320 for r in rows))
        with np.load(DATA/"reserve_block_menu.npz") as menu:
            for v in STARTS:
                z = menu[v]
                self.assertEqual(z.shape, (21, len(TRAIN), 7))
                self.assertTrue(np.isfinite(z).all())
                self.assertEqual(len(set(menu["edits_"+v][:, 0])), 6)
                self.assertGreater(np.min(np.linalg.eigvalsh(z[:, :, [0, 1, 1, 2]].reshape(-1, 2, 2))), -1.e-10)

    def test_rank_and_reference(self):
        data = batches()
        self.assertEqual(len(data), 72)
        opts = {(q["device"], q["arm"], q["start"], int(q["index"])): q for q in read_trace("options")}
        self.assertEqual(len(opts), 1512)
        chosen = 0
        with np.load(DATA/"reserve_block_menu.npz") as direct:
            for (d, a, v), q in data.items():
                ref = (d == D and v in STARTS and a in ("adaptive", "tangent"))
                if ref:
                    np.testing.assert_array_equal(direct["edits_"+v], q["edits"])
                for method in ("linear", "finite"):
                    pred = q[method]
                    price = merit(d, a, pred.swapaxes(0, 1), q["goal"], "risk")
                    for j in range(21):
                        r = opts[d, a, v, j]
                        self.assertAlmostEqual(float(r[method+"_price"]), price[j], places=9)
                        if ref:
                            z = direct[v][j]
                            err = float(np.mean(abs(loss(z)-loss(pred[j]))))
                            self.assertAlmostEqual(err, float(r[method+"_mae_L"]), places=9)
                for j, seq in enumerate(GROUPS):
                    row = opts[d, a, v, j]
                    if not int(row["picked"]):
                        continue
                    chosen += 1
                    self.assertTrue(int(row["admissible"]))
                    self.assertEqual(row["verified"], "solve")
                    self.assertEqual(int(q["picked"][len(seq)-1]), j)
                    self.assertEqual(int(row["linear_rank" if a == "tangent" else "finite_rank"]), 1)
                    z = q["z"][len(seq)+7]
                    for method in ("linear", "finite"):
                        pred = q[method][j]
                        self.assertAlmostEqual(float(row[method+"_mae_L"]), np.mean(abs(loss(z)-loss(pred))), places=9)
        self.assertEqual(chosen, 144)

    def test_cloak_full_menu(self):
        """Use only the independent Green labels, with no transfer across arms."""
        data = batches()
        rows = {(q["start"], int(q["index"])): q for q in read_trace("options")
                if q["device"] == D and q["arm"] == "adaptive" and q["start"] in STARTS}
        self.assertEqual(len(rows), 63)
        h = {m: [] for m in ("linear", "finite")}
        with np.load(DATA/"reserve_block_menu.npz") as direct:
            for v in STARTS:
                q = data[D, "adaptive", v]
                z = direct[v]
                prices = merit(D, "adaptive", z.swapaxes(0, 1), q["goal"], "risk")
                accepted = [grade(D, "common", x, q["goal"])["feasible"] for x in z]
                for k, pool in enumerate((range(6), range(6, 21))):
                    order = sorted(pool, key=lambda j: (int(rows[v, j]["repeat"]), prices[j], j))
                    self.assertEqual(q["picked"][k], order[0])
                    for rank, j in enumerate(order, start=1):
                        r = rows[v, j]
                        self.assertEqual(int(r["admissible"]), 1)
                        self.assertEqual(int(r["ref_accept"]), int(accepted[j]))
                        self.assertEqual(int(r["ref_verified_rank"]), rank)
                        self.assertAlmostEqual(float(r["ref_price"]), prices[j], places=7)
                        for m in h:
                            a = int(r[m+"_accept"])
                            err = abs(loss(z[j])-loss(q[m][j]))
                            h[m].append([np.mean(err), np.max(err), a > accepted[j], a < accepted[j]])
        for m, mae, mx, fa, fr in (("linear", 246.131, 1172.784, 32, 1), ("finite", .814, 8.773, 0, 0)):
            mean, peak, false_pass, false_fail = np.asarray(h[m]).T
            self.assertAlmostEqual(np.mean(mean)*1.e6, mae, delta=.001)
            self.assertAlmostEqual(np.max(peak)*1.e6, mx, delta=.001)
            self.assertEqual((sum(false_pass), sum(false_fail)), (fa, fr))

    def test_completeness(self):
        summary = read_trace("summary")
        self.assertEqual(len(summary), 72)
        paired = read_trace("paired")
        self.assertEqual({(r["device"], r["start"], int(r["count"])) for r in paired},
                         {(d, v, k) for d in ORDER for v in STARTS for k in (1, 2)})
        self.assertEqual(len(paired), 36)
        self.assertTrue(all(abs(float(r["delta_price"])) < 1.e-8 for r in paired if int(r["same"])))
        branches = read_trace("rank")
        self.assertEqual(len(branches), 144)
        for r in branches:
            self.assertTrue(1 <= int(r["verified"]) <= int(r["size"]) <= (6 if r["count"] == "1" else 15))
            if r["device"] == D and r["start"] in STARTS and r["arm"] in ("adaptive", "tangent"):
                self.assertEqual(int(r["verified"]), int(r["size"]))
        ledger = read_trace("ledger")
        self.assertEqual(len(ledger), 720)
        self.assertEqual(sum(int(q["columns"]) for q in ledger), 27360)
        self.assertTrue(all(0. <= float(q["projected"]) < np.inf for q in ledger))

    def test_offline_rebuild(self):
        for k, rows in tables().items():
            for x, y in zip(rows, read_trace(k), strict=True):
                self.assertEqual(set(x), set(y))
                for p, value in x.items():
                    if isinstance(value, (str, np.str_)):
                        self.assertEqual(value, y[p])
                    else:
                        self.assertAlmostEqual(float(value), float(y[p]), places=9)
