"""Independent replay of the archived grouped search. No exterior caches or PDE solves."""
from collections import defaultdict
import csv
from functools import lru_cache
import hashlib
from itertools import product
from pathlib import Path
import unittest

import numpy as np
from reproduction import geometry
from .tol_flow import identity


DATA = Path(__file__).parent/"data"
DEVICES = ("circ_rot", "comp_conc", "comp_rot", "comp_cloak", "circ_cloak", "circ_conc")
MESHES = (30, 40)
SCENES = ("nominal", "short160", "mix_minus_1560_80", "mix_minus_1640_0", "plus5")
SYSTEMS = ("nominal", "mix_minus_1640", "plus5")
SOURCES = ("nominal", "mix_minus_1560_80", "plus5")
CASES = tuple(product(MESHES, SCENES))
STARTS = ("fab", "joint", "secondary")
SLOTS = ("robustness", "nominal", "margin")
TOL = 1.e-10
# Freeze the ordering and radii rather than inferring them from the output.
GLOBAL = (
    (("center", 0), ("open", 12), ("risk", 4), ("risk", 12), ("risk", 32),
     ("risk", 72), ("margin", 12), ("nominal", 16)),
    (("center", 0), ("risk", 4), ("risk", 16), ("risk", 40), ("margin", 8), ("nominal", 8)),
)
LOCAL = (("center", 0), ("risk", 1), ("risk", 2), ("risk", 4), ("risk", 8), ("risk", 16),
         ("risk", 32), ("margin", 1), ("margin", 3), ("margin", 6), ("margin", 12),
         ("nominal", 4), ("nominal", 12))


@lru_cache(None)
def records(name):
    with (DATA/(name+".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def by(rows, **attrs):
    return [q for q in rows if all(q[k] == v for k, v in attrs.items())]


def digest(sid, p):
    return hashlib.sha256(sid.astype("<i4").tobytes()+p.astype("<f8").tobytes()).hexdigest()


def layouts(name):
    with np.load(DATA/(name+".npz"), allow_pickle=False) as f:
        keys = [k[:-5] for k in f.files if k.endswith("__sid")]
        if len(f.files) != 2*len(set(keys)):
            raise ValueError("Duplicate or unexpected layout entries")
        return {tuple(k.split("__")): (f[k+"__sid"], f[k+"__params"]) for k in keys}


def goal(d):
    t = {"circ_rot": np.pi/3, "comp_rot": np.pi/8}.get(d, 0.)
    g = np.exp(-1.) if d.endswith("cloak") else {"circ_conc": 1.5, "comp_conc": np.exp(.5)}.get(d, 1.)
    return g*np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def metrics(d, C, E):
    """Reconstruct polar quantities by singular values, not the seven-component scorer."""
    s = np.linalg.svd(C, compute_uv=False)
    gain = np.sqrt(s[:, 0]*s[:, 1])
    b = (s[:, 0]-s[:, 1])/2
    theta = np.degrees(np.arctan2(C[:, 1, 0]-C[:, 0, 1], C[:, 0, 0]+C[:, 1, 1]))
    J = np.linalg.norm(C-goal(d), ord=2, axis=(1, 2))
    if d.endswith("rot"):
        err = np.abs((theta-(60. if d == "circ_rot" else 22.5)+180.) % 360. - 180.)
    elif d.endswith("conc"):
        err = np.abs(gain-(1.5 if d == "circ_conc" else np.exp(.5)))
    else:
        err = E
    return dict(E=E, J=J, L=np.hypot(E, J), F=err, gain=gain, b=b, angle_deg=theta)


def decode(d, z, tangent=False):
    if z.shape != (10, 7) or not np.isfinite(z).all():
        raise ValueError("Unexpected observation")
    gram = z[:, [0, 1, 1, 2]].reshape(10, 2, 2)
    vals = np.linalg.eigvalsh(gram)
    C = z[:, 3:].reshape(10, 2, 2)+goal(d)
    if (not tangent and np.min(vals) < -1.e-12) or np.min(np.linalg.det(C)) <= 0.:
        raise ValueError("Nonphysical field")
    return metrics(d, C, np.sqrt(np.maximum(vals[:, 1], 0.)))


def reduce(d, obs):
    l, f = (obs[k].reshape(2, 5) for k in ("L", "F"))
    groups = dict(L0=l[:, 0], F0=f[:, 0], Fpeak=f.max(axis=1), Lplus=l[:, 4])
    if d.endswith("rot"):
        groups["b0"] = obs["b"].reshape(2, 5)[:, 0]
    return {f"{k}_{m}": x for k, values in groups.items() for m, x in zip(MESHES, values, strict=True)}


def validate_score(test, d, r, values, base, prefix=""):
    quantities, caps = reduce(d, values), reduce(d, base)
    ratio = {k: v/caps[k] for k, v in quantities.items()}
    n, w = max(values["L"][::5]), max(values["L"])
    peak = max(ratio.values())
    fields = dict(N=n, W=w, max_ratio=peak, **quantities)
    np.testing.assert_allclose([float(r[prefix+k]) for k in fields], list(fields.values()),
                               rtol=1.e-11, atol=1.e-10)
    test.assertEqual(int(r[prefix+"feasible"]), int(peak <= 1.+TOL))
    # Independent float evaluation can choose another active constraint at equality.
    test.assertAlmostEqual(ratio[r[prefix+"binding"]], peak, delta=1.e-10)
    if "merit" in r and not prefix:
        excess = [max(0., u-.998) for u in ratio.values()]
        score = w/max(base["L"])+.25*n/max(base["L"][::5])+6*max(excess)+2*sum(excess)
        test.assertAlmostEqual(float(r["merit"]), score, delta=2.e-9)


def check_front(test, rows):
    valid = [r for r in rows if int(r["feasible"])]
    test.assertTrue(valid)
    def point(q):
        return float(q["W"]), float(q["N"])
    for r in rows:
        w, n = point(r)
        test.assertEqual(int(r["front"]), int(bool(int(r["feasible"])) and not any(
            a <= w and b <= n and (a < w or b < n) for a, b in map(point, valid))))
    return min(valid, key=point)


def ranked(r, limit, nominal=False):
    n, w, u = (float(r[k]) for k in ("N", "W", "max_ratio"))
    return (max(0., u-limit), *((n, w) if nominal else (w, n)))


def initial(rows, excluded):
    unique = {}
    for r in rows:
        if r["key"] not in excluded:
            unique.setdefault(r["key"], r)
    result = {}
    for tag in SLOTS:
        bound = .99 if tag == "margin" else 1.+TOL
        picked = min(unique.values(), key=lambda x: ranked(x, bound, tag == "nominal"))
        result[tag] = unique.pop(picked["key"])
    return result


def history(d):
    tab = by(records("joint_extended"), device=d)
    return {("fab" if q["variant"] == "robust" else q["variant"]): q for q in tab}


def compare_columns(obs, rows, columns):
    table = {(int(r["mesh"]), r["scenario"]): r for r in rows}
    if len(table) != 10 or len(rows) != 10:
        raise ValueError("Missing or duplicate observation")
    for k in columns:
        np.testing.assert_allclose(obs[k], [float(table[q][k]) for q in CASES], atol=2.e-10, rtol=0.)


def response_check(test, d, rows, z):
    np.testing.assert_allclose(z[d+"__goal"], goal(d), atol=1.e-14, rtol=0.)
    base = decode(d, z[d+"__fab_00__z"])
    test.assertTrue(all(v > 1.e-12 for v in reduce(d, base).values()))
    for r in rows:
        for mode in ("z", "tangent", "legacy"):
            src = z[d+"__"+r["label"]+"__"+mode]
            data = decode(d, src, mode == "tangent")
            validate_score(test, d, r, data, base, "" if mode == "z" else mode+"_")
            actual = z[d+"__"+r["label"]+"__z"]
            if mode == "legacy":
                np.testing.assert_allclose(src[[0, 1, 5, 6]], actual[[0, 1, 5, 6]], atol=1.e-12, rtol=0.)
            if mode == "tangent" and r["rule"] == "center":
                np.testing.assert_array_equal(src, actual)
    for start, h in history(d).items():
        obs = decode(d, z[d+"__"+start+"_00__z"])
        compare_columns(obs, by(records("joint_direct"), device=d, tag=h["tag"]),
                        ("E", "J", "L", "angle_deg", "gain"))
    check_front(test, rows)
    return base

def actions(test, d, key, trace, x, menu, p):
    test.assertEqual(len(trace), int(key["radius"]))
    atoms = defaultdict(list)
    seen = set()
    for entry in trace:
        i, c, t = map(int, (entry["atom"], entry["cell"], entry["dest"]))
        test.assertTrue(0 <= c < 2500 and 0 <= t < len(p) and c not in seen)
        seen.add(c)
        test.assertIn(t, menu[:, c])
        test.assertNotEqual(t, x[c])
        if d == "circ_rot" and key["rule"] == "margin":
            iy, ix = divmod(c, 50)
            if 7 <= np.hypot(iy-24.5, ix-24.5) < 7+8/3:
                test.assertGreaterEqual(p[t, 0], p[x[c], 0])
        atoms[i].append((c, t))
    test.assertEqual(list(atoms), list(range(int(key["atoms"]))))
    out = x.copy()
    for atom in atoms.values():
        cells, dest = map(list, zip(*atom, strict=True))
        test.assertTrue(1 <= len(cells) <= 4)
        out[cells] = dest
        if len(atom) == 1:
            continue
        i, j = divmod(cells[0], 50)
        origin = 100*(i//2)+2*(j//2)
        block = [origin+k for k in (0, 1, 50, 51)]
        orbit = [50*i+j, 50*(49-j)+i, 50*(49-i)+49-j, 50*j+49-i]
        # Omitted cells must be fixed by the *same* menu row as the edited cells.
        after = x.copy()
        after[cells] = dest
        test.assertTrue(any(set(cells) <= set(group) and np.any(np.all(
            menu[:, group] == after[group], axis=1)) for group in (block, orbit)))
    test.assertEqual(np.count_nonzero(out != x), len(trace))
    return out


def geometry_check(test, d, rows, steps, domain, layouts_, initial_layouts, local_seed):
    sid, p, menu = (domain[d+"__"+k] for k in ("sid", "params", "menu"))
    record, = by(records("joint_domains"), device=d)
    cut = int(record["prior"])
    test.assertEqual(len(sid), cut+int(record["new"]))
    test.assertEqual(p.shape, (len(sid), 9))
    test.assertEqual(menu.shape, (21, 2500))
    test.assertEqual(len(steps), 809)
    test.assertTrue(0 <= menu.min() <= menu.max() < len(sid))
    for indices, col in ((slice(cut), "prior_digest"), (slice(cut, None), "digest")):
        h = hashlib.sha256(identity().encode()+sid[indices].tobytes()+p[indices].tobytes())
        test.assertEqual(h.hexdigest(), record[col])
    lookup = {(int(k), a.tobytes()): i for i, (k, a) in enumerate(zip(sid, p, strict=True))}
    test.assertEqual(len(lookup), len(sid))
    _, shell, _ = geometry.device_region_masks(*geometry.unit_centroids_mm(), d)
    test.assertTrue(np.all(menu[:, ~shell.ravel()] == menu[0, 0]))
    moves = defaultdict(list)
    for q in steps:
        moves[q["label"]].append(q)
    starts = history(d)
    test.assertEqual([q["start"] for q in rows], [v for v in STARTS for _ in range(14)]+["local"]*13)
    for variant in (*STARTS, "local"):
        path = by(rows, start=variant)
        if variant == "local":
            sx, px = layouts_[d, local_seed]
            schedule = [(2, rule, radius) for rule, radius in LOCAL]
        else:
            sx, px = initial_layouts[d, starts[variant]["tag"]]
            test.assertEqual(digest(sx, px), starts[variant]["key"])
            schedule = [(j, rule, rad) for j, stage in enumerate(GLOBAL) for rule, rad in stage]
        center = np.array([lookup[int(k), a.tobytes()] for k, a in
                           zip(sx.flat, px.reshape(-1, 9), strict=True)])
        test.assertTrue((menu == center).any(axis=0).all())
        test.assertEqual(len(path), len(schedule))
        test.assertEqual([(int(r["stage"]), r["rule"], int(r["radius"])) for r in path], schedule)
        previous, result = {}, {}
        for i, q in enumerate(path):
            test.assertEqual((q["label"], int(q["record"])), (f"{variant}_{i:02d}", i))
            stage = int(q["stage"])
            if i == len(GLOBAL[0]) and variant != "local":
                center = result[next(j for j in range(i) if int(path[j]["chosen"]))]
            trace = moves.pop(q["label"], [])
            group = stage, q["rule"]
            before, rejected = previous.get(group, ([], 0))
            test.assertGreaterEqual(int(q["rejected"]), rejected)
            test.assertEqual([tuple(r[k] for k in ("atom", "cell", "dest")) for r in trace[:len(before)]],
                             [tuple(r[k] for k in ("atom", "cell", "dest")) for r in before])
            previous[group] = trace, int(q["rejected"])
            code = actions(test, d, q, trace, center, menu, p)
            result[i] = code
            actual_k, actual_p = layouts_[d, q["label"]]
            test.assertEqual(digest(actual_k, actual_p), q["key"])
            test.assertEqual(sid[code].reshape(50, 50).tobytes(), actual_k.tobytes())
            test.assertEqual(p[code].reshape(50, 50, 9).tobytes(), actual_p.tobytes())
        for stage in sorted({j for j, _, _ in schedule}):
            sub = [r for r in path if int(r["stage"]) == stage]
            chosen = min(sub, key=lambda r: (-int(r["feasible"]), float(r["merit"])))
            test.assertEqual([r["label"] for r in sub if int(r["chosen"])], [chosen["label"]])
    test.assertFalse(moves)


def choices_check(test, d, rows, front):
    history_keys = {r["key"] for r in by(records("joint_shortlist"), device=d)}
    test.assertEqual(len(history_keys), 4)
    slots = initial(rows[:42], history_keys)
    pool = by(front, tag="robustness")+by(front, tag="nominal")+by(front, tag="margin")
    test.assertEqual(len(pool), 3)
    for r in pool:
        test.assertEqual((r["key"], r["label"]), (slots[r["tag"]]["key"], slots[r["tag"]]["label"]))
    seed = min(pool, key=lambda x: ranked(x, 1.+TOL))
    test.assertEqual((rows[42]["key"], rows[42]["label"]), (seed["key"], "local_00"))
    excluded = history_keys | {r["key"] for r in pool}
    slots["update"] = min((r for r in rows[42:] if r["key"] not in excluded),
                          key=lambda r: ranked(r, .997))
    test.assertEqual([(r["slot"], r["label"]) for r in rows if r["slot"]],
                     [(tag, r["label"]) for r in rows for tag, x in slots.items() if r is x])
    return seed, {**{v: rows[14*j] for j, v in enumerate(STARTS)}, **slots}


def r6_budget(test, rows, factors):
    expected = {(r["start"], int(r["record"]), r["rule"], m, s)
                for r in rows for m, s in product(MESHES, SYSTEMS)}
    expected.update((v, -1, "anchor", m, s) for v, m, s in product((*STARTS, "local"), MESHES, SYSTEMS))
    test.assertEqual(len(expected), 354)
    rhs = 0
    for q in factors:
        expected.remove((q["start"], int(q["record"]), q["rule"], int(q["mesh"]), q["state"]))
        test.assertTrue(0 <= float(q["residual"]) < 1.e-7 and 0 < float(q["seconds"]) < np.inf)
        if q["rule"] == "center":
            rhs += 14*(1 if q["state"] == "plus5" else 2)
    test.assertFalse(expected)
    test.assertEqual(rhs, 980)
    for v in (*STARTS, "local"):
        test.assertLess(sum(float(q["seconds"]) for q in by(factors, start=v)),
                        sum(float(q["seconds"]) for q in by(rows, start=v)))

def direct_check(test, d, seed, forecasts, front, logs, short, z, base):
    test.assertEqual([r["tag"] for r in front], [*STARTS, *SLOTS, "update"])
    test.assertEqual(len({r["key"] for r in front}), 7)
    test.assertEqual([r["tag"] for r in front if int(r["anchor"])], [seed["tag"]])
    test.assertEqual(len(logs), 70)
    for r in front:
        tag = r["tag"]
        pred = forecasts[tag]
        test.assertEqual((r["key"], r["label"]), (pred["key"], pred["label"]))
        test.assertEqual(digest(*short[d, tag]), r["key"])
        for k in ("N", "W", "max_ratio", "feasible"):
            test.assertEqual(float(r["pred_"+k]), float(pred[k]))
        table = by(logs, tag=tag)
        test.assertEqual([(int(q["mesh"]), q["scenario"]) for q in table], list(CASES))
        for q in table:
            test.assertEqual((q["key"], q["label"]), (r["key"], r["label"]))
            test.assertEqual(q["source"], SOURCES[(0, 0, 1, 1, 2)[SCENES.index(q["scenario"])]])
            test.assertTrue(0 < float(q["dP_Pa"]) < np.inf)
        C = np.array([[float(q[k]) for k in ("Cxx", "Cxy", "Cyx", "Cyy")] for q in table]).reshape(-1, 2, 2)
        test.assertTrue(np.all(np.linalg.det(C) > 0.))
        measured = metrics(d, C, np.array([float(q["E"]) for q in table]))
        compare_columns(measured, table, ("J", "L", "gain", "F", "b", "angle_deg"))
        validate_score(test, d, r, measured, base)
        if tag in STARTS or seed["tag"] == tag:
            anchor = tag if tag in STARTS else "local"
            start = z[d+"__"+anchor+"_00__z"]
            np.testing.assert_allclose(start[:, 3:].reshape(-1, 2, 2)+goal(d), C, atol=2.e-10, rtol=0.)
            compare_columns(decode(d, start), table, ("E", "L", "F", "b"))
    winner = check_front(test, front)
    test.assertEqual([r["key"] for r in front if int(r["chosen"])], [winner["key"]])
    return winner


def mac_budget(test, calls, choices, winner):
    expected = {("trials", tag, choices[tag]["key"], m, state)
                for tag, m, state in product((*SLOTS, "update"), MESHES, SOURCES)}
    expected.update(("checks", "robust", winner["key"], m, s)
                    for m, s in product(MESHES, ("minus5", "mix_minus_1560_0")))
    test.assertEqual(len(expected), 28)
    test.assertEqual(len({q["field_sha256"] for q in calls}), 28)
    test.assertEqual(len({q["identity"] for q in calls}), 1)
    for q in calls:
        expected.remove((q["role"], q["tag"], q["key"], int(q["mesh"]), q["state"]))
        h, g = {"mix_minus_1560_80": (1560, 80), "mix_minus_1560_0": (1560, 0)}.get(q["state"], (1600, 0))
        test.assertEqual((int(q["height_um"]), int(q["gap_um"])), (h, g))
        test.assertAlmostEqual(float(q["drag"]), 12*(800/(h+g))**2, places=12)
        test.assertTrue(0 < int(q["ndof"]) <= int(q["nnz"]))
        test.assertTrue(0 <= int(q["sealed"]) < (50*int(q["mesh"]))**2)
        for name in ("residual_x", "residual_y"):
            test.assertTrue(0 <= float(q[name]) < 1.e-7)
        for name in ("seconds", "peak_mib"):
            test.assertTrue(0 < float(q[name]) < np.inf)
        for name in ("identity", "field_sha256"):
            test.assertRegex(q[name], r"^[0-9a-f]{64}$")
    test.assertFalse(expected)


class GuardTrace(unittest.TestCase):
    def test_menu_and_selection(self):
        candidates = layouts("guard_candidates")
        past = layouts("joint_shortlist")
        short = layouts("guard_shortlist")
        winners = layouts("guard_winners")
        self.assertEqual((len(candidates), len(short), len(winners)), (330, 42, 6))
        for name, count in (("search", 330), ("front", 42), ("factors", 2124), ("mac", 168),
                            ("limits", 52), ("direct", 420), ("steps", 4854)):
            self.assertEqual(len(records("guard_"+name)), count)
        self.assertEqual({r["device"] for r in records("guard_steps")}, set(DEVICES))
        with np.load(DATA/"guard_observations.npz") as z, np.load(DATA/"guard_domain.npz") as lib:
            self.assertEqual((len(z.files), len(lib.files)), (996, 18))
            for d in DEVICES:
                with self.subTest(device=d):
                    def table(name):
                        return by(records("guard_"+name), device=d)
                    rows, front = table("search"), table("front")
                    self.assertEqual(len(rows), 55)
                    base = response_check(self, d, rows, z)
                    caps = reduce(d, base)
                    self.assertEqual([q["bound"] for q in table("limits")], list(caps))
                    np.testing.assert_allclose([float(q["value"]) for q in table("limits")],
                                               list(caps.values()), rtol=0., atol=1.e-10)
                    seed, choices = choices_check(self, d, rows, front)
                    geometry_check(self, d, rows, table("steps"), lib, candidates, past, seed["label"])
                    r6_budget(self, rows, table("factors"))
                    win = direct_check(self, d, seed, choices, front, table("direct"), short, z, base)
                    self.assertEqual(digest(*winners[d, "robust"]), win["key"])
                    mac_budget(self, table("mac"), choices, win)

    def test_ties_and_infeasible_seed(self):
        from .guard_select import screen, frontier
        from .guard_refine import seed, reserve
        points = [("old", .1, .2, .8), ("a", .6, .7, 1.), ("b", .5, .8, 1.),
                  ("a", .01, .02, .3), ("c", .3, 1., .995), ("d", .4, .9, .98)]
        rows = [dict(key=k, N=n, W=w, max_ratio=u) for k, n, w, u in points]
        self.assertEqual(screen(rows, ["old"]), dict(robustness=1, nominal=4, margin=5))
        self.assertEqual(reserve(rows, {"old", "a", "d"}), 4)
        with self.assertRaises(ValueError):
            reserve(rows, set("abcd") | {"old"})
        with self.assertRaises(ValueError):
            screen(rows, ["old", "b", "c"])
        roles = [dict(tag=k, N=.2, W=w, max_ratio=u, feasible=0)
                 for k, w, u in zip(SLOTS, (.7, .6, .4), (1.1, 1.1, 1.2), strict=True)]
        self.assertEqual(seed(roles)["tag"], "nominal")
        fallback = dict(tag="fab", N=.3, W=.9, max_ratio=1., feasible=1)
        self.assertEqual(frontier([*roles, fallback]), fallback)
        self.assertEqual([r["front"] for r in roles], [0]*3)

    def test_inner_protection_and_increment(self):
        from .guard_search import increments, protected
        cells = np.array([31*50+24, 32*50+24, 34*50+24, 35*50+24])
        moves = np.column_stack((cells, [1, 1, 2, 1]))
        atoms = [(0,), (1,), (2,), (2, 3), (1, 2)]
        p = np.array([[.5], [.48], [.5]])
        mask = protected(np.zeros(2500, int), moves, atoms, p)
        np.testing.assert_array_equal(mask, [True, False, True, True, False])
        der = np.arange(280.).reshape(10, 4, 7)
        lengths, ids, response = increments(moves, atoms, der)
        for i, a in enumerate(atoms):
            self.assertEqual(lengths[i], len(a))
            np.testing.assert_array_equal(ids[i, :len(a)], cells[list(a)])
            self.assertTrue(np.all(ids[i, len(a):] == 2500))
            np.testing.assert_array_equal(response[:, i], der[:, list(a)].sum(axis=1))

    def test_guarded_path_rollback(self):
        from .guard_search import increments, path
        # Slot 1 fails an adjacency test. Slot 2 is disallowed only on the margin path.
        cells = np.array([122, 123, 122, 124])
        moves = np.column_stack((cells, [1, 2, 3, 4]))
        atoms = [(0, 1), (2,), (3,)]
        z = np.tile([.006, 0., .001, 0., 0., 0., 0.], (10, 1))
        delta = np.zeros((10, 4, 7))
        delta[:, :, 0] = [-.002, -.002, -.0008, -.0003]
        inc = increments(moves, atoms, delta)
        ids = np.zeros(2500, dtype=int)
        for rule, i in (("margin", 3), ("open", 2)):
            (out, obs, trace, rejected), = path(
                "circ_rot", ids, moves, atoms, inc, z, goal("circ_rot"),
                lambda state, c, dest: dest != 2, rule, (1,), np.array([True, False, True]))
            self.assertEqual(rejected, 0)
            self.assertEqual(trace, [[moves[i].tolist()]])
            self.assertEqual(np.flatnonzero(out).tolist(), [cells[i]])
            np.testing.assert_allclose(obs, z+delta[:, i])
        (out, obs, trace, rejected), = path(
            "circ_rot", ids, moves, atoms, inc, z, goal("circ_rot"),
            lambda state, c, dest: dest != 2, "open", (2,))
        self.assertEqual(rejected, 1)
        self.assertEqual(trace, [[moves[2].tolist()], [moves[3].tolist()]])
        self.assertEqual(out[cells].tolist(), [3, 0, 3, 4])
        np.testing.assert_allclose(obs, z+delta[:, 2:].sum(axis=1))
        self.assertFalse(ids.any())


if __name__ == "__main__":
    unittest.main()
