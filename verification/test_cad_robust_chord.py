"""Check near-tangent Gielis cuts on the actual robust 40 mm STEP files.

Use each writer's Python with -m verification.test_cad_robust_chord <robust-dir> <csv>.
The normal unittest uses only the compact checked-in tables and frozen layouts.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import unittest

import numpy as np

from .limit_work import DATA
from .test_cad_chord import _measure, _parametric, _source_curve, _step_curves


def _refine(arcs, fixed, fraction):
    """Bracketing density check. The cut station is shared by the two curves."""
    # _parametric identifies the lower-left lobe. Reflect the actual wire
    # (including its derivative) when the production station is above the centre.
    if fraction > .5:
        fixed, fraction = -fixed, 1-fraction
        arcs = [(lambda t, v=v: v(t)*[1., -1.], lambda t, dy=dy: -dy(t), g)
                for v, dy, g in arcs]
    first, last = [_measure(_parametric(arcs, n), fixed, fraction) for n in (1, 16)]
    if max(abs(last[k] - first[k]) for k in first) > 1e-7:
        raise ValueError("Unstable parametric cut")
    return {k: last[k] for k in ("tip_y_um", "fixed_crossings", "fixed_delta_um", "fixed_chord_um")}


def _probe(case, root, role, params):
    import gmsh
    from .cad_manufacturing import _chord
    from .cad_step import _cap
    from reproduction.geometry import unit_centroids_mm

    qa = case["step_" + role + "_qa"]
    flagged = {tuple(r["cell"]): r["chord_um"] for r in qa["gielis_short_cells"]}
    if not flagged:
        return
    suffix = "pillars_only_compound" if role == "pillars" else "plugin_insert_with_base"
    name = f"STEP/{case['stem']}_{suffix}.step"
    path = root / name
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != case["sha256"][name] or gmsh.__version__ != qa["gmsh_version"]:
        raise ValueError("Unexpected file or Gmsh build")
    xy = np.stack(unit_centroids_mm(50, 40.), axis=-1)
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        gmsh.option.setNumber("Geometry.OCCImportLabels", 0)
        m = gmsh.model
        m.add("wire")
        solids = m.occ.importShapes(str(path))
        m.occ.synchronize()
        if len(solids) != 2500 + (role == "insert"):
            raise ValueError("Unexpected solid count")
        for solid in solids:
            x, y, z = m.occ.getCenterOfMass(*solid)
            cell = (int((x+20.)/.8), int((y+20.)/.8))
            if cell not in flagged or z < 0:
                continue
            p = params[cell]
            c, s = np.cos(p[2]), np.sin(p[2])
            faces = m.getBoundary([solid], combined=False, oriented=False)
            top = max(faces, key=lambda f: m.occ.getCenterOfMass(*f)[2])
            points, edges = _cap(m, top, 1.6)
            rot = np.array([[c, -s], [s, c]])
            wire = _step_curves(m, edges, xy[cell], rot)
            cut = _chord((points[:, :2] - xy[cell]) @ rot)
            chord = flagged.pop(cell)
            if cut["station_axis"] != "y" or abs(chord - cut["chord_um"]) > 1e-5:
                raise ValueError(f"Could not reproduce sampled warning {cell}")
            fraction = cut["station_fraction"]
            fixed = 800*p[1]*(fraction-.5)
            row = dict(gmsh=gmsh.__version__, device=case["device_key"], key=case["layout_sha256"],
                       role=role, step_sha256=digest, i=cell[0], j=cell[1], fraction=fraction,
                       sampled_chord_um=chord, lower_frame_y_um=-abs(fixed))
            for prefix, arcs in (("source", _source_curve(p)), ("step", wire)):
                row.update({prefix+"_"+k: v for k, v in _refine(arcs, fixed, fraction).items()})
            yield row
        if flagged:
            raise ValueError(f"Unresolved warning cells {flagged}")
    finally:
        gmsh.finalize()


def _batch(task):
    return list(_probe(*task))


def _run(root, jobs):
    from .cad_matrix import verified_layout
    controls = json.loads((DATA / "cad_controls.json").read_bytes())
    tasks = []
    checks = sorted((root / "checks").glob("*Robust*.json"))
    if len(checks) != 6:
        raise ValueError("Expected exactly six robust layouts")
    for check in checks:
        case = json.loads(check.read_bytes())
        _, (_, params, _) = verified_layout(root, case, controls)
        for role in ("pillars", "insert"):
            if case["step_" + role + "_qa"]["gielis_short_cells"]:
                tasks.append((case, root, role, params))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for batch in pool.map(_batch, tasks):
            yield from batch


class TestRobustChordEvidence(unittest.TestCase):
    def test_every_flagged_step_station_is_bound_to_the_production_file(self):
        folder = DATA / "cad_p0"
        proof = json.loads((folder / "cad_delivery_regression.json").read_bytes())
        with (folder / "cad_manufacturing_cells.csv").open(encoding="utf8") as stream:
            flags = {(r["device"], role, int(r["i"]), int(r["j"])): float(r[role+"_chord_um"])
                     for r in csv.DictReader(stream) if r["variant"] == "robust"
                     for role in ("pillars", "insert") if r[role+"_chord_um"]}
        self.assertTrue(flags)
        layouts = json.loads((DATA / "robust_40mm_metrics.json").read_bytes())["devices"]
        results = {}
        for version, run in proof["versions"].items():
            expected = flags.copy()
            with (folder / f"cad_robust_chords_{version[0]}.csv").open(encoding="utf8") as stream:
                for r in csv.DictReader(stream):
                    d, role = r["device"], r["role"]
                    cell = d, role, int(r["i"]), int(r["j"])
                    self.assertAlmostEqual(expected.pop(cell), float(r["sampled_chord_um"]), delta=1.e-5)
                    self.assertEqual(r["gmsh"], version)
                    self.assertEqual(r["step_sha256"], run["step_sha256"][f"{d}/robust/{role}"])
                    self.assertEqual(r["key"], layouts[d]["key"])
                    for name in ("source", "step"):
                        delta = float(r[name+"_fixed_delta_um"])
                        tip = float(r[name+"_tip_y_um"])
                        self.assertAlmostEqual(float(r["lower_frame_y_um"])-tip, delta, delta=1.e-8)
                        self.assertEqual(int(r[name+"_fixed_crossings"]), 4 if delta > 0 else 2)
                        chord = float(r[name+"_fixed_chord_um"])
                        result = d, cell[2:], name
                        self.assertAlmostEqual(chord, results.setdefault(result, chord), delta=1.e-5)
                    self.assertEqual(int(r["step_fixed_crossings"]), 4)
                    self.assertGreater(float(r["step_fixed_chord_um"]), 0.)
                    self.assertLess(float(r["step_fixed_chord_um"]), 80.)
            self.assertFalse(expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("delivery", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    results = list(_run(args.delivery, args.jobs))
    with args.output.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print("Checked", len(results), "STEP profile warnings")
