"""Exercise the locked CAD inputs without CAD packages, catalog Git objects or solvers."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from .cad_layout import (
    _boxes, load_paper_layout, load_robust_layout, reference_dimensions, validate_robust_metrics,
)
from .limit_work import DATA
from .neighbor_fields import geometry_id
from .paper_design import ARMS, inspect_arm, save_npz_exclusive


MICRO = SimpleNamespace(SHAPE_NAMES=("Rect", "Ellipse", "Capsule", "Superellipse", "Fish", "Gielis"))


class TestCADLayout(unittest.TestCase):
    def test_reference_lengths_use_the_source_side(self):
        for device, _ in ARMS:
            ref = load_robust_layout(device, MICRO)[1]
            dims = reference_dimensions(ref, 40.)
            fh = ref["provenance"]["finite_height_1p6mm"]
            self.assertEqual(dims["reference_side_mm"], 40.)
            self.assertEqual(dims["h_eff_ref_scaled_um"], round(fh["nominal_h_min_um"], 4))
            self.assertEqual(dims["g_min_ref_scaled_um"], round(fh["nominal_g_min_um"], 4))
        ref = load_paper_layout("circ_cloak", MICRO)[1]
        self.assertEqual(reference_dimensions(ref, 40.)["g_min_ref_scaled_um"],
                         round(10*ref["min_clearance_um"], 4))

    def test_metrics_reject_invalid_grid_scope_or_swapped_device(self):
        p = load_robust_layout("circ_cloak", MICRO)[1]["provenance"]
        fh = p["finite_height_1p6mm"]
        other = load_robust_layout("circ_conc", MICRO)[1]["provenance"]
        first, second = p["metrics"]
        for edit in (dict(metrics=[first, second, dict(first, E=999)]),
                     dict(metrics=[dict(first, C=second["C"]), second]),
                     dict(metrics=[dict(first, rel_res=float("nan")), second]),
                     dict(target_scale_mm=36.), dict(target_height_mm=2.), dict(tolerance_um=9.),
                     dict(finite_height_1p6mm=other["finite_height_1p6mm"]),
                     dict(finite_height_1p6mm=dict(fh, M40_nominal=dict(fh["M40_nominal"], gain=1.5))),
                     dict(high_grid=other["high_grid"]), dict(archive_commit="0"*40)):
            with self.subTest(fields=list(edit)), self.assertRaises(ValueError):
                validate_robust_metrics("circ_cloak", p["key"], dict(p, **edit))

    def test_mainline_devices_and_boundaries_match_decision_table(self):
        with (DATA / "limit_decisions.csv").open(encoding="utf8", newline="") as stream:
            decisions = {r["arm"]: r for r in csv.DictReader(stream)
                         if (r["stage"], r["method"], r["mesh"]) == ("plain", "shared", "20")}
        self.assertEqual(len(decisions), 12)
        for device, matched in ARMS:
            with self.subTest(device=device, matched=matched):
                des, ref = load_paper_layout(device, MICRO, matched=matched)
                meta = ref["provenance"]
                row = decisions[device + ("_matched" if matched else "_free")]
                self.assertEqual(meta["arm"], row["arm"])
                self.assertEqual(meta["key"], row["key"])
                self.assertEqual(geometry_id(des["unit_shape_id"], des["unit_params"]), row["key"])
                self.assertEqual(sum(ref["shape_counts"].values()), des["shell_mask"].sum())
                self.assertEqual(ref["E_worst"], float(row["E"]))
                self.assertEqual(ref["J_core_spectral"], float(row["J"]))
                self.assertGreaterEqual(ref["min_clearance_um"], 8.0)
                json.dumps(ref, allow_nan=False)

    def test_inspect_npz_replay(self):
        arrays, _, _ = inspect_arm("comp_rot_matched", "legacy")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "layout.npz"
            save_npz_exclusive(path, arrays)
            des, ref = load_paper_layout("comp_rot", MICRO, policy="legacy",
                                         matched=True, layout_path=path)
            for field in ("unit_params", "unit_shape_id", "idx"):
                np.testing.assert_array_equal(des[field], arrays[field])
            self.assertEqual(ref["provenance"]["layout_file"]["sha256"],
                             hashlib.sha256(path.read_bytes()).hexdigest())
            with self.assertRaises(ValueError):
                load_paper_layout("comp_rot", MICRO, policy="legacy", layout_path=path)

    def test_run_npz_and_certified_decision(self):
        arrays, _, _ = inspect_arm("circ_conc_free", "certified")
        _, ref = load_paper_layout("circ_conc", MICRO, policy="certified")
        meta = ref["provenance"]
        record = {k: meta[k] for k in ("arm", "device", "matched", "stage", "proposal", "selected", "key")}
        record.update(policy="screen", certified=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "paper_circ_conc_free_screen_cert_layout.npz"
            sidecar = path.with_name("paper_circ_conc_free_screen_cert_decision.json")
            np.savez(path, unit_shape_id=arrays["unit_shape_id"].astype(np.int64),
                     unit_params=arrays["unit_params"], idx=arrays["idx"], key=arrays["key"])
            sidecar.write_text(json.dumps(record), encoding="utf8")
            des, ref = load_paper_layout("circ_conc", MICRO, policy="certified", layout_path=path)
            self.assertEqual(des["key"], record["key"])
            self.assertEqual(ref["provenance"]["decision_file"]["name"], sidecar.name)
            # This arm has identical screen and certified layouts.
            with self.assertRaisesRegex(ValueError, "decision"):
                load_paper_layout("circ_conc", MICRO, policy="screen", layout_path=path)

    def test_rejects_false_provenance_and_self_consistent_replacements(self):
        arrays, _, _ = inspect_arm("circ_rot_free")
        sid, params = arrays["unit_shape_id"], arrays["unit_params"]
        changed = params.copy()
        changed[0, 0, 0] += 1e-14
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "layout.npz"
            for update in (dict(idx=arrays["idx"][::-1]), dict(shell=~arrays["shell"]),
                           dict(policy="legacy"), dict(unit_shape_id=sid + 0.5),
                           dict(unit_params=changed, key=geometry_id(sid, changed)),
                           dict(unit_shape_id=sid.T, unit_params=params.transpose(1, 0, 2))):
                with self.subTest(fields=list(update)):
                    np.savez(path, **(arrays | update))
                    with self.assertRaises(ValueError):
                        load_paper_layout("circ_rot", MICRO, layout_path=path)

    def test_boxes_use_pitch_coordinates_and_do_not_clip_at_cell_edges(self):
        params = np.zeros((1, 2, 9))
        params[0, 0, :3] = 1.2, .2, np.pi/2
        params[0, 1, :3] = .2, .6, 0
        bounds = _boxes(np.array([[0, 2]]), params)
        np.testing.assert_allclose(bounds, [[[.4, .6, -.1, 1.1], [.2, .8, .2, .8]]])
