"""Offline checks for source reuse, geometry matching, and the extra direct state."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import guard_replay as gr
from . import fab_replay as fr
from . import joint_replay as jr
from . import fab_panel as fp


def read(name):
    return fp.read(fp.DATA/(name+".csv"))


def keys(name):
    return {dev: fr.geometry_id(*pair)
            for (dev, _), pair in fr.winners(fp.DATA/(name+".npz")).items()}


class GuardReplay(unittest.TestCase):
    def test_full_histories(self):
        for origin, (name, _) in gr.HISTORY.items():
            winners, index = gr.previous(origin)
            self.assertEqual(len(index), 528)
            expected = keys(name)
            for (dev, m, src), row in index.items():
                self.assertIn((dev, "robust"), winners)
                self.assertEqual(row["key"], expected[dev])
                self.assertEqual(len(bytes.fromhex(row["checksum"])), 32)
                self.assertIn(m, (30, 40))
                self.assertIn(src, gr.SOURCES)

    def test_whole_or_partial(self):
        # An identical tag and device do not allow the wrong geometry to reuse a field.
        case = "circ_rot", "robust"
        before = {case: jr.uniform()}
        after = {case: jr.uniform()}
        after[case][1][0, 0, 2] = np.nextafter(0., 1.)
        digest = fr.fingerprint()
        meta = fr.metadata(30, "nominal", before, 1, digest)
        size = 8*fr.ORDER+5
        data = dict(meta, fields=np.ones((1, 50, 50, 2, 2)), edits=np.zeros((1, 3)),
                    residuals=np.zeros(1), symmetry=np.zeros(1), flux=np.zeros(1),
                    blocks=np.ones((1, size, size)), rhs=np.ones((1, size, 2)), base=np.ones((1, 2, 2)),
                    flags=np.zeros((1, 3), int), seconds=1.)
        data["sha256"] = fr.checksum(data)
        row = dict(key=meta["keys"][0], checksum=data["sha256"])
        index = {(case[0], 30, "nominal"): row}
        with TemporaryDirectory() as td, patch.object(gr, "previous", return_value=(before, index)):
            base = Path(td)
            folder = base/"current"/"replay_circ_rot"
            folder.mkdir(parents=True)
            job = jr.Job(folder, base/"Fab1", base/"Tol_v1", before, 30, "nominal", digest)
            old = gr.previous_path(job, "Joint1")
            old.parent.mkdir(parents=True)
            fr.persist(old, **data)
            gr.run(job)
            gr.run(job)
            with np.load(job.file, allow_pickle=False) as f:
                saved = dict(f)
            self.assertEqual(str(saved["origin"]), "Joint1")
            self.assertEqual(int(saved["fresh_solves"]), 0)
            self.assertEqual(int(saved["new_blocks"]), 0)
            with self.assertRaises(ValueError):
                gr.validate(dict(saved, origin=""), meta)
            with self.assertRaises(ValueError):
                gr.validate(dict(saved, joint_main=2), meta)
            other = job._replace(layouts=after)
            self.assertFalse(gr.matching(other, fr.geometry_id(*after[case])))
            with self.assertRaises(ValueError):
                gr.run(other)
            caches, hits = gr.initial_blocks(other, fr.layout_ids(after)[0])
            self.assertEqual(hits["joint_main"], 1)
            self.assertEqual(caches[0], fr.layout_ids(before)[0])
            row["checksum"] = "0"*64
            with self.assertRaises(ValueError):
                gr.initial_blocks(other, fr.layout_ids(after)[0])
            with self.assertRaises(ValueError):
                gr.run(job)

    def test_signed_geometry(self):
        qa = read("joint_winner_qa")
        winners = keys("joint_winners")
        self.assertEqual(len(gr.check_qa(qa, winners)), 180)
        for patch_values in (dict(layout_sha256="bad"), dict(h_min_um=79.99),
                             dict(strict_ok=0), dict(g_min_um="nan")):
            with self.assertRaises(ValueError):
                gr.check_qa([dict(qa[0], **patch_values), *qa[1:]], winners)
        with self.assertRaises(ValueError):
            gr.check_qa([*qa, dict(qa[0], g_min_um=200.)], winners)

    def test_train_library_signature_and_mesh(self):
        case = "circ_rot", "robust"
        layouts = {case: jr.uniform()}
        wanted = fr.layout_ids(layouts)[0]
        sid = np.array([wanted[0][0]], dtype=np.int32)
        params = np.frombuffer(wanted[0][1], dtype=np.float64).reshape(1, -1)
        signature = jr.signature(sid, params)
        with TemporaryDirectory() as td, patch.object(fp, "read", return_value=[
                dict(device=case[0], digest=signature)]):
            base = Path(td)
            job = jr.Job(base/"new"/"replay_circ_rot", base/"Fab1", base/"Tol_v1",
                         layouts, 40, "plus5", fr.fingerprint())
            old = base/"Joint1"
            old.mkdir()
            fr.persist(jr.library(old, case[0]), sid=sid, params=params)
            path = jr.blockfile(old, case[0], 40, "plus5")
            size = 8*fr.ORDER+5
            data = dict(m=40, state="plus5", key=signature, S=np.ones((1, size, size)),
                        d=np.ones((1, size, 2)), B=np.ones((1, 2, 2)), flags=np.zeros((1, 3), int))
            fr.persist(path, **data)
            matched, hits = gr.initial_blocks(job, wanted)
            self.assertEqual(matched[0], wanted)
            self.assertEqual(hits["joint_catalog"], 1)
            for fields in (dict(m=30), dict(state="minus5"), dict(key="bad")):
                fr.persist(path, **dict(data, **fields))
                with self.assertRaisesRegex(ValueError, "Stale Joint1"):
                    gr.initial_blocks(job, wanted)

    def test_nine_and_ten_views(self):
        for layout, archive in (("joint_winners", "joint_panel"),
                                ("joint_secondary", "joint_secondary_panel")):
            winners = keys(layout)
            raw, direct = read(archive), read("joint_direct")
            rows = gr.extend(raw, direct, winners)
            self.assertEqual(len(rows), 636)
            exact = {(r["device"], int(r["mesh"]), r["scenario"]): r for r in direct
                     if r["key"] == winners[r["device"]]}
            for old, r in zip(raw, rows, strict=True):
                self.assertEqual(r["variant"], "guard")
                self.assertAlmostEqual(r["L_extra"], float(old["L_extra"]), places=12)
                for k in fp.MODEL_DATA:
                    self.assertEqual(r[k], float(old[k]))
                    alt = exact.get((r["device"], r["mesh"], r["scenario"]), old)
                    self.assertAlmostEqual(r[k+"_extra"], float(alt[k]), places=10)
            one = next(r for r in exact.values() if r["scenario"] == "nominal")
            with self.assertRaises(ValueError):
                gr.extend(raw[:-1], direct, winners)
            with self.assertRaises(ValueError):
                gr.extend(raw, direct+[dict(one, L="1.")], winners)
            with self.assertRaises(ValueError):
                gr.extend(raw, direct+[dict(one, source="plus5")], winners)
            with self.assertRaises(ValueError):
                gr.extend([dict(raw[0], geometry="bad"), *raw[1:]], direct, winners)
            with self.assertRaises(ArithmeticError):
                gr.extend(raw, [dict(r, J="1.") if r is one else r for r in direct], winners)


class GuardPublished(unittest.TestCase):
    def test_final_replay(self):
        rows, traces = read("guard_panel"), read("guard_replay")
        direct = read("guard_direct")
        winners = keys("guard_winners")
        self.assertEqual(len(traces), 528)
        self.assertEqual(len(rows), 636)
        expected = {(d, m, s) for d in winners for m in (30, 40) for s in gr.SOURCES}
        for q in traces:
            state = d, m, s = q["device"], int(q["mesh"]), q["source"]
            expected.remove(state)
            self.assertEqual(q["key"], winners[d])
            self.assertEqual(len(bytes.fromhex(q["checksum"])), 32)
            for k in ("residual", "symmetry", "flux"):
                self.assertTrue(0 <= float(q[k]) < 1.e-7)
            self.assertGreater(float(q["seconds"]), 0.)
            whole = int(q["reused_whole"])
            self.assertEqual(whole, int(bool(q["origin"])))
            self.assertEqual(whole+int(q["fresh_solves"]), 1)
            if whole:
                self.assertEqual(q["checksum"], gr.previous(q["origin"])[1][state]["checksum"])
            self.assertTrue(all(int(q[k]) >= 0 for k in (*gr.COUNTS, *gr.OBS)))
            blocks = sum(int(q[k]) for k in ("reused_fab", "reused_domain", "reused_tol", "new_blocks"))
            self.assertEqual(blocks, (1-whole)*int(q["blocks"]))
            self.assertLessEqual(sum(int(q[k]) for k in gr.COUNTS), int(q["reused_domain"]))
            if s in fr.SPATIAL:
                self.assertEqual(blocks, 0)
        self.assertFalse(expected)
        qa = gr.check_qa(read("guard_winner_qa"), winners)
        for q, rebuilt in zip(rows, gr.extend(rows, direct, winners), strict=True):
            d = q["device"]
            source = qa[d, "robust", q["geometry"]]
            self.assertEqual(float(source["h_min_um"]), float(q["width_um"]))
            self.assertEqual(float(source["g_min_um"]), float(q["clearance_um"]))
            for k, v in rebuilt.items():
                if isinstance(v, str):
                    self.assertEqual(q[k], v)
                else:
                    self.assertAlmostEqual(float(q[k]), v, places=11)
            for suffix in ("", "_extra"):
                self.assertGreater(float(q["dP_Pa"+suffix]), 0.)
                self.assertAlmostEqual(float(q["L"+suffix]), np.hypot(float(q["E"+suffix]),
                                                                      float(q["J"+suffix])), places=11)
