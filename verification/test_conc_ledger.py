"""Offline input, repeat and failure checks for the full-device archive reader."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import conc_ledger as audit
from .conc_batch import label


CAD = ("circ_conc", "cad", 8, 1600, 0, 1)
BG = ("uniform", "bg", 8, 1600, 0, 1)
FLAT = (*CAD[:-1], 0)


def sample(job):
    d, v, m, t, g, z = job
    env = dict(python="3", os="Linux", scipy="1", numpy="2", shapely="2", pypardiso="0.4.7")
    data = dict(device=d, variant=v, mesh=m, depth_um=t, gap_um=g, level=z, key=audit.KEYS[d, v],
                archive=audit.ARCHIVE, signature=audit.SIGNATURE, ordering="native", runner=audit.RUNNER,
                sealed=0, runtime=json.dumps(env), ndof=500000, nnz=4000000, refinements=0, peak=1120.,
                seconds=10., residuals=np.array([1e-13, 2e-13]),
                fields=np.broadcast_to(.01*np.eye(2), (50, 50, 2, 2)).copy())
    if z:
        data.update(pressure=np.ones((50, 50, 2)), work_residual=3e-12, flux=np.ones(2)*1e-14,
                    vertical_rms=np.ones(2)*.001, vertical_energy=np.ones(2)*.01,
                    upper=np.eye(2)*g*1e-5, over_tip=np.eye(2)*g*2e-6)
    return data


class TestLedger(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def save(self, job, **updates):
        path = self.root / (label(*job)+".npz")
        np.savez(path, **dict(sample(job), **updates))
        return path

    def test_typed_and_csv_records(self):
        self.save(CAD, runner=audit.EARLY)
        self.save(FLAT)
        gap = ("comp_conc", "cad", 8, 1760, 160, 1)
        self.save(gap, ordering="reverse")
        jobs = [CAD, FLAT, gap]
        bank, rows, repeats = audit.collect(self.root, jobs)
        self.assertEqual((len(bank), len(rows), repeats), (5, 3, []))
        for job, row in zip(jobs, rows, strict=True):
            k = label(*job)
            self.assertEqual(tuple(row), audit.COLUMNS)
            self.assertEqual(row["origin"], "fresh")
            audit.admit(job, {key: str(val) for key, val in row.items()}, bank[k], bank.get(k+"__p"))
        self.assertFalse(rows[1]["pressure_sha256"] or rows[1]["work_residual"])

    def test_field_integrity_and_energy(self):
        r, a, p = audit._fresh(self.save(CAD), CAD)
        for edit in (dict(key=audit.KEYS["comp_conc", "cad"]), dict(depth_um=1760), dict(work_residual=1e-8),
                     dict(sha256=""), dict(pressure_sha256=""), dict(flux_x=-1.), dict(residual_y=1e-7),
                     dict(vertical_energy_y=1.), dict(vertical_rms_x=0.), dict(over_tip_y=.02),
                     dict(signature=""), dict(origin="archive", runner="", runtime="", work_residual=""),
                     dict(seconds=float("nan")), dict(mesh=8.5), dict(runtime="{}")):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                audit.admit(CAD, dict(r, **edit), a, p)
        with self.assertRaises(ValueError):
            audit.admit(CAD, r, a*1.1, p)
        for x in (-a, a[..., 0], a.astype("float32"), a+np.array([[0., 1.], [0., 0.]])):
            with self.assertRaises(ValueError):
                audit.admit(CAD, dict(r, sha256=audit.digest(x)), x, p)
        with self.assertRaises(ValueError):
            audit.admit(CAD, r, a, p+1.)

    def test_partial_and_duplicate(self):
        with self.assertRaises(FileNotFoundError):
            audit.collect(self.root, [CAD])
        self.assertEqual(audit.collect(self.root, [CAD], partial=True), ({}, [], []))
        with self.assertRaises(ValueError):
            audit.collect(self.root, [CAD, CAD], partial=True)
        for job in (FLAT, (*CAD[:2], 10, *CAD[3:])):
            self.save(job, runner=audit.EARLY)
            with self.assertRaises(ValueError):
                audit.collect(self.root, [job], partial=True)
        self.save(CAD, archive="wrong")
        with self.assertRaises(ValueError):
            audit.collect(self.root, [CAD], partial=True)

    def test_repeat_precedence_and_divergence(self):
        for z in (0, 1):
            job = (*BG[:-1], z)
            k = label(*job)
            path = self.save(job)
            r, a, p = audit._fresh(path, job)
            old = dict(r, origin="archive", runner="", runtime="", work_residual="")
            if not z:
                old.update(sealed="", refinements="")
            with patch.object(audit, "_controls", return_value={k: (old, a, p)}):
                self.save(job, fields=a*(1+1e-11))
                bank, ledger, repeats = audit.collect(self.root, [job])
                self.assertEqual(ledger[0]["origin"], "fresh")
                self.assertEqual(repeats[0]["fresh_sha256"], audit.digest(bank[k]))
                self.assertAlmostEqual(repeats[0]["field_relative"], 1.e-11, places=13)
                self.assertEqual(repeats[0]["pressure_relative"], 0. if z else "")
                self.save(job, fields=a*1.00001)
                with self.assertRaises(ValueError):
                    audit.collect(self.root, [job], partial=True)
                if z:
                    self.save(job, pressure=p*1.00001)
                    with self.assertRaises(ValueError):
                        audit.collect(self.root, [job])
                path.unlink()
                bank, ledger, repeats = audit.collect(self.root, [job])
                self.assertEqual(ledger[0]["origin"], "archive")
                self.assertFalse(repeats)
