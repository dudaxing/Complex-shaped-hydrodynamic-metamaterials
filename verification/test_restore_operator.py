"""R6 catalogue checks using an analytical wall without CAD or PARDISO dependencies."""
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from reproduction.em_solver import rect_sdf
from . import restore_operator as ro
from .restore_operator_check import sample,comparison


class Rectangle:
    def __init__(self,micro,bias,radius,shrink,samples):
        if (bias,radius,shrink,samples)!=(0.,0.,0.,2880):
            raise ValueError("Expected nominal wall")

    def eval_shape_sdf_world(self,x,y,cx,cy,kind,p,poly):
        if kind!=0 or poly is not None:
            raise ValueError("Unexpected shape")
        return rect_sdf(x,y,cx,cy,*p[:3])


def catalogue(root,m,pair):
    substitute=SimpleNamespace(ProcessWall=Rectangle)
    with patch.dict("sys.modules",{"verification.tol_geometry":substitute}):
        return ro.library(root,m,"nominal",*pair,micro=object())


class Operator(unittest.TestCase):
    def test_small_system(self):
        with TemporaryDirectory() as tmp:
            # Solve one high mesh in CI. The numerical audit exercises all four.
            lib=catalogue(tmp,50,sample())
            q=comparison(50,lib)
            self.assertEqual((q["dof_mac"],q["dof_r6"]),(24170,154))
            self.assertLess(max(q[k] for k in ("rel_mac","rel_r6","adjoint_diff")),1.e-9)
            self.assertAlmostEqual(q["error"],.001772663528,delta=2.e-9)
            self.assertGreater(q["lower"],0.)
            self.assertGreater(q["upper"],q["lower"])

    def test_cache(self):
        with TemporaryDirectory() as tmp:
            sid,p=sample()
            orig=catalogue(tmp,30,(sid,p))
            flipped=(sid[::-1,:],p[::-1,:])
            with patch.object(ro.op,"condense_tile",side_effect=AssertionError("Incomplete cache")):
                second=catalogue(tmp,30,flipped)
            for a,b in zip(orig,second,strict=True):
                np.testing.assert_array_equal(a[[2,3,0,1]],b)
            path=ro._settings(tmp,30,"nominal")[0]
            self.assertNotEqual(path,ro._settings(tmp,30,"plus5")[0])
            self.assertNotEqual(path,ro._settings(tmp,60,"nominal")[0])
            self.assertNotEqual(path,ro._settings(tmp,30,"d1680")[0])
            with closing(sqlite3.connect(path)) as conn:
                self.assertEqual(conn.execute("SELECT count(*) FROM tiles").fetchone()[0],3)
                with conn:
                    conn.execute("UPDATE tiles SET digest=zeroblob(32)")
            with self.assertRaisesRegex(ValueError,"Corrupt"):
                catalogue(tmp,30,flipped)

    def test_bad_input(self):
        sid,p=sample()
        with TemporaryDirectory() as tmp:
            for m,s in ((10,"nominal"),(40.5,"plus5"),(60,"minus2_random2"),(50,"stokes")):
                with self.assertRaises(ValueError):
                    ro.library(tmp,m,s,sid,p)
            with self.assertRaises(ValueError):
                ro.solve(tmp,60,"nominal",{})
            with self.assertRaises(ValueError):
                ro.solve(tmp,60,"nominal",{"bad":(sid,p)})
            p[1,0,1]=np.nan
            with self.assertRaises(ValueError):
                catalogue(tmp,60,(sid,p))
            self.assertFalse(list(Path(tmp).iterdir()))
