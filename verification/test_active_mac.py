"""Portable MAC backend checks, plus an explicit read-only historical replay."""
import hashlib
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from . import active_mac as am
from .fab_mac import specification
from .fab_replay import UNIFORM, SPATIAL
from .reserve_model import frozen, load, read


def replay(parent):
    """Check real archived input fields out of tree. No solver call or reuse in active search."""
    parent = Path(parent).resolve()
    layouts = {**frozen(), **load(am.DATA/"reserve_shortlist.npz")}
    results = {}
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for stage in ("critical", "stress", "followup"):
            prior = parent/("Reserve1_"+stage)
            expected = {(x["device"], x["variant"], int(x["mesh"]), x["scenario"]): x
                        for x in read(am.DATA/f"reserve_{stage}.csv")}
            maxdiff, count, n = 0., 0, 0
            for row in read(am.DATA/f"reserve_{stage}_mac.csv"):
                d, v, m, s = row["device"], row["variant"], int(row["mesh"]), row["state"]
                pair = am.fp.uniform() if v == am.BG else layouts[d,v]
                req = am.job(root, d, v, pair, m, s)
                meta = req[2]
                with np.load(am.location(prior,m,s,(d,v)),allow_pickle=False) as f:
                    data = dict(f)
                if (row["key"] != meta["key"] or row["map_sha256"] != meta["map_sha256"]
                        or meta["drag"] != data["drag"] or meta["depth_um"] != data["height_um"]+data["gap_um"]
                        or row["identity"] != data["identity"] or row["field_sha256"] != am._hash(data["fields"])
                        or any(row[k] != str(data[k].item()) for k in
                               ("device","state","mesh","key","field_sha256","map_sha256","samples"))):
                    raise ValueError("Mismatched archived source")
                # The release identifiers differ. Only convert the temporary copy after checking the old ledger.
                data.update(meta)
                am.validate(data,meta)
                am.persist(req[0],**data)
                n += 1
                if v == am.BG:
                    continue
                ctrl = am.job(root,d,am.BG,am.fp.uniform(),m,s)
                measured = am.observe(req,ctrl,s,parent=parent)
                actual = expected.pop((d,v,m,s))
                if set(actual) != set(measured):
                    raise ArithmeticError("Unexpected output format")
                for k,x in measured.items():
                    if k in ("device","variant","scenario","key"):
                        if x != actual[k]:
                            raise ValueError("Unmatched layout or condition")
                    else:
                        err = abs(float(x)-float(actual[k]))
                        if not err < 1.e-10:
                            raise ArithmeticError("Different measurement")
                        maxdiff = max(maxdiff,err)
                count += 1
            if expected or (n,count) != {"critical":(120,108),"stress":(258,230),"followup":(8,6)}[stage]:
                raise ArithmeticError("Incomplete historical replay")
            results[stage] = n,count,maxdiff
    return results


def _field(x):
    return np.broadcast_to(x*np.eye(2),(50,50,2,2)).copy()


def _mock_solver(x):
    return dict(fields=_field(x), residuals=np.array([1.e-12,2.e-12]), ndof=100, nnz=500,
                peak_mib=1.1, pardiso="mock")


def _seed(req,x):
    values = _mock_solver(x)
    am.persist(req[0], **values, **req[2], sealed=0, seconds=.5, field_sha256=am._hash(values["fields"]))


class ActiveMac(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()/"case"
        self.root.mkdir()
        self.d = "circ_cloak"
        self.pair = frozen()[self.d,"inc"]

    def request(self, s, label="inc", m=30):
        return am.job(self.root,self.d,label,am.fp.uniform() if label==am.BG else self.pair,m,s)

    def test_panel_groups(self):
        self.assertEqual((len(am.SCENARIOS),len(am.SOURCES)),(57,44))
        self.assertEqual(set(am.SOURCES), set(UNIFORM)|set(SPATIAL))
        self.assertEqual([len({am.source(s) for m,s in am.LEVELS[k] if m==30})
                          for k in ("train","direct","extended")],[5,7,9])
        all_names = set()
        for src in am.SOURCES:
            ref = self.request(src)
            for s in am.siblings(src):
                self.assertNotIn(s,all_names)
                all_names.add(s)
                self.assertEqual(am.source(s),src)
                self.assertEqual(am.siblings(s),am.siblings(src))
                req = self.request(s)
                self.assertEqual(req[0],ref[0])
                self.assertEqual(req[2],ref[2])
                if src in UNIFORM:
                    settings = specification("plus5" if s.startswith("plus5_short") else s)
                    self.assertEqual(req[2]["geometry"],settings["geometry"])
                    self.assertAlmostEqual(req[2]["drag"],settings["drag"],13)
                    self.assertEqual(req[2]["depth_um"],settings["height_um"]+settings["gap_um"])
        self.assertEqual(all_names,set(am.SCENARIOS))
        self.assertEqual(set(am.siblings("raised40")),{"height1640","raised40"})
        self.assertEqual(set(am.siblings("mix_minus_1640")),{"mix_minus_1560_80","mix_minus_1640_0"})
        self.assertEqual(len({self.request(s)[0] for s in am.SCENARIOS}),44)

    def test_spatial_assignment(self):
        ii,jj = np.indices((50,50))
        for d in am.ORDER:
            x,y = am.geometry.unit_centroids_mm()
            shell = am.geometry.device_region_masks(x,y,d)[1].astype(int)
            maps = dict(shell=shell,background=1-shell,gradient=np.where(ii<25,-1,1),checker=1-2*((ii+jj)%2))
            for i in range(4):
                maps["random"+str(i)] = np.random.default_rng(984301+i).permutation([1,-1]*1250).reshape(50,50)
            for name,x in maps.items():
                for prefix,sign in (("minus2",-2),("plus2",2)):
                    s = prefix+"_"+name
                    expected = sign*x
                    np.testing.assert_array_equal(am.offsets(d,s),expected)
                    self.assertEqual(am.map_digest(am.offsets(d,s)),
                                     hashlib.sha256(expected.astype("i1").tobytes()).hexdigest())

    def test_spawn_cache_integrity(self):
        req = pickle.loads(pickle.dumps(self.request("round20")))
        _seed(req,.10)
        with patch.object(am,"direct",side_effect=AssertionError("unexpected solve")):
            cost = am.run(req)
            self.assertEqual(cost["residual"],2.e-12)
            self.assertEqual(cost["source"],"round20")
            self.assertEqual(cost["key"],am.geometry_id(*self.pair))
            self.assertEqual(cost["variant"],"inc")
        req[1][1][0,0,0] += .001
        with self.assertRaises(ValueError):
            am.read(req)
        req = self.request("round20")
        with np.load(req[0]) as f:
            data = dict(f)
        for k,bad in (("fields",_field(.11)), ("identity","wrong"), ("map_sha256","wrong"),
                      ("residuals",[0.,.001]), ("drag",1.), ("samples",1)):
            am.persist(req[0],**{**data,k:bad})
            with self.assertRaises(ValueError):
                am.run(req)

    def test_observation_and_lid(self):
        req = self.request("height1640")
        bg = self.request("raised40",am.BG)
        _seed(req,.18)
        _seed(bg,.15)
        with patch.object(am.fp,"control",return_value=_field(.15)) as ctrl:
            for s,gap in (("height1640",0.),("raised40",40.)):
                v = am.observe(req,bg,s)
                ctrl.assert_called_with(self.root.parent,30,"nominal")
                # Scalar mobility for the uniform diagonal mock fields.
                a = (gap/1640.)**3
                q = 12./(1640./800.)**2
                def flow(k):
                    return k*(1.-a)**2/(1.-a*q*k)+a/q
                gain = flow(.18)/flow(.15)
                self.assertAlmostEqual(v["gain"],gain,11)
                self.assertAlmostEqual(v["F"],abs(gain-1.),11)
                self.assertAlmostEqual(v["Cxx"],gain,11)
                self.assertAlmostEqual(v["Cyy"],gain,11)
                self.assertAlmostEqual(v["b"],0.)
                self.assertAlmostEqual(v["L"],np.hypot(v["E"],v["J"]))
                self.assertEqual(v["scenario"],s)

    def test_reject_wrong_requests(self):
        for s in ("stokes","similarity990","parabola","plus7","short41"):
            with self.assertRaises(ValueError):
                self.request(s)
        with self.assertRaises(ValueError):
            self.request("height1640","../invalid")
        with self.assertRaises(ValueError):
            am.job(self.root,self.d,am.BG,self.pair,30,"nominal")
        with self.assertRaises(ValueError):
            self.request("height1640",m=50)
        req = self.request("plus2_checker")
        for bg in (self.request("minus2_checker",am.BG), self.request("plus2_checker",am.BG,40),
                   self.request("plus2_checker","best")):
            with self.assertRaises(ValueError):
                am.observe(req,bg,"plus2_checker")

    def test_worker_routing(self):
        # Exercise both worker branches with a deterministic no-solver stub.
        wall = SimpleNamespace(ProcessWall=lambda model,bias,radius,shrink,samples: (bias,radius,shrink))
        with (patch.dict(sys.modules,{"verification.tol_geometry":wall}),
              patch.object(am,"archived_workflow",return_value=(None,None,None)),
              patch.object(am,"direct",return_value=dict(_mock_solver(.11),sealed=0)) as direct,
              patch.object(am,"assemble",return_value=()) as assemble,
              patch.object(am,"_connected",return_value=0), patch.object(am,"solve",return_value=_mock_solver(.12))):
            am.initialize(self.root)
            am.run(self.request("mix_plus"))
            self.assertEqual(direct.call_args.args[0],(5.,20.,.005))
            for s in ("minus2_background","plus2_shell","minus2_checker","plus2_random3"):
                req = self.request(s)
                am.run(req)
                walls,_,_,active = assemble.call_args.args
                np.testing.assert_array_equal(np.where(active,walls[1][0],walls[0][0]),am.offsets(self.d,s))
                u,_ = am.read(req)
                np.testing.assert_array_equal(u,_field(.12))
            self.assertEqual(direct.call_count,1)
            self.assertEqual(assemble.call_count,4)
