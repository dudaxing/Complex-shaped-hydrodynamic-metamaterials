"""Offline, branch-sensitive checks of the paired rotor evidence."""
import unittest

import numpy as np

from . import lid_limit as a
from . import lid_limit_gaps as gg


class Models(unittest.TestCase):
    def test_isolation(self):
        # Two distinct real roots in (0,1) are needed for this test.
        p=np.convolve([gg.R(1,7),gg.R(-1)],[gg.R(3,5),gg.R(-1)])
        self.assertEqual(gg.isolate(p),[2**gg.BITS//7,3*2**gg.BITS//5])
        with self.assertRaises(ValueError):
            gg.isolate([gg.R(-1,2),gg.R(1)])
        with self.assertRaises(ValueError):
            gg.isolate([gg.R(1,9),gg.R(-2,3),gg.R(1)])

    def test_envelope(self):
        n=np.array([8.,12.,16.,20.,24.])
        for p in (1,2):
            y=.42+6./n**p
            c=a.envelope(n,y,p)
            lo,hi=a.interval(n,y,p,c)
            self.assertAlmostEqual(lo,hi,13)
            lo,hi=a.interval(n,y,p,.999*c)
            self.assertGreater(lo,hi)
            z=a.extrapolate(n,y,p)
            self.assertLess(z["richardson_holdout_max"],1.e-13)
            self.assertAlmostEqual(z["richardson"],.42,13)

    def test_gap_phasor(self):
        rng=np.random.default_rng(727)
        for depth in (1600,1680):
            args=[]
            for _ in range(2):
                k=rng.normal(size=(2,2))
                k=np.eye(2)*.005+.001*k@k.T
                # Nondiagonal global and core tensors, with noncommuting pairs.
                m=np.array([[.011,.0006],[-.0004,.012]])+rng.normal(size=(2,2))*.00025
                args.append([m,k])
            args[0][0]=np.array([[.93,-.37],[.37,.93]])@args[1][0]
            z=gg.phasor(*(gg.pair(*v,depth) for v in args))
            for g in (0,13,79,160,240):
                x=[]
                for core,k in args:
                    u=np.array([[core,2*k-core]])
                    x.append(a.couple(u,depth/800.,g/800.)[0,0])
                U,_,V=np.linalg.svd(x[0]@np.linalg.inv(x[1]))
                mat=U@V
                r,i=[float(np.polynomial.polynomial.polyval(gg.R(g,gg.GMAX)**3,p)) for p in z]
                self.assertAlmostEqual(np.arctan2(i,r),np.arctan2(mat[1,0],mat[0,0]),13)


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables=a.replay()

    def test_archive(self):
        for name,t in self.tables.items():
            a.compare(t,a.read(a.DATA/f"lid_limit_{name}.csv"))
        self.assertEqual(len(self.tables["panel"]),len(list(a.ar.systems()))*4*len(a.GAPS))
        with np.load(a.DATA/"lid_limit_fields.npz",allow_pickle=False) as f:
            data=dict(f)
        data[a.ar.name("M",70,1600,a.U)][0,0,0,0]+=1.e-7
        with self.assertRaises(ValueError):
            a.validate(data,a.read(a.DATA/"lid_limit_ledger.csv"))

    def test_heldout_failure(self):
        selected={(r["method"],r["mesh"]):r for r in self.tables["panel"] if
                  r["variant"]==a.U and r["depth_um"]==1600 and not r["gap_um"]}
        self.assertLess(selected["M",50]["margin_deg"],0.)
        self.assertLess(selected["M",60]["margin_deg"],0.)
        self.assertGreater(selected["M",70]["margin_deg"],0.)
        self.assertGreater(selected["P",24]["margin_deg"],0.)

    def test_continuous_signs(self):
        obs={(p["method"],p["mesh"],p["depth_um"],p["gap_um"],p["variant"]):p["F"]
             for p in self.tables["panel"]}
        for method,m,d in a.ar.systems():
            for v in (a.FAB,a.G,a.H,"fab_nominal"):
                roots=[r for r in self.tables["roots"] if
                       (r["method"],r["mesh"],r["depth_um"],r["reference"])==(method,m,d,v)]
                for g in a.GAPS:
                    t=gg.R(g,gg.GMAX)**3
                    sign=roots[0]["left"]
                    for row in roots:
                        if 0<=row["bin"]<int(t*2**gg.BITS):
                            sign=row["right"]
                    ref=obs[method,m,1600,0,a.FAB] if v=="fab_nominal" else obs[method,m,d,g,v]
                    self.assertGreater(sign*(obs[method,m,d,g,a.U]-ref),0.)

    def test_exclusions(self):
        with np.load(a.DATA/"lid_limit_fields.npz",allow_pickle=False) as f:
            b=dict(f)

        def data(method,m,v,d,g):
            return a.observe_gap(*(b[a.ar.name(method,m,d,k)] for k in (v,a.BG)),d,g)

        for r in self.tables["conflict"]:
            method,m,d=r["method"],r["mesh"],r["depth_um"]
            split=r["split_um"]
            nominal=data(method,m,a.U,d,split)
            cap=data(method,m,a.FAB,1600,0)
            low=data(method,m,a.U,d,160+split)
            ref=data(method,m,a.H,1600,160)
            if split:
                margin=np.deg2rad(nominal["F"]-cap["F"])
                self.assertGreater(r["nominal_lower_rad"],2.e-10)
                self.assertGreater(margin+1.e-13,r["nominal_lower_rad"])
            if r["short_lower_um_s"]:
                penalty=a.Q*1.e12/64*(a.equiv(a.D,low["F"])-a.equiv(a.D,ref["F"]))
                self.assertGreater(penalty+1.e-9,r["short_lower_um_s"])
            if r["excluded"]:
                self.assertGreater(r["short_lower_um_s"],a.EPS+a.TOL)
                short=[p for p in self.tables["vertical"] if
                       (p["method"],p["mesh"],p["depth_um"])==(method,m,d)]
                self.assertEqual(len(short),7)
                self.assertFalse(any(p["pass_cap"] and p["pass_pair"] for p in short))

    def test_cross_method_consistency(self):
        joint=self.tables["joint"]
        k={(p["power"],p["stress"]):p for p in joint
           if (p["depth_um"],p["gap_um"],p["field"])==(1600,0,"margin_deg")}
        self.assertGreater(k[1,0]["lo2"],0.)
        self.assertEqual(k[1,0]["overlap2"],1)
        self.assertEqual(k[2,0]["overlap2"],0)
        for p in joint:
            self.assertGreaterEqual(p["inflation"],1.-1.e-10)
            self.assertLessEqual(p["inflation"],p["zero_inflation"]+1.e-10)
            self.assertEqual(p["inflation"]<=2.,bool(p["overlap2"]))

    def test_stream_crosscheck(self):
        from . import lid_limit_cross as c
        rows=c.replay()
        a.compare(rows,a.read(a.DATA/"lid_limit_stream.csv"))
        self.assertEqual(len(rows),2)

    def test_matched_wall(self):
        from . import lid_limit_wall as w
        rows=w.replay()
        a.compare(rows,a.read(a.DATA/"lid_limit_wall.csv"))
        self.assertEqual(len(rows),24)


class AdaptiveEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from . import lid_limit_new as f
        cls.tables=f.replay()

    def test_after_selection(self):
        self.assertEqual(len(self.tables["vertical"]),28)
        self.assertEqual(len(self.tables["conflict"]),4)
        for k,v in self.tables.items():
            a.compare(v,a.read(a.DATA/f"lid_limit_new_{k}.csv"))
        for row in self.tables["conflict"]:
            self.assertTrue(row["excluded"])
            self.assertGreater(row["short_lower_um_s"],a.EPS+a.TOL)
        for row in self.tables["vertical"]:
            self.assertFalse(row["pass_cap"] and row["pass_pair"])

    def test_angular_segment(self):
        # Affine combinations of measured output vectors, not interpolated geometries.
        base={(int(p["mesh"]),int(p["depth_um"])):p
              for p in a.read(a.DATA/"lid_limit_vertical.csv")
              if p["method"]=="P" and int(p["offset_um"])==0}
        hist={int(p["mesh"]):float(p["F"]) for p in a.read(a.DATA/"lid_limit_panel.csv")
              if (p["method"],p["variant"],int(p["depth_um"]),int(p["gap_um"]))==("P",a.H,1600,160)}
        intervals={1600:[],1680:[]}
        speed=a.Q*1.e12/64
        for row in self.tables["vertical"]:
            if row["offset_um"]:
                continue
            m,d=row["mesh"],row["depth_um"]
            u=base[m,d]
            x,y=float(u["signed_deg_nom"]),float(u["signed_deg_short"])
            dx,dy=x-row["signed_deg_nom"],y-row["signed_deg_short"]
            self.assertTrue(x>dx>0 and y<0 and dy>0)
            b=2*np.rad2deg(np.arcsin((a.equiv(a.D,hist[m])+a.EPS/speed)/2))
            lo,hi=(x-row["cap"])/dx,(y+b)/dy
            self.assertAlmostEqual(x-lo*dx,row["cap"],13)
            self.assertAlmostEqual(speed*(a.equiv(a.D,abs(y-hi*dy))-a.equiv(a.D,hist[m])),a.EPS,11)
            intervals[d].append((lo,hi))
        low,high=zip(*intervals[1600])
        self.assertAlmostEqual(max(low),.06029846,7)
        self.assertAlmostEqual(min(high),.20154299,7)
        self.assertTrue(all(lo>1 for lo,hi in intervals[1680]))
