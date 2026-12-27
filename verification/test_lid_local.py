"""Offline tests for the local resolved-gap problem. No polygon or MKL dependency."""
import unittest
import numpy as np
from scipy import sparse as sp

from . import lid_local as flow, lid_local_audit as audit, lid_local_run as run
from . import lid_local_height as alternate, lid_local_layers as layers
from . import lid_local_witness as witness
from .neighbor_schur import distances, mac, _solve
from .stop_model import DATA, read


def post(m):
    p,u,v=distances((0,.52,.25,.4),m)
    return np.stack([p,u[:-1],v[:,:-1]])


class LocalSystem(unittest.TestCase):
    def test_empty_channel(self):
        for m in (5,8,11):
            z=flow.system(np.ones((3,m,m)))
            x,n,r=flow.solve(z)
            q,_,stats=flow.metrics(z,x)
            self.assertLess(r,5.e-9)
            self.assertLess(n,140)
            self.assertLess(stats["w_fraction"],1.e-8)
            h=1./m
            y=(np.arange(2*m)+.5)*h
            exact=y*(2.-y)/2+h*h/8.
            u,v,w=z.lift(x)
            np.testing.assert_allclose(u[0,0,:,0],exact,atol=2.e-10,rtol=0.)
            np.testing.assert_allclose(q,(2./3.+h*h/3.)*np.eye(2),atol=2.e-10,rtol=0.)

    def test_planar(self):
        for m in (10,18):
            d=post(m)
            legacy=mac(d,1./m,True)
            A=legacy.A+sp.diags(3.*legacy.F.sum(1))
            sys=flow.system(d,planar=True)
            self.assertLess(np.linalg.norm((sys.saddle-A).data),1.e-12)
            exact=legacy.F.T@_solve(A,legacy.F,pin=legacy.pressure[0,0])
            q=flow.metrics(sys,flow.solve(sys)[0])[0]
            np.testing.assert_allclose(q,exact,atol=2.e-11,rtol=0.)

    def test_direct(self):
        m=8
        for g in (0,2):
            sys=flow.system(post(m),g)
            A=sys.saddle
            self.assertEqual((A-A.T).nnz,0)
            chi=np.r_[np.zeros(sys.nv),np.ones(len(sys.cells))]
            np.testing.assert_array_equal(A@chi,np.zeros(len(chi)))
            x,_,r=flow.solve(sys)
            y,_,_=flow.solve(sys,direct=True)
            a,_,info=flow.metrics(sys,x)
            b,_,_=flow.metrics(sys,y)
            self.assertLess(np.linalg.norm(a-b),1.e-10)
            self.assertLess(np.linalg.norm(x[:sys.nv]-y[:sys.nv]),1.e-8)
            z=dict(m=m,g=g,residual=r,**info,**dict(zip(("Qxx","Qxy","Qyx","Qyy"),a.ravel())))
            self.assertLess(np.linalg.norm(a-b),audit.cap(z))
            self.assertLess(info["rec"],1.e-7)
            self.assertLess(info["power"],1.e-7)

    def test_monotone_identity(self):
        # The embedded nominal velocity is still incompressible when the pillar is shortened.
        m=9
        a,b=(flow.system(post(m),k) for k in (0,2))
        base=flow.solve(a,direct=True)[0]
        after=flow.solve(b,direct=True)[0]
        pad=np.vstack([x[y] for x,y in zip(a.lift(base),b.active,strict=True)])
        vel=after[:b.nv]
        A=b.saddle[:b.nv,:b.nv]
        np.testing.assert_allclose(b.saddle[b.nv:,:b.nv]@pad,0.,atol=1.e-12)
        exact=(b.rhs.T@after-a.rhs.T@base)/m
        redist=(vel-pad).T@(A@(vel-pad))/m
        wall=(a.rhs.T@base-pad.T@(A@pad))/m
        for q in (redist,wall):
            self.assertGreater(np.linalg.eigvalsh(q).min(),-1.e-10)
        np.testing.assert_allclose(redist+wall,exact,atol=1.e-11,rtol=0.)

    def test_passivity_ceiling(self):
        rng=np.random.default_rng(72841)
        for _ in range(40):
            U=np.linalg.qr(rng.normal(size=(2,2)))[0]
            lam=rng.uniform(0.,1.,2)
            K=U@np.diag(lam/3.)@U.T
            for g in (20,80,160,320,1120):
                a=(g/1600.)**3
                roof=(g/800.)**3/12.
                inc=audit.projected(2*K,g)-2*K
                expected=roof*(1.-lam)**2/(1.-a*lam)
                np.testing.assert_allclose(U.T@inc@U,np.diag(expected),atol=2.e-15)
                self.assertLessEqual(max(expected),roof)

    def test_dimensional_assembly(self):
        for m in (10,20):
            for g in (0,80,160):
                d=post(m)
                A=flow.system(d,m*g//800)
                B=alternate.assemble(d,m,1600,g)
                self.assertLess(np.linalg.norm((A.saddle-B.saddle).data),1.e-12)
                np.testing.assert_allclose(A.rhs,B.rhs,atol=0.,rtol=0.)
        q=alternate.run_case(np.ones((3,8,8)),40,1680,20)[0]
        expected=2.1**3/12.+2.1/40**2/6.
        np.testing.assert_allclose(q,expected*np.eye(2),atol=2.e-10,rtol=0.)
        with self.assertRaises(ValueError):
            alternate.assemble(post(10),10,1600,20)

    def test_witness(self):
        # Independent integration of the clamped functions and both mixed partials.
        x,weights=np.polynomial.legendre.leggauss(6)
        x=(x+1)/2
        weights/=2
        L=.6
        f=np.array([16.*x*x*(1.-x)**2,32.*x*(1.-x)*(1.-2*x)/L,
                    32.*(1.-6*x+6*x*x)/L**2])
        for d in witness.DEPTHS:
            for g in witness.GAPS:
                h=g/800.
                A=witness.proof(d,g)
                for key,v in (("energy_even",np.array([1-3*x*x+2*x**3,6.*x*(x-1)/h,
                                                        6.*(2.*x-1)/h**2])),
                              ("energy_odd",np.array([h*x*(1-x)**2,1.-4*x+3*x*x,
                                                       2.*(3.*x-2.)/h]))):
                    integrand=sum(c*np.outer(f[j]**2,v[2-j]**2) for j,c in enumerate((1,2,1)))
                    value=2.*L*h*weights@integrand@weights
                    self.assertAlmostEqual(value/float(A[key]),1.,delta=1.e-12)
                if g==160:
                    self.assertGreater(A["ratio_lower"],witness.F(10438,10000))
        with self.assertRaises(ValueError):
            witness.proof(1600,800)
        q=read(DATA/"lid_local_witness.csv")
        for x,y in zip(q,witness.certificate(),strict=True):
            for k,v in y.items():
                self.assertEqual(x[k],str(v))

    def test_bad_gap(self):
        for f in (-1,1.5,20):
            with self.assertRaises(ValueError):
                flow.system(post(10),f)


class LocalData(unittest.TestCase):
    def test_source_and_energy(self):
        items,source=run.sources()
        self.assertEqual(len(items),18)
        self.assertEqual(len(source),31)
        db=read(DATA/"lid_local_sources.csv")
        self.assertEqual(len(db),len(source))
        for p,q in zip(db,source,strict=True):
            for k,x in q.items():
                self.assertEqual(p[k],str(x))
        raw=read(DATA/"lid_local_raw.csv")
        matches={(q["label"],int(q["m"]),int(q["g"])):q for q in raw}
        self.assertEqual(len(raw),18*5*4)
        self.assertEqual(len(matches),len(raw))
        with np.load(DATA/"lid_local_profiles.npz",allow_pickle=False) as f:
            self.assertEqual(len(f.files),18*5*3)
            for q in items:
                for m in run.MESHES:
                    for g in (-1,*run.GAPS):
                        r=matches[q.label,m,g]
                        self.assertEqual(r["sig"],run.fingerprint())
                        self.assertEqual(r["key"],q.key)
                        self.assertLessEqual(float(r["residual"]),5.e-9)
                        self.assertLess(max(float(r[k]) for k in ("power","rec")),1.e-6)
                        self.assertGreater(np.linalg.eigvalsh(audit.matrix(r)).min(),0.)
                        if g<0:
                            continue
                        z=f[f"{q.label}__{m}__{g}"]
                        self.assertEqual(z.shape,(2*m,6))
                        self.assertTrue(np.isfinite(z).all())
                        self.assertTrue((z[:,4:]>=0).all())
                        np.testing.assert_array_equal(z[0,4:],0.)
                        for key,k in (("Q",0),("T",2*m-g*m//800)):
                            np.testing.assert_allclose(z[k:,:4].sum(0)/m,
                                audit.matrix(r,key).ravel(),atol=1.e-12,rtol=0.)

    def test_heights(self):
        archive=read(DATA/"lid_local_height.csv")
        self.assertEqual(len(archive),3*2*4*5)
        base={(q["label"],int(q["m"]),int(q["g"])):q for q in read(DATA/"lid_local_raw.csv")}
        self.assertEqual(sum(int(q["reuse"]) for q in archive),18)
        for q in archive:
            self.assertEqual(q["sig"],layers.fingerprint())
            self.assertLess(float(q["residual"]),5.e-9)
            self.assertLess(max(float(q["power"]),float(q["rec"])),1.e-6)
            self.assertEqual(int(q["gap_nodes"])*800,int(q["mz"])*int(q["gap_um"]))
            a=audit.matrix(q)
            self.assertGreater(np.linalg.eigvalsh(a).min(),0.)
            if int(q["reuse"]):
                key=q["label"],int(q["mesh"]),int(q["gap_um"])
                np.testing.assert_array_equal(a,audit.matrix(base[key]))
                np.testing.assert_allclose(audit.matrix(q,"K"),audit.matrix(base[key[0],key[1],-1]),
                                           atol=2.e-9,rtol=0.)

    def test_path_brackets(self):
        rows=read(DATA/"lid_local_slopes.csv")
        self.assertEqual(len(rows),96)
        for q in rows:
            self.assertLess(float(q["path_error"]),float(q["size"]))
            self.assertGreater(float(q["path_max_lower"]),1.)
            self.assertLess(float(q["path_min_lower"]),float(q["path_min_upper"]))
            if int(q["gap_um"])==20:
                self.assertEqual(q["exponent"],"")
            else:
                self.assertLess(float(q["exponent_lower"]),float(q["exponent"]))
                self.assertLess(float(q["exponent"]),float(q["exponent_upper"]))
                self.assertLess(float(q["exponent_upper"]),3.)

    def test_rectangle_results(self):
        rows=read(DATA/"lid_local_rectangle.csv")
        ref=witness.proof(1600,160)
        self.assertEqual(len(rows),len(witness.MESHES))
        for m,q in zip(witness.MESHES,rows,strict=True):
            self.assertEqual(m,int(q["mesh"]))
            self.assertEqual(float(ref["ratio_lower"]),float(q["continuum_lower"]))
            change=float(q["Qyy160"])-float(q["Qyy0"])
            self.assertAlmostEqual(change,float(q["increment"]),delta=1.e-15)
            lower=(change-float(q["cap0"])-float(q["cap160"]))/float(ref["roof"])
            self.assertAlmostEqual(lower,float(q["discrete_lower"]),delta=1.e-12)
            self.assertGreater(lower,1.)
            for gap in ("0","160"):
                self.assertLess(float(q["residual"+gap]),5.e-9)
                self.assertLess(float(q["power"+gap]),1.e-6)
                self.assertLess(float(q["rec"+gap]),1.e-6)
                self.assertLess(abs(float(q["Qxy"+gap])),1.e-9)

    def test_discrete_evidence(self):
        data=read(DATA/"lid_local_comparison.csv")
        self.assertEqual(len(data),180)
        for q in data:
            self.assertGreater(float(q["lower_ratio"]),1.)
            self.assertGreater(float(q["delta_min"]),0.)
        changes=read(DATA/"lid_local_edits.csv")
        checked=set()
        for q in changes:
            for k,y in (("interaction","interaction"),("anchor","anchor_interaction")):
                self.assertLessEqual(float(q[k+"_lower"]),float(q[y]))
                self.assertGreaterEqual(float(q[k+"_upper"]),float(q[y]))
            if (q["src"]=="X21_15_inc" and q["after"]=="hedge" and q["gap_um"]=="160"
                    and int(q["mesh"])>=40):
                self.assertGreater(float(q["interaction_lower"]),0.)
                self.assertLess(float(q["anchor_upper"]),0.)
                checked.add(q["mesh"])
        self.assertEqual(checked,{"40","60","80"})
        shifts=read(DATA/"lid_local_redistribution.csv")
        self.assertEqual(len(shifts),len(data))
        for q in shifts:
            self.assertGreater(float(q["w_ratio"]),1.)
            self.assertGreater(float(q["below_fraction"]),0.)
            self.assertLess(float(q["below_fraction"]),1.)

    def test_replay(self):
        for name,records in audit.tables().items():
            archive=read(DATA/f"lid_local_{name}.csv")
            self.assertEqual(len(archive),len(records))
            for q,r in zip(archive,records,strict=True):
                self.assertEqual(set(q),set(r))
                for k,x in r.items():
                    if isinstance(x,str):
                        self.assertEqual(q[k],x)
                    else:
                        self.assertAlmostEqual(float(q[k]),x,delta=2.e-10)
