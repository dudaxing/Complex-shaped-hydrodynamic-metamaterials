"""Independent kinetic and archive checks for the three-dimensional assembly."""
import unittest
import os
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from . import lid_full as f, lid_full_audit as a, lid_full_cell as periodic
from . import lid_full_modes as modes
from .neighbor_schur import distances
from .stop_model import DATA,read


def box(m):
    return (np.ones((m,m)),np.ones((m+1,m)),np.ones((m,m+1)))


def full(tab):
    u=f.assembly(tab)
    return (u+u.T-sp.diags(u.diagonal())).tocsc()


class Galerkin(unittest.TestCase):
    def test_reverse(self):
        from .lid_full_reverse import ordered
        tab=f.forms(distances((0,.54,.44,.2),6),6,.2,2)
        a=full(tab)
        rev=ordered(f.assembly(tab))
        b=rev+rev.T-sp.diags(rev.diagonal())
        self.assertEqual((b-a[::-1,::-1]).nnz,0)
        x=sp.linalg.spsolve(b.tocsc(),tab["rhs"][::-1].copy())[::-1]
        np.testing.assert_allclose(a@x,tab["rhs"],atol=1.e-11)

    def test_schedule(self):
        from .lid_full_batch import commands
        jobs=list(commands(DATA))
        labels=[q[0] for q in jobs]
        self.assertEqual(len(labels),len(set(labels)))
        self.assertEqual(set(labels),{k for _,_,_,_,l,_,k in a.series() if l})
        for d,v,m,g,l,h,k in a.series():
            if not l:
                self.assertTrue(any(a.key(d,v,m,0,z,h) in labels for z in (1,2,3)))
            else:
                cmd=dict(jobs)[k]
                self.assertEqual(cmd[cmd.index("--tag")+1],v)
                self.assertEqual(cmd[cmd.index("--depth")+1],str(h))

    def test_quadrature(self):
        for level in (1,2,3):
            for depth,gap in ((2.,0.),(2.,.2),(2.1,.2)):
                coeff,blocks=f.profile(gap,level,48,depth)
                _,ref=f.profile(gap,level,96,depth)
                np.testing.assert_allclose(sum(F@w for w,F,*_ in blocks),coeff,atol=1.e-12)
                for (w,*x),(w1,*x1) in zip(blocks,ref,strict=True):
                    for j in (0,1,2):
                        np.testing.assert_allclose(f.gram(x[j],x[j],w),f.gram(x1[j],x1[j],w1),
                                                   atol=2.e-11,rtol=2.e-11)

    def test_parabola(self):
        for depth,gap,level in ((2.,0.,1),(2.,.2,1),(2.,.2,2),(2.1,.2,2),(2.1,0.,3)):
            tab=f.forms(box(5),5,gap,level,depth)
            x=sp.linalg.spsolve(full(tab),tab["rhs"])
            out=f.outputs(tab,x)
            np.testing.assert_allclose(out["fields"][0,0],depth**3/12*np.eye(2),atol=1.e-11)
            np.testing.assert_allclose(out["vertical_rms"],0.,atol=1.e-11)
            np.testing.assert_allclose(out["pressure"],0.,atol=1.e-11)
            # Exact flux integral between the pillar tip and ceiling.
            exact=depth*gap**2/4-gap**3/6
            np.testing.assert_allclose(out["upper"][0,0],exact*np.eye(2),atol=1.e-11)

    def test_isolated_column(self):
        # A single lower pressure node with no active face cannot transport
        # fluid across the interface. Removing that node changes no velocity.
        m=5
        grids=box(m)
        grids[1][2:4,2]=-1.
        grids[2][2,2:4]=-1.
        cleared=tuple(q.copy() for q in grids)
        self.assertEqual(f._connected(cleared),1)
        for level in (1,2):
            states=[]
            for raw in (grids,cleared):
                tab=f.forms(raw,m,.2,level)
                x=sp.linalg.spsolve(full(tab),tab["rhs"])
                states.append((x[:-m*m],modes.lift(tab,x)))
            np.testing.assert_allclose(states[0][0],states[1][0],atol=1.e-10)
            np.testing.assert_allclose(states[0][1][:,:,:,:3],states[1][1][:,:,:,:3],
                                       atol=1.e-10)

    def test_energy(self):
        # Independent energy on a random divergence-free vector, using the
        # unshifted primitive in place of the solver's lifted velocity.
        for gap,level in ((0.,1),(.2,1),(.2,2),(.1,3)):
            m=6
            tab=f.forms(distances((0,.54,.44,.2),m),m,gap,level)
            h=1/m
            A=full(tab)
            pr=tab["pressure"]
            n=A.shape[0]-pr[0].shape[0]
            B=A[n:,:n].toarray()
            x=np.random.default_rng(11703).normal(size=n)
            x-=B.T@np.linalg.solve(B@B.T,B@x)
            np.testing.assert_allclose(B@x,0.,atol=5.e-13)
            X=np.split(x,np.cumsum([p.shape[1] for p in pr])[:-1])
            V=np.zeros((len(X),len(tab["g"])))
            for i,v in enumerate(X):
                if i<tab["reg"]:
                    V[i,tab["fj"]]=v
                else:
                    V[i]=v
            D=np.stack([tab["E"]@v for v in V])
            np.testing.assert_allclose(tab["c"]@D,0.,atol=5.e-13)
            energy=0.
            for k,(weight,F,G,J,_) in enumerate(tab["z"]):
                u=F.T@V
                du=G.T@V
                w=J.T@D/h
                dw=F.T@D/h
                np.testing.assert_allclose((tab["E"]@u.T).T/h,dw,atol=1.e-12)
                if not k:
                    exclude=np.flatnonzero(~tab["valid"].ravel())
                    np.testing.assert_allclose(w[:,exclude],0.,atol=1.e-12)
                    w=w[:,tab["pi"]]
                    u=u[:,tab["fj"]]
                M=tab["U"] if k else tab["V"]
                L=tab["J"] if k else tab["B"]
                integ=np.sum(u*(M@u.T).T,axis=1)+np.sum(w*(L@w.T).T,axis=1)
                integ+=du**2@tab["g"].sum(axis=1)+h*h*np.sum(dw**2,axis=1)
                energy+=weight@integ
            self.assertAlmostEqual(energy/(x@(A[:n,:n]@x)),1.,places=12)


    def test_pressure_moments(self):
        # Independently recover weak pressure moments from the vertical equation.
        for gap,level in ((0.,1),(.2,1),(.2,2),(.1,3)):
            m=6
            h=1/m
            tab=f.forms(distances((0,.54,.44,.2),m),m,gap,level)
            A=full(tab)
            result=sp.linalg.spsolve(A,tab["rhs"])
            faces=tab["fj"];cols=tab["pi"];reg=tab["reg"]
            n=len(tab["c"])
            parts=np.split(result,np.cumsum([d.shape[1] for d in tab["pressure"]]))
            p=np.zeros((m*m,2))
            p[slice(None) if gap else cols]=parts[-1]/h
            raw=f.outputs(tab,result)
            coeff=modes.lift(tab,result)
            z,weights,v=modes.profile(coeff,int(800*gap),level=level)
            self.assertTrue(np.all(np.diff(z)>0.))
            np.testing.assert_allclose(np.tensordot(weights,v[:,:,:,:2],axes=1),
                                       raw["fields"],atol=1.e-12)
            np.testing.assert_allclose(raw["pressure"][0,0],p.mean(0),atol=1.e-10)
            for j in range(2):
                X=np.zeros((n,len(tab["g"])))
                for i,part in enumerate(parts[:-1]):
                    X[i,faces if i<reg else slice(None)]=part[:,j]
                D=(tab["E"]@X.T).T
                horizontal=np.zeros_like(X)
                moments=tab["c"][:,None]*p[:,j]
                for k,(weight,F,G,J,R) in enumerate(tab["z"]):
                    U=F.T@X
                    dU=G.T@X
                    W=J.T@D/h
                    dW=F.T@D/h
                    active=slice(None) if k else cols
                    regular=slice(None) if k else faces
                    L=tab["J"] if k else tab["B"]
                    M=tab["U"] if k else tab["V"]
                    horizontal[:,regular]+=(F*weight)@(M@U[:,regular].T).T
                    horizontal+=(G*weight)@dU*tab["g"].sum(axis=1)
                    arc=((R.T@J)*weight)@(L@W[:,active].T).T
                    arc+=h*h*((R.T@F)*weight)@dW[:,active]
                    if k:
                        # On top of solid, reference the gap bubble; the odd
                        # mode alone has an independent zero-mean pressure test.
                        arc[:reg+1,~tab["valid"].ravel()]=0.
                    moments[:,active]+=arc/h**2
                for i in range(n):
                    loc=slice(None) if i>=reg else faces
                    rhs=tab["g"][loc,j]*tab["c"][i]
                    lhs=horizontal[i,loc]+h*(tab["E"].T@moments[i])[loc]
                    np.testing.assert_allclose(lhs,rhs,atol=2.e-11)
                    if i<reg:
                        moments[i,~tab["valid"].ravel()]=0.
                    self.assertAlmostEqual(moments[i].mean(),coeff[i,0,0,3,j],places=11)

    def test_transfer_bound(self):
        rng=np.random.default_rng(8729)
        A=rng.normal(scale=.001,size=(8,8,2,2))+.012*np.eye(2)
        B=.0001*rng.normal(size=A.shape)+1.05*A
        core=np.ogrid[:8,:8][0]**2+np.ogrid[:8,:8][1]**2<6
        bound=a.incompatibility(A,B,2.,core)
        Y=a.macro(A,B,2.)
        self.assertAlmostEqual(bound["fit_core"],np.linalg.norm((B-Y)[core].mean(0),2),places=14)
        self.assertGreater(bound["common_lb"],0.)
        for _ in range(8):
            P=np.eye(2)+rng.normal(size=(2,2))*.001
            c=(2./3.)*np.eye(2)
            diff=B-c-(A-c)@P
            err=max(np.linalg.norm(u,2) for u in (diff[core].mean(0),diff.mean((0,1))))
            self.assertGreaterEqual(err,bound["common_lb"])
            self.assertLess(a.incompatibility(A,B-diff,2.,core)["common_lb"],1.e-14)

    def test_periodic(self):
        for gap in (0,160):
            z=[periodic.flux(6,gap,i)[0] for i in (1,2,3)]
            self.assertTrue(min(z)>0 and min(np.diff(z))>=-1.e-12)

    def test_effective(self):
        for D in (2.,2.1):
            u=np.zeros((2,2,2,2))
            u[:]=np.array([[.013,.002],[.002,.009]])
            alpha=(.2/D)**3
            v=a.couple(u,D,.2)
            np.testing.assert_allclose(a.effective(D*u,v,D),alpha,rtol=2.e-13)


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        live=os.environ.get("LID_FULL_LIVE")
        cls.locked=Path(live) if live else None
        cls.bank=a.archived()
        cls.ledger=read(DATA/"lid_full_costs.csv")

    def test_bank(self):
        a.check(self.bank,self.ledger,live=self.locked)
        k=next(iter(self.bank))
        bad=self.bank.copy()
        bad[k]=-bad[k]
        with self.assertRaises(ValueError):
            a.check(bad,self.ledger,live=self.locked)

    def test_replay(self):
        points,effects,gates=a.response(self.bank)
        names=("points","effects","gates","fixed")
        for name,expected in zip(names,(points,effects,gates,a.stress(points)),strict=True):
            actual=read(DATA/f"lid_full_{name}.csv")
            self.assertEqual(len(actual),len(expected))
            for r,t in zip(actual,expected,strict=True):
                self.assertEqual(set(r),set(t))
                for k,value in t.items():
                    if isinstance(value,str):
                        self.assertEqual(r[k],value)
                    else:
                        self.assertAlmostEqual(float(r[k]),float(value),places=9)
        for q in gates:
            if q["variant"]=="inc":
                self.assertEqual(float(q["D"]),0.)
        for r in points:
            C=np.array([r["C"+p] for p in a.KEYS]).reshape(2,2)
            AA=np.array([r["A"+p] for p in a.KEYS]).reshape(2,2)
            B=np.array([r["B"+p] for p in a.KEYS]).reshape(2,2)
            np.testing.assert_allclose(C@B,AA,atol=1.e-12)
            self.assertAlmostEqual(r["gain"],np.sqrt(np.linalg.det(C)),places=12)

    def test_modes(self):
        with np.load(modes.FIELDS,allow_pickle=False) as f:
            fields=dict(f)
        modes.validate(fields,read(modes.COSTS),self.bank,self.ledger)

    def test_vertical_refinement(self):
        for m,l,h in a.SAMPLE:
            if l<=1:
                continue
            for d,vs in a.DEVICES.items():
                for v in ("bg",*vs):
                    for g in a.GAPS:
                        vals=[self.bank[a.key(d,v,m,g,z,h)] for z in (1,l)]
                        self.assertGreater(min(a.eig_gap(vals)),-1.e-10)

    def test_transfer(self):
        # Same nominal 3D input, calibrated closure recovers global mobility.
        pts,_,_=a.response(self.bank)
        groups={}
        for r in pts:
            k=tuple(r[j] for j in ("device","variant","mesh","level","depth_um","gap_um"))
            groups.setdefault(k,{})[r["method"]]=r
        for k,v in groups.items():
            self.assertEqual(set(v),set(a.METHODS))
            for name in ("K","Kbg"):
                for z in a.KEYS:
                    self.assertAlmostEqual(v["3D"][name+z],v["macro"][name+z],places=10)
            if not k[-1]:
                for name in ("anchor","macro","bgfit"):
                    self.assertAlmostEqual(v["3D"]["gain"],v[name]["gain"],places=12)
        for r in a.stress(pts):
            self.assertAlmostEqual(np.log(r["g160"]/r["g0"]),
                                   r["signed_log_core"]-r["signed_log_bg"],places=11)
            if r["method"]=="3D":
                self.assertEqual(r["err_D"],0.)
            if r["depth_um"]==1600 and r["variant"]=="inc":
                self.assertEqual(r["D"],0.)

    def test_local_comparison(self):
        data=list(periodic.compare())
        stored=read(DATA/"lid_full_cell.csv")
        self.assertEqual(len(stored),len(periodic.MESHES)*len(periodic.GAPS)*len(periodic.LEVELS))
        for r,z in zip(data,stored,strict=True):
            for k,v in r.items():
                self.assertAlmostEqual(float(z[k]),float(v),places=10)
            if r["level"]>1:
                first=next(w for w in data if w["mesh"]==r["mesh"] and
                           w["gap_um"]==r["gap_um"] and w["level"]==r["level"]-1)
                self.assertGreaterEqual(r["Q_gal"],first["Q_gal"]-1.e-11)


if __name__=="__main__":
    unittest.main()
