"""Summarize the independent full-device evidence. No new linear solves."""
import numpy as np
from . import lid_full as flow, lid_full_audit as audit, lid_full_modes as modes
from .stop_model import DATA,read


def planes():
    # W(H_p) = integral of horizontal negative divergence over the lower slab.
    _,blocks=flow.profile(.2,modes.LEVEL)
    w,F,*_=blocks[0]
    with np.load(modes.FIELDS,allow_pickle=False) as archive:
        for d in audit.DEVICES:
            a=archive[modes.label(d,160)]
            tip=np.tensordot(F@w,a[:,:,:,2,0],axes=1)
            c,_=flow.profile(.2,modes.LEVEL)
            mean=np.tensordot(c,a[:,:,:,0,0],axes=1).mean()/2
            yield 100*tip.T/mean


def graph():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from matplotlib.colors import TwoSlopeNorm

    q=read(DATA/"lid_full_fixed.csv")
    m=sorted(z[0] for z in audit.SAMPLE if z[1:]==(1,1600))
    pts={(r["device"],r["variant"],int(r["mesh"]),r["method"]):r
         for r in q if (r["depth_um"],r["level"])==("1600","1")}
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
                         "axes.titleweight":"bold","axes.labelsize":10,
                         "axes.spines.top":False,"axes.spines.right":False})
    fig,ax=plt.subplots(2,3,figsize=(13.8,7.1),layout="constrained",
                        gridspec_kw={"width_ratios":[1.09,1.,1.1]})
    tip=list(planes())
    vmax=max(np.max(abs(x)) for x in tip)
    pos=np.arange(len(m))
    names=("Complex","Circular")
    for i,(d,variants) in enumerate(audit.DEVICES.items()):
        left,mid,right=ax[i]
        im=left.imshow(tip[i],extent=(0,40,0,40),origin="lower",cmap="RdBu_r",
                       norm=TwoSlopeNorm(0.,-vmax,vmax),interpolation="nearest")
        left.set(xlabel="x (mm)",ylabel="y (mm)",xticks=range(0,41,10),yticks=range(0,41,10))
        left.set_title(names[i]+"   |   Vertical exchange",fontsize=11)
        fig.colorbar(im,ax=left,shrink=.82,pad=.022,label=r"$w_{tip}/\bar u_x$ (%)")
        for name,tag,color,mark,offset in (
                ("3D","3D Galerkin","#15375C","o",-.17),
                ("anchor","Cubic transfer","#C94E28","s",0.),
                ("macro","Matched total flux","#009772","^",.17)):
            delta=[float(pts[d,"inc",z,name]["g0"])-float(pts[d,"inc",z,name]["g160"]) for z in m]
            mid.scatter(pos+offset,delta,color=color,marker=mark,label=tag,s=44,zorder=4)
        mid.set_title("Gain loss of H",fontsize=11)
        mid.set_ylabel(r"$G_0-G_{160}$")
        mid.yaxis.set_major_locator(MaxNLocator(5))
        mid.legend(loc="best",frameon=False,fontsize=9)
        mid.set_ylim(bottom=0.)
        for v,shift,color,mark in (("fab",-.10,"#8361AD","s"),(variants[-1],.10,"#137377","o")):
            pair=[float(pts[d,v,z,"anchor"]["err_DF160"]) for z in m]
            right.scatter(pos+shift,np.abs(pair),s=44,marker=mark,label=v,color=color,zorder=4)
        right.axhline(audit.margin60(d),color="#BB4829",ls="--",lw=1.5,label="M60 exclusion margin")
        right.set_title("Cubic transfer vs 3D",fontsize=11)
        right.set_ylabel(r"$|\mathrm{error\ in\ }\Delta F_{160}|$ ($\mu$m/s)")
        right.set_yscale("log")
        right.margins(y=.38)
        right.legend(loc="best",frameon=False,fontsize=9)
        for j,w in enumerate((left,mid,right)):
            w.text(-.13,1.02,"abcdef"[3*i+j],fontweight="bold",transform=w.transAxes,fontsize=13)
            if j:
                w.grid(axis="y",color="#E0E6ED",lw=.8)
                w.set_axisbelow(True)
                w.set_xlabel("Horizontal cells per pitch")
                w.set(xticks=pos,xticklabels=[f"M{z}" for z in m],xlim=(-.5,len(m)-.5))
    out=DATA.parent/"figures"/"lid_full.png"
    out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,dpi=210,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    graph()
