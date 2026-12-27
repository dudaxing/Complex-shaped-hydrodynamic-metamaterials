"""Publication-size plots using the locally replayed evidence."""
from pathlib import Path

import numpy as np

from .lid_limit import U,FAB,G
from .lid_limit_archive import FAMILIES


def plot(data,dest=Path(__file__).parent/"figures"):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    cap="#8d4b21"
    blue="#165774"
    teal="#168578"
    red="#c74f39"
    gray="#566676"
    mpl.rcParams.update({"font.size":9,"axes.labelsize":9,"axes.titlesize":11,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "axes.edgecolor":"#acbdc5","xtick.color":"#354959",
                         "ytick.color":"#354959","text.color":"#102736",
                         "axes.labelcolor":"#102736","axes.titleweight":"semibold",
                         "legend.fontsize":8,"legend.frameon":False,"xtick.major.size":3})
    f,((a,b),(c,d))=plt.subplots(2,2,figsize=(11.6,7.15),layout="constrained")
    f.set_constrained_layout_pads(w_pad=.15,h_pad=.17,hspace=.08,wspace=.04)
    p={(r["method"],r["mesh"],r["depth_um"],r["gap_um"],r["variant"]):r
       for r in data["panel"]}
    x,y=FAMILIES["M"],FAMILIES["P"]
    axis=(np.arange(len(x)),np.arange(len(x)+1,len(x)+1+len(y)))
    for ax,title in zip((a,b,c,d),("a   Signed rotation error","b   Error relative to the nominal cap",
                                  "c   Signed difference by core band","d   Intersection across meshes")):
        ax.set_title(title,loc="left",pad=10)
        ax.set_axisbelow(True)
        ax.grid(axis="x" if ax is d else "y",alpha=.18)
        if ax!=d:
            ax.axhline(0,color=gray,lw=.8)
    for ax in (a,b):
        ax.axvspan(len(x)-.7,len(x)+.7,color="#f1f4f5",zorder=-2)
        ax.set_xticks(np.concatenate(axis),[f"M{k}" for k in x]+[f"P{k}" for k in y],
                      rotation=35,ha="right")
    for (method,seq),ix in zip((("M",x),("P",y)),axis):
        for v,label,color,marker in ((G,"G",cap,"^"),(FAB,"fab",gray,"s"),(U,"U0",blue,"o")):
            z=[p[method,m,1600,0,v]["signed_deg"] for m in seq]
            a.plot(ix,z,lw=1.5,marker=marker,ms=5,label=label if method=="M" else None,
                   color=color,markerfacecolor="white" if v!=U else color)
        for dep,color,marker in ((1600,blue,"o"),(1680,red,"s")):
            z=[p[method,m,dep,0,U]["margin_deg"]*1000 for m in seq]
            b.plot(ix,z,label=f"{dep} µm" if method=="M" else None,color=color,
                   lw=1.6,marker=marker,ms=5)
    a.set_ylabel("Rotation − 22.5° (deg)")
    a.legend(loc="lower right",ncol=3)
    a.set_xlabel("MAC (M) and fitted Taylor–Hood (P), 1600 µm, sealed")
    b.set_ylabel("U0 absolute error − fab(1600, 0) error (mdeg)")
    b.set_xlabel("Mesh-specific cap, sealed at each depth")
    b.legend(loc="lower right",ncol=2)
    rows=[r for r in data["regions"] if r["method"] in ("M","P") and r["mesh"] in (50,60,70,80,8,16,24)
          and (r["variant"],r["reference"],r["depth_um"],r["gap_um"])==(U,FAB,1600,0)]
    z=np.arange(len(rows))
    signs=np.zeros((2,len(rows)))
    for field,color,label in (("edge_deg",blue,"0–1"),("middle_deg",teal,"1–3"),
                              ("deep_deg","#e4a447","≥3")):
        vals=np.array([r[field]*1000 for r in rows])
        c.bar(z,vals,.6,bottom=signs[(vals>0).astype(int),z],color=color,label=label)
        signs[(vals>0).astype(int),z]+=vals
    c.plot(z,[r["signed_deg"]*1000 for r in rows],"o",mec="white",color="#172632",ms=6,label="Sum")
    c.set_xticks(z,[r["method"]+str(r["mesh"]) for r in rows])
    c.set_ylabel("U0 − fab signed rotation (mdeg)")
    c.set_xlabel("Core depth bands in pitches, 1600 µm, sealed")
    c.legend(loc="lower center",ncol=4)
    c.margins(y=.19)
    groups=("M","P","all")
    for dep,color,shift in ((1600,blue,.12),(1680,red,-.12)):
        for j,k in enumerate(groups):
            r=next(q for q in data["windows"] if (q["depth_um"],q["family"])==(dep,k))
            y0=2-j+shift
            if r["lo_um"]=="":
                d.text(4,y0,"Empty",fontsize=8,color=color,va="center")
                continue
            i,h=r["lo_um"],r["hi_um"]
            d.plot([i,h],[y0,y0],color=color,lw=3.5,marker="|",ms=9,mew=1.5,
                   label=f"{dep} µm" if j==0 else None)
            d.text(i-2.5,y0,f"{i:.1f}",va="center",ha="right",color=color,fontsize=8)
            d.text(h+2.5,y0,f"{h:.1f}",va="center",ha="left",color=color,fontsize=8)
    d.set_yticks([2,1,0],["MAC","Fitted","Both"])
    d.set_ylim(-.45,2.7)
    d.set_xlim(0,160)
    d.set_xlabel("U0 gap meeting the angular cap (µm)")
    d.legend(loc="upper right",ncol=2)
    dest.mkdir(parents=True,exist_ok=True)
    f.savefig(dest/"lid_limit.png",dpi=195)
    plt.close(f)
