"""Main lid study figures. Requires matplotlib and the compact CSVs only."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from .lid_mac import rows,DEVICES,DATA

OUT=DATA.parent/"figures"
ARMS=("generic","flat","adaptive")
TITLE=("Complex concentrator","Circular concentrator","Complex rotator",
       "Circular rotator","Complex cloak","Circular cloak")
ABBR=("X-conc","C-conc","X-rot","C-rot","X-cloak","C-cloak")
NAMES=("Prior generator","Uniform search","Adaptive search")
COLORS=("#607890","#cb682b","#00796a")
INK="#132d3d"
plt.rcParams.update({"font.size":9.5,"axes.spines.top":False,"axes.spines.right":False,
                     "text.color":INK,"axes.labelcolor":INK,"axes.edgecolor":"#a0b0bb",
                     "xtick.color":INK,"ytick.color":INK,"axes.titleweight":"bold",
                     "axes.titlepad":10,"lines.linewidth":1.7,"legend.frameon":False})


def finish(fig,name):
    fig.savefig(OUT/(name+".png"),dpi=190,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def overview():
    fig,axs=plt.subplots(2,2,figsize=(11.6,7.05))
    fig.subplots_adjust(hspace=.46,wspace=.28)
    for ax in axs.flat:
        ax.grid(axis="y",color="#e2e9ee",linewidth=.8)
        ax.set_axisbelow(True)
    ax=axs[0,0]
    ax.set_title("a    Short-pillar response missed by the closure",loc="left")
    for d,n,c in zip(DEVICES[:2],("Complex","Circular"),COLORS[1:],strict=True):
        q=sorted((int(r["mesh"]),100*float(r["incr_rel"])) for r in rows("full_effects")
                 if r["device"]==d and r["variant"]=="inc" and r["level"]=="1" and r["depth_um"]=="1600")
        if len(q)!=4:
            raise ArithmeticError(q)
        ax.plot(*zip(*q),"o-",color=c,label=n)
    ax.set(xticks=[8,10,12,16],ylabel="Increment error (%)",xlabel="Horizontal cells per pitch, 3D whole array")
    ax.legend(ncol=2,loc="lower left",fontsize=8.5)
    ax.set_ylim(34,46)
    ax=axs[0,1]
    ax.set_title("b    M60 exclusion margin at zero initial gap",loc="left")
    ax.axhline(0,color=INK,lw=1)
    for j,d in enumerate(DEVICES[:2]):
        for r,style in zip((0,80),("o-","s--"),strict=True):
            q=sorted((float(a["kappa"]),float(a["excess_um_s"])) for a in rows("bounds")
                     if a["device"]==d and int(a["mesh"])==60 and int(a["gap"])==0
                     and int(a["rise"])==r and (not j or float(a["frame"])>0))
            ax.plot(*zip(*q),style,color=COLORS[1+j],label=("X" if not j else "C")+f" {1600+r}")
    ax.set(xlabel="Transfer multiplier",ylabel="Required minus upper (µm/s)",xticks=[1,1.5,2])
    ax.legend(ncol=2,fontsize=8,loc="lower left")
    ax.set_ylim(-1.45,.67)
    ax=axs[1,0]
    ax.set_title("c    Feasible layouts among 21 per arm",loc="left")
    xx=np.arange(6)
    for j,a in enumerate(ARMS):
        q={r["device"]:int(r["passed"]) for r in rows("summary") if
           r["mode"]=="strict" and r["space"]=="joint" and r["arm"]==a}
        pos=xx+(j-1)*.25
        y=[q[d] for d in DEVICES]
        ax.bar(pos,y,width=.22,color=COLORS[j],label=NAMES[j])
        for x,t in zip(pos,y):
            ax.text(x,t+.22,str(t),ha="center",fontsize=8)
    ax.set(xticks=xx,xticklabels=ABBR,ylabel="Passed all hard tests",ylim=(0,16))
    ax.legend(loc="upper left",fontsize=8)
    ax=axs[1,1]
    ax.set_title("d    Shared purchases, adaptive arm",loc="left")
    for j,(policy,name) in enumerate(zip(("front","exact","risk"),("Two fronts","Exact winner","Risk-limited"),strict=True)):
        q={r["device"]:1148-float(r["mac"]) for r in rows("policy")
           if r["policy"]==policy and r["arm"]=="adaptive"}
        ax.bar(xx+(j-1)*.25,[q[d] for d in DEVICES],width=.22,color=COLORS[j],label=name)
    ax.set(xticks=xx,xticklabels=ABBR,ylabel="MAC savings vs 1,148",ylim=(0,214))
    ax.legend(loc="upper right",fontsize=8,ncol=2)
    finish(fig,"lid")


def trade():
    fig,axes=plt.subplots(2,3,figsize=(13.2,7.2))
    fig.subplots_adjust(hspace=.43,wspace=.29,top=.85)
    allrows=[q for q in rows("truth") if q["mode"]=="strict" and q["space"]=="joint"
             and q["arm"]=="adaptive"]
    for d,ax,title in zip(DEVICES,axes.flat,TITLE,strict=True):
        tab=[q for q in allrows if q["device"]==d]
        ax.set_title(title,loc="left")
        good=any(int(q["feasible"]) for q in tab)
        a,b=("N","W") if good else ("margin","score")
        for j,c in enumerate(COLORS):
            t=[q for q in tab if (0 if not q["variant"].startswith("r0g") and not
               q["variant"].startswith("r80g") else 1+int(q["rise"])//80)==j]
            for q in t:
                ok=int(q["feasible"])
                if good and not ok:
                    continue
                point=(float(q[a]),float(q[b]))
                ax.scatter(*point,c=c,s=34,alpha=.87,linewidths=.5,edgecolors="white",zorder=3)
                if int(q["chosen"]):
                    ax.scatter(*point,facecolors="none",edgecolors=INK,s=130,lw=1.3,zorder=4)
        if good:
            x=sorted((float(q[a]),float(q[b])) for q in tab if int(q["nw"]))
            ax.plot(*zip(*x),":",color=INK)
            ax.set(xlabel="Nominal peak N",ylabel="Worst loss W")
        else:
            ax.set(xlabel="Violation index",ylabel="Score P")
            ax.set_xscale("log")
            ticks={"comp_conc":[.5,1,2,3],"circ_conc":[.1,.2,.5,1,2],
                   "comp_rot":[.05,.1,.2,.5,1,2]}[d]
            ax.set_xticks(ticks,labels=[f"{x:g}" for x in ticks])
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.grid(color="#e5ecf0",linewidth=.7)
        ax.margins(.15)
        ax.tick_params(axis="both",labelsize=8.5)
        ax.ticklabel_format(useOffset=False,axis="y")
    labels=("Seven legacy designs","New section, 1600 µm","New section, 1680 µm","Selected")
    fig.legend([Line2D([],[],ls="",marker="o",color=c,markerfacecolor=c if j<3 else "none")
                for j,c in enumerate((*COLORS,INK))],labels,ncol=4,loc="upper center",bbox_to_anchor=(.5,.96))
    finish(fig,"lid_trade")


if __name__=="__main__":
    overview()
    trade()
