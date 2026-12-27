"""Diagnostic plots based solely on archived observations. Run python -m verification.plot_restore."""
import numpy as np
from matplotlib import pyplot as plt
from .restore_forecast import rows
from .restore_study import DATA


def draw():
    names=("comp_rot","circ_rot","comp_cloak","circ_cloak","comp_conc","circ_conc")
    labels=["Complex rotator","Circular rotator","Complex cloak","Circular cloak",
            "Complex concentrator","Circular concentrator"]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.titleweight":"bold",
                         "axes.spines.right":False,"axes.spines.top":False,"axes.edgecolor":"#90a4af",
                         "axes.labelcolor":"#243748","text.color":"#192f45","ytick.color":"#3e5463",
                         "xtick.color":"#3e5463","axes.titlepad":13})
    fig,ax=plt.subplots(2,2,figsize=(11.4,7.5))
    fig.subplots_adjust(left=.095,right=.97,top=.928,bottom=.093,wspace=.44,hspace=.52)
    blue,grey,red,gold="#036f78","#8198a5","#be4628","#db8a27"
    path=rows("path")
    a=ax[0,0]
    a.set_title("a    Two edits give a mesh-dependent shift",loc="left")
    grids=[30,40,50,60]
    for j,color,label,style in (("edit918",grey,"R6, first edit","--"),
                                ("delta_r6",gold,"R6, both edits",":"),
                                ("delta_MAC",blue,"MAC, both edits","-")):
        q=[r for r in path if r["scenario"]=="nominal"]
        a.plot(grids,[1000*float(r[j]) for r in q],style+"o",color=color,lw=1.8,ms=4,label=label)
    a.set(xticks=grids,xticklabels=[f"M{g}" for g in grids],ylabel="Signed change from G (mdeg)",ylim=(-9.3,2.2))
    a.axhline(0,color=grey,lw=.8)
    a.legend(frameon=False,ncol=3,fontsize=8,loc="upper center",columnspacing=1.0,handlelength=1.45)
    a=ax[0,1]
    a.set_title("b    Complex rotator, nominal angle error",loc="left")
    data=[r for r in rows("direct") if r["device"]=="comp_rot" and r["scenario"]=="nominal" and int(r["mesh"])>40]
    caps={r["mesh"]:float(r["F"]) for r in rows("controls") if r["device"]=="comp_rot"}
    x=np.arange(11)
    ls=["inc","best","hedge","seek","lead","guard","refine","coarse1","coarse3","coupled0","coupled1"]
    for g,off,color in (("50",-.17,blue),("60",.17,gold)):
        values=[1000*(float(next(r for r in data if r["variant"]==v and r["mesh"]==g)["F"])-caps[g]) for v in ls]
        a.bar(x+off,values,width=.32,color=color,label=f"M{g}")
    a.axhline(0,color="#263f55",linewidth=.9)
    a.set(ylabel="Absolute error minus fab (mdeg)",xticks=x,xticklabels=["H","B","C","S","L","G","R","L1","L3","U0","U1"])
    a.legend(frameon=False,ncol=2,loc="upper right",fontsize=8)
    a.set_xlabel("Seven controls     |     Coarse L     |     Coupled U",fontsize=8)
    a=ax[1,0]
    a.set_title("c    Feasible layouts per nine-layout menu",loc="left")
    full=rows("summary")
    cols=[("legacy","coarse"),("lift","coarse"),("uncapped","coarse"),("coupled","coarse"),
          ("coupled","coupled"),("strict","coupled")]
    R=np.array([[int(next(q for q in full if (q["device"],q["mode"],q["arm"])==(d,m,t))["n"]) for m,t in cols] for d in names])
    a.imshow(R,cmap="GnBu",vmin=0,vmax=10,aspect="auto",interpolation="none")
    for (i,j),v in np.ndenumerate(R):
        a.text(j,i,str(v),color="white" if v>=7 else (red if v==0 else "#152d42"),
               ha="center",va="center",weight="bold")
    a.set(yticks=np.arange(6),yticklabels=labels,xticks=np.arange(6),
          xticklabels=["Legacy\nL","Lift\nL","No cap\nL","Main\nL","Main\nU","Strict\nU"])
    a.tick_params(axis="both",labelsize=8,length=0,pad=5)
    a.axvline(3.5,color="white",linewidth=2)
    a=ax[1,1]
    a.set_title("d    Coupled menu, billed verification work",loc="left")
    runs=rows("repeated")
    y=np.arange(len(names))
    for j,(tag,label,col) in enumerate((("front","Front",grey),("exact","Winner",gold),("risk","Risk",blue))):
        u=[float(next(r for r in runs if r["device"]==d and r["mode"]=="coupled"
                      and r["arm"]=="coupled" and r["policy"]==tag)["mean"]) for d in names]
        a.barh(y+(j-1)*.24,u,height=.22,color=col,label=label)
    a.axvline(1030,color=red,ls="--",lw=1.)
    a.set(yticks=y,yticklabels=labels,xlim=(0,1100),xlabel="Two-load MAC systems   (cap 1,030)")
    a.invert_yaxis()
    a.tick_params(axis="y",labelsize=8,length=0)
    a.legend(frameon=False,ncol=3,fontsize=8,loc="lower center",bbox_to_anchor=(.5,-.36))
    fig.savefig(DATA.parent/"figures"/"restore.png",dpi=210,bbox_inches="tight",pad_inches=.15)
    plt.close(fig)


if __name__=="__main__":
    draw()
