"""Static figures built from released observations and frozen decisions."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from .active_model import DATA, rows, ORDER, MESHES, ALL
from .active_decision import MODES

NAMES=("Complex concentrator","Circular cloak","Complex cloak",
       "Circular concentrator","Circular rotator","Complex rotator")
LABELS=["Fixed","Peak","Full","Balanced","Active"]
INK,GRAY,TEAL,BLUE,GOLD,RED="#162f42","#4d6879","#00786d","#4d639f","#bb6726","#9c3056"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titleweight":"bold",
                     "axes.spines.top":False,"axes.spines.right":False,"text.color":INK,
                     "axes.labelcolor":INK,"axes.edgecolor":"#bdccd5","xtick.color":GRAY,"ytick.color":GRAY})


def frame(w,h,heading,note):
    fig=plt.figure(figsize=(w,h))
    fig.text(.055,.957,heading,size=17,weight="bold",va="top")
    fig.text(.055,.901,note,size=10.5,color=GRAY,va="top")
    return fig


def save(fig,slug):
    fig.savefig(DATA.parent/"figures"/f"active_{slug}.png",dpi=165,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def front():
    fig=frame(13.6,8.0,"Nominal and worst-case loss after common verification",
              "All strategies share the same seven layouts per device. Higher values indicate improvements relative to H.")
    p=[q for q in rows("profiles") if q["stage"]=="updated"]
    active={q["device"]:q["variant"] for q in rows("outcomes") if q["stage"]=="locked" and q["strategy"]=="active"}
    axes=fig.subplots(2,3)
    for d,n,ax in zip(ORDER,NAMES,axes.flat,strict=True):
        group=[r for r in p if r["device"]==d]
        inc=next(r for r in group if r["variant"]=="inc")
        for q in group:
            x,y=[100*(1.-float(q[k])/float(inc[k])) for k in ("N","W")]
            v=q["variant"]
            color,marker=(GRAY,"s") if v in ALL[:3] else (TEAL,"o")
            if v=="refine":
                color,marker=BLUE,"D"
            ax.scatter(x,y,marker=marker,facecolors=color if int(q["feasible"]) else "white",
                       edgecolors=color,s=54,lw=1.5,zorder=4)
            if int(q["chosen"]):
                ax.scatter(x,y,facecolors="none",edgecolors=INK,s=174,lw=1.0,zorder=5)
            if v==active[d]:
                ax.scatter(x,y,marker="+",color=GOLD,s=355,lw=1.5,zorder=3)
        ax.grid(color="#e4ebed",lw=.7)
        ax.axhline(0.,color=GRAY,lw=.6)
        ax.axvline(0.,color=GRAY,lw=.6)
        ax.set_title(n,loc="left",pad=9)
        ax.margins(.2)
    for ax in axes[-1]:
        ax.set_xlabel("Nominal improvement (%)")
    for ax in axes[:,0]:
        ax.set_ylabel("Worst-case improvement (%)")
    handles=[Line2D([],[],marker=m,color=c,ls="",markerfacecolor="none" if i==3 else c,
                    label=t,ms=9 if i>=3 else 6) for i,(m,c,t) in enumerate(
                    [("s",GRAY,"Control"),("o",TEAL,"Initial"),("D",BLUE,"Feedback"),
                     ("o",INK,"Updated choice"),("+",GOLD,"Locked active choice")])]
    fig.legend(handles=handles,loc="lower center",ncol=5,frameon=False,bbox_to_anchor=(.52,.059))
    fig.text(.5,.034,"Filled = passes the updated screen     •     Open = rejected     •     The panel includes unmeasured R6 predictions.",
             color=GRAY,ha="center")
    fig.subplots_adjust(top=.807,bottom=.205,left=.075,right=.975,wspace=.28,hspace=.36)
    save(fig,"front")


def budgets():
    fig=frame(13.6,7.3,"Where the verification budget went",
              "Each strategy receives 96 M30 and 96 M40 solves. A complete source costs eight solves per mesh.")
    ax,bx=fig.subplots(1,2,gridspec_kw={"width_ratios":[1.1,1.]})
    log=rows("budget")
    group=[q for q in log if q["strategy"]=="active"]
    y=np.arange(6)
    for m,delta,col in zip(MESHES,(-.18,.18),(TEAL,BLUE),strict=True):
        z=[int(next(q for q in group if q["device"]==d)["mac"+str(m)]) for d in ORDER]
        bars=ax.barh(y+delta,z,height=.31,color=col,label=f"M{m}")
        ax.bar_label(bars,padding=3,color=col)
    ax.set_xlim(0.,28.)
    ax.set_xticks(range(0,25,4))
    ax.set_yticks(y,NAMES)
    ax.invert_yaxis()
    ax.axvline(16,color=GOLD,lw=1.4,ls="--",label="Equal allocation")
    ax.set_xlabel("Active verification solves")
    ax.set_title("Allocation by mesh",loc="left",pad=12)
    ax.legend(frameon=False,ncol=3,loc="upper center",bbox_to_anchor=(.52,-.115))
    costs=[sum(int(q["channels"]) for q in log if q["strategy"]==a) for a in MODES]
    done=[sum(int(q["completed"]) for q in log if q["strategy"]==a) for a in MODES]
    y=np.arange(len(MODES))
    bx.barh(y,done,height=.55,color=TEAL,label="Complete")
    bx.barh(y,np.subtract(costs,done),height=.55,color="#e4aa66",left=done,label="Partial")
    for j,(x,z) in enumerate(zip(costs,done,strict=True)):
        bx.text(x+.8,j,f"{x}",va="center",weight="bold")
    bx.set_xlim(0.,max(costs)*1.14)
    bx.set_yticks(y,LABELS)
    bx.invert_yaxis()
    bx.set_title("Coverage at the same cost",loc="left",pad=12)
    bx.set_xlabel("Distinct device, mesh and source combinations")
    bx.legend(frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(.5,-.115))
    for a in (ax,bx):
        a.grid(axis="x",color="#e4ebed")
        a.set_axisbelow(True)
    fig.subplots_adjust(top=.79,bottom=.21,left=.195,right=.965,wspace=.32)
    save(fig,"allocation")


def audit():
    fig=frame(13.5,7.9,"Paired forecast errors on held-out sources",
              "Every point is one non-reference layout, mesh, scenario and metric. Marks beyond the bars exceed the historical and local allowance.")
    p=[q for q in rows("errors_transfer") if q["group"]=="audit" and q["model"]=="depth"]
    axes=fig.subplots(2,3)
    for d,n,ax in zip(ORDER,NAMES,axes.flat,strict=True):
        group=[q for q in p if q["device"]==d]
        for j,(m,k) in enumerate([(m,k) for m in MESHES for k in ("L","F")]):
            items=[q for q in group if q["mesh"]==str(m) and q["metric"]==k]
            xs=j+np.linspace(-.27,.27,len(items))
            ax.vlines(xs,[float(x["low"])-float(x["predicted"]) for x in items],
                      [float(x["high"])-float(x["predicted"]) for x in items],color="#a4bdcc",lw=1.45)
            ax.scatter(xs,[float(x["error"]) for x in items],s=16,zorder=4,
                       c=[TEAL if int(x["covered"]) else RED for x in items],edgecolors="white",lw=.25)
        ax.axhline(0,color=INK,lw=.8)
        ax.set_title(n,loc="left",pad=9)
        ax.grid(axis="y",color="#e4ebed",lw=.6)
        ax.set_xticks(np.arange(4),["M30 L","M30 F","M40 L","M40 F"])
        ax.set_xlim(-.5,3.5)
    for ax in axes[:,0]:
        ax.set_ylabel("MAC − prediction (μm/s)")
    fig.legend(handles=[Line2D([],[],marker="o",ls="",color=c,label=t) for c,t in
                        [(TEAL,"Inside interval"),(RED,"Outside interval")]],ncol=2,
               frameon=False,loc="lower center",bbox_to_anchor=(.5,.05))
    fig.text(.5,.037,"Vertical scales vary by device. Interval misses are distinct from acceptance errors.",
             ha="center",color=GRAY)
    fig.subplots_adjust(top=.8,bottom=.173,left=.085,right=.968,wspace=.29,hspace=.36)
    save(fig,"audit")


if __name__=="__main__":
    front()
    budgets()
    audit()
