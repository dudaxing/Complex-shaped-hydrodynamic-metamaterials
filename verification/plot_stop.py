"""Static figures built from released observations and frozen decisions."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from .stop_model import DATA, rows, ORDER, MESHES, ALL
from .stop_engine import POLICIES

NAMES=("Complex concentrator","Circular cloak","Complex cloak",
       "Circular concentrator","Circular rotator","Complex rotator")
LABELS=("Census","Pareto","Exact","Shuffle","Risk","Relaxed","Raw","Fixed","Peak","Cold")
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
    fig.savefig(DATA.parent/"figures"/f"stop_{slug}.png",dpi=165,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def budget():
    t=rows("decisions")
    reps=rows("repetitions")
    fig=frame(13.4,7.7,"How many complete-device solves did each rule need?",
              "Additional MAC queries only. Each device has a 592-solve cap, split equally between M30 and M40.")
    ax,bx=fig.subplots(1,2,gridspec_kw={"width_ratios":[1.65,1]})
    mat=np.array([[int(next(q["mac"] for q in t if q["policy"]==p and q["device"]==d))
                   for d in ORDER] for p in POLICIES])
    from matplotlib.colors import LinearSegmentedColormap
    ax.imshow(mat,aspect="auto",cmap=LinearSegmentedColormap.from_list("calm",[TEAL,"#e0efeb","#f1f6f9"]))
    for i,z in enumerate(mat):
        for j,u in enumerate(z):
            ax.text(j,i,str(u),color="white" if u<mat.min()+.27*np.ptp(mat) else INK,
                    weight="bold" if i==4 else "normal",ha="center",va="center")
    ax.set_xticks(np.arange(6),[q.replace(" ","\n") for q in NAMES],size=9)
    ax.set_yticks(np.arange(len(LABELS)),LABELS)
    ax.set_title("Frozen path by device",loc="left",pad=12)
    for i,(p,k) in enumerate(zip(POLICIES,mat.sum(axis=1))):
        items=[q for q in reps if q["policy"]==p]
        if items:
            by_seed={}
            for q in items:
                by_seed[q["seed"]]=by_seed.get(q["seed"],0)+int(q["mac"])
            a,b=np.percentile(list(by_seed.values()),[5,95])
            bx.plot([a,b],[i,i],lw=5,color="#b8d2d5",solid_capstyle="round")
        bx.scatter(k,i,c=GOLD if p=="risk" else TEAL,s=48,zorder=4)
        bx.annotate(str(k),(k,i),xytext=(9,5),textcoords="offset points",size=9,weight="bold")
    bx.set_xlim(1400,3900)
    bx.set_ylim(len(POLICIES)-.5,-.5)
    bx.set_yticks(range(len(POLICIES)),LABELS)
    bx.grid(axis="x",color="#e0e8ed")
    bx.set_title("Six-device total",loc="left",pad=12)
    bx.set_xlabel("Additional two-load solves")
    fig.subplots_adjust(top=.80,bottom=.19,left=.107,right=.97,wspace=.28)
    fig.text(.055,.058,"Dots show the released seed. Lines span the 5th–95th percentiles over 256 random orders. Common search adds 336 solves.",
             color=GRAY)
    save(fig,"budget")


def spatial():
    t=[r for r in rows("forecast_errors") if r["age"]=="new" and int(r["spatial"])]
    fig=frame(13.4,7.4,"Spatial forecasts on the 24 new layouts",
              "Both metrics in equivalent velocity units. The right panel separates familiar offset patterns from unseen ones.")
    ax,bx=fig.subplots(1,2,gridspec_kw={"width_ratios":[1.18,1]})
    for a,keys,col,labels,title in ((ax,ORDER,"device",NAMES,"Prediction error by device"),
                       (bx,("seen","opposite","novel"),"split",("Same sign","Opposite sign","New pattern"),"Interval misses by pattern")):
        y=np.arange(len(keys))
        for i,(model,label,color) in enumerate(zip(("raw","white","space"),
                      ("Uncorrected","White kernel","Spatial kernel"),(GRAY,GOLD,TEAL))):
            val=[]
            for k in keys:
                q=[x for x in t if x[col]==k and x["model"]==model]
                val.append(np.mean([float(r["absolute"]) if a is ax else 100*(1-int(r["covered"])) for r in q]))
            a.barh(y+(i-1)*.22,val,height=.19,color=color,label=label,zorder=3)
        a.invert_yaxis()
        a.set_yticks(y,labels)
        a.set_title(title,loc="left",pad=11)
        a.grid(axis="x",color="#e0e8ed")
    ax.set_xlabel("Mean absolute paired error (μm/s)")
    bx.set_xlabel("Outside empirical interval (%)")
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,frameon=False,ncol=3,loc="lower center",bbox_to_anchor=(.54,.045))
    fig.subplots_adjust(top=.79,bottom=.195,left=.185,right=.96,wspace=.4)
    save(fig,"transfer")


def front():
    fig=frame(13.6,8.0,"Direct Pareto comparison across 57 manufacturing conditions",
              "All strategies share the same seven layouts per device. Higher values indicate improvements relative to H.")
    p=rows("truth")
    active={q["device"]:q["variant"] for q in rows("decisions") if q["policy"]=="risk"}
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
                     ("o",INK,"Census winner"),("+",GOLD,"Risk-limited choice")])]
    fig.legend(handles=handles,loc="lower center",ncol=5,frameon=False,bbox_to_anchor=(.52,.059))
    fig.text(.5,.034,"Filled = feasible     •     Open = rejected     •     Every point uses 114 directly supported mesh and condition pairs.",
             color=GRAY,ha="center")
    fig.subplots_adjust(top=.807,bottom=.205,left=.075,right=.975,wspace=.28,hspace=.36)
    save(fig,"front")


def critical():
    """Pointwise gates and two-grid peak ratios have different aggregation rules."""
    fig=frame(13.4,8.4,"Which failures persist on the finer meshes?",
              "Same geometry and matching controls at each resolution. Red cells exceed the indicated test limit.")
    ax=fig.add_axes([.33,.154,.646,.625])
    ticks=["M30","M40","M50","M60","M30 + M40","M50 + M60"]
    tags=dict(zip(ALL,"HBCSLGR",strict=True))
    panels=[]
    pts=rows("failure_grids")
    case={"minus2_background":"Background −2 μm","minus2_gradient":"Gradient −2 μm",
          "height1680":"Depth 1,680 μm","height1720":"Depth 1,720 μm"}
    for (d,s,v) in sorted({(r["device"],r["scenario"],r["variant"]) for r in pts}):
        a=[r for r in pts if (r["device"],r["scenario"],r["variant"])==(d,s,v)]
        x=[max(float(r["DL"]),float(r["DF"])) for r in sorted(a,key=lambda q:int(q["mesh"]))]
        label="Complex conc." if d=="comp_conc" else "Complex rot."
        panels.append((f"{label}  {tags[v]}    /    {case[s]}",[*x,max(x[:2]),max(x[2:])],.1))
    coarse=rows("extra_bands")
    for q in coarse:
        if q["band"]!="coarse" or int(q["passed"]) or q["metric"]=="max_delta":
            continue
        def match(y):
            return all(q[j]==y[j] for j in ("metric","device","variant","case"))
        h=[float(r["ratio"]) for r in rows("extra_grid") if match(r)]
        h.extend(float(r["ratio"]) for r in coarse if match(r))
        p="Circular conc." if q["device"]=="circ_conc" else "Complex rot."
        j="Peak ratio" if q["metric"]=="W10" else "Angle error ratio"
        panels.append((f"{p}  {tags[q['variant']]}    /    {j}",h,1.))
    colors=[]
    for i,(label,values,limit) in enumerate(panels):
        colors.append([matplotlib.colors.to_rgb("#f7d6de" if z>limit else "#e3f1ec") for z in values])
        for j,z in enumerate(values):
            ax.text(j,i,f"{z:.6f}",ha="center",va="center",color=RED if z>limit else INK,
                    weight="bold" if j>=4 or z>limit else "normal")
    ax.imshow(np.array(colors),aspect="auto")
    ax.set_xticks(range(len(ticks)),ticks)
    ax.set_yticks(range(len(panels)),[x[0] for x in panels])
    ax.tick_params(top=True,bottom=False,labeltop=True,labelbottom=False,length=0,pad=10)
    for i in range(len(panels)-1):
        ax.axhline(i+.5,color="white",lw=5 if panels[i][2]!=panels[i+1][2] else 1)
    ax.axvline(3.5,color="white",lw=6)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    fig.text(.055,.084,"Top eight rows show the larger paired difference (limit 0.10 μm/s). Bottom four rows show ratios (limit 1).",color=GRAY)
    fig.text(.055,.053,"For peak ratios use the two-grid columns. They divide the maximum losses over the same ten conditions and both meshes.",color=GRAY)
    save(fig,"critical")


if __name__=="__main__":
    budget()
    spatial()
    front()
    critical()
