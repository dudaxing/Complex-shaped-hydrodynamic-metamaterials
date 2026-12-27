"""Periodic-cell closure tests. All curves are read from the released tables."""
import numpy as np

from .stop_model import DATA, read


def graph():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
                         "axes.titleweight":"bold","axes.labelsize":10,
                         "axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(2,3,figsize=(14.3,7.4),layout="constrained")
    a,b,c,d,e,f=axes.ravel()
    titles=("Minimum increase vs bound","Anchored prediction error",
            "Shape and gap interaction","Throughput increment","Vertical flow",
            "Effective exponent in gap")
    for i,(panel,title) in enumerate(zip(axes.ravel(),titles,strict=True)):
        panel.set_title(title,fontsize=11,pad=9)
        panel.text(-.13,1.035,"abcdef"[i],fontweight="bold",transform=panel.transAxes,fontsize=13)
        panel.grid(axis="y",color="#E0E6ED",lw=.8)
        panel.set_axisbelow(True)
        panel.yaxis.set_major_locator(MaxNLocator(6))
    blue="#15375C"
    red="#C94E28"
    green="#009772"
    table=read(DATA/"lid_local_summary.csv")
    a.axhline(1.,ls="--",lw=1.4,color="#666D76")
    for gap,cl,mk in ((80,blue,"o"),(160,red,"s")):
        rows=[s for s in table if int(s["gap_um"])==gap]
        def series(key):
            return np.array([float(s[key]) for s in rows])
        m=series("mesh")
        leg=f"{gap} μm"
        a.plot(m,series("lower"),color=cl,marker=mk,label=leg,lw=2)
        b.fill_between(m,100*series("anchor_min"),100*series("anchor_max"),color=cl,alpha=.11)
        b.plot(m,100*series("anchor_median"),color=cl,marker=mk,lw=2,label=leg)
    a.set_ylim(.96,1.55)
    a.set_ylabel(r"Minimum of $b_-$ over 18 sections")
    a.text(21,1.011,"Cubic upper bound",color="#565B62",fontsize=9)
    a.legend(loc="upper right",frameon=False)
    b.set_ylabel(r"Relative error in $\Delta Q$ (%)")
    b.text(.04,.065,"Median and range",fontsize=9,transform=b.transAxes)
    b.set_ylim(20,80)
    for ax in (a,b):
        ax.set_xticks(m,[f"M{int(k)}" for k in m])
        ax.set_xlabel("Cells per pitch")
    changes=[q for q in read(DATA/"lid_local_edits.csv")
             if q["mesh"]=="80" and q["gap_um"]=="160"
             and (q["before"],q["after"]) in
             (("best","hedge"),("best","coupled3"),("lead","coupled1"))]
    loc=np.arange(len(changes))
    c.axhline(0,color="#666D76",lw=.9)
    for offset,key,name,cl in ((-.18,"interaction","3D",blue),
                               (.18,"anchor_interaction","Anchored",red)):
        y=[1000.*float(s[key]) for s in changes]
        c.bar(loc+offset,y,width=.34,color=cl,label=name)
    c.legend(frameon=False,loc="lower left",fontsize=9)
    xt=[("X" if q["device"]=="comp_conc" else "R")+f"\n{q['i']},{q['j']}" for q in changes]
    c.set_xticks(loc,xt,fontsize=8)
    c.set(xlabel="Edited location at M80, gap 160 μm",ylabel=r"$10^3\,(\Delta r_b-\Delta r_a)$")
    groups=(("bg","Background",blue,"o"),("X33_16_inc","X (33,16)",red,"s"),
            ("R33_31_inc","R (33,31)",green,"^"))
    slopes=read(DATA/"lid_local_slopes.csv")
    with np.load(DATA/"lid_local_profiles.npz",allow_pickle=False) as archive:
        for key,name,cl,mk in groups:
            p=archive[f"{key}__80__0"]
            q=archive[f"{key}__80__160"]
            x=10.*(np.arange(160)+.5)
            y=(q-p)[:,[0,3]].sum(1)[::-1]
            d.plot(x,1000.*y,color=cl,label=name,lw=2)
            xw=10.*(160.-np.arange(160))
            for w,style in ((q,"-"),(p,"--")):
                e.plot(xw,1000.*np.linalg.norm(w[:,4:],axis=1),ls=style,color=cl,
                       lw=2 if style=="-" else 1.15)
            for mesh,mz,style in ((40,160,"-"),(80,80,"--")):
                rows=[s for s in slopes if s["label"]==key and s["depth_um"]=="1600"
                      and int(s["mesh"])==mesh and int(s["mz"])==mz and s["exponent"]]
                f.plot(range(3),[float(s["exponent"]) for s in rows],color=cl,ls=style,
                       marker=mk if style=="-" else None,lw=2 if style=="-" else 1.15)
    for ax in (d,e):
        ax.axvspan(0.,160.,color="#E9DEC9",alpha=.45,zorder=-1)
        ax.axvline(160.,lw=1.,ls=":",color="#936136")
        ax.set(xticks=[0,160,320,480,640,800],xlim=(0,800),xlabel="Distance below lid (μm)")
    d.set_ylabel(r"$10^3\,\mathrm{tr}(\Delta\,\overline{u}_{xy})$")
    d.legend(frameon=False,loc="upper right",fontsize=9)
    e.set_ylabel(r"$10^3$ × vertical RMS, both loads")
    e.plot([],[],color="#41474F",label="Gap 160 μm")
    e.plot([],[],ls="--",color="#41474F",label="No gap")
    e.legend(frameon=False,loc="upper right",fontsize=9)
    f.axhline(3.,color="#666D76",lw=1.,ls=":")
    f.set_xticks(np.arange(3),["20–40","40–80","80–160"])
    f.set(xlabel="Gap doubling interval (μm)",ylabel=r"$\log_2(\|\Delta Q_{2g}\|/\|\Delta Q_g\|)$")
    f.plot([],[],color="#41474F",label=r"$m=40,\ m_z=160$")
    f.plot([],[],ls="--",color="#41474F",label=r"$m=80,\ m_z=80$")
    f.legend(frameon=False,loc="best",fontsize=9)
    out=DATA.parent/"figures"/"lid_local.png"
    out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,dpi=185,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    graph()
