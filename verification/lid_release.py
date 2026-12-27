"""Study-only selection and budget audit. No change to paper or fabrication layouts."""
from . import lid_mac as lm,lid_model as md,lid_study as st,lid_risk as rk
from .fab_archive import write_npz


def record():
    pairs=st.layouts()
    archive={};checks=[];selected=[]
    for q in lm.rows("truth"):
        if (q["mode"],q["space"])!=("strict","joint"):
            continue
        d,v,a=q["device"],q["variant"],q["arm"]
        limits={"inherited":q["hard17"],"nominal":q["n"],"max_loss":float(q["W"])/float(q["WH"]),
                "max_function":q["K"],"low_loss":float(q["Wlow"])/float(q["WL"]),
                "low_function":q["Klow"],"fine":q["fine_ratio"],"DL":1+(float(q["DL"])-st.EPS)/10,
                "DF":1+(float(q["DF"])-st.EPS)/10}
        flags={k:int(float(b)>1+st.TOL) for k,b in limits.items()}
        if int(q["feasible"])!=int(not any(flags.values())):
            raise ValueError("Conflicting gate values")
        checks.append(dict(device=d,arm=a,variant=v,feasible=q["feasible"],key=q["key"],
                           dominant=max(limits,key=lambda k:float(limits[k])),**flags))
        if a!="adaptive" or not int(q["chosen"]):
            continue
        sid,p=lm.upstream()[d,v] if v in st.LEGACY else pairs[d,a]
        k=lm.geometry_id(sid,p)
        r,g=int(q["rise"]),int(q["gap"])
        if k!=q["lateral"] or st.key(k,r,g)!=q["key"]:
            raise ValueError("Changed released geometry")
        archive[d,v]=sid,p
        selected.append(dict(device=d,variant=v,lateral=k,key=q["key"],height_um=1600+r-g,
                             depth_um=1600+r,gap_um=g,score=q["score"],**{k:q[k] for k in st.DIMS}))
    if len(set(d for d,v in archive))!=len(archive):
        raise ValueError("Repeated winner")
    return archive,selected,checks


def audit():
    cost=lm.rows("mac")
    for m in lm.GRIDS:
        batch=[q for q in cost if int(q["mesh"])==m]
        yield dict(mesh=m,solves=len(batch),seconds=sum(float(q["seconds"]) for q in batch),
                   residual=max(float(q["residual"]) for q in batch),
                   ndof=max(int(q["ndof"]) for q in batch),peak_mib=max(float(q["peak_mib"]) for q in batch))


if __name__=="__main__":
    a,b,c=record()
    write_npz(lm.DATA/"lid_accepted.npz",a)
    lm.save("accepted",b)
    lm.save("gates",c)
    lm.save("cost",audit())
