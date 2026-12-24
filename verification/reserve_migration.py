"""Out-of-sample transfer on new layouts, and paired M30/M40 changes at fixed geometry."""
from .reserve_analysis import (DATA, ORDER, VARIANTS, SOURCES, LOCK, MESHES, FULL, OUT, EPS, TOL,
                               calibration, equiv, scale, records, read, cases)


def validation(dest=DATA):
    """Neither the supported-process reruns on new geometries nor the challenges train the reserve."""
    supported = {}
    for s, previous in ((FULL, "held"), (OUT, "outside_errors")):
        for q in read(DATA/f"bridge_{previous}.csv"):
            if q["variant"] == "inc":
                supported[q["device"], int(q["mesh"]), s, q["metric"]] = q
    panel = {(q["device"], q["variant"], int(q["mesh"]), q["scenario"]): q
             for q in records("panel", dest)}
    paired = {(q["device"], q["variant"], int(q["mesh"]), q["metric"]): q
              for q in records("paired", dest)}
    data = {(q["device"], q["variant"], int(q["mesh"]), q["scenario"]): q
            for q in records("checked", dest)}
    for d in ORDER:
        for v in SOURCES:
            for m in MESHES:
                for s in (FULL, OUT, LOCK[d]):
                    r = panel[d, v, m, s]
                    x, h = [data[d, t, m, s] for t in (v, "inc")]
                    if (r["method"] != "prediction" or r["key"] != x["key"] or
                            x["method"] != "MAC" or h["method"] != "MAC"):
                        raise ValueError("Unmatched support")
                    for j, metric in enumerate(("L", "F")):
                        ctrl = (paired[d, "inc", m, metric] if s == LOCK[d]
                                else supported[d, m, s, metric])
                        if ctrl["key"] != h["key"] or abs(float(ctrl["actual"])-float(h[metric])) > 1.e-11:
                            raise ArithmeticError("Reference changed")

                        def value(q, k):
                            u = float(q[k])
                            return scale(s)*(u if metric == "L" else equiv(d, u))

                        est = value(r, metric)-value(ctrl, "predicted")
                        actual = value(x, metric)-value(h, metric)
                        budget = calibration(d)[0][j]
                        if s == LOCK[d]:
                            y = paired[d, v, m, metric]
                            if abs(est-float(y["est_delta"])) > 1.e-10 or y["key"] != r["key"]:
                                raise ArithmeticError("Critical prediction changed")
                        if abs(actual-float(x["D"+metric])) > 1.e-10:
                            raise ArithmeticError("Actual change mismatch")
                        yield dict(device=d, variant=v, key=x["key"], mesh=m, scenario=s, metric=metric,
                                   domain="critical" if s == LOCK[d] else "repeat", reserve=budget,
                                   absolute_error=abs(value(x, metric)-value(r, metric)),
                                   control_error=abs(value(h, metric)-value(ctrl, "predicted")),
                                   est_delta=est, delta=actual, signed=actual-est, err_delta=abs(actual-est),
                                   covered=int(actual-est <= budget+10*TOL), est_pass=int(est <= EPS+10*TOL),
                                   guarded=int(est+budget <= EPS+10*TOL), passed=int(actual <= EPS+10*TOL))


def grid(dest=DATA):
    data = {(q["device"], q["variant"], int(q["mesh"]), q["scenario"]): q
            for q in records("checked", dest)}
    for d in ORDER:
        for v in VARIANTS:
            for m in MESHES:
                for stage in ("train", "verified", "panel"):
                    g = [data[d, v, m, s] for k, s in cases(d, stage) if k == m]
                    def peak(col):
                        return max(g, key=lambda q: float(q[col]))

                    r = peak("L")
                    f = peak("F")
                    nominal, = [q for q in g if q["scenario"] == "nominal"]
                    yield dict(device=d, variant=v, key=r["key"], mesh=m, stage=stage,
                               N=nominal["L"], W=r["L"], worst=r["scenario"], source=r["method"],
                               peak_F=f["F"], active=f["scenario"], F_source=f["method"],
                               DL=peak("DL")["DL"], DF=peak("DF")["DF"],
                               upper_L=peak("upper_L")["upper_L"], upper_F=peak("upper_F")["upper_F"],
                               pointwise=int(all(int(q["reserved"]) for q in g)))
