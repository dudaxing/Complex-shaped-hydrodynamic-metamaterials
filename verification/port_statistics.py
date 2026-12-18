"""Deterministic summaries for prediction, decision quality, timing and grid shifts."""
import json

import numpy as np

from .neighbor_fields import DATA, DEVICES
from .port_search import label
from .study_lattice_mfdco import dump
from .study_ports import COMPARE


def avg(values):
    return float(np.mean(values))


def distribution(values):
    v = np.asarray(values)
    return dict(mean=float(v.mean()), median=float(np.median(v)), max=float(v.max()),
                min=float(v.min()), count=len(v))


def summarize(cases, refined):
    panels = list(cases.values())
    methods = list(panels[0]["evaluation"])
    err = {}
    clean = np.array([not d[0]["altered_cells"] and not r["altered_cells"]
                      for c in panels for d in [c["decision"]["diagnostics6"]] for r in d[1:]])
    for k in methods:
        ev = [c["evaluation"][k] for c in panels]
        all_errors = [row for e in ev for row in e["errors"]]
        field = [row for c in panels for row in c["evaluation"]["field"]["errors"]]
        err[k] = dict(pairs=avg([e["pair_accuracy"] for e in ev]),
                      best_proposal=sum(e["top1"] for e in ev),
                      hits=sum(e["regret"] == 0 for e in ev),
                      regret=distribution([e["regret"] for e in ev]),
                      regret_proposal=distribution([e["regret_proposal"] for e in ev]))
        for m in all_errors[0]:
            v = np.array([r[m] for r in all_errors])
            ref = np.array([r[m] for r in field])
            err[k][m] = dict(**distribution(v), below_field=int(np.sum(v < ref)),
                             clean=distribution(v[clean]), clipped=distribution(v[~clean]))
    performance = {}
    for model in COMPARE:
        for matched in (False, True):
            group = [cases[label(d, matched)] for d in DEVICES]
            values = [c["validation"] for c in group]
            choices = [v["selected"][model] for v in values]
            first = [v["M20"][0] for v in values]
            medium = [v["M20"][i] for v, i in zip(values, choices)]
            fine = [v["M25"][str(i)] for v, i in zip(values, choices)]
            stages = dict(anchor=first, M20=medium, M25=fine)
            if model == "port6" and refined:
                stages["M30"] = [refined[label(d, matched)]["M30"] for d in DEVICES]
            timing = []
            for c, val in zip(group, values):
                lock = c["decision"]
                j = lock["proposal"][model]
                t = c["search"]["timing"]["search"]+val["seconds"][str(j)]
                if model != "field":
                    suffix = "6" if model == "port6" else ""
                    t += sum(d["sec"] for d in lock["diagnostics"+suffix])
                    t += lock["background"+suffix]["sec"]
                timing.append(t)
            performance[label(model, matched)] = dict(accepted=sum(j != 0 for j in choices),
                budget_seconds=distribution(timing), **{
                stage: {k: avg([v[k] for v in series]) for k in ("E", "J", "L", "cv", "Ep_worst_mPa")}
                for stage, series in stages.items()})
    timing = dict(search=distribution([c["search"]["timing"]["search"] for c in panels]),
                  anchor=distribution([c["search"]["timing"]["anchor"] for c in panels]),
                  M20=distribution([t for c in panels for t in c["validation"]["seconds"].values()]),
                  M25=distribution([t for c in panels for t in c["validation"]["seconds25"].values()]))
    for name, suffix in (("port", ""), ("port6", "6")):
        diagnostics = [c["decision"]["diagnostics"+suffix] for c in panels]
        background = [c["decision"]["background"+suffix]["sec"] for c in panels]
        timing[name] = dict(background=distribution(background),
              first=distribution([diag[0]["sec"] for diag in diagnostics]),
              incremental=distribution([r["sec"] for diag in diagnostics for r in diag[1:]]),
              all=distribution([bg+sum(r["sec"] for r in d) for bg, d in zip(background, diagnostics)]),
              max_res=max(r["rel_res"] for d in diagnostics for r in d),
              max_flux=max(r["flux_res"] for d in diagnostics for r in d))
    return dict(error=err, performance=performance, timing=timing)


def main():
    cases = json.loads((DATA/"port_mfdco_results.json").read_text())["cases"]
    fine = json.loads((DATA/"port_mfdco_refinement.json").read_text())
    for name, c in cases.items():
        j = c["validation"]["selected"]["port6"]
        assert j == fine[name]["selected"] and fine[name]["key"] == c["search"]["rows"][j]["key"]
    summary = summarize(cases, fine)
    dump(DATA/"port_mfdco_statistics.json", summary)
    for name, d in summary["error"].items():
        print(name, *(f'{d[k]["mean"]:.7f}' for k in ("W", "C", "abs_E", "abs_J", "abs_L", "regret")),
              round(d["pairs"], 4), d["best_proposal"], d["hits"])


if __name__ == "__main__":
    main()
