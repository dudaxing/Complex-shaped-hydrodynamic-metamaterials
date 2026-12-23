"""Reconstruct equal-budget tolerance envelopes and cross-grid disagreements offline."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from .neighbor_fields import DATA, DEVICES
from .tol_layouts import VARIANTS
from .tol_flow import GEOMETRY, identity
from .tol_response import SCENARIOS, MESHES, ROBUST_GROUPS, write_table

MILD = ("nominal", "minus2", "plus2", "round10", "shrink25", "mix_inner", "mix_outer",
        "height1580", "height1620", "short20", "raised20")
STRESS = tuple(k for k, v in SCENARIOS.items() if v[0] in ROBUST_GROUPS)


def rows(table):
    with (DATA / f"tol_{table}.csv").open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def index(table, keys):
    records = rows(table)
    lookup = {tuple(r[k] for k in keys): r for r in records}
    if len(lookup) != len(records):
        raise ValueError("Duplicate result in "+table)
    return lookup


def compare():
    panel = index("panel", ("device", "variant", "mesh", "scenario"))
    clear = index("clearance", ("device", "variant", "geometry"))
    transfer = index("transfer", ("device", "variant", "scenario"))
    result = []
    for dev in DEVICES:
        for v in VARIANTS:
            def row(m, s):
                return panel[dev, v, str(m), s]

            def envelope(grid, cases, field="L"):
                return max((float(row(m, s)[field]), m, s) for m in grid for s in cases)

            geom = [clear[dev, v, s] for s in GEOMETRY]
            bad = [q["geometry"] for q in geom if int(q["qa_ok"]) == 0]
            nominal = row(40, "nominal")
            item = dict(device=dev, variant=v, key=nominal["layout_sha256"],
                        L0_30=row(30, "nominal")["L"], L0_40=nominal["L"],
                        mac0=transfer[dev, v, "minus5"]["L0_mac"],
                        geometry_fails=len(bad), fails="|".join(bad),
                        passes_pm2=int(all(s not in bad for s in ("minus2", "plus2"))),
                        passes_pm5=int(all(s not in bad for s in ("minus5", "plus5"))),
                        h_min=min(float(q["h_min_um"]) for q in geom),
                        g_min=min(float(q["g_min_um"]) for q in geom))
            for label, grid, cases in (("mild", MESHES, MILD), ("m30", (30,), STRESS),
                                        ("m40", (40,), STRESS), ("pooled", MESHES, STRESS)):
                loss, m, s = envelope(grid, cases)
                item[label+"_L"] = loss
                item[label+"_worst"] = f"M{m}/{s}"
            item["delta_L_grid_max"] = max(abs(float(row(40, s)["delta_L"])-float(row(30, s)["delta_L"]))
                                            for s in STRESS)
            item["regret"] = envelope(MESHES, STRESS, "regret")[0]
            item["L_wall_direct"] = max(float(item["mac0"]), *[
                float(transfer[dev, v, s]["L_mac"]) for s in ("minus5", "plus5")])
            item["L_wall_r6"] = envelope((30,), ("nominal", "minus5", "plus5"))[0]
            item["dp_low_pct"] = min(float(row(m, s)["dP_change_pct"]) for m in MESHES for s in STRESS)
            item["dp_high_pct"] = envelope(MESHES, STRESS, "dP_change_pct")[0]
            result.append(item)
    scenarios = []
    for m in MESHES:
        for s, (group, *_) in SCENARIOS.items():
            block = [panel[d, v, str(m), s] for d in DEVICES for v in VARIANTS]
            q = dict(mesh=m, scenario=s, group=group)
            for k in ("L", "delta_L", "L_fixed", "E", "J", "angle_error_deg",
                      "gain_error", "dP_Pa", "dP_change_pct"):
                x = np.array([float(r[k]) for r in block])
                j = np.argmax(abs(x))
                q[k+"_mean"] = x.mean()
                q[k+"_max_abs"] = abs(x[j])
                q[k+"_where"] = block[j]["device"]+"/"+block[j]["variant"]
            scenarios.append(q)
    return result, scenarios


def interactions():
    """Departure from log-additive pressure and additive loss in a single predictor."""
    panel = index("anchor", ("device", "variant", "mesh", "scenario"))
    sets = {"mix_minus": ("minus5", "round20", "shrink50"),
            "mix_plus": ("plus5", "round20", "shrink50"),
            "plus2": ("plus2_shell", "plus2_background"),
            "minus2": ("minus2_shell", "minus2_background"),
            "mix_minus_1560_0": ("mix_minus", "height1560"),
            "mix_minus_1560_80": ("mix_minus", "height1560", "raised80")}
    out = []
    for d in DEVICES:
        for v in VARIANTS:
            for m in MESHES:
                def pair(s):
                    q = panel[d, v, str(m), s]
                    return np.array([100*np.log1p(float(q["dP_change_pct"])/100), float(q["delta_L"])])

                for s, terms in sets.items():
                    dp, loss = pair(s)-sum(pair(t) for t in terms)
                    out.append(dict(device=d, variant=v, mesh=m, scenario=s, terms="|".join(terms),
                                    residual_log_dp_x100=dp, residual_delta_L=loss))
    return out


def decisions():
    """Use available direct controls, the short-pillar identity and anchored estimates."""
    panel = index("anchor", ("device", "variant", "mesh", "scenario"))
    raw = index("panel", ("device", "variant", "mesh", "scenario"))
    direct = {m: index(table, ("device", "variant", "scenario"))
              for m, table in ((30, "transfer"), (40, "transfer40"))}
    joint = {m: {**index(f"joint{m}", ("device", "variant", "scenario")),
                 **index(f"contact{m}", ("device", "variant", "scenario"))} for m in MESHES}
    geometry = {**index("clearance", ("device", "variant", "geometry")),
                **index("spatialqa", ("device", "variant", "geometry"))}
    for q in (r for m in MESHES for r in direct[m].values()):
        if q["scenario"] not in ("minus5", "plus5"):
            raise ValueError("Invalid direct perturbation")
    result = []
    for d in DEVICES:
        scores = {}
        for v in VARIANTS:
            for m in MESHES:
                for s in STRESS:
                    ref = panel[d, v, str(m), s]
                    values = {k: float(ref[k]) for k in ("L", "E", "J", "gain", "angle_deg", "dP_change_pct")}
                    if s in ("minus5", "plus5", "mix_minus_1560_80", "mix_minus_1560_0"):
                        q = (joint if s.startswith("mix_") else direct)[m][d, v, s]
                        if (q["key"] != ref["key"] or abs(values["L"]-float(q["L_corrected"])) > 1e-10
                                or abs(values["dP_change_pct"]-float(q["dp_corrected_pct"])) > 1e-9):
                            raise ValueError("Inconsistent held-out prediction")
                        for key, name in (("L", "L_mac"), ("E", "E_mac"), ("J", "J_mac"),
                                          ("gain", "gain_mac"), ("angle_deg", "angle_deg_mac" if s.startswith("mix_") else "angle_mac"),
                                          ("dP_change_pct", "dp_mac_pct")):
                            values[key] = float(q[name])
                    values["raw"] = float(raw[d, v, str(m), s]["L"])
                    values["anchor"] = float(ref["L"])
                    scores[v, m, s] = values
        for v in VARIANTS:
            def extremes(key, grid=MESHES, cases=STRESS, fn=max):
                return fn((scores[v, m, s][key], f"M{m}/{s}") for m in grid for s in cases)

            item = dict(device=d, variant=v, key=panel[d, v, "40", "nominal"]["key"])
            profile = {s: geometry[d, v, raw[d, v, "40", s]["geometry"]] for s in STRESS}
            item["qa_pass_count"] = sum(int(q["qa_ok"]) for q in profile.values())
            item["qa_mild_pass_count"] = sum(int(profile[s]["qa_ok"]) for s in MILD)
            item["qa_spatial_pass_count"] = sum(int(q["qa_ok"]) for s, q in profile.items()
                                                  if SCENARIOS[s][0] == "spatial")
            for m in MESHES:
                item[f"nominal{m}"] = scores[v, m, "nominal"]["L"]
                for metric in ("E", "J", "gain", "angle_deg", "dP_Pa"):
                    item[f"{metric}_nominal{m}"] = float(panel[d, v, str(m), "nominal"][metric])
            wall = ("nominal", "minus5", "plus5")
            for label, cases, grid in (("direct", wall, MESHES), ("mild", MILD, MESHES),
                                       ("full30", STRESS, (30,)), ("full40", STRESS, (40,)),
                                       ("full", STRESS, MESHES)):
                item[label+"_L"], item[label+"_case"] = extremes("L", grid, cases)
            verified = (*wall, "short20", "short40", "short80", "short160", "mix_minus_1560_80", "mix_minus_1560_0")
            item["checked_L"], item["checked_case"] = extremes("L", MESHES, verified)
            for key in ("E", "J", "anchor", "raw"):
                item["max_"+key], item["case_"+key] = extremes(key)
            for key in ("gain", "angle_deg", "dP_change_pct"):
                item["min_"+key] = extremes(key, fn=min)[0]
                item["max_"+key] = extremes(key)[0]
            item["max_regret"] = max(scores[v, m, s]["L"]-min(scores[w, m, s]["L"] for w in VARIANTS)
                                     for m in MESHES for s in STRESS)
            result.append(item)
    return result


def errors(truth):
    validation = {}
    for estimate in ("r6", "corrected"):
        for field in ("L", "delta_L", "dp"):
            def value(q, key):
                return float(q[field+"_"+key+("_pct" if field == "dp" else "")])
            delta = np.array([abs(value(q, estimate)-value(q, "mac")) for q in truth])
            validation[estimate+"_"+field] = dict(mae=float(delta.mean()), maximum=float(delta.max()))
        validation[estimate+"_sign"] = sum(int(float(q["delta_L_"+estimate])*float(q["delta_L_mac"]) > 0)
                                              for q in truth)
    return validation


def audit():
    matrix = rows("solves")
    truth = rows("transfer")
    fine = rows("transfer40")
    results = dict(solves=int(sum(int(q["solves"]) for q in matrix)),
                   blocks=int(sum(int(q["new_blocks"]) for q in matrix)),
                   max_residual=max(float(q["residuals"]) for q in matrix),
                   max_flux=max(float(q["flux"]) for q in matrix),
                   max_reciprocity=max(float(q["symmetry"]) for q in matrix),
                   clipped=sum(int(q["clipped"]) for q in matrix),
                   sealed_total=sum(int(q["sealed"]) for q in matrix))
    return dict(catalog_identity=identity(), meshes=MESHES, controls="open affine pressure, two axes",
                representation="Track A lateral viscosity, common depth plus uniform bypass",
                geometry=GEOMETRY, scenarios=SCENARIOS, mild=MILD, stress=STRESS,
                computation=results, held_out=errors(truth), held_out40=errors(fine),
                joint30=errors(rows("joint30")), joint40=errors(rows("joint40")),
                contact30=errors(rows("contact30")), contact40=errors(rows("contact40")))


def main():
    out, scenarios = compare()
    write_table(DATA / "tol_envelope.csv", out)
    write_table(DATA / "tol_scenarios.csv", scenarios)
    write_table(DATA / "tol_decision.csv", decisions())
    write_table(DATA / "tol_interaction.csv", interactions())
    proof = audit()
    proof["full_mac"] = {
        "meshes": MESHES, "systems_including_background": 190, "rhs": 380,
        "states": ["nominal", "minus5", "plus5", "mix_minus_1560_80", "mix_minus_1560_0"],
        "fixed_lid": "Use the nominal full-depth channel field, eliminate the uniform bypass analytically",
        "selection": "Use direct controls where available and nominal-anchored R6 otherwise"
    }
    proof["data_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sorted(DATA.glob("tol_*")) if p.suffix in (".csv", ".npz")}
    proof["analysis_sha256"] = {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                                for p in sorted(Path(__file__).parent.glob("tol_*.py"))}
    (DATA / "tol_study.json").write_text(json.dumps(proof, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(proof["computation"], proof["held_out"])


if __name__ == "__main__":
    main()
