"""Concentrator experiment. Verify all admitted fields before deriving tables."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
import numpy as np
from reproduction import geometry
from .conc_batch import CASES, label
from .conc_inputs import DATA, KEYS, case
from .conc_reversal import GOALS, measure, drift
from .neighbor_fields import masks, geometry_id
from .conc_convergence import tables as convergence


DEST = DATA / "conc3d"


def need(ok, message):
    if not ok:
        raise ValueError(message)


def closure(u, t, b):
    """Independent algebra using the shift relative to the open slab."""
    K = u.mean((0, 1))
    eye = np.eye(2)
    q = 12/t**2
    alpha = (b/t)**3
    need(0 <= b < t and np.linalg.eigvalsh(K)[1]*q <= 1+1e-9, "Invalid plate mobility")
    if not b:
        return t*u
    P = np.linalg.solve(eye-alpha*q*K, (1-alpha)*eye)
    base = t**3/12*eye
    return base+(t*u-base)@P


def scenario(t, g):
    if t == 1600:
        return "nominal" if not g else f"short{g}"
    need(t == 1600+g, "Wrong pillar height in lifted configuration")
    return f"raised{g}"


def tensors(name, a):
    return {name+k: val for k, val in zip(("xx", "xy", "yx", "yy"), a.ravel(), strict=True)}


def point(d, v, m, z, t, g, u, bg):
    core = masks(geometry, d)[0]
    K, Kb = [x.mean((0, 1)) for x in (u, bg)]
    obs = measure(u, bg, d)
    err = obs["gain"]-GOALS[d]
    return dict(device=d, variant=v, key=KEYS[d, v], mesh=m, level=z,
                scenario=scenario(t, g), depth_um=t, height_um=t-g, gap_um=g,
                signed=err, F=abs(err), goal=GOALS[d], **obs,
                **tensors("A", u[core].mean(0)), **tensors("B", bg[core].mean(0)),
                **tensors("K", K), **tensors("Kbg", Kb))


def field(bank, d, v, m, z, t, g):
    if z:
        return bank[label(d, v, m, t, g, z)]
    return closure(bank[label(d, v, m, t, 0, 0)], t/800, g/800)


def observations(bank, jobs, partial=False):
    result, pairs, checks = [], [], []
    settings = list(dict.fromkeys((m, l, t, g) for _, _, m, t, g, z in jobs if z for l in (0, z)))
    for m, z, t, g in settings:
        try:
            values = {(d, v): field(bank, d, v, m, z, t, g) for d, v in CASES}
        except KeyError:
            if partial:
                continue
            raise
        bg = values["uniform", "bg"]
        for d in GOALS:
            cad, fab = [point(d, v, m, z, t, g, values[d, v], bg) for v in ("cad", "fab")]
            result.extend([cad, fab])
            delta = cad["gain"]-fab["gain"]
            mid = (cad["signed"]+fab["signed"])/2
            diff = cad["F"]-fab["F"]
            need(abs(diff*(cad["F"]+fab["F"])-2*delta*mid) < 5e-14, "Pair identity")
            pairs.append(dict(device=d, mesh=m, level=z, scenario=cad["scenario"],
                              gain_cad=cad["gain"], gain_fab=fab["gain"], separation=delta,
                              midpoint=mid, rank_radius=abs(diff)/2,
                              **{"delta_"+k: cad[k]-fab[k] for k in
                                 ["F", "L", "J", "b", "E", "dP_Pa", "worst_amplitude"]}))
        if z:
            for (d, v), a in values.items():
                for test, args in (("nominal", (1600, 0, z)), ("vertical", (t, g, z-1))):
                    if test == "nominal" and not g or test == "vertical" and z == 1:
                        continue
                    k = label(d, v, m, *args)
                    if k not in bank and partial:
                        continue
                    inc = (a-bank[k]).mean((0, 1))
                    lo, hi = np.linalg.eigvalsh(.5*(inc+inc.T))
                    if test == "vertical" or t == 1600:
                        need(lo >= -1e-10, f"Nested mobility violation {k}")
                    checks.append(dict(device=d, variant=v, mesh=m, level=z,
                                       scenario=scenario(t, g), check=test, eig_lo=lo, eig_hi=hi))
    return result, pairs, checks


def effects(points, bank, partial=False):
    """Split response error, signed bias, changes of the numerator and denominator."""
    out = []
    index = {(p["device"], p["variant"], p["mesh"], p["level"], p["scenario"]): p
             for p in points}
    for a in points:
        d, v, m, z, s = (a[k] for k in ("device", "variant", "mesh", "level", "scenario"))
        if z == 0:
            continue
        try:
            b = index[d, v, m, 0, s]
            u = index[d, v, m, z, "nominal"]
            w = index[d, v, m, 0, "nominal"]
        except KeyError:
            if partial:
                continue
            raise
        t, g = a["depth_um"], a["gap_um"]
        diff = dict(device=d, variant=v, mesh=m, level=z, scenario=s, gap_um=g)
        for k in ("gain", "F", "E", "J", "b", "L", "dP_Pa"):
            diff[k+"_3d"] = a[k]
            diff[k+"_25d"] = b[k]
            diff[k+"_bias"] = a[k]-b[k]
            diff[k+"_change_3d"] = a[k]-u[k]
            diff[k+"_change_25d"] = b[k]-w[k]
            diff[k+"_change_diff"] = (a[k]-u[k])-(b[k]-w[k])
        diff["log_core"] = np.log(a["core_root"]/u["core_root"])
        diff["log_bg"] = np.log(a["background_root"]/u["background_root"])
        diff["log_gain"] = np.log(a["gain"]/u["gain"])
        need(abs(diff["log_core"]-diff["log_bg"]-diff["log_gain"]) < 1.e-12, "Gain identity")
        diff["anchor_gain"] = diff["anchor_residual"] = diff["base_effect"] = ""
        if t == 1600:
            def anchor(dev, variant):
                return closure(field(bank, dev, variant, m, z, t, 0)/(t/800), t/800, g/800)
            ref = measure(anchor(d, v), anchor("uniform", "bg"), d)["gain"]
            diff.update(anchor_gain=ref, anchor_residual=a["gain"]-ref, base_effect=ref-b["gain"])
        out.append(diff)
    return out


def gap_margins(pairs):
    """Separate absolute performance under a gap from additional sensitivity."""
    nominal = {(q["device"], q["mesh"], q["level"]): q for q in pairs
               if q["scenario"] == "nominal"}
    out = []
    for a in pairs:
        if a["scenario"] == "nominal":
            continue
        d, m, z = a["device"], a["mesh"], a["level"]
        ref = nominal[d, m, z]
        dc, df = (ref["gain_"+v]-a["gain_"+v] for v in ("cad", "fab"))
        excess = dc-df
        need(abs(a["separation"]-ref["separation"]+excess) < 1e-12, "Loss decomposition")
        below = all(q["gain_"+v] <= GOALS[d] for q in (ref, a) for v in ("cad", "fab"))
        if below:
            need(abs(a["delta_F"]-ref["delta_F"]-excess) < 1e-12, "F decomposition")
        out.append(dict(device=d, mesh=m, level=z, scenario=a["scenario"],
                        drop_cad=dc, drop_fab=df, excess_loss=excess,
                        margin_nominal=-ref["delta_F"], margin_gap=-a["delta_F"],
                        below_target=int(below),
                        fraction_spent=excess/(-ref["delta_F"]) if below and ref["delta_F"] < 0 else ""))
    return out


def mechanism(pairs):
    """A model-specific sensitivity check, never a high-resolution 3D field."""
    fine = read_csv("reversal_rank")
    out = []
    for d in GOALS:
        for s in ("nominal", "short160"):
            subset = {(p["mesh"], p["level"]): p for p in pairs
                      if p["device"] == d and p["scenario"] == s}
            high, = [p for p in fine if p["device"] == d and int(p["mesh"]) == 60
                     and int(p["gap_um"]) == (0 if s == "nominal" else 160)]
            for (m, z), a in sorted(subset.items()):
                if z == 0:
                    continue
                b = subset[m, 0]
                bias = a["midpoint"]-b["midpoint"]
                split = a["separation"]-b["separation"]
                # Translate the *two* coordinates of the fine 2.5D pair by the
                # measured coarse model error. This is conditional on transfer.
                mm = float(high["midpoint_error"])+bias
                dd = float(high["separation"])+split
                delta = abs(mm+dd/2)-abs(mm-dd/2)
                out.append(dict(device=d, scenario=s, mesh=m, level=z, bias_mid=bias,
                                bias_split=split, mid_3d=a["midpoint"], mid_25d=b["midpoint"],
                                delta_F_3d=a["delta_F"], delta_F_25d=b["delta_F"],
                                M60_mid_25d=high["midpoint_error"], conditional_mid=mm,
                                conditional_split=dd, conditional_delta_F=delta,
                                conditional_radius=abs(delta)/2))
    return out


def attribution(points, bank):
    """Exact changes in gain by source and spatial support on the locked core."""
    out = []
    previous = {}
    for p in sorted(points, key=lambda r: r["mesh"]):
        d, v, m, z, t, g = (p[k] for k in
                            ("device", "variant", "mesh", "level", "depth_um", "gap_um"))
        now = (m, z, t, g)
        core = masks(geometry, d)[0]
        references = {}
        key = d, v, z, t, g
        if key in previous:
            references["horizontal"] = previous[key]
        previous[key] = now
        if z:
            references["model"] = (m, 0, t, g)
        if g:
            references["assembly"] = (m, z, 1600, 0)
        for source, ref in references.items():
            a = drift(field(bank, d, v, *ref), field(bank, d, v, *now),
                      field(bank, "uniform", "bg", *ref), field(bank, "uniform", "bg", *now),
                      core)
            out.append(dict(device=d, variant=v, mesh=m, level=z, scenario=p["scenario"],
                            source=source, mesh0=ref[0], level0=ref[1],
                            scenario0=scenario(*ref[2:]), **a))
    return out


def layers(bank, ledger):
    """Depth budgets for matched drivings. The upper region includes open channels."""
    out = []
    for a in ledger:
        m, z, g, t = (int(a[k]) for k in ("mesh", "level", "gap_um", "depth_um"))
        if not z or not g:
            continue
        d, v = a["device"], a["variant"]
        base = field(bank, d, v, m, z, 1600, 0).mean((0, 1))
        current = field(bank, d, v, m, z, t, g).mean((0, 1))
        for i, axis in enumerate("xy"):
            k0, k1 = base[i, i], current[i, i]
            upper, tip = (float(a[s+"_"+axis]) for s in ("upper", "over_tip"))
            out.append(dict(device=d, variant=v, mesh=m, level=z, scenario=scenario(t, g),
                            axis=axis, K0=k0, K1=k1, upper=upper, over_tip=tip,
                            upper_share=upper/k1, tip_in_upper=tip/upper,
                            lower_change=(k1-upper-k0)/k0, channel_term=(upper-tip)/k0,
                            tip_term=tip/k0, net_change=(k1-k0)/k0,
                            vertical_energy=float(a["vertical_energy_"+axis]),
                            vertical_rms=float(a["vertical_rms_"+axis])))
    return out


def read_csv(name):
    with (DEST/(name+".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def table_text(rows):
    buf = io.StringIO()
    header = tuple(rows[0])
    writer = csv.DictWriter(buf, fieldnames=header, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        need(set(header) == set(row), "Ragged table")
        writer.writerow(row)
    return buf.getvalue()


def compare(old, new, name):
    need(len(old) == len(new), name+" row count")
    for i, (u, v) in enumerate(zip(old, new, strict=True)):
        need(set(u) == set(v), name+" columns")
        for key, x in v.items():
            if isinstance(x, (float, np.floating)):
                ok = np.isclose(float(u[key]), x, rtol=2e-7, atol=2e-11)
            else:
                ok = str(x) == u[key]
            need(ok, (name, i, key, u[key], x))


def transfer_test(points):
    """One-step bias transfer on the common Z1 ladder. No fine 3-D target is used."""
    out = []
    lookup = {(p["device"], p["variant"], p["scenario"], p["mesh"], p["level"]): p
              for p in points}
    for d in GOALS:
        for s in ("nominal", "short160", "raised160"):
            meshes = sorted({m for x, v, y, m, z in lookup if x == d and y == s and z == 1})
            for lo, hi in zip(meshes, meshes[1:]):
                pair = dict(device=d, scenario=s, coarse=lo, fine=hi)
                split = []
                for v in ("cad", "fab"):
                    def gain(m, z):
                        return lookup[d, v, s, m, z]["gain"]
                    bias = gain(lo, 1)-gain(lo, 0)
                    base = gain(hi, 0)
                    estimate = base+bias
                    y = gain(hi, 1)
                    err = estimate-y
                    pair.update({v+"_"+k: val for k, val in dict(
                        bias=bias, raw=base, estimate=estimate, truth=y, raw_error=base-y,
                        error=err, improvement=abs(base-y)-abs(err)).items()})
                    split.append(err)
                pair["error_mid"] = sum(split)/2
                pair["error_split"] = split[0]-split[1]
                for q in ("raw", "estimate", "truth"):
                    pair["delta_F_"+q] = (abs(pair["cad_"+q]-GOALS[d]) -
                                         abs(pair["fab_"+q]-GOALS[d]))
                pair["worst_error"] = max(map(abs, split))
                pair["rank_slack"] = abs(pair["delta_F_estimate"])/2-pair["worst_error"]
                pair["rank_agreement"] = int(pair["delta_F_truth"]*pair["delta_F_estimate"] > 0)
                out.append(pair)
    return out


def paths(points):
    """Same gap, two assembly paths; changes are always relative to the same nominal field."""
    lookup = {(p["device"], p["variant"], p["scenario"], p["mesh"], p["level"]): p
              for p in points}
    out = []
    for (d, v, s, m, z), p in lookup.items():
        if not s.startswith("short"):
            continue
        g = p["gap_um"]
        a = lookup[d, v, "nominal", m, z]
        b = lookup[d, v, f"raised{g}", m, z]
        row = dict(device=d, variant=v, mesh=m, level=z, gap_um=g)
        for metric in ("gain", "F", "L", "E", "J", "b", "dP_Pa", "Kxx"):
            dx = p[metric]-a[metric]
            dy = b[metric]-a[metric]
            row[metric+"_short"] = dx
            row[metric+"_raised"] = dy
            row[metric+"_plate"] = dy-dx
        for name in ("short", "raised"):
            r = row["gain_"+name]
            row["p_"+name] = ""
            if g == 160 and (d, v, name+"80", m, z) in lookup:
                small = lookup[d, v, name+"80", m, z]["gain"] - a["gain"]
                if r*small > 0:
                    row["p_"+name] = np.log2(r/small)
        out.append(row)
    return out


def decisions(points):
    """Do not pool numerical grids into a manufacturing distribution.

    Only use complete nominal/short/raised triples. Intervals concern a
    hypothetical common additive gain change, not a geometric feasibility test.
    """
    out = []
    lookup = {(p["device"], p["variant"], p["scenario"], p["mesh"], p["level"]): p
              for p in points}
    high = read_csv("reversal_panel")
    for d, v, s, m, z in lookup:
        if v != "cad" or not s.startswith("short"):
            continue
        g = s.removeprefix("short")
        scenarios = ("nominal", s, "raised"+g)
        cad, fab = [[lookup[d, x, a, m, z] for a in scenarios] for x in ("cad", "fab")]
        row = dict(device=d, mesh=m, level=z, gap_um=g)
        for k in ("F", "E", "J", "L", "b", "dP_Pa", "worst_amplitude"):
            row[k+"_cad_max"] = max(p[k] for p in cad)
            row[k+"_fab_max"] = max(p[k] for p in fab)
            row[k+"_excess"] = max(p[k]-q[k] for p, q in zip(cad, fab, strict=True))
        row["worst_F_state"] = max(cad, key=lambda x: x["F"])["scenario"]
        row["worst_L_state"] = max(cad, key=lambda x: x["L"])["scenario"]
        row["min_gain_cad"] = min(p["gain"] for p in cad)
        row["min_gain_fab"] = min(p["gain"] for p in fab)
        if z:
            hf = {q["variant"]: q for q in high
                  if q["device"] == d and q["mesh"] == "60" and q["scenario"] == "nominal"}
            e, cap = float(hf["cad"]["signed"]), float(hf["fab"]["F"])
            lo, hi = -cap-e, cap-e
            row.update(m60_shift_min=lo, m60_shift_max=hi,
                       protect_min=max(-p["F"]-p["signed"] for p in cad[1:]),
                       protect_max=min(p["F"]-p["signed"] for p in cad[1:]))
            row["uniform_feasible"] = int(max(lo, row["protect_min"]) <= min(hi, row["protect_max"]))
            row["min_differential"] = max(0., row["protect_min"]-hi, lo-row["protect_max"])
        else:
            row.update(m60_shift_min="", m60_shift_max="", protect_min="", protect_max="",
                       uniform_feasible="", min_differential="")
        out.append(row)
    return out


def derive(bank, jobs, ledger):
    points, pairs, checks = observations(bank, jobs)
    return dict(points=points, pairs=pairs, mobility_checks=checks, paths=paths(points),
                attribution=attribution(points, bank), layers=layers(bank, ledger),
                gap_margins=gap_margins(pairs),
                transfer_test=transfer_test(points), decision=decisions(points),
                effects=effects(points, bank), model_transfer=mechanism(pairs), **convergence(points))


def verify_sources():
    from .conc_ledger import EARLY, RUNNER
    driver = Path(__file__).with_name("conc_solve.py").read_text(encoding="utf8")
    need(hashlib.sha256(driver.encode()).hexdigest() == RUNNER, "Final driver")
    # Rebuild the exact early source by reversing only the independent Z0 change.
    a, b = driver.index("def planar_equilibrated"), driver.index("def solve_one")
    early = (driver[:a]+driver[b:]).replace(
        "        ans = planar_equilibrated(grids, m, 12./(depth/800)**2)",
        '        ans = flow.planar(grids, m, 12./(depth/800)**2)\n'
        '        ans["peak"] = ans.pop("peak_mib")\n        ans.update(refinements=0)')
    need(hashlib.sha256(early.encode()).hexdigest() == EARLY, "Early driver")
    for key, val in KEYS.items():
        need(geometry_id(*case(*key)) == val, "Input array mismatch")


def check_bank(bank, jobs, ledger):
    from .conc_ledger import admit
    need(len(ledger) == len(jobs), "Ledger size")
    keys = set()
    for job, r in zip(jobs, ledger, strict=True):
        k = label(*job)
        q = k+"__p"
        admit(job, r, bank[k], bank.get(q))
        keys.add(k)
        if job[-1]:
            keys.add(q)
    need(set(bank) == keys, "Unexpected array")


def check_publication(jobs, ledger, repeats):
    """An optional full rerun must not relabel archived controls as published fresh runs."""
    from .conc_batch import archived, independent_blank
    for j, row in zip(jobs, ledger, strict=True):
        fresh = not archived(j) or independent_blank(j)
        need((row["origin"] == "fresh") == fresh, "Wrong source for publication: "+label(*j))
    expected = sorted(label(*j) for j in jobs if independent_blank(j))
    need(sorted(q["label"] for q in repeats) == expected, "Published repeat set")
    fresh_hash = {r["label"]: (r["sha256"], r["pressure_sha256"]) for r in ledger}
    for r in repeats:
        need(fresh_hash[r["label"]] == (r["fresh_sha256"], r["fresh_pressure_sha256"]),
             "Repeat hash differs from ledger")


def main(root=None, write=False):
    from .conc_batch import extended, independent_blank
    from .conc_ledger import collect
    verify_sources()
    jobs = list(extended())
    need(len(set(jobs)) == len(jobs), "Duplicated system")
    if write and root is None:
        raise ValueError("Writing requires a complete solver directory")
    if root is not None:
        bank, ledger, repeats = collect(root, jobs)
    else:
        with np.load(DEST/"fields.npz", allow_pickle=False) as f:
            bank = dict(f)
        ledger = read_csv("ledger")
        repeats = read_csv("repeats")
    check_bank(bank, jobs, ledger)
    if write or root is None:
        check_publication(jobs, ledger, repeats)
    blank = {label(*j) for j in jobs if independent_blank(j)}
    need(blank.issubset({x["label"] for x in repeats}), "Missing independent blanks")
    for r in repeats:
        need(0 <= float(r["field_relative"]) < 1.e-8 and
             (r["pressure_relative"] == "" or 0 <= float(r["pressure_relative"]) < 1.e-8),
             "Blank discrepancy")
    results = derive(bank, jobs, ledger)
    if write:
        results.update(ledger=ledger, repeats=repeats)
        np.savez_compressed(DEST/"fields.npz", **bank)
        for name, rows in results.items():
            (DEST/(name+".csv")).write_bytes(table_text(rows).encode())
    else:
        for name, rows in results.items():
            compare(read_csv(name), rows, name)
        if root is not None:
            # Re-solves can differ at the byte level, including solver timings.
            with np.load(DEST/"fields.npz", allow_pickle=False) as f:
                for k, a in bank.items():
                    np.testing.assert_allclose(a, f[k], rtol=1e-7, atol=1e-9, err_msg=k)
    print("Systems", len(jobs), "fresh", sum(r["origin"] == "fresh" for r in ledger))
    print("Verified", {k: len(v) for k, v in results.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    main(args.collect, args.write)
