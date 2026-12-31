"""Offline replay of the historical M50/M60 nominal 2.5D gate and fixed-lid closures."""
import argparse
import csv
import hashlib
import io
import json
import math

import numpy as np
from reproduction import geometry
from . import conc_reversal as rev, gap_bound as gb
from .cad_layout import _checked_json
from .cad_reconfirm import one, require
from .conc_inputs import DATA, KEYS, DEVICES
from .conc_ledger import digest
from .conc_study import closure, scenario
from .neighbor_fields import masks

STORE = DATA/"gap2"/"gate_sources.npz"
PANEL = DATA/"conc3d"/"reversal_panel.csv"
PANEL_SHA = "9b22dd8bafd0744f111e59a588efed502f87ec84cc132820ff7184fb18288d17"
LEDGER_SHA = "c0a779434a0d1cf09cc65df26693545649b86ae0ac930223e1d09d67a21fa72f"
NAMES = {"circ_conc": "lead", "comp_conc": "best"}
CONTRAST = ("G", "F", "E", "J", "L", "b", "D", "worst_amplitude", "dP_Pa")


def _spec():
    # The two ledger rows for the background at each mesh point to one identical array.
    for d in DEVICES:
        for m in rev.FINE:
            yield d, m, "bg", "background", f"bg_M{m}", "extra", f"circ_conc__nominal__background__{m}"
            mode, name = ("extra", "nominal__lead") if d == "circ_conc" else ("nominal", "best")
            yield d, m, "cad", NAMES[d], f"{d}_cad_M{m}", mode, f"{d}__{name}__{m}"
            yield d, m, "fab", "fab", f"{d}_fab_M{m}", "fab", f"{d}__fab__{m}"


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _sources(arrays):
    expected = {item[4] for item in _spec()} | {"ledger"}
    require(set(arrays) == expected, "gate field inventory")
    raw = str(arrays["ledger"])
    require(_sha(raw.encode()) == LEDGER_SHA, "archived gate ledger")
    costs = json.loads(raw)
    bank = {}
    for d, m, v, tag, k, *_ in _spec():
        cost = one(costs, device=d, mesh=m, variant=tag, source="nominal")
        x = arrays[k]
        key = KEYS["uniform", "bg"] if v == "bg" else KEYS[d, v]
        require(x.dtype == np.float64, k)
        rev.check_field(x, cost, key)
        bank[d, m, v] = x, cost
    return bank


def rebuild(write=False):
    """Only this optional audit needs the historical Git commit or its large field sets."""
    ids = rev.identities()
    require(all(ids[d, "cad"] == (NAMES[d], KEYS[d, "cad"]) for d in DEVICES), "gate CAD")
    costs = [r for r in rev.records("restore_costs") if r["device"] in DEVICES
             and r["source"] == "nominal" and int(r["mesh"]) in rev.FINE
             and r["variant"] in ("background", NAMES[r["device"]], "fab")]
    arrays = {"ledger": json.dumps(costs, sort_keys=True, separators=(",", ":"))}
    for mode, name in (("extra", "stop_extra_fields"), ("nominal", "restore_nominal_fields"),
                       ("fab", "restore_fab_fields")):
        with rev.arrays(name) as f:
            for *_, k, source, key in _spec():
                if mode == source:
                    arrays[k] = f[key]
    _replay(arrays, {})
    if write:
        STORE.parent.mkdir(exist_ok=True)
        np.savez_compressed(STORE, **arrays)
    with np.load(STORE, allow_pickle=False) as f:
        require(sorted(f.files) == sorted(arrays), "gate archive inventory")
        for k, x in arrays.items():
            np.testing.assert_array_equal(x, f[k])


def _pair(a, b, A, B, blank):
    d, s = a["device"], a["gap_um"]
    delta = {"delta_"+k: a[k]-b[k] for k in CONTRAST}
    sep = delta["delta_G"]
    mid = .5*(a["signed"]+b["signed"])
    gap = delta["delta_F"]
    rev.close(gap*(a["F"]+b["F"]), 2*sep*mid)
    # Sharp distances to the two lines e_a=e_b and e_a=-e_b.
    common = -mid if sep else 0.
    single = math.copysign(b["F"], a["signed"])-a["signed"]
    radius = min(abs(mid), abs(sep)/2)
    rev.close(abs(single), abs(gap))
    rev.close(radius, abs(gap)/2)
    rev.close(abs(a["signed"]+common), abs(b["signed"]+common))
    rev.close(abs(a["signed"]+single), b["F"])
    # Check the rounded integrated core matrices with outward arithmetic.
    binary = gb.paired(A, B, blank, 0, 0, 0, gb.target(d), proved=True)["delta_F"]
    require(binary.status == "certified" and binary.lo-1e-12 <= gap <= binary.hi+1e-12,
            "inconsistent gate contrast")
    verdict = ""
    if s == 0 and b["variant"] == "fab":
        if binary.hi <= 0:
            verdict = True
        elif binary.lo > 0:
            verdict = False
    return dict(device=d, mesh=a["mesh"], scenario=a["scenario"], gap_um=s,
                variant=a["variant"], tag=a["tag"], key=a["key"],
                reference=b["variant"], reference_key=b["key"], **delta,
                midpoint_error=mid, common_shift_tie=common, single_shift_tie=single,
                radius_tie=radius, binary_delta_F_lo=binary.lo, binary_delta_F_hi=binary.hi,
                nominal_pass=verdict)


def _checked_candidate(d, m, item, identities):
    tag, key, x = item
    require(isinstance(tag, str) and tag and tag not in ("bg", "fab", "cad")
            and isinstance(key, str) and len(key) == 64 and all(c in "0123456789abcdef" for c in key)
            and key not in KEYS.values() and identities.setdefault(d, (tag, key)) == (tag, key),
            (d, m, "candidate identity"))
    require(isinstance(x, np.ndarray) and x.shape == (50, 50, 2, 2) and x.dtype == np.float64
            and np.isfinite(x).all(), (d, m, "candidate Z0 field"))
    k = x.mean((0, 1))
    require(np.linalg.norm(k-k.T) < 1e-9 and 0 < np.linalg.eigvalsh(k)[0]
            and np.linalg.eigvalsh(k)[1] < 1/3, (d, m, "candidate mobility"))
    return tag, key, x


def _summary(pairs):
    for d in DEVICES:
        for v in ("cad", "new"):
            selected = {r["mesh"]: r for r in pairs if r["device"] == d and not r["gap_um"]
                        and r["variant"] == v and r["reference"] == "fab"}
            if not selected:
                continue
            first = next(iter(selected.values()))
            q = dict(device=d, variant=v, tag=first["tag"], key=first["key"])
            for m in rev.FINE:
                for col in ("nominal_pass", "delta_F", "common_shift_tie", "single_shift_tie", "radius_tie"):
                    q[f"M{m}_{col}"] = selected.get(m, {}).get(col, "")
            passes = [q[f"M{m}_nominal_pass"] for m in rev.FINE]
            yield dict(q, complete=len(selected) == len(rev.FINE),
                       pass_both="" if "" in passes else all(passes))


def _replay(arrays, fields):
    require(set(fields) <= {(d, m) for d in DEVICES for m in rev.FINE}, "extra candidate state")
    bank = _sources(arrays)
    raw = PANEL.read_bytes().replace(b"\r\n", b"\n")
    require(_sha(raw) == PANEL_SHA, "reversal_panel.csv")
    panel = list(csv.DictReader(io.StringIO(raw.decode())))
    record = _checked_json("cad_reconfirm.json")["devices"]
    points, pairs, identities = [], [], {}
    for d in DEVICES:
        core = masks(geometry, d)[0]
        for m in rev.FINE:
            bg, blank_cost = bank[d, m, "bg"]
            cases = {}
            for v in ("cad", "fab"):
                x, cost = bank[d, m, v]
                require(cost["map_sha256"] == blank_cost["map_sha256"], (d, m, v))
                cases[v] = cost["variant"], cost["key"], x
            if (d, m) in fields:
                cases["new"] = _checked_candidate(d, m, fields[d, m], identities)
            nominal = {}
            for g in rev.GAPS:
                blank = rev.fixed_lid(bg, g)
                np.testing.assert_allclose(blank, closure(bg, 2., g/800.), atol=2e-15, rtol=1e-12)
                rows, matrices = {}, {}
                for v, (tag, key, x) in cases.items():
                    u = rev.fixed_lid(x, g)
                    np.testing.assert_allclose(u, closure(x, 2., g/800.), atol=2e-15, rtol=1e-12)
                    matrices[v] = u[core].mean(0)
                    q = rev.measure(u, blank, d)
                    q["signed"] = q["gain"]-rev.GOALS[d]
                    q["F"] = abs(q["signed"])
                    if v != "new":
                        r = one(panel, device=d, mesh=m, gap_um=g, variant=v)
                        require(r["key"] == key and r["source"] == "fields"
                                and r["scenario"] == scenario(1600, g) and int(r["height_um"]) == 1600-g
                                and r["field_sha256"] == digest(x) and r["bg_sha256"] == digest(bg),
                                (d, m, g, v))
                        rev.close(r["residual"], bank[d, m, v][1]["residual"])
                        rev.close(r["bg_residual"], blank_cost["residual"])
                        for k, value in q.items():
                            rev.close(r[k], value)
                        if not g:
                            rev.close(record[d][f"M{m}"]["F" if v == "cad" else "fab_F"], q["F"])
                    gain = q.pop("gain")
                    if not g:
                        nominal[v] = gain
                    row = dict(device=d, mesh=m, level=0, variant=v, tag=tag, key=key,
                               scenario=scenario(1600, g), depth_um=1600, height_um=1600-g, gap_um=g,
                               goal=rev.GOALS[d], G=gain, D=nominal[v]-gain, **q,
                               field_sha256=digest(x), bg_sha256=digest(bg))
                    points.append(row)
                    rows[v] = row
                for v, ref in (("cad", "fab"), ("new", "fab"), ("new", "cad")):
                    if v in rows:
                        pairs.append(_pair(rows[v], rows[ref], matrices[v], matrices[ref], blank[core].mean(0)))
    return dict(gate_points=points, gate_pairs=pairs, gate_summary=list(_summary(pairs)))


def tables(fields):
    """fields[(device,M)] = (tag, key, raw Z0 field), after external driver and key checks."""
    with np.load(STORE, allow_pickle=False) as f:
        require(len(f.files) == len(set(f.files)), "duplicate gate sources")
        return _replay({k: f[k] for k in f.files}, fields)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    opt = parser.add_mutually_exclusive_group()
    opt.add_argument("--rebuild", action="store_true", help="write the Git-backed offline controls")
    opt.add_argument("--archive-check", action="store_true", help="compare offline controls to Git")
    args = parser.parse_args()
    if args.rebuild or args.archive_check:
        rebuild(args.rebuild)
    for summary in tables({})["gate_summary"]:
        print(summary)
