"""Assemble 57 matched observations per arm and mesh, with continuous gap checks."""
import argparse
from pathlib import Path
import numpy as np
from . import fab_panel as fp
from . import fab_replay as fr
from .balance_replay import CROSS
from .balance_analysis import ALL, ALIAS
from .balance_continuous import Branch, enclose, compact
from .balance_model import function, STATES
from .reserve_model import ORDER, MESHES, folder, DATA, read
from .floor_model import constants, names
from .reserve_fields import CHANNELS, CHECKS, background, field
from .reserve_model import EXTRA, MIX, LAYERS
from .reserve_replay import layouts
from .floor_gain import verify_gain


from .floor_panel import raw, process, backgrounds


def read_mac(root, d, tag, m, group, key):
    if fp.geometry_id(*group) != key:
        raise ValueError("Layout key")
    return {s: field(root, d, tag, group, m, s) for s in (*CHANNELS, *CHECKS)}


def response(base, dest=DATA, devices=ORDER):
    refs = backgrounds(base, devices)
    qa = {(r["device"], r["variant"], r["geometry"]): r for r in read(dest/"reserve_shortlist_qa.csv")}
    frozen = {(r["device"], r["arm"], int(r["mesh"]), r["key"], r["scenario"]): r
              for r in read(dest/"reserve_direct.csv")}
    panel, logs, compacted, curves, proof = [], [], {}, [], []
    with np.load(dest/"reserve_observations.npz", allow_pickle=False) as f:
        goals = {d: f[d+"__goal"] for d in devices}
    for d in devices:
        control = {(m, s): background(base.parent, d, m, s) for m in MESHES for s in (*CHANNELS, *CHECKS)}
        group = layouts(base, d)
        r6, log = raw(base, d, group)
        logs.extend(log)
        core, _, ext = fp.masks(fp.geometry, d)
        goal = goals[d]
        caps = dict(zip(names(d), constants(d, "full")[0], strict=True))
        for (_, a), pair in group.items():
            key = fp.geometry_id(*pair)
            for m in MESHES:
                arm, tag = a.split("_")
                mac = read_mac(folder(base, arm), d, tag, m, pair, key)
                bg = control[m, "nominal"]
                branches = {}
                for wall in ("nominal", "plus5"):
                    code = f"{d}_{a}_{m}_{wall}"
                    coef = compacted[code] = compact(mac[wall], control[m, wall], d)
                    branch = branches[wall] = Branch(coef, d, goal)
                    cap = caps[f"F6_{m}"]
                    result = enclose(branch, cap)
                    curves.append(dict(device=d, arm=a, mesh=m, wall=wall, code=code, key=key, **result))
                    if d.endswith("conc"):
                        proof.append(dict(device=d, arm=a, mesh=m, wall=wall, code=code, key=key,
                                          **verify_gain(coef)))
                for s in ALL:
                    family, src, h, g, scale = process(s)
                    if scale != 1.:
                        raise ValueError("Unexpected scale")
                    plane = (s if s in mac else "nominal" if s.startswith("short") else
                             "mix_minus_1560_80" if s == ALIAS else "plus5" if s in CROSS else
                             MIX if s == "mix_plus_1560_80" else "")
                    geom = src if src in fr.SPATIAL else fp.ALL_STATES[src][0]
                    z = qa[d, a, geom]
                    if z["layout_sha256"] != key or int(z["strict_ok"]) != 1:
                        raise ValueError("Unverified geometry")

                    def assess(u, b):
                        U, B = (fp.couple(x, (h+g)/800., g/800.) for x in (u, b))
                        return fp.metrics(U, B, 2*bg, core, ext, goal)

                    pred = assess(mac["nominal"]+(r6[a, m, src]-r6[a, m, "nominal"]),
                                  bg+(refs[m, src, d]-refs[m, "nominal", d]))
                    if plane:
                        x = fp.SCENARIOS[plane]
                        if x[1] != src or h+g != sum(x[2:4]):
                            raise ValueError("Wrong fixed-depth channel")
                        if s in fp.DIRECT:
                            fp._mobility_drop(mac[plane], r6[a, m, src])
                        actual = assess(mac[plane], control[m, plane])
                    else:
                        actual = pred
                    F = function(d, actual["E"], actual["angle_deg"], actual["gain"])
                    if s in (*STATES, *EXTRA):
                        hit = frozen[d, arm, m, key, s]
                        if any(abs(actual[k]-float(hit[k])) > 1.e-10 for k in fp.MODEL_DATA):
                            raise ValueError("Direct measurements changed after selection")
                    if plane in branches:
                        u, v, _ = branches[plane].point((g/160.)**3)
                        if not max(abs(actual["L"]-u), abs(F-v)) < 1.e-10:
                            raise ArithmeticError("Gap compression inconsistent")
                    method = "MAC" if s in mac else "gap_from_MAC" if plane else "prediction"
                    r = dict(device=d, variant=a, key=key, mesh=m, scenario=s, group=family,
                             geometry=geom, height_um=h, gap_um=g, method=method, plane=plane, F=F,
                             width_um=float(z["h_min_um"]), clearance_um=float(z["g_min_um"]),
                             b=.5*np.hypot(actual["Cxx"]-actual["Cyy"], actual["Cxy"]+actual["Cyx"]),
                             **{k: actual[k] for k in (*fp.MODEL_DATA, "Cxx", "Cxy", "Cyx", "Cyy")},
                             **{"estimate_"+k: pred[k] for k in fp.MODEL_DATA})
                    if ((method != "prediction") != (s in LAYERS["plus17"]) or
                            not np.isfinite([r[k] for k in (*fp.MODEL_DATA, "F")]).all()):
                        raise ValueError("Panel data or support error")
                    panel.append(r)
        print("verified", d, flush=True)
    for name, rows in (("panel", panel), ("replay", logs), ("continuous", curves), ("monotone", proof)):
        if rows:
            fp.write_table(dest/f"reserve_{name}.csv", rows)
    np.savez_compressed(dest/"reserve_continuous.npz", **compacted)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--out", type=Path, default=DATA)
    p.add_argument("--devices", nargs="+", choices=ORDER, default=ORDER)
    args = p.parse_args()
    if list(args.devices) != list(ORDER) and args.out.resolve() == DATA.resolve():
        p.error("Partial results require a scratch directory")
    response(args.base.resolve(), args.out, args.devices)
