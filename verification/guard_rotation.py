"""Read nominal MAC endpoints and R6 controls for the rotator. Offline effect tables."""
import argparse
from pathlib import Path

import numpy as np
from .guard_rotation_fields import (ROOT, STAGES, BRIDGE, DEVICE, DATA, MESHES, archived_workflow,
                                    bands, experiments, geometry_id, identity, SAMPLES, sources, changed)
from .joint_cause import direct_fields, read_csv, score, run_path, _hash, BG, write_table
from .joint_select import direct_fields as joint_fields

METHODS = ("R6", "R6_F", "R6_H", "R6_J")
OBS = ("angle_deg", "anisotropy", "b2", "u1", "u2", "v1", "v2", "gain",
       "L", "L2", "E", "E2", "J", "J2", "scale_part", "angle_part", "anisotropy_part", "dP_Pa")


def end_fields(fab, joint, m):
    a, p, f, h, j = sources()
    bg, fields = direct_fields(fab, m, [geometry_id(*q) for q in (a, p, f)])
    direct = {name: field for name, field in zip(STAGES[:2], fields[1:], strict=True)}
    old = {(r["tag"], r["state"]): r for r in read_csv("joint_mac")
           if r["mesh"] == str(m) and r["device"] == DEVICE and r["role"] == "trials"}
    for name, pair, tag in zip(STAGES[2:], (h, j), ("risk", "cap"), strict=True):
        data = joint_fields(joint, DEVICE, tag, pair, m, "nominal")
        u = data["fields"]
        if _hash(u) != old[tag, "nominal"]["field_sha256"]:
            raise ValueError("MAC fields disagree with the archived digests")
        direct[name] = u, float(max(data["residuals"])), int(data["sealed"])
    return bg, direct


def response(u, bg):
    obs = score(u, bg)
    x, y, z, t = (obs["C"+k] for k in ("xx", "xy", "yx", "yy"))
    obs.update(u1=.5*(x+t), u2=.5*(z-y), v1=.5*(x-t), v2=.5*(y+z), b2=obs["anisotropy"]**2)
    return obs


def measures(root=ROOT, fab=Path("output/Fab1"), joint=Path("output/Joint1")):
    layouts, lookup = experiments()
    labels = {geometry_id(*pair): lab for pair, lab in zip(sources()[1:], STAGES, strict=True)}
    masks = {key: {g: next((i for (grp, i), k in lookup.items() if k == key and grp == g), "")
                   for g in ("restore", "first", "bridge", "groups")} for key in layouts}
    rows = []
    for m in MESHES:
        bg, direct = end_fields(fab, joint, m)
        for key, name in labels.items():
            u, res, sealed = direct[name]
            rows.append(dict(mesh=m, method="MAC", stage=name, key=key, **masks[key], residual=res,
                             flux="", reciprocity="", sealed=sealed, seconds="", blocks="",
                             library_seconds="", **response(u, bg)))
        with np.load(run_path(fab.parent/"Tol_v1", m, 6, "nominal"), allow_pickle=False) as t:
            if t["identity"] != identity() or tuple(t["names"][0]) != BG or t["mesh"] != m:
                raise ValueError("Unexpected R6 background")
            ref = t["fields"][0]
        with np.load(root/f"nominal{m}.npz", allow_pickle=False) as t:
            if (t["identity"] != identity() or t["order"] != 6 or t["drag"] != 3.
                    or t["samples"] != SAMPLES or t["mesh"] != m or t["keys"].tolist() != list(layouts)
                    or any(not np.max(t[k]) < 1.e-7 for k in ("residual", "flux", "reciprocity"))
                    or np.any(t["sealed"])):
                raise ValueError("Unexpected R6 observations")
            data = dict(t)
        fields = dict(zip(layouts, data["fields"], strict=True))
        shifts = {method: direct[labels[key]][0]-fields[key]
                  for method, key in zip(METHODS[1:], (lookup["first", 0], lookup["groups", 0],
                                                       lookup["groups", 3]), strict=True)}
        for n, key in enumerate(layouts):
            u = fields[key]
            for method in METHODS:
                raw = method == "R6"
                values = response(u, ref) if raw else response(u+shifts[method], bg)
                rows.append(dict(mesh=m, method=method, stage=labels.get(key, "control"),
                                 key=key, **masks[key], residual=data["residual"][n],
                                 flux=data["flux"][n], reciprocity=data["reciprocity"][n],
                                 sealed=data["sealed"][n], seconds=data["seconds"][n] if raw else "",
                                 blocks=int(data["blocks"]) if raw and n == 0 else "",
                                 library_seconds=float(data["library_seconds"]) if raw and n == 0 else "",
                                 **values))
    return rows


def geometry_rows(root):
    """Diagnose manufacturability separately from the nominal flow solve."""
    from .fab_qa import _scan, GEOMETRY, SPATIAL
    from .fab_generate import Filter
    layouts, _ = experiments()
    _, _, _, h, j = sources()
    inner = bands()["inner"]
    cells = inner & changed(h, j)
    micro = archived_workflow(root.resolve())[0]
    gate = Filter(micro)
    # Deliberately inadmissible mixed states are audited, never sent to R6.
    extra = {}
    for name, base, source in [("old_angle_new_length", h, j), ("new_angle_old_length", j, h)]:
        sid, p = (v.copy() for v in base)
        p[cells, 0] = source[1][cells, 0]
        extra[geometry_id(sid, p)] = (name, (sid, p))
    controls = {**layouts, **{key: val[1] for key, val in extra.items()}}
    checks = _scan(micro, {(DEVICE, key): pair for key, pair in layouts.items()}, GEOMETRY, True)
    rows = []
    for key, (sid, par) in controls.items():
        col = [q for q in checks if q["layout_sha256"] == key]
        if key in layouts and len(col) != len(GEOMETRY)+len(SPATIAL):
            raise ValueError("Missing geometry states")
        extent = max(abs(gate.bounds[gate.register(int(k), p)]).max()
                     for k, p in zip(sid.flat, par.reshape(-1, 9), strict=True))
        rows.append(dict(key=key, role=extra[key][0] if key in extra else "solved",
                         inner_mean_um=800*par[inner, 0].mean(), moved_mean_um=800*par[cells, 0].mean(),
                         extent_um=extent, nom_gap_um=next((q["g_min_um"] for q in col if q["geometry"] == "nominal"), ""),
                         min_width_um=min((q["h_min_um"] for q in col), default=""),
                         min_gap_um=min((q["g_min_um"] for q in col), default=""),
                         states=len(col), passed=sum(q["strict_ok"] for q in col)))
    return rows


def interaction(values, active):
    """Mean finite contrast of a complete binary cube, averaged over complementary bits."""
    n = len(values)
    if n < 2 or n & (n-1) or not 0 < active < n:
        raise ValueError("Expected a power of two and nonempty intervention")
    signs = np.array([(-1)**((~i) & active).bit_count() for i in range(n)])
    return (signs @ values)/(n >> active.bit_count())


def summarize(rows):
    """Keep finite contrasts, path allocations and endpoint validation distinct."""
    results = []
    _, lookup = experiments()
    for m in MESHES:
        for method in ("MAC", *METHODS):
            records = {row["key"]: np.array([float(row[k]) for k in OBS])
                       for row in rows if int(row["mesh"]) == m and row["method"] == method}

            def at(family, mask):
                return records[lookup[family, mask]]

            def put(section, item, difference):
                results.append(dict(mesh=m, method=method, section=section, factor=item,
                                    **dict(zip(OBS, difference, strict=True))))

            put("step", "projection_to_fab", at("restore", 2)-at("restore", 0))
            for section, label in (("first", "fab_to_secondary"), ("groups", "secondary_to_primary")):
                put("step", label, at(section, 3)-at(section, 0))
            if method == "MAC":
                continue
            for j, name in enumerate(STAGES[:3]):
                put("restore", name, at("restore", 2*j+1)-at("restore", 2*j))
            for name, labels in (("first", ("support", "others")), ("groups", ("inner", "remote"))):
                cube = np.array([at(name, j) for j in range(4)])
                cross = interaction(cube, 3)
                put(name, "cross", cross)
                for j, label in enumerate(labels):
                    put(name, label+"_alone", cube[1 << j]-cube[0])
                    put(name, label+"_shapley", interaction(cube, 1 << j))

            cube = np.array([at("bridge", j) for j in range(16)])
            for mask in range(1, 16):
                label = "+".join(k for bit, k in enumerate(BRIDGE) if mask & (1 << bit))
                put("bridge", label, interaction(cube, mask))
            for i in range(2):
                pair = np.mean([cube[4*i:4*i+4], cube[4*i+8:4*i+12]], axis=0)
                put("conditional", "support+angle_"+str(i), interaction(pair, 3))

            # Split the inner-group allocation along both orders of angle/profile
            # replacement, averaging equally over the two remote backgrounds.
            paths = []
            for x in (0, 1):
                for w in (0, 1):
                    z = cube[8*x+w:8*x+8:2]
                    pieces = (z[0]-at("groups", 2*x), interaction(z, 1),
                              interaction(z, 2), at("groups", 2*x+1)-z[3])
                    paths.append((w, np.array(pieces)))
            remote = interaction(np.array([at("groups", j) for j in range(4)]), 2)
            for w in (0, 1):
                inner_terms = np.mean([q for i, q in paths if i == w], axis=0)
                terms = np.vstack((inner_terms, remote))
                np.testing.assert_allclose(terms.sum(axis=0), at("groups", 3)-at("groups", 0),
                                           atol=1.e-12, rtol=0.)
                for label, term in zip(("retract", "angle", "profile", "extend", "remote"),
                                       terms, strict=True):
                    put("path"+str(w), label, term)
    return results


def split_interactions(rows):
    """Separate nonlinear readout from non-additivity of the core matrix."""
    results = []
    for m in MESHES:
        for method in METHODS:
            group = [r for r in rows if int(r["mesh"]) == m and r["method"] == method]
            for family in ("first", "groups", "bridge"):
                cube = {int(r[family]): r for r in group if r[family] != ""}
                for base in range(0, len(cube), 4):
                    part = [cube[base+i] for i in range(4)]
                    u, v = (np.array([complex(float(q[k+"1"]), float(q[k+"2"])) for q in part])
                            for k in ("u", "v"))
                    linear = u[1]+u[2]-u[0]
                    if np.min(np.real(np.r_[u, linear])) <= 0:
                        raise ValueError("Expected a single polar branch")
                    angle = np.angle(u, deg=True)
                    readout = np.angle(linear, deg=True)-angle[1]-angle[2]+angle[0]
                    hydraulic = angle[3]-np.angle(linear, deg=True)
                    a, b = v[1]-v[0], v[2]-v[0]
                    estimate = v[0]+a+b
                    dv = v[3]-estimate
                    projection = 2*(a.conjugate()*b).real
                    excess = 2*(estimate.conjugate()*dv).real+abs(dv)**2
                    results.append(dict(mesh=m, method=method, experiment=family, base=base,
                                        angle_readout_deg=readout, angle_response_deg=hydraulic,
                                        angle_total_deg=readout+hydraulic, b2_readout=projection,
                                        b2_response=excess, b2_total=projection+excess))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--fab", type=Path, default=Path("output/Fab1"))
    p.add_argument("--joint", type=Path, default=Path("output/Joint1"))
    p.add_argument("--out", type=Path, default=DATA)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    metrics = measures(args.root, args.fab, args.joint)
    tables = {"metrics": metrics, "effects": summarize(metrics), "interactions": split_interactions(metrics),
              "geometry": geometry_rows(args.root)}
    for name, table in tables.items():
        write_table(args.out/f"guard_rotation_{name}.csv", table)
        print(name, len(table))
