"""Compress old R6 and MAC fields for the cross-grid mechanism audit, without solving."""

import argparse
from functools import lru_cache
from pathlib import Path
import numpy as np

from reproduction import geometry
from . import fab_replay as fr
from .reserve_analysis import DATA, read, STARTS, VARIANTS, load, frozen, origin, MESHES
from .reserve_fields import field
from .reserve_model import process
from .reserve_critical import BG, fp, location, _hash
from .reserve_stress import ACTIVE
from .reserve_critical import LOCK

CLOAK = "comp_cloak"
ROTOR = "circ_rot"
DEVICES = (CLOAK, ROTOR)
A2, T2 = "adaptive_refine", "tangent_refine"
CAL = ("mix_plus", "minus2_background")
REPEATS = ("mix_minus_1560_0", "mix_minus_1560_80", "mix_minus_1640_0")
EXTRA = ("expand50", "plus2_random3")


def series(d):
    for s in (LOCK[d], *ACTIVE[d], *CAL, *(EXTRA if d == CLOAK else REPEATS)):
        names = ("inc", A2, T2) if s in EXTRA else VARIANTS
        yield s, names


def reference(v):
    if v == "inc":
        return "Coop1"
    return "Bridge1" if v in STARTS else "Reserve1"


@lru_cache(None)
def replay_sha():
    return {
        (q["device"], q["key"], int(q["mesh"]), q["source"]): q["group_checksum"]
        for prefix in ("coop", "bridge", "reserve")
        for q in read(DATA / f"{prefix}_replay.csv")
        if q["device"] in DEVICES
    }


@lru_cache(None)
def direct_sha():
    samples = [
        ("Bridge1_holdout", "bridge_holdout"),
        ("Bridge1_outside", "bridge_outside"),
        ("Reserve1_extra", "reserve_extra"),
        ("Reserve1_critical", "reserve_critical"),
        ("Reserve1_stress", "reserve_stress"),
        ("Reserve1_followup", "reserve_followup"),
    ]
    return {
        (root, q["device"], q["variant"], int(q["mesh"]), q["state"]): q["field_sha256"]
        for root, name in samples
        for q in read(DATA / f"{name}_mac.csv")
    }


def evidence(root, device, state, label, mesh, all_pairs):
    if state in REPEATS or state == "nominal":
        # mix_minus_1640_0 shares the exact same total depth as mix_minus_1560_80.
        wall = "mix_minus_1560_80" if state == "mix_minus_1640_0" else state
        if label == BG:
            return fp.control(root, mesh, wall)
        if wall == REPEATS[0] and label == "inc":
            # The rotor's incumbent belongs to the Coop validation set, outside its training cache.
            from .bridge_fields import old_sha
            from .bridge_model import origin as bridge_origin

            variant = bridge_origin(device, "inc")
            old_arm, old_tag = variant.split("_")
            with np.load(
                location(root / ("Coop1_" + old_arm) / "checks", mesh, wall, (device, old_tag))
            ) as f:
                a = f["fields"]
                if (
                    fp.geometry_id(*all_pairs[device, label]) != f["key"]
                    or _hash(a) != old_sha()[device, variant, mesh, wall]
                ):
                    raise ValueError("Stale control")
                return a
        arm, tag = ("adaptive", label) if label in STARTS else label.split("_")
        return field(root / ("Reserve1_" + arm), device, tag, all_pairs[device, label], mesh, wall)

    layout = fp.uniform() if label == BG else all_pairs[device, label]
    source = "Reserve1_" + (
        "critical" if state == LOCK[device] else "followup" if state == EXTRA[1] else "stress"
    )
    d, tag = device, label
    if state in CAL:
        if label in STARTS or label == BG:
            source = "Bridge1_holdout" if state == CAL[0] else "Bridge1_outside"
            if label != BG:
                tag = origin(d, label)
            elif state == CAL[0]:
                d, tag = fp.BG
        else:
            source = "Reserve1_extra"
    path = location(root / source, mesh, state, (d, tag))
    with np.load(path) as f:
        a = f["fields"]
        expected = direct_sha()[source, d, tag, mesh, state]
        if (
            fp.geometry_id(*layout) != f["key"]
            or expected != f["field_sha256"]
            or _hash(a) != expected
            or not 0 <= np.max(f["residuals"]) < 1.0e-7
        ):
            raise ValueError(f"Source mismatch: {path}")
        return a


def replay(root, d, m, src, layouts):
    out = {}
    for directory in dict.fromkeys(map(reference, VARIANTS)):
        with np.load(fr.path_for(root / directory / ("replay_" + d), m, src)) as bank:
            data = dict(bank)
        checksum = fr.checksum(data)
        if (
            data["sha256"] != checksum
            or data["state"] != src
            or data["mesh"] != m
            or data["order"] != 6
            or np.max(data["residuals"]) >= 1.0e-7
        ):
            raise ValueError("Stale replay")
        for v in VARIANTS:
            if reference(v) != directory:
                continue
            key = fp.geometry_id(*layouts[d, v])
            if replay_sha()[d, key, m, src] != checksum:
                raise ValueError("Unknown replay group")
            (pos,) = np.flatnonzero(data["keys"] == key)
            out[v] = data["fields"][pos]
    out[BG] = fp.baseline(root / "Tol_v1", m, src, fp.load_layouts(), fp.identity())[0][d, "free"][1]
    return out


def masks(d):
    core, _, outer = fp.masks(geometry, d)
    x, y = geometry.unit_centroids_mm()
    r1, r2, _, _ = geometry.get_device_boundaries(d)
    theta = np.arctan2(y, x)
    r = np.hypot(x, y)
    pitch = x[1, 0] - x[0, 0]
    dist = (r - r2(theta)) / pitch if d == CLOAK else (r1(theta) - r) / pitch
    mask = outer if d == CLOAK else core
    if np.any(dist[mask] < 0):
        raise ValueError("Wrong mask")
    return [mask & z for z in (dist < 1, (dist >= 1) & (dist < 3), dist >= 3)]


def compress(d, samples):
    # Six blocks in order Bp, Ba, Hp, Ha, Xp, Xa. Raw fields, before the gap closure.
    basis = np.stack(samples, axis=0)
    if basis.shape != (6, 50, 50, 2, 2) or not np.isfinite(basis).all():
        raise ValueError("Unexpected samples")
    radial = masks(d)
    moments = [basis.mean(axis=(1, 2))]
    core = fp.masks(geometry, d)[0]
    for mask in (core, *radial):
        moments.append(basis[:, mask].sum(axis=1) / core.sum())
    # Use QR of differences to preserve the small differences in the dominant mode.
    # Column pairs: Bp, Ba, Hp-Bp, Ha-Ba, Xp-Hp, Xa-Ha.
    shifted = np.concatenate([*basis[:2], *(basis[2:4] - basis[:2]), *(basis[4:] - basis[2:4])], axis=-1)
    grams = []
    if d == CLOAK:
        for mask in radial:
            a = shifted[mask].reshape(-1, 12)
            grams.append(np.linalg.qr(a, mode="r"))
    else:
        grams = [np.zeros((12, 12)) for _ in radial]
    return np.array(moments), np.array(grams)


def name(d, v, m, s):
    return "__".join((d, v, str(m), s))


def collect(root):
    layouts = {**frozen(), **load(DATA / "reserve_shortlist.npz")}
    bank = {}
    for d in DEVICES:
        for m in MESHES:
            zero = replay(root, d, m, "nominal", layouts)
            mac = {v: evidence(root, d, "nominal", v, m, layouts) for v in (*VARIANTS, BG)}
            for s, names in series(d):
                src = process(s)[1]
                r6 = replay(root, d, m, src, layouts)
                fields = {
                    v: (mac[v] + (r6[v] - zero[v]), evidence(root, d, s, v, m, layouts)) for v in (BG, *names)
                }
                for v in names[1:]:
                    code = name(d, v, m, s)
                    mean, factor = compress(d, (*fields[BG], *fields["inc"], *fields[v]))
                    bank[code + "_mean"] = mean
                    if d == CLOAK:
                        bank[code + "_qr"] = factor
                    bank[code + "_key"] = np.array([fp.geometry_id(*layouts[d, t]) for t in ("inc", v)])
                print("compressed", d, m, s, flush=True)
    return bank


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Parent directory containing Reserve1, Bridge1, Coop1, Tol_v1")
    a = p.parse_args()
    np.savez_compressed(DATA / "active_mech_witness.npz", **collect(a.root.resolve()))
