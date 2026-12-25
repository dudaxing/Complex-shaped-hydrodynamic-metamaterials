"""Compress the historical circular-cloak audit. No MAC or R6 solves."""
import argparse
from pathlib import Path
import numpy as np
from reproduction import geometry
from .active_mac import offsets, BG, _hash, map_digest
from .active_model import DATA, MESHES, rows, ALL, masks, scale
from .active_mech import shapley, cloak, unit

DEVICE = "circ_cloak"
AUDIT = ("minus2_random2", "minus2")
PAIRS = tuple((m, s) for m in MESHES for s in (*AUDIT, "minus2_background")) + ((40, "minus2_gradient"),)
ARCHIVE = DATA / "stop_spatial_witness.npz"


def rings():
    x, y = geometry.unit_centroids_mm()
    ext = masks(geometry, DEVICE)[2]
    radius = geometry.get_device_boundaries(DEVICE)[1](np.arctan2(y, x))
    near = (np.hypot(x, y) - radius) / (x[1, 0] - x[0, 0])
    return (ext & (near < 1), ext & (near >= 1) & (near < 3), ext & (near >= 3))


def code(m, s, v):
    return f"M{m}__{s}__{v}"


def collect(root):
    """QR is performed on actual exterior cells, preserving inner products for each ring."""
    labels = {(int(r["mesh"]), r["source"], r["variant"]): r
              for name in ("audit_mac", "costs") for r in rows(name) if r["device"] == DEVICE}
    out = {}
    for m, s in PAIRS:
        folder = root / ("Active1_audit" if s in AUDIT else "Active1_mac")
        fields = {}
        with np.load(root / "Active1" / f"forecast_{DEVICE}_{m}_{s}.npz") as bank:
            for v in (BG, *ALL):
                q = labels[m, s, v]
                with np.load(folder / f"M{m}_{s}_{DEVICE}_{v}.npz") as z:
                    b = z["fields"]
                    if not (z["map_sha256"] == q["map_sha256"] == map_digest(offsets(DEVICE, s))
                            and z["key"] == q["key"]
                            and z["mesh"] == m and z["source"] == s and z["tag"] == v
                            and _hash(b) == q["field_sha256"] == z["field_sha256"]
                            and np.max(z["residuals"]) < 1.e-7):
                        raise ValueError("Unrecognized historical MAC solution")
                    fields[v] = np.stack((bank[v], b))
        for v in ALL[1:]:
            value = np.concatenate((fields[BG], fields["inc"]-fields[BG], fields[v]-fields["inc"]))
            u = np.concatenate(value, axis=-1)
            k = code(m, s, v)
            out[k] = np.stack([np.linalg.qr(u[z].reshape(-1, 12), mode="r") for z in rings()])
            out[k + "_key"] = np.array([labels[m, s, w]["key"] for w in (BG, "inc", v)])
    return out


def split_norm(A, E):
    # Exact finite difference via the original principal direction and an endpoint switch.
    a, v = np.linalg.eigh(A.T @ A)
    b, w = np.linalg.eigh((A+E).T @ (A+E))
    denom = np.sqrt(a[-1]) + np.sqrt(b[-1])
    u = v[:, -1]
    directional = ((2*A+E) @ u * (E @ u)).reshape(3, -1).sum(axis=1) / denom
    switch = np.diff(b).item() * (u @ w[:, 0])**2 / denom
    return np.r_[directional, switch]


def reference_bands(qr):
    """Marginal replacement of H at each possible background and increment."""
    B, BM, H, HM, D, DM = (qr[:, :, i:i+2].reshape(-1, 2) for i in range(0, 12, 2))
    effects = np.zeros(4)
    for b in (0, 1):
        W = unit((BM if b else B).T @ (BM if b else B))
        E = (HM-H) @ W
        reference = split_norm(H @ W, E)
        for j in (0, 1):
            full = split_norm((H+(DM if j else D)) @ W, E)
            effects += (2 if b == j else 1) * (full-reference) / 6
    return effects


def mechanism(bank):
    raw = {(int(q["mesh"]), q["scenario"], q["variant"]): q for q in rows("errors_transfer")
           if q["device"] == DEVICE and q["model"] == "depth" and q["metric"] == "F"}
    old = {(int(q["mesh"]), q["scenario"], q["variant"]): q for q in rows("panel")
           if q["device"] == DEVICE}
    for m, s in PAIRS:
        for v in ALL[1:]:
            k = code(m, s, v)
            qr = bank[k]
            r = raw[m, s, v]
            if (bank[k+"_key"][2] != r["key"] or bank[k+"_key"][1] != old[m, s, "inc"]["key"]
                    or bank[k+"_key"][2] != old[m, s, v]["key"]):
                raise ValueError("Mismatched layout")
            def value(b, h, x):
                return scale(s) * cloak(qr, b, h, x)[2]["delta"]
            x0, x1, parts, spread = shapley(value)
            bands = scale(s) * reference_bands(qr)
            p, h, a = cloak(qr, 0, 0, 0)
            b = cloak(qr, 1, 1, 1)[2]
            error = max(abs(x0 - float(r["predicted"])), abs(x1 - float(r["direct"])),
                        abs(p - float(old[m, s, v]["F"])), abs(h - float(old[m, s, "inc"]["F"])))
            if max(error, abs(sum(bands) - parts[1]), abs(sum(parts) - (x1-x0))) > 1.e-10:
                raise ValueError("Inconsistent exterior reconstruction")
            yield dict(mesh=m, source=s, variant=v, key=r["key"], predicted=x0, direct=x1,
                       residual=x1-x0, low=float(r["low"]), high=float(r["high"]),
                       covered=int(r["covered"]), upper_ok=int(r["upper_ok"]),
                       corrected=value(1, 1, 0), bg=parts[0], reference=parts[1], increment=parts[2],
                       near=bands[0], middle=bands[1], far=bands[2], switch=bands[3],
                       rotation_pred=a["turn_deg"], rotation_mac=b["turn_deg"],
                       ratio_pred=a["least_ratio"], ratio_mac=b["least_ratio"],
                       max_order_spread=max(spread), replay_error=error)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Parent folder of the archived Active1 directories")
    args = p.parse_args()
    archive = collect(args.root.resolve())
    summary = list(mechanism(archive))
    print(len(summary), "pairs, max discrepancy", max(q["replay_error"] for q in summary))
    np.savez_compressed(ARCHIVE, **archive)
