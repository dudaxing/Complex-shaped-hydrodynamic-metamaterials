"""R6 or other trace orders, sampling each obstacle on the V6 world grid.

Preserve V6's floating-point tie convention for reproducibility. This does not
change the reference MAC solver or impose a preferred physical wall convention.
"""
from pathlib import Path
from time import perf_counter

import numpy as np

from . import port_operator as op

ALIGNMENT = "v6-world-v1"
NEAR = 1.e-10  # in pitch units, used to find sign-sensitive samples, never to snap them


class _World:
    """Adapter for op.distances: unit-tile samples evaluated in absolute mm."""
    def __init__(self, micro, n, m, size, i, j):
        self.micro, self.m = micro, m
        self.dx, self.pitch = size/(n*m), size/n
        self.i, self.j = i, j

    def shape_local_polygon(self, kind, p, n_pts):
        return self.micro.shape_local_polygon(kind, p, n_pts=n_pts)*self.pitch

    def eval_shape_sdf_world(self, x, y, cx, cy, kind, p, poly):
        if cx != 0. or cy != 0.:
            raise ValueError("expected centered unit tile coordinates")
        # Restore the exact integer or half-integer stencil index first.
        # Forming cx + x*pitch here would change V6's wall ties.
        u = (np.rint((x+.5)*(2*self.m))*.5+self.i*self.m)*self.dx
        v = (np.rint((y+.5)*(2*self.m))*.5+self.j*self.m)*self.dx
        a, b = (self.i+.5)*self.pitch, (self.j+.5)*self.pitch
        params = p.copy()
        params[:2] *= self.pitch
        return self.micro.eval_shape_sdf_world(u, v, a, b, kind, params, poly)/self.pitch

    def sample(self, kind, p, index=slice(None)):
        x, y, _ = op._coordinates(self.m)
        poly = self.shape_local_polygon(kind, p, 80) if kind in (4, 5) else None
        return self.eval_shape_sdf_world(x[index], y[index], 0., 0., kind, p, poly)


def _near(world, kind, p):
    """S1/S3 use an implicit sign even if their polygonal distance is nonzero."""
    near = np.abs(world.sample(kind, p)) <= NEAR
    if kind in (1, 3):
        x, y, _ = op._coordinates(world.m)
        c, s = np.cos(p[2]), np.sin(p[2])
        u, v = np.abs(c*x+s*y)/(.5*p[0]), np.abs(c*y-s*x)/(.5*p[1])
        power = 2. if kind == 1 else p[3]
        scale = np.maximum(np.maximum(u, v), 1.e-12)
        radius = scale*((u/scale)**power+(v/scale)**power)**(1./power)
        near |= np.abs(radius-1.) <= NEAR
    return np.flatnonzero(near)


def _fill(micro, n, m, r, size, kind, p, indices, bucket):
    """Cache one Schur block per distinct sign pattern for a given geometry."""
    cell = np.asarray(indices, dtype=int)
    positions = np.column_stack(np.divmod(cell, n))
    if not bucket:
        first = _World(micro, n, m, size, *positions[0])
        near = _near(first, kind, p)
        bucket.update(near=near, signatures={}, blocks={})
    near, signatures, blocks = (bucket[k] for k in ("near", "signatures", "blocks"))
    if len(near):
        missing = np.array([idx not in signatures for idx in indices])
        if missing.any():
            i, j = positions[missing].T
            if kind in (4, 5):
                signs = np.array([_World(micro, n, m, size, a, b).sample(kind, p, near) <= 0.
                                  for a, b in zip(i, j)])
            else:
                world = _World(micro, n, m, size, i[:, None], j[:, None])
                signs = world.sample(kind, p, near) <= 0.
            for idx, bits in zip(cell[missing], np.packbits(signs, axis=1), strict=True):
                signatures[int(idx)] = bits.tobytes()
    result = []
    before = len(blocks)
    for idx, (i, j) in zip(indices, positions, strict=True):
        sig = signatures[idx] if len(near) else b""
        if sig not in blocks:
            world = _World(micro, n, m, size, i, j)
            blocks[sig] = op._block(world, kind, p, m, r)
        result.append(blocks[sig])
    return result, len(blocks)-before


def solve_aligned(micro, cap, sid, params, m, r, cache):
    """Use a persistent dict per pinned implementation. Return (velocity, diagnostics).

    Aligned cache entries are namespaced by grid, order, size and exact geometry.
    Each entry can hold multiple sign-pattern blocks. 'cache_size' counts blocks.
    """
    sid, params = np.asarray(sid), np.asarray(params, dtype=float)
    n = len(sid)
    if (not n or sid.shape != (n, n) or params.shape != (n, n, 9)
            or not np.isin(sid, np.arange(6)).all() or not np.isfinite(params).all()
            or (params[..., :2] <= 0).any()):
        raise ValueError("invalid square array of TOMAS geometries")
    if not (isinstance(m, (int, np.integer)) and isinstance(r, (int, np.integer))
            and m >= 4 and 1 <= r <= m):
        raise ValueError("require integer m >= 4 and 1 <= r <= m")
    m, r, size = int(m), int(r), float(cap.DOMAIN_SIZE_MM)
    grouped = {}
    flat = params.reshape(-1, 9)
    for idx, (kind, p) in enumerate(zip(sid.ravel(), flat)):
        key = (ALIGNMENT, n, size, m, r, int(kind), p.tobytes())
        grouped.setdefault(key, []).append(idx)
    misses = sensitive = variants = 0
    blocks = [None]*(n*n)
    for key, cells in grouped.items():
        kind, p = key[-2], flat[cells[0]]
        bucket = cache.setdefault(key, {})
        try:
            result, extra = _fill(micro, n, m, r, size, kind, p, cells, bucket)
        except (ArithmeticError, RuntimeError, ValueError) as exc:
            raise ArithmeticError(f"M={m} S{kind} params={p.tolist()}: {exc}") from exc
        misses += extra
        sensitive += int(len(bucket["near"]) > 0)
        variants += len({id(block) for block in result})
        for idx, block in zip(cells, result, strict=True):
            blocks[idx] = block
    u, diag = op._global(blocks, n, r)
    changes = np.array([b[3] for b in blocks])
    cached = sum(len(v["blocks"]) for k, v in cache.items() if k[0] == ALIGNMENT)
    diag.update(cache_hits=n*n-misses, cache_misses=misses, cache_size=cached,
                sensitive_geometries=sensitive, unique_geometries=len(grouped),
                unique_blocks=variants, altered_cells=int(changes[:, :2].any(axis=1).sum()),
                altered_pressure_points=int(changes[:, 0].sum()),
                altered_velocity_points=int(changes[:, 1].sum()),
                sealed_pressure_points=int(changes[:, 2].sum()),
                local_asymmetry=max(b[4] for b in blocks))
    return u, diag


DATA = Path(__file__).resolve().parent / "data"
MESHES = (20, 25, 30)


def background_counts(m, n=50, width=.56, size=4.):
    """Axis-aligned square. Pressure and both active velocity counts factor by axis."""
    pitch, dx = size/n, size/(n*m)
    x = (np.arange(n*m)+.5)*dx
    centers = (np.arange(n)+.5)*pitch
    d = np.abs(x.reshape(n, m)-centers[:, None])-.5*(width*pitch)
    counts = (d <= 0.).sum(axis=1)
    local = (np.abs((np.arange(m)+.5)/m-.5) <= width/2).sum()

    def stats(k):
        # A w-by-h rectangle removes w*h pressures, (w+1)*h u, w*(h+1) v.
        return dict(solid_p=int(k*k), ndof=int(3*(n*m)**2+2*n*m-3*k*k-2*n*k))
    return dict(local_count=int(local), counts=counts.tolist(), local=stats(local*n),
                world=stats(counts.sum()))


def _background_error(u, exact):
    def norm(x):
        return x/(np.trace(x.mean(axis=(0, 1)))/2)
    center = u[5:-5, 5:-5, 0, 0]
    return dict(cv=float(center.std()/center.mean()),
                relative=float(np.linalg.norm(norm(u)-norm(exact))/np.linalg.norm(norm(exact))))


def _square(micro, cap, m, truth):
    sid = np.zeros((50, 50), int)
    p = np.zeros((50, 50, 9))
    p[..., :2] = micro.BG_PILLAR_W
    stats = background_counts(m)
    stats["mac"] = _background_error(truth, truth)
    fields = {}
    for key, solve, args in (("local", op.solve, (micro,)),
                             ("world", solve_aligned, (micro, cap))):
        now = perf_counter()
        u, diag = solve(*args, sid, p, m, 6, {})
        fields[key] = u
        stats[key].update(elapsed=perf_counter()-now, solver=diag, **_background_error(u, truth))
    return stats, fields


def _patch(micro, cap, m):
    """A 3-by-3 patch only, using V6's monolithic nine-neighbor geometry."""
    from scipy.sparse.linalg import splu
    from .neighbor_schur import mac, _means
    from .port_patch_study import controls
    sid, p, _ = controls()["six"]
    p[0, 0, :3] = [.56, .56, 0.]
    n = len(sid)
    size = cap.DOMAIN_SIZE_MM
    pitch = size/n
    _, *grids = cap.build_assembled_tomas_sdf(sid, p, M_cell=m)
    grids = [d/pitch for d in grids]
    mismatch = np.zeros(3, int)
    for i, j in np.ndindex(n, n):
        world = _World(micro, n, m, size, i, j)
        sample = world.sample(int(sid[i, j]), p[i, j])
        for k, sub in enumerate(np.split(sample, [m*m, 2*m*m+m])):
            ref = grids[k][i*m:(i+1)*m+int(k == 1), j*m:(j+1)*m+int(k == 2)]
            mismatch[k] += np.count_nonzero((sub <= 0.) != (ref.ravel() <= 0.))
    system = mac(grids, 1./m, False)
    u = splu(system.A, diag_pivot_thresh=.01).solve(system.F)
    ref = _means(system.fields(u), m)
    result = dict(sign_mismatch=mismatch.tolist())
    for order in (6, m):
        x, diag = solve_aligned(micro, cap, sid, p, m, order, {})
        result[str(order)] = dict(relative=float(np.linalg.norm(x-ref)/np.linalg.norm(ref)),
                                  solver=diag)
    return result


def _read_background(m, work):
    """The read-only path never invokes a full reference solve."""
    if work is not None:
        with np.load(work/f"mac-v1-{m}-background.npz", allow_pickle=False) as data:
            a = np.stack([data[k] for k in ("ux_x", "ux_y", "uy_x", "uy_y")], axis=-1)
            return a.reshape(50, 50, 2, 2), int(data["ndof"]), float(data["rel_res"])
    with np.load(DATA/"grid_alignment_background.npz", allow_pickle=False) as data:
        return data[f"mac{m}"], int(data[f"ndof{m}"]), float(data[f"res{m}"])


def _rectangle_audit(micro, cap, m):
    """All S0 shell occurrences in the three fixed layout panels; no flow solves."""
    out = {}
    x, y, _ = op._coordinates(m)
    memo = {}
    for stem in ("port_mfdco", "band_mfdco", "band_extra"):
        with np.load(DATA/f"{stem}_layouts.npz", allow_pickle=False) as f:
            ar = dict(f)
        sid = ar["shape_id"]
        hits = {}
        total = 0
        for name in [k[:-6] for k in ar if k.endswith("_shell")]:
            coords = np.argwhere(ar[name+"_shell"])
            loc = np.searchsorted(ar["ids"], ar[name])
            for a, b in np.argwhere(sid[loc] == 0):
                hits.setdefault(int(loc[a, b]), []).append((name, int(a), *coords[b]))
                total += 1
        counts = np.zeros(3, int)
        changed, layouts, geometries = 0, set(), []
        for row, records in hits.items():
            p = ar["params"][row]
            key = p.tobytes()
            if key not in memo:
                d = micro.eval_shape_sdf_world(x, y, 0., 0., 0, p)
                near = np.flatnonzero(np.abs(d) <= NEAR)
                memo[key] = (near, d[near] <= 0.)
            near, signs = memo[key]
            if not len(near):
                continue
            i, j = np.array([r[-2:] for r in records]).T
            world = _World(micro, 50, m, cap.DOMAIN_SIZE_MM, i[:, None], j[:, None])
            diff = (world.sample(0, p, near) <= 0.) != signs
            changed_rows = diff.any(axis=1)
            if changed_rows.any():
                geometries.append(int(ar["ids"][row]))
                changed += int(changed_rows.sum())
                layouts.update(r[:2] for r, change in zip(records, changed_rows) if change)
                kinds = np.digitize(near, [m*m, 2*m*m+m])
                for k in range(3):
                    counts[k] += diff[:, kinds == k].sum()
        out[stem] = dict(rectangle_cells=total, changed_cells=changed, changed_layouts=len(layouts),
                         changed_signs=counts.tolist(), affected_rows=sorted(geometries))
    return out


def diagnose(work=None):
    import json
    from tempfile import TemporaryDirectory
    from .study_lattice_mfdco import REV, archived_workflow
    result = dict(V6=REV, order=6, meshes={})
    arrays = {}
    with TemporaryDirectory() as tmp:
        micro, _, cap = archived_workflow(Path(tmp))
        for m in MESHES:
            truth, ndof, residual = _read_background(m, work)
            summary, fields = _square(micro, cap, m, truth)
            if ndof != summary["world"]["ndof"] or not residual < 1.e-8:
                raise ValueError("inconsistent MAC reference")
            summary["mac"].update(ndof=ndof, rel_res=residual)
            patch = _patch(micro, cap, m)
            shell = _rectangle_audit(micro, cap, m)
            arrays.update({k+str(m): v for k, v in dict(mac=truth, ndof=ndof, res=residual,
                                                        **fields).items()})
            result["meshes"][str(m)] = dict(background=summary, patch=patch, shell_S0=shell)
            print(m, summary["world"]["relative"], patch[str(m)]["relative"], shell, flush=True)
    np.savez_compressed(DATA/"grid_alignment_background.npz", **arrays)
    (DATA/"grid_alignment_results.json").write_text(
        json.dumps(result, allow_nan=False, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mac-cache", type=Path, help="optional read-only V6 background cache")
    diagnose(parser.parse_args().mac_cache)
