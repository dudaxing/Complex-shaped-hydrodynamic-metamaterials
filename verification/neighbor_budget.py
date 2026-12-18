"""Retrospective exterior-field budget for the two frozen deployed passes.

Only reads existing menus, N40 labels and assembled MAC caches. All new
same-mesh periodic solves are in memory. No layouts are searched or rescored
for selection. Run with python -B to suppress bytecode in the archived folder.
"""
import argparse
import hashlib
import io
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .lattice_coupling import matrices
from .neighbor_fields import (DATA, DEVICES, REV, archived_workflow, bind, cache_path,
                              darcy, geometry_id, masks, observation, read_report, velocity)
from .neighbor_periodic import periodic_grid
from .neighbor_search import menu
from .study_lattice_mfdco import TENSOR_KEYS, V6FILES, dump


def check_work(work):
    """Ensure V6 imports and manifest validation will not refresh cached files."""
    if not (work / "mac_manifest.json").is_file():
        raise FileNotFoundError("Precompute the neighbor_fields cache first")
    bind(work)
    names = [f"verification/{name}.py" for name in V6FILES]
    raw = subprocess.check_output(["git", "archive", "--format=zip", REV, *names],
                                  cwd=DATA.parents[1])
    with ZipFile(io.BytesIO(raw)) as archive:
        for name in names:
            path = work / REV / Path(name).name
            if path.read_bytes() != archive.read(name):
                raise ValueError(f"Invalid archived module: {path}")


def cached_mac(work, mesh, key, mask):
    """An absent or invalid solve must fail the audit instead of triggering a run."""
    fields = []
    for name in (key, "background"):
        with np.load(cache_path(work, mesh, name), allow_pickle=False) as data:
            if not float(data["rel_res"]) < 1e-8:
                raise ArithmeticError(f"Failed MAC residual check: M={mesh}, {name}")
            fields.append(velocity(data))
    return observation(*fields, mask[0], mask[2])[:-2]


def op(a):
    return float(np.linalg.norm(a, ord=2))


def fro(a):
    return float(np.linalg.norm(a))


def sizes(a):
    return dict(op=op(a), fro=fro(a))


def compare(estimate, truth):
    a, b = fro(estimate), fro(truth)
    if min(a, b) <= 1e-15:
        raise ArithmeticError("Cannot compare field directions for a vanishing update")
    return dict(cosine=float(np.vdot(estimate, truth)/(a*b)),
                amplitude_ratio=a/b, relative_error=fro(estimate-truth)/b,
                error=sizes(estimate-truth))


def terms(f):
    return dict(angle=f["direct"]-f["pred"], cell=f["P20"]-f["direct"],
                assembly=f["H20"]-f["P20"])


def field_budget(f):
    """The argument is one layout or the change in response between two layouts."""
    parts = terms(f)
    gap = f["H20"] - f["pred"]
    closure = fro(sum(parts.values())-gap)
    if closure > 1e-12 or fro(gap) <= 1e-15:
        raise ArithmeticError("Field decomposition failed or total gap vanished")
    shares = {k: float(np.vdot(v, gap)/fro(gap)**2) for k, v in parts.items()}
    np.testing.assert_allclose(sum(shares.values()), 1., atol=1e-12, rtol=0.)
    coarse = f["H14"]-f["P14"]
    return dict(fields={k: sizes(v) for k, v in f.items()},
                gap_to_H20={k: sizes(f["H20"]-f[k]) for k in ("pred", "direct", "P20")},
                terms={k: sizes(v) for k, v in parts.items()},
                projection_shares=shares, closure_fro=closure,
                R14=sizes(coarse), transfer_R14_to_R20=compare(coarse, parts["assembly"]),
                gap_after_R14=sizes(gap-coarse), relative_gap_after_R14=fro(gap-coarse)/fro(gap))


def scalar_budget(old, new):
    # A telescoping chain of changes in worst-direction errors. Do not add norms.
    d = {k: op(new[k])-op(old[k]) for k in old}
    chain = dict(pred=d["pred"], **terms(d))
    np.testing.assert_allclose(sum(chain.values()), d["H20"], atol=1e-12, rtol=0.)
    return dict(delta_E=d, ordered_contributions=chain)


def direct_panel(work, cap, full=None):
    """Reuse the four V6 tables extracted by neighbor_search.prepare, read only."""
    if full is None:
        db = cap.build_unified_current_strict8_db(str(work/"catalog"/REV))
        direct = matrices(*(db[k] for k in TENSOR_KEYS))
        return db["shape_id"], db["params"], direct
    with np.load(full/"geometry.npz", allow_pickle=False) as db:
        return db["shape_id"], db["params"], np.load(full/"direct.npy", allow_pickle=False)


def audit(work, full=None):
    check_work(work)
    micro, _, cap = archived_workflow(work)
    setup = cap._setup_darcy_two_basis(N=50)
    history = read_report()["cases"]
    ids, params, direct = direct_panel(work, cap, full)
    packed = io.BytesIO()
    np.save(packed, direct, allow_pickle=False)
    pred = np.load(work/"catalog"/"deployed.npy", allow_pickle=False)
    if direct.shape != pred.shape or not np.all(np.linalg.eigvalsh(direct) > 0):
        raise ValueError("Invalid N40 direct panel")
    cache, devices, changes = {}, {}, []
    with np.load(DATA/"lattice_mfdco_layouts.npz", allow_pickle=False) as archive:
        for dev in DEVICES:
            mask = masks(cap, dev)
            shell = mask[1]
            np.testing.assert_array_equal(shell, archive[dev+"_shell"])
            tag = dev+"_deployed"
            locked = archive[tag]
            rows, fields = [], []
            for j, (sid, p, d) in enumerate(menu(work, dev)[:2]):
                hist = history[tag]["passes"][j]
                with np.load(work/f"{dev}_menu.npz", allow_pickle=False) as menu_file:
                    idx = menu_file[f"idx{j}"]
                np.testing.assert_array_equal(idx, locked[j])
                if hashlib.sha256(idx.tobytes()).hexdigest() != hist["layout_sha256"]:
                    raise ValueError(f"Layout digest mismatch: {dev}, pass {j+1}")
                np.testing.assert_array_equal(sid[shell], ids[idx])
                np.testing.assert_array_equal(p[shell], params[idx])
                key = geometry_id(sid, p)
                grid = np.broadcast_to(np.eye(2), (*shell.shape, 2, 2)).copy()
                grid[shell] = pred[idx]
                np.testing.assert_allclose(darcy(grid, setup, mask), d, atol=1e-11, rtol=1e-9)
                grid[shell] = direct[idx]
                f = dict(pred=d[:-2], direct=darcy(grid, setup, mask)[:-2])
                for m in (14, 20):
                    f[f"H{m}"] = cached_mac(work, m, key, mask)
                    k = periodic_grid(micro, sid, p, m, cache)
                    f[f"P{m}"] = darcy(k, setup, mask)[:-2]
                np.testing.assert_allclose([op(f["H20"]), op(f["pred"])],
                                           [hist["M20"]["E_worst"], hist["darcy"]["E_worst"]],
                                           atol=1e-9, rtol=1e-7)
                rows.append(dict(geometry_id=key, **field_budget(f)))
                fields.append(f)
                print(dev, j+1, "periodic cache", len(cache), flush=True)
            old, new = fields
            change = {k: new[k]-old[k] for k in old}
            changes.append(change)
            devices[dev] = dict(outer_cells=int(mask[2].sum()), passes=rows,
                                change=field_budget(change), **scalar_budget(old, new))
    pooled = {k: np.vstack([v[k] for v in changes]) for k in changes[0]}
    periodic = {}
    bg = np.zeros(9)
    bg[:2] = .56
    for m in (14, 20):
        k0 = float(np.trace(cache[m, 0, bg.tobytes()])/2.)
        tensors = np.array([v for key, v in cache.items() if key[0] == m])
        eig = np.linalg.eigvalsh(tensors/k0)
        periodic[str(m)] = dict(unique=len(tensors), k0=k0,
                                min_eig=float(eig.min()), max_eig=float(eig.max()))
    return dict(v6_commit=REV, direct_sha256=hashlib.sha256(packed.getbuffer()).hexdigest(),
                periodic=periodic, devices=devices, pooled_change=field_budget(pooled))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="prepared neighbor workspace")
    parser.add_argument("full", type=Path, nargs="?", help="optional original MF-DCO full/ directory")
    parser.add_argument("--output", type=Path, default=DATA/"neighbor_budget_results.json")
    args = parser.parse_args()
    result = audit(args.work.resolve(), args.full.resolve() if args.full else None)
    dump(args.output, result)
    print(result["pooled_change"])


if __name__ == "__main__":
    main()
