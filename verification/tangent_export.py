"""Inspect or export a locked 50 × 50 tangent design without running a solver."""
import argparse
import json
from pathlib import Path

import numpy as np

from .limit_work import DATA, geometry_id


def _resolve(case, arm, stage, policy, which):
    source = case["stages"][stage]
    index, keys = source["index"], case["keys"]
    if (not index or index[0] != 0 or len(set(index)) != len(index)
            or any(type(i) is not int or not 0 <= i < len(keys) for i in index)):
        raise ValueError("invalid menu-to-union mapping")
    local_keys = [keys[i] for i in index]
    choice = source["decisions"][policy]
    lock = choice["pre"]
    j, selected = choice["proposal"], choice["selected"]
    if (type(j) is not int or not 0 < j < len(index) or type(selected) is not int
            or selected not in (0, j) or choice["key"] != local_keys[selected]
            or choice["queries"] != [local_keys[0], local_keys[j]]
            or (lock["name"], lock["stage"], lock["selector"]) != (arm, stage, policy)
            or lock["proposal"] != j or lock["keys"] != local_keys):
        raise ValueError("decision does not match the locked proposal and layout keys")
    local = {"selected": selected, "proposal": j, "anchor": 0}[which]
    return local, index[local], local_keys[local]


def _rebuild(layouts, arm, row, count):
    shell = layouts[arm+"_shell"]
    indices = layouts[arm]
    ids = layouts["ids"]
    kinds, table = layouts["shape_id"], layouts["params"]
    if (shell.dtype != bool or shell.shape != (50, 50) or not shell.any()
            or indices.shape != (count, shell.sum()) or indices.dtype.kind not in "iu"
            or ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any(ids < 0)
            or np.any(ids[1:] <= ids[:-1]) or kinds.shape != ids.shape
            or table.shape != (len(ids), 9)):
        raise ValueError("invalid compact layout table")
    idx = indices[row]
    loc = np.searchsorted(ids, idx)
    if np.any(loc >= len(ids)) or not np.array_equal(ids[loc], idx):
        raise ValueError("shell uses an absent catalog ID")
    if not np.isin(kinds[loc], np.arange(6)).all() or not np.isfinite(table[loc]).all():
        raise ValueError("invalid pillar geometry")
    sid = np.zeros((50, 50), dtype=np.int32)
    params = np.zeros((50, 50, 9), dtype=np.float64)
    params[..., :2] = .56
    sid[shell], params[shell] = kinds[loc], table[loc]
    return dict(unit_shape_id=sid, unit_params=params, shell=shell, idx=idx)


def design(arm, stage="mixed", policy="active", which="selected"):
    """Return the reconstructed geometry and its archived per-grid metrics."""
    archive = json.loads((DATA/"tangent_results.json").read_text(encoding="utf8"))
    case = archive["cases"][arm]
    local, row, key = _resolve(case, arm, stage, policy, which)
    with np.load(DATA/"tangent_layouts.npz", allow_pickle=False) as layouts:
        arrays = _rebuild(layouts, arm, row, len(case["keys"]))
    if geometry_id(arrays["unit_shape_id"], arrays["unit_params"]) != key:
        raise ValueError("geometry hash mismatch")
    metrics = []
    for mesh, observations in sorted(case["metrics"].items(), key=lambda x: int(x[0])):
        matches = [item for item in observations if item["i"] == row]
        if len(matches) != 1 or matches[0]["key"] != key or matches[0]["mesh"] != int(mesh):
            raise ValueError(f"inconsistent M{mesh} observation for union row {row}")
        metrics.append(matches[0])
    arrays.update(key=key, arm=arm, stage=stage, policy=policy, which=which,
                  menu_index=local, union_index=row, V6=archive["V6"])
    return arrays, metrics


def save(path, arrays):
    """Create a new npz with exclusive access, including on a concurrent export."""
    path = Path(path)
    if path.suffix.lower() != ".npz":
        raise ValueError("output must end in .npz")
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", help="e.g. circ_rot_free or comp_cloak_matched")
    parser.add_argument("--stage", default="mixed", help="plain, early, split, integral or mixed")
    parser.add_argument("--policy", "--selector", default="active", help="flat, secant or active")
    parser.add_argument("--which", choices=("selected", "proposal", "anchor"), default="selected")
    parser.add_argument("--output", type=Path, help="create a new .npz file (default: inspect only)")
    args = parser.parse_args(argv)
    try:
        arrays, metrics = design(args.arm, args.stage, args.policy, args.which)
        if args.output:
            save(args.output, arrays)
    except KeyError as exc:
        parser.error(f"unknown selection or missing archive entry {exc}")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(args.arm, args.stage, args.policy, args.which,
          f"menu={arrays['menu_index']} union={arrays['union_index']}", arrays["key"])
    for row in metrics:
        print(f"M{row['mesh']}  E={row['E']:.7f}  J={row['J']:.7f}  L={row['L']:.7f}")
    if args.output:
        print("Saved", args.output)


if __name__ == "__main__":
    main()
