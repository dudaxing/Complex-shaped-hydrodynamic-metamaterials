"""M33 and M40 anchor-only external checks of three-mesh transport. No selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .grid_panel import NAMES
from .limit_wall import init, warm


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--mesh", type=int, choices=(33, 40), nargs="+", default=(33, 40))
    args = p.parse_args()
    root = args.work.resolve()
    init(root)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(warm, [(root, n, m) for m in args.mesh for n in (None, *NAMES)]))
