"""Sample the archived geometry before and after local substitutions. No fluid solve."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from .coop_cloak import DEVICE, DATA, layouts, region, MESHES, SOURCES
from .port_operator import distances
from .study_lattice_mfdco import archived_workflow
from .tol_flow import SAMPLES, GEOMETRY
from .tol_geometry import ProcessWall
from .tol_response import write_table


def sample(wall, mesh, pair, cell):
    sid, p = (v[cell] for v in pair)
    (pp, u, v), flags = distances(wall, sid, p, mesh)
    if any(flags):
        raise ArithmeticError("The intervention changed the open traces")
    fluid = pp > 0
    ux = fluid[:-1] & fluid[1:] & (u[1:-1] > 0)
    vy = fluid[:, :-1] & fluid[:, 1:] & (v[:, 1:-1] > 0)
    return wall.polygon(sid, p).area, ~fluid, ~ux, ~vy


def archive(micro):
    cube = layouts(DEVICE)
    edits = [r for r in region() if r["bit"]]
    rows = []
    for source in SOURCES:
        wall = ProcessWall(micro, *GEOMETRY[source], samples=SAMPLES)
        for m in MESHES:
            for r in edits:
                loc = (r["i"], r["j"])
                a, b = (sample(wall, m, cube[k], loc) for k in (0, 15))
                row = dict(mesh=m, source=source, bit=r["bit"], cell=r["cell"],
                           before_area=a[0], after_area=b[0])
                for k, x, y in zip(("p", "u", "v"), a[1:], b[1:], strict=True):
                    row.update({k+"_before": x.sum(), k+"_after": y.sum(), k+"_changed": (x ^ y).sum()})
                rows.append(row)
    return rows


if __name__ == "__main__":
    with TemporaryDirectory() as work:
        write_table(DATA/"coop_cloak_sampling.csv", archive(archived_workflow(Path(work))[0]))
