"""Counterfactual robust selectors using only the anchor's predicted grid drift."""
import argparse
import json
from pathlib import Path

import numpy as np

from .grid_design import record
from .grid_forecast import digest, get, inputs
from .grid_panel import NAMES, keys, panel
from .grid_policy import MESHES, losses, propose, transport
from .neighbor_fields import bind
from .study_lattice_mfdco import dump

CHEAP = ("trace", "common")


def shared(z20, anchors, mode):
    """Keep the M20 response increments. Move the common offset only."""
    if mode not in CHEAP:
        raise ValueError(mode)
    delta = anchors-anchors[:1]
    if mode == "trace":
        shift = .5*np.trace(delta[:, -2:], axis1=1, axis2=2)
        delta = np.zeros_like(delta)
        delta[:, -2:] = shift[:, None, None]*np.eye(2)
    return z20[None]+delta[:, None]


def ablate(work, name):
    h0, goal = inputs(name)
    z0 = get(work, name, 20)[0]
    anchors = np.stack([z0[0], *(get(work, name, m, True)[0][0] for m in MESHES[1:])])
    tables = {}
    for mode in CHEAP:
        z = shared(z0, anchors, mode)
        values = losses(transport(z, h0), goal)
        lock = dict(keys=keys(name), digest=digest(z, h0, goal), loss=values.tolist(),
                    proposals={"robust": propose(values, "robust")})
        tables[mode] = record(work, name, True, z, h0, goal, panel(name), lock, ("robust",))
    path = work/(name+"_drift_choices.json")
    if path.is_file():
        if json.loads(path.read_text()) != tables:
            raise ValueError("anchor drift decision changed")
    else:
        dump(path, tables)
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    w = parser.parse_args().work.resolve()
    bind(w)
    for arm in NAMES:
        ablate(w, arm)
        print("anchor-only decision", arm, flush=True)
