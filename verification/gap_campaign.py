"""Paired reproducible work plan. Run expensive steps in the isolated solver tree."""
import argparse
from pathlib import Path
from .gap_jobs import CASES, FIT, DEVICES, screens, job, fitted, run
from .gap_pick import promote
from .gap_model import ROOT, prepare, search

# A uniform blank is shared. M10 screening support is added separately for every arm.
CONTROL = ((18, 'N'), (36, 'N'), (18, 'S'))
ADVANCED = CONTROL + (
    (10, 's'), (10, 'r'), (10, 'R'), (12, 'N'), (16, 'N'), (20, 'N'),
    (30, 'N', 0), (30, 'N'), (16, 'S'), (16, 'R'), (12, 'S'),
    (8, 'N'), (8, 'S'), (8, 'N', 2), (8, 'S', 2), (12, 'N', 2), (8, 'N', 3),
    (50, 'N', 0), (60, 'N', 0))
FIT_NEW = tuple(pair for pair in FIT if pair[1] == 1)
TIP = ((3, 1), (4, 1))


def build(dest):
    from .conc_bundle import build as assemble
    assemble(dest)
    for file in ('gap_jobs', 'gap_model', 'gap_pick', 'gap_r6', 'gap_campaign',
                 'gap_fitted', 'gap_tipfit', 'conc_ledger', 'gap_mode', 'gap_rich'):
        data = (ROOT/(file+'.py')).read_bytes().replace(b'\r\n', b'\n')
        (dest/'verification'/(file+'.py')).write_bytes(data)
    name = 'data/conc3d/fields.npz'
    (dest/'verification'/name).write_bytes((ROOT/name).read_bytes())
    prepare(dest)
    (dest/'results').mkdir()


def jobs(root, choices):
    for d in DEVICES:
        yield from screens(root, d)
    for pairs, settings in ((CASES, CONTROL), (choices, ADVANCED)):
        for q in settings:
            for d, v in pairs:
                yield job(d, v, *q)


def fitted_jobs(choices):
    for pairs, settings, s in ((CASES, FIT, 'N'), (choices, FIT_NEW, 'N'),
                               ((*CASES, *choices), ((3, 1),), 'N'),
                               ((*CASES, *choices), TIP, 'S')):
        for m, z in settings:
            for d, v in pairs:
                yield d, v, m, s, z


def tip(root, cases, settings=TIP):
    from .gap_tipfit import solve
    from .gap_jobs import inputs
    import json
    import numpy as np
    for m, z in settings:
        cache = {}
        for d, v in cases:
            path = Path(root)/f'tip_{d}_{v}_P{m}_Z{z}.npz'
            if path.exists():
                continue
            print("start", path, flush=True)
            x, meta = solve(d, *inputs(root, d, v), m, level=z, budget=3., cache=cache)
            tmp = path.with_suffix('.pending.npz')
            np.savez_compressed(tmp, fields=x, meta=json.dumps(meta))
            tmp.replace(path)
            print(path, meta["dof"], round(meta["seconds"], 1), meta["residuals"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('bundle', 'beam', 'screen', 'confirm', 'fit', 'tip', 'mode', 'rich'))
    p.add_argument('--dest', type=Path, default=Path('.'))
    p.add_argument('--threads', type=int, default=5)
    a = p.parse_args()
    dest = a.dest.resolve()
    root = dest/'results'
    if a.phase == 'bundle':
        build(dest)
    elif a.phase == 'beam':
        for d in DEVICES:
            search(dest, d)
    elif a.phase == 'screen':
        for d in DEVICES:
            run(root, screens(root, d), a.threads)
    else:
        choices = [(d, v) for d, (v, _) in promote(root).items()]
        print('promoted', choices)
        if a.phase == 'confirm':
            run(root, jobs(root, choices), a.threads)
        elif a.phase == 'fit':
            fitted(root, CASES)
            fitted(root, choices, FIT_NEW)
            fitted(root, [*CASES, *choices], ((3, 1),))
        elif a.phase == 'mode':
            from .gap_mode import run as ablate
            ablate(root, [*CASES, *choices], threads=a.threads)
        elif a.phase == 'rich':
            from .gap_rich import run as enriched
            enriched(root, [*CASES, *choices])
        else:
            tip(root, [*CASES, *choices])


if __name__ == '__main__':
    main()
