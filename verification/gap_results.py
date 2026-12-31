"""Replay only checked fields. Keep promotion isolated from the confirmation support."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from reproduction import geometry
from . import conc_ledger
from .conc_inputs import ARCHIVE, KEYS
from .conc_batch import extended
from .conc_reversal import measure
from .neighbor_fields import masks
from .gap_model import ROOT, DEVICES, DEPTH, GOALS, metrics, feature
from .gap_campaign import jobs, fitted_jobs
from .gap_jobs import beam, label
from .gap_pick import promote, read_mac

OLD = ROOT/'data'/'conc3d'
DESIGN = ('cad', 'fab', 'new')


def sha(path):
    data = Path(path).read_bytes()
    if path.suffix in ('.py', '.md', '.csv', '.json'):
        data = data.replace(b'\r\n', b'\n')
    return hashlib.sha256(data).hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def old():
    with (OLD/'ledger.csv').open(encoding='utf8') as f:
        ledger = {r['label']: r for r in csv.DictReader(f)}
    with np.load(OLD/'fields.npz', allow_pickle=False) as data:
        for j in extended():
            k = label(*j)
            d, v, m, t, g, z = j
            u = data[k]
            conc_ledger.admit(j, ledger[k], u, data[k+'__p'] if z else None)
            if not z and t != 1600:
                continue  # extra closures with enlarged plate spacing are not open-gap 3D solves
            yield j, u if z else u*(t/800.)


def read_fit(path, j, key):
    d, v, m, s, z = j
    with np.load(path, allow_pickle=False) as data:
        require(set(data.files) == {'fields', 'meta'}, path)
        a, r = data['fields'], json.loads(str(data['meta']))
    src = ROOT/('gap_fitted.py' if s == 'N' else 'gap_tipfit.py')
    check = dict(device=d, key=key, archive=ARCHIVE, mesh=m, level=z, phase=0,
                 depth_um=1600, gap_um=DEPTH[s][1], chord=.012,
                 field_sha256=conc_ledger.digest(a), source_sha256=sha(src))
    if s == 'S':
        check['base_sha256'] = sha(ROOT/'gap_fitted.py')
        require(min(r['tip_trace_rms']) > 0 and r['sheet_min_quality'] > 0, path)
    require(all(r[k] == x for k, x in check.items()), (path, 'identity'))
    require(a.shape == (50, 50, 2, 2) and a.dtype == np.float64 and np.isfinite(a).all(), path)
    require(r['dof'] > r['trace_dof'] > 0 and r['triangles'] > 0 and r['min_quality'] > 0, path)
    tests = (*r['residuals'], r['local_res'], r['asym'], r['reciprocity'])
    avg = a.mean((0, 1))
    require(len(tests) == 5 and all(0 <= value < 1.e-7 for value in tests)
            and np.linalg.norm(avg-avg.T) < 1.e-7*np.linalg.norm(avg)
            and np.linalg.eigvalsh((avg+avg.T)/2).min() > 0, path)
    return r, a


def fit_name(j):
    d, v, m, s, z = j
    return f"{'fit' if s=='N' else 'tip'}_{d}_{v}_P{m}_Z{z}"


def fit_path(root, j):
    """Prefer all local repeats for a uniform fitted family, irrespective of metric."""
    file = fit_name(j)+'.npz'
    if (root/'paircheck'/file).is_file():
        return root/'paircheck'/file
    return root/file


def load(root, partial=False):
    root = Path(root)
    promot = promote(root)
    choices = [(d, v) for d, (v, _) in promot.items()]
    screen = [r for _, rows in promot.values() for r in rows]
    keys = {**KEYS, **{(r['device'], r['tag']): r['key'] for r in screen}}
    names = {f'beam_{d}' for d in DEVICES}
    layouts = {d: beam(root, d) for d in DEVICES}
    states, cost, fitted, gates = {}, [], [], {}

    def add(mode, d, v, m, t, g, z, u):
        s, = [s for s, q in DEPTH.items() if q == (t, g)]
        k = mode, m, z, s, d, v
        require(k not in states, k)
        states[k] = u

    for j, u in old():
        add('mac', *j, u)
    for j in jobs(root, choices):
        k = label(*j)
        require(k not in names, k)
        names.add(k)
        path = root/(k+'.npz')
        if partial and not path.exists():
            continue
        r, u = read_mac(path, j, keys[j[:2]])
        cost.append(r)
        if j[2] in (50, 60) and j[-1] == 0:
            gates[j[0], j[2]] = (j[1], r['key'], u/2.)
            continue
        add('mac', *j, u)
    repeated = []
    for j in fitted_jobs(choices):
        d, v, m, s, z = j
        k = fit_name(j)
        require(k not in names, k)
        names.add(k)
        path = fit_path(root, j)
        if partial and not path.exists():
            continue
        r, u = read_fit(path, j, keys[d, v])
        if path.parent != root:
            other, y = read_fit(root/path.name, j, keys[d, v])
            repeated.append(dict(label=k, device=d, variant=v, scenario=s, mesh=m, level=z,
                                 same_mesh=r['mesh_sha256'] == other['mesh_sha256'],
                                 local_mesh=r['mesh_sha256'], cloud_mesh=other['mesh_sha256'],
                                 local_field=r['field_sha256'], cloud_field=other['field_sha256'],
                                 cloud_seconds=other['seconds'], cloud_dof=other['dof'],
                                 cloud_max_res=max(other['residuals']), local_seconds=r['seconds'],
                                 relative_field=np.linalg.norm(u-y)/np.linalg.norm(u),
                                 max_abs=float(abs(u-y).max())))
        fitted.append(dict(label=k, variant=v, filename=path.relative_to(root).as_posix(), **r))
        add('fit', d, v, m, *DEPTH[s], z, u)
    actual = {p.stem for p in root.glob('*.npz')}
    if partial:
        print('Pending', len(names-actual), 'extra', sorted(actual-names))
    else:
        require(names == actual, ('Work plan mismatch', sorted(names ^ actual)))
    pts, rows = [], []
    for (mode, m, z, s, d, v), u in sorted(states.items()):
        if v == 'bg':
            continue
        blank = states[mode, m, z, s, 'uniform', 'bg']
        tag = 'new' if (d, v) in choices else v
        core = masks(geometry, d)[0]
        A, B = (t[core].mean(0) for t in (u, blank))
        base = dict(device=d, variant=tag, tag=v, method=mode, mesh=m, level=z,
                    scenario=s, key=keys[d, v])
        r = dict(**base, A=A, B=B, blank=blank, u=u)
        if tag in DESIGN:
            rows.append(r)
        q = measure(u, blank, d)
        q['G'] = q.pop('gain')
        q['signed'] = q['G']-GOALS[d]
        q['F'] = abs(q['signed'])
        q['L'] = np.hypot(q['E'], q['J'])
        for k, x in metrics(feature(d, u, blank), d).items():
            np.testing.assert_allclose(x, q[k], atol=2e-13, rtol=1e-11)
        a, b = DEPTH[s]
        pts.append(dict(base, depth_um=a, height_um=a-b, gap_um=b, **q,
                        **{c+i+j: X[ii, jj] for c, X in [('A', A), ('B', B)]
                           for ii, i in enumerate('xy') for jj, j in enumerate('xy')}))
    pts = with_losses(pts)
    tables = dict(screen=screen, mac=cost, fitted=fitted, points=pts)
    if repeated:
        tables['repeated'] = repeated
        if not partial:
            require({p.stem for p in (root/'paircheck').glob('*.npz') if not p.name.startswith('beam_')}
                    == {r['label'] for r in repeated}, 'Unexpected duplicate')
    if gates or not partial:
        from . import gap_gate
        tables.update(gap_gate.tables(gates))
    return tables, rows, layouts


def with_losses(pts):
    index = {(r['device'], r['tag'], r['method'], r['mesh'], r['level'], r['scenario']): r
             for r in pts}
    require(len(index) == len(pts), 'duplicate')
    for k, row in index.items():
        base = index.get((*k[:-1], 'N'))
        row['D'] = base['G']-row['G'] if base else ''
        row['db'] = row['b']-base['b'] if base else ''
    return pts
