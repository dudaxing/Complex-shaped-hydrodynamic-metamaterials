"""Offline check: python -B -m verification.gap_publish. No full solves required."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile
import numpy as np

from . import gap_assess as assess
from . import gap_results as results
from . import gap_limit, gap_mechanism, gap_energy, gap_mode, gap_rich
from .gap_model import ROOT, DATA, DEVICES
from .gap_results import require, sha, OLD
from .conc_inputs import ARCHIVE

ORIGIN = '5202573efc69dbefd57355611ce2ecccd0cc03b8'
CONTROL = ('inputs.npz', 'ledger.csv', 'fields.npz', 'reversal_panel.csv')


def tables(root, partial=False):
    t, rows, layouts = results.load(root, partial)
    with np.load(OLD/'fields.npz', allow_pickle=False) as bank:
        for k, item in assess.designs(bank, layouts, t['screen']):
            t.setdefault(k, []).append(item)
        t['prediction'] = list(assess.predictions(bank, layouts, t, rows))
    t['errors'] = list(assess.errors(t['prediction']))
    t['validation'] = list(assess.validation(t['prediction']))
    t['sensitivity'] = list(assess.sensitivity(t['screen']))
    t['changes'] = list(assess.comparisons(t['points']))
    t['worst'] = list(assess.worst(t['points']))
    t.update(gap_mechanism.tables(rows))
    t.update(gap_energy.tables(rows, layouts))
    t.update(gap_limit.tables(rows))
    t.update(gap_mode.tables(root, rows, layouts, partial=partial))
    t.update(gap_rich.tables(root, rows, layouts, partial=partial, mode_effects=t['mode_effect']))
    t['cost'] = costs(root, t, layouts)
    return t


def costs(root, tables, layouts):
    costs = []
    for d in (*DEVICES, 'uniform'):
        if d in DEVICES:
            rows = layouts[d]
            c = rows['cad'][0]
            with np.load(root/f'beam_{d}.npz') as bank:
                wall = float(bank['seconds'])
            costs.append(dict(device=d, method='R6', level=6, cases=len(rows),
                              rhs=2*len(rows)+c['adj_columns'], seconds=wall,
                              blocks=c['tiles'], moves=c['moves'], adj_columns=c['adj_columns'],
                              evaluations=sum(x[0].get('score_evals', 0) for x in rows.values()),
                              max_res=max([c['adj_residual']]+[r['residual'] for r, _, _ in rows.values()])))
        for method in ('mac', 'fitted', 'mode_cost', 'rich_cost'):
            picked = [r for r in tables[method] if r['device'] == d]
            body_fitted = method in ('fitted', 'rich_cost')
            for level in sorted({r['level'] for r in picked}):
                batch = [r for r in picked if r['level'] == level]
                costs.append(dict(device=d, method=method, level=level, cases=len(batch),
                                  rhs=2*len(batch), seconds=sum(r['seconds'] for r in batch),
                                  max_dof=max(r['dof' if body_fitted else 'ndof'] for r in batch),
                                  peak_mib='' if body_fitted else max(r['peak_mib'] for r in batch),
                                  max_res=max(max(r['residuals']) if body_fitted else
                                              max(r['residual_x'], r['residual_y']) for r in batch)))
    return costs


def cell(x):
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, (list, dict, tuple)):
        return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False)
    if isinstance(x, float):
        require(math.isfinite(x), 'Nonfinite export')
    return '' if x is None else str(x)


def same(x, y):
    if x == y:
        return True
    try:
        a, b = float(x), float(y)
    except ValueError:
        return False
    return math.isclose(a, b, rel_tol=2.e-9, abs_tol=2.e-11)


def emit(dest, t, check=False):
    dest.mkdir(parents=True, exist_ok=True)
    for k, rows in t.items():
        if not rows:
            continue
        path = dest/(k+'.csv')
        columns = list(dict.fromkeys(name for r in rows for name in r))
        if check:
            with path.open(encoding='utf8', newline='') as f:
                reader = csv.DictReader(f)
                require(reader.fieldnames == columns, (k, 'columns'))
                for i, (raw, row) in enumerate(zip(reader, rows, strict=True)):
                    for name in columns:
                        x = cell(row.get(name))
                        require(same(raw[name], x), (k, i, name, raw[name], x))
        else:
            with path.open('w', encoding='utf8', newline='') as f:
                writer = csv.DictWriter(f, columns, lineterminator='\n')
                writer.writeheader()
                for row in rows:
                    writer.writerow({key: cell(v) for key, v in row.items()})


def pack(dest, root):
    path = dest/'solves.zip'
    files = sorted((*root.glob('*.npz'), *(root/'reduced').glob('*.npz'),
                    *(root/'rich').glob('*.npz'), *(root/'paircheck').glob('fit_*.npz'),
                    *(root/'paircheck').glob('tip_*.npz')))
    with zipfile.ZipFile(path, 'w') as stream:
        for f in files:
            info = zipfile.ZipInfo(f.relative_to(root).as_posix())
            stream.writestr(info, f.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    return {f.relative_to(root).as_posix(): sha(f) for f in files}


def origin(catalog, archive=None):
    cloud = {}
    if archive is not None:
        with zipfile.ZipFile(archive) as z:
            cloud = {name.removeprefix('results/'): hashlib.sha256(z.read(name)).hexdigest()
                     for name in z.namelist() if name.startswith('results/') and name.endswith('.npz')}
        require(all(catalog.get(k) == v for k, v in cloud.items()), 'migration mismatch')
    return [dict(case=name, sha256=key, host='colab_cpu' if name in cloud else 'local_cpu')
            for name, key in catalog.items()]


def unpack(dest, root, catalog):
    with zipfile.ZipFile(dest/'solves.zip') as z:
        names = z.namelist()
        require(len(names) == len(catalog) and set(names) == set(catalog), 'case set')
        for name in names:
            path = Path(name)
            require(not path.is_absolute() and path.parent in (Path('.'), Path('reduced'), Path('rich'), Path('paircheck'))
                    and path.suffix == '.npz', name)
            file = root/path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(z.read(name))
            require(sha(file) == catalog[name], name)


def manifest(dest, tables, catalog):
    src = sorted([*ROOT.glob('gap_*.py'), *ROOT.glob('conc_*.py'), ROOT/'neighbor_fields.py',
                  ROOT/'lid_limit_fem.py', ROOT/'lid_limit_nested.py'])
    files = sorted([*dest.glob('*.csv'), dest/'gate_sources.npz', dest/'solves.zip', *dest.glob('*.png')])
    return dict(origin=ORIGIN, archive=ARCHIVE, inputs={k: sha(OLD/k) for k in CONTROL},
                sources={f.name: sha(f) for f in src}, files={f.name: sha(f) for f in files},
                rows={k: len(x) for k, x in tables.items()}, cases=catalog)


def check(dest=DATA):
    expected = json.loads((dest/'manifest.json').read_text(encoding='utf8'))
    require(expected['files']['solves.zip'] == sha(dest/'solves.zip'), 'solves.zip')
    with TemporaryDirectory() as d:
        root = Path(d)
        unpack(dest, root, expected['cases'])
        with (dest/'origin.csv').open(encoding='utf8') as f:
            hosts = list(csv.DictReader(f))
        require(len(hosts) == len(expected['cases']) and all(
                r['host'] in ('colab_cpu', 'local_cpu') for r in hosts)
                and {r['case']: r['sha256'] for r in hosts} == expected['cases'], 'origin')
        t = tables(root)
        require(manifest(dest, t, expected['cases']) == expected, 'Hashes or counts changed')
        emit(dest, t, True)
        return t


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--publish', type=Path)
    group.add_argument('--preview', type=Path)
    p.add_argument('--cloud', type=Path, help='Optional authenticated pre-migration snapshot')
    a = p.parse_args()
    if a.publish or a.preview:
        root = a.publish or a.preview
        dest = DATA if a.publish else root.parent/'preview'
        t = tables(root, partial=bool(a.preview))
        emit(dest, t)
        if a.publish:
            from .gap_plot import plot
            plot(dest)
            catalog = pack(dest, root)
            origins = origin(catalog, a.cloud)
            for r in origins:
                if r['host'] == 'colab_cpu' and r['case'].startswith(('fit_', 'tip_')):
                    require('paircheck/'+r['case'] in catalog, 'Missing same-platform repeat')
            emit(dest, {'origin': origins})
            data = manifest(dest, t, catalog)
            (dest/'manifest.json').write_bytes((json.dumps(data, sort_keys=True, indent=2)+'\n').encode())
    else:
        t = check()
    print({k: len(rows) for k, rows in t.items()})


if __name__ == '__main__':
    main()
