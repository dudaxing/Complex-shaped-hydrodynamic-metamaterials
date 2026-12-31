"""Arm ablations, direct predictions, controls, and matched non-degradation tests."""
from collections import defaultdict
import numpy as np
from .gap_model import Transfer, train, STATES, GOALS, metrics, feature
from .gap_jobs import shortlist
from .gap_pick import corrected, CAP
from .gap_jobs import label, job
from .conc_study import closure

CHANNELS = ('G', 'F', 'b', 'E', 'J', 'L')
LOSSES = ('F', 'b', 'E', 'J', 'L', 'D', 'worst_amplitude', 'dP_Pa')
TIE = 1.e-12


def direction(x):
    return 1 if x > TIE else -1 if x < -TIE else 0


def designs(bank, layouts, screen):
    """Check scores all the way through reassembly, and export each modified site."""
    winners = {(r['device'], r['tag']) for r in screen if r['advanced']}
    for d, rows in layouts.items():
        tr = Transfer(d, train(bank, d))
        center = rows['cad'][0]['center']
        np.testing.assert_allclose(center, tr.base, atol=1e-12)
        kind, par = rows['cad'][1]
        for v, (r, (sid, p), _) in rows.items():
            if 'arm' not in r:
                continue
            z = corrected(d, rows, bank, v)
            for w, score in [(np.asarray(r['tangent']), 'linear_score'), (z, 'reassembled_score')]:
                y = tr.objective(d, tr.base, w[None, :], r['arm'])[0]
                np.testing.assert_allclose(y, r[score], atol=2.e-12)
            changes = (kind != sid) | (par != p).any(axis=-1)
            if int(changes.sum()) != r['radius']:
                raise ValueError('radius')
            common = dict(device=d, tag=v, arm=r['arm'], key=r['key'],
                          screened=v in shortlist(rows), advanced=(d, v) in winners)
            pred = metrics(tr.predict(z, [(30, 'N'), (16, 'N'), (16, 'S'), (16, 'R')]), d)
            yield 'beam', dict(**{k: x for k, x in r.items() if k not in common},
                               **common, G30=pred['G'][0], b30=pred['b'][0],
                               F30=pred['F'][0], E30=pred['E'][0], b16S=pred['b'][2],
                               D16S=pred['G'][1]-pred['G'][2], D16R=pred['G'][1]-pred['G'][3])
            for i, j in np.argwhere(changes):
                yield 'edits', dict(common, i=i, j=j, kind0=kind[i, j], kind=sid[i, j],
                                    params0=par[i, j].tolist(), params=p[i, j].tolist())


def predictors(d, bank, rows, v, exact):
    anchors = train(bank, d)
    z = corrected(d, rows, bank, v)
    ops = {name: Transfer(d, anchors, name) for name in ('identity', 'scale', 'secant')}
    yield 'cad', ops['secant'], anchors[0, 0], anchors[0, 0]
    yield 'planar30', None, z, anchors[0, 0]
    yield 'closure30', None, z, anchors[0, 0]
    yield 'tangent', ops['secant'], np.array(rows[v][0]['tangent']), anchors[0, 0]
    for method, f in ops.items():
        yield method, f, z, anchors[0, 0]
    if exact is not None:
        yield 'secant_oracle2d', ops['secant'], exact, anchors[0, 0]


def predictions(bank, layouts, tables, records):
    exact = {r['device']: feature(r['device'], r['u'], r['blank']) for r in records
             if (r['method'], r['mesh'], r['level'], r['variant']) == ('mac', 30, 0, 'new')}
    pts = {(r['device'], r['tag'], r['mesh'], r['scenario']): r for r in tables['points']
           if r['method'] == 'mac' and r['level'] == 1}
    for item in tables['screen']:
        d, v = item['device'], item['tag']
        blank = bank[label(*job("uniform", "bg", 30, "N", 0))]
        cad30 = bank[label(*job(d, "cad", 30, "N", 0))]
        trial30 = cad30+(layouts[d][v][2]-layouts[d]['cad'][2])
        for name, op, z, ref in predictors(d, bank, layouts[d], v, exact.get(d) if item['advanced'] else None):
            for (dev, tag, m, s), p in pts.items():
                if d != dev or tag != v:
                    continue
                if name == 'closure30' and s not in ('N', 's', 'S'):
                    continue
                src = {8: 10, 18: 16, 36: 30}.get(m, m)
                if (src, s) not in STATES:
                    raise ValueError((m, s))
                def predict(t, field):
                    if name == 'closure30':
                        g = {'N': 0, 's': .1, 'S': .2}[s]
                        return np.stack([feature(d, closure(field, 2., g), closure(blank, 2., g)), t])
                    return np.stack([t, t]) if op is None else op.predict(t, [(src, s), (src, 'N')])
                out = predict(z, trial30)
                ctrl = metrics(predict(ref, cad30), d)
                miss = min(np.linalg.eigvalsh([[x[0], x[1]], [x[1], x[2]]])[0] for x in out)
                a = metrics(out, d)
                y = {k: a[k][0] for k in CHANNELS}
                if s != 'N' and p['D'] != '':
                    y['D'] = a['G'][1]-a['G'][0]
                    ctrl['D'] = [ctrl['G'][1]-ctrl['G'][0]]
                phase = ('screen' if (m == 10 and s in ('N', 'S')) else
                         'extra_grid' if m != src else 'confirm')
                r = dict(device=d, tag=v, model=name, mesh=m, donor=src, scenario=s, phase=phase,
                         advanced=item['advanced'], min_gram_eigenvalue=miss)
                cad = pts[d, 'cad', m, s]
                for k, val in y.items():
                    r[k], r['pred_'+k], r['err_'+k] = p[k], val, val-p[k]
                    r['ref_'+k] = cad[k]
                    r['pred_ref_'+k] = ctrl[k][0]
                    shift = val-ctrl[k][0]
                    r['err_shift_'+k] = shift-(p[k]-cad[k])
                    r['rank_'+k] = int(direction(shift) == direction(p[k]-cad[k]))
                    r['tie_'+k] = int(direction(shift) == 0)
                yield r


def errors(pred):
    groups = defaultdict(list)
    for r in pred:
        for k in (*CHANNELS, 'D'):
            if k in r:
                for d in ('both', r['device']):
                    groups[d, r['phase'], r['model'], k].append(r)
    for (d, phase, model, k), rows in sorted(groups.items()):
        err = np.array([r['err_'+k] for r in rows])
        yield dict(device=d, phase=phase, model=model, metric=k, n=len(rows), bias=err.mean(),
                   mae=abs(err).mean(), maximum=max(abs(err)), rmse=np.sqrt(np.mean(err**2)),
                   mae_shift=np.mean([abs(r['err_shift_'+k]) for r in rows]),
                   ties=sum(r['tie_'+k] for r in rows), sign_hits=sum(r['rank_'+k] for r in rows))


def comparisons(points):
    systems = defaultdict(dict)
    for p in points:
        if p['variant'] in ('new', 'cad', 'fab'):
            systems[p['device'], p['method'], p['mesh'], p['level'], p['scenario']][p['variant']] = p
    for (d, mode, m, z, s), row in sorted(systems.items()):
        for v, ref in (('new', 'cad'), ('new', 'fab'), ('cad', 'fab')):
            if v not in row or ref not in row:
                continue
            r, b = row[v], row[ref]
            diff = {k: r[k]-b[k] for k in ('G', *LOSSES, 'db') if r[k] != '' and b[k] != ''}
            ok = [k for k in CAP if k in diff and (k != 'D' or s != 'N')]
            yield dict(device=d, variant=v, reference=ref, method=mode, mesh=m, level=z,
                       scenario=s, **{'delta_'+k: x for k, x in diff.items()},
                       no_regress=all(diff[k] <= 0 for k in ok),
                       cap_ok=all(diff[k] <= CAP[k] for k in ok),
                       missing_D=s != 'N' and 'D' not in diff,
                       loss_and_b=s != 'N' and 'D' in diff and max(diff['D'], diff['b']) < 0)


def worst(points):
    groups = defaultdict(dict)
    for r in points:
        if r['level'] > 0 and r['variant'] in ('new', 'cad', 'fab'):
            groups[r['device'], r['method'], r['mesh'], r['level']][r['variant'], r['scenario']] = r
    for (d, mode, m, z), group in sorted(groups.items()):
        for states in ('NS', 'NSR', 'NsSrR'):
            if not all((v, s) in group for s in states for v in ('cad', 'new', 'fab')):
                continue
            for v in ('cad', 'new', 'fab'):
                roi = [group[v, s] for s in states]
                summary = {}
                for k in LOSSES:
                    peak = max(roi, key=lambda r: r[k])
                    summary['max_'+k], summary['at_'+k] = peak[k], peak['scenario']
                yield dict(device=d, variant=v, method=mode, mesh=m, level=z, support=states,
                           F_nominal=roi[0]['F'], relative_F=summary['max_F']/GOALS[d], **summary)


def validation(pred):
    """Per-device empirical M10 maxima, tested on locked layouts only."""
    rows = [r for r in pred if r['model'] == 'secant']
    for k, tol in CAP.items():
        for r in rows:
            if r['phase'] == 'screen' or k not in r:
                continue
            sample = [abs(q['err_shift_'+k]) for q in rows if q['phase'] == 'screen'
                      and q['device'] == r['device'] and k in q]
            radius = max(sample)
            shift = r['pred_'+k]-r['pred_ref_'+k]
            change = r[k]-r['ref_'+k]
            yield dict(device=r['device'], tag=r['tag'], phase=r['phase'], metric=k,
                       mesh=r['mesh'], scenario=r['scenario'], count=len(sample),
                       predicted=shift, actual=change, error=shift-change, radius=radius,
                       covered=abs(shift-change) <= radius, cap=tol, point_pass=shift <= tol,
                       reserved_pass=shift+radius <= tol, actual_pass=change <= tol)


def sensitivity(screen):
    """One-coordinate weight thresholds between every pair of eligible designs."""
    for chosen in screen:
        if not (chosen['advanced'] and chosen['screen_ok']):
            continue
        for v in screen:
            if v['device'] != chosen['device'] or v['advanced'] or not v['screen_ok']:
                continue
            for k, t in CAP.items():
                slope = (v[k]-chosen[k])/t*(1 if k in ('D', 'b') else .25)
                margin = v['score']-chosen['score']
                crossing = 1-margin/slope if slope != 0 else -1
                yield dict(device=v['device'], winner=chosen['tag'], challenger=v['tag'],
                           margin=margin, metric=k, slope=slope,
                           tie_multiplier=crossing if crossing >= 0 else '',
                           beats_incumbent=chosen['score'] < 0)
