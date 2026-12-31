"""Publication plots from the accepted tables. No extrapolated points."""
import csv
from pathlib import Path
import numpy as np

from .gap_model import DEVICES, GOALS, DATA

NAMES = {'comp_conc': 'Complex', 'circ_conc': 'Circular'}
INK = '#133451'
TEAL = '#087f78'
OCHRE = '#bc5226'
GRAY = '#657688'


def series(dest, name):
    with (dest/(name+'.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def plot(dest=DATA):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    dest = Path(dest)
    pts = series(dest, 'points')
    by = {(r['device'], r['method'], int(r['mesh']), r['scenario'], r['variant']): r
          for r in pts if r['level'] == '1'}
    method = [('mac', v) for v in (10, 12, 16, 18, 20, 30, 36)]+[('fit', v) for v in (3, 4, 6, 8)]
    gap = [('mac', v) for v in (10, 12, 16, 18)]+[('fit', v) for v in (3, 4)]
    handles = [(v, name, color, marker) for v, name, color, marker in
               [('fab', 'fab control', GRAY, 's'), ('cad', 'Locked CAD', INK, 'o'),
                ('new', 'R6 finalist', TEAL, 'D')]]
    with mpl.rc_context({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': '#ccd5de',
                         'xtick.color': INK, 'ytick.color': INK, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.spines.left': False, 'ytick.major.size': 0}):
        fig, axs = plt.subplots(3, 2, figsize=(12.6, 10.1))
        fig.subplots_adjust(left=.078, bottom=.104, top=.855, right=.973, hspace=.43, wspace=.19)
        fig.text(.047, .949, 'Concentrator response across two discretizations', weight='bold', size=18)
        fig.text(.047, .917, 'Open sides   /   two pressure gradients   /   each layout normalized by its matched blank',
                 color=GRAY, size=11)
        fig.legend(handles=[Line2D([], [], marker=m, label=t, color=c, ls='', ms=6)
                            for _, t, c, m in handles], loc='upper right',
                   bbox_to_anchor=(.979, .935), ncol=3, frameon=False, columnspacing=.8)
        for j, d in enumerate(DEVICES):
            axs[0, j].set_title(NAMES[d]+' concentrator', weight='bold', fontsize=13, loc='left', pad=10)
            for i, (grids, state, key, title) in enumerate([
                    (method, 'N', 'G', r'Nominal  $10^3(G-\gamma)$'),
                    (gap, 'S', 'D', r'Short-post loss  $10^3 D$'),
                    (gap, 'S', 'b', r'Nonconformity  $10^3 b$')]):
                ax = axs[i, j]
                mid = sum(s == 'mac' for s, _ in grids)
                ax.set_axisbelow(True)
                ax.grid(axis='y', color='#e7ecf2')
                ax.axvspan(mid-.5, len(grids)-.5, color='#f5eee4', alpha=.8, zorder=-2)
                ax.set_ylabel(title)
                xs = np.arange(len(grids))
                ax.set_xticks(xs, [('M' if k == 'mac' else 'P')+str(m) for k, m in grids])
                ax.set_xlim(-.5, len(xs)-.5)
                for k, (v, _, c, marker) in enumerate(handles):
                    values = np.array([float(by[d, mode, m, state, v][key]) for mode, m in grids])
                    offset = GOALS[d] if key == 'G' else 0.
                    ax.scatter(xs+(k-1)*.17, 1e3*(values-offset), marker=marker, s=35, color=c,
                               edgecolor='white', linewidth=.45, zorder=4)
                if i == 0:
                    ax.axhline(0, ls='--', c=OCHRE, lw=1)
                elif i == 2:
                    ax.set_ylim(bottom=0)
        fig.text(.049, .044, 'M  staggered cut-wall grid      P  fitted finite elements (shaded)      S  160 µm shorter posts under a fixed lid',
                 weight='bold')
        fig.text(.049, .021, 'The two horizontal indices are not equivalent. The primary P-gap runs omit the tip exponential. See the paired mode tests.',
                 color=GRAY)
        fig.savefig(dest/'response.png', dpi=175)
        plt.close(fig)

        fig, axs = plt.subplots(2, 2, figsize=(12.7, 7.7))
        fig.subplots_adjust(left=.086, right=.975, bottom=.15, top=.813, wspace=.2, hspace=.46)
        fig.text(.045, .934, 'Does the finalist reduce the sensitivity to shorter posts?', weight='bold', size=17)
        fig.text(.045, .89, 'Change from the locked design in each matched calculation. Lower is better for both quantities.',
                 color=GRAY, size=11)
        for j, d in enumerate(DEVICES):
            axs[0, j].set_title(NAMES[d]+' concentrator', weight='bold', loc='left', size=13, pad=9)
            for i, (key, lab) in enumerate([('D', 'Increment in loss'), ('b', 'Increment in nonconformity')]):
                ax = axs[i, j]
                y = np.array([float(by[d, mode, m, 'S', 'new'][key])-float(by[d, mode, m, 'S', 'cad'][key])
                              for mode, m in gap])*1.e6
                ax.set_axisbelow(True)
                ax.grid(axis='y', color='#e7ecf2')
                ax.axhline(0, color=INK, lw=.9)
                xs = np.arange(len(gap))
                ax.set_xticks(xs, [('M' if k == 'mac' else 'P')+str(m) for k, m in gap])
                ax.set_ylabel(lab+r'  $\times 10^6$')
                bars = ax.bar(xs, y, width=.64, color=[TEAL if v < 0 else OCHRE for v in y])
                ax.bar_label(bars, labels=[f'{v:+.1f}' for v in y], padding=4, fontsize=9)
                ax.margins(y=.24)
                low, high = ax.get_ylim()
                ax.set_ylim(min(low, -.17*max(abs(y))), max(high, .17*max(abs(y))))
                ax.axvline(3.5, color='#d0d6df', ls=':')
        fig.text(.05, .062, 'Green  decrease      Orange  increase      M10  screening      Remaining grids  confirmation', weight='bold')
        fig.text(.05, .03, 'All values use a fixed lid and a 160 µm gap. Changes compare layouts at the same mesh and vertical approximation.',
                 color=GRAY)
        fig.savefig(dest/'increments.png', dpi=175)
        plt.close(fig)


if __name__ == '__main__':
    plot()
