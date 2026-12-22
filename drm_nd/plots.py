#!/usr/bin/env python
"""
Figures from finished run folders (reads config.yaml, errors.json, history.csv, slices.npz; never trains).

  python plots.py slices  runs/pilot --seed 0 --exact gaussian --out figs/pilot_slices.pdf
        one row per problem: exact u, computed u_theta, error u - u_theta on the plane x_3 = slice_z
  python plots.py lambda  runs/runB --metric L2_rel --out figs/error_vs_lambda.pdf
        error against the final lambda, mean over seeds with the min-max range, one line per problem,
        and a dashed reference line of slope -1 (the O(1/lambda) rate of hypothesis (H2))
  python plots.py history runs/pilot --seed 0 --out figs/pilot_history.pdf
        relative L2 error (from the training log) against training time, one panel per problem;
        vertical lines mark the start of each lambda stage

Colors: each problem keeps one color in every figure (fixed order below, colorblind-checked default palette).
Solution values use a one-hue sequential scale; signed errors a blue-red scale with a gray midpoint at zero.
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                         # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter  # noqa: E402
import numpy as np                                     # noqa: E402
import yaml                                            # noqa: E402

# fixed problem order, names and colors (categorical slots 1-5 of the validated default palette)
ORDER = [('clamped', None), ('simply_supported', None), ('cahn_hilliard', 'point'), ('cahn_hilliard', 'mean'),
         ('neumann_type', None)]
NAMES = {('clamped', None): 'clamped', ('simply_supported', None): 'simply supported',
         ('cahn_hilliard', 'point'): 'Cahn–Hilliard (point value)',
         ('cahn_hilliard', 'mean'): 'Cahn–Hilliard (mean value)', ('neumann_type', None): 'Neumann type'}
COLORS = {('clamped', None): '#257de0', ('simply_supported', None): '#f47230',
          ('cahn_hilliard', 'point'): '#00b894', ('cahn_hilliard', 'mean'): '#ee7fac',
          ('neumann_type', None): '#f2a600'}
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
SEQ = LinearSegmentedColormap.from_list('seq_blue', ['#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e'])
DIV = LinearSegmentedColormap.from_list('div_blue_red', ['#0e3d7e', '#338ced', '#efefef', '#ec4647', '#8f1d1e'])

plt.rcParams.update({'font.size': 9, 'axes.edgecolor': TEXT2, 'axes.labelcolor': TEXT, 'xtick.color': TEXT2,
                     'ytick.color': TEXT2, 'axes.titlesize': 9, 'legend.frameon': False})


def load_runs(root):
    runs = []
    for dirpath, _, files in os.walk(root):
        if 'errors.json' in files and 'config.yaml' in files:
            with open(os.path.join(dirpath, 'config.yaml')) as fh:
                cfg = yaml.safe_load(fh)
            with open(os.path.join(dirpath, 'errors.json')) as fh:
                err = json.load(fh)
            key = (cfg['problem'], cfg['ch_constraint'] if cfg['problem'] == 'cahn_hilliard' else None)
            runs.append({'dir': dirpath, 'cfg': cfg, 'err': err, 'key': key,
                         'final_lambda': cfg['lbfgs_stages'][-1][0]})
    if not runs:
        raise SystemExit(f'no finished runs under {root}')
    return runs


def select(runs, args):
    out = [r for r in runs if (args.exact is None or r['cfg']['exact'] == args.exact)
           and (args.dim is None or r['cfg']['dim'] == args.dim)
           and (args.tag is None or r['cfg'].get('tag', '') == args.tag)]
    if not out:
        raise SystemExit('no runs match the selection (--exact / --dim / --tag)')
    return out


def save(fig, path):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fig.savefig(path, bbox_inches='tight', dpi=200)
    print(f'wrote {path}')


# ------------------------------------------------------------------------------------------------
def fig_slices(runs, args):
    picked = {}
    for r in runs:
        if r['cfg']['seed'] == args.seed and r['key'] in NAMES:
            picked.setdefault(r['key'], r)          # one run per problem (first found)
    keys = [k for k in ORDER if k in picked]
    if not keys:
        raise SystemExit(f'no runs with seed {args.seed}')
    fig, axes = plt.subplots(len(keys), 3, figsize=(7.2, 2.15 * len(keys)), squeeze=False)
    for i, k in enumerate(keys):
        z = np.load(os.path.join(picked[k]['dir'], 'slices.npz'))
        u, v = z['u_exact'], z['u_net']
        e = u - v
        lo, hi = min(u.min(), v.min()), max(u.max(), v.max())
        emax = np.abs(e).max()
        ext = [0, 1, 0, 1]
        for j, (F, kw, title) in enumerate([(u, dict(cmap=SEQ, vmin=lo, vmax=hi), 'exact $u$'),
                                            (v, dict(cmap=SEQ, vmin=lo, vmax=hi), r'computed $u_\theta$'),
                                            (e, dict(cmap=DIV, vmin=-emax, vmax=emax), r'error $u-u_\theta$')]):
            ax = axes[i, j]
            im = ax.imshow(F.T, origin='lower', extent=ext, interpolation='bilinear', **kw)
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            cb.locator = MaxNLocator(4)
            cb.formatter = FuncFormatter(lambda x, _: '0' if abs(x) < 1e-14 else f'{x:.1e}')
            cb.update_ticks()
            cb.ax.tick_params(labelsize=6, colors=TEXT2)
            cb.outline.set_edgecolor(GRID)
            ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
            if i == 0:
                ax.set_title(title, color=TEXT)
            if j == 0:
                rel = picked[k]['err']['L2_rel']
                ax.set_ylabel(f'{NAMES[k]}\n(rel. $L^2$ error {rel:.1e})\n$x_2$', color=TEXT, fontsize=8)
            if i == len(keys) - 1:
                ax.set_xlabel('$x_1$')
    d = picked[keys[0]]['cfg']['dim']
    if d == 3:
        fig.suptitle(f"slice $x_3 = {float(np.load(os.path.join(picked[keys[0]]['dir'], 'slices.npz'))['z']):g}$",
                     color=TEXT, y=1.0)
    fig.tight_layout()
    save(fig, args.out)


# ------------------------------------------------------------------------------------------------
def fig_lambda(runs, args):
    by = defaultdict(lambda: defaultdict(list))
    for r in runs:
        if r['key'] in NAMES and r['err'].get(args.metric) is not None and r['err'].get('status') == 'ok':
            by[r['key']][r['final_lambda']].append(r['err'][args.metric])
    if not by:
        raise SystemExit(f'no finished runs with {args.metric}')
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    all_lam, all_val = [], []
    for k in [k for k in ORDER if k in by]:
        lams = np.array(sorted(by[k]))
        vals = [np.array(by[k][l]) for l in lams]
        mean = np.array([v.mean() for v in vals]); lo = np.array([v.min() for v in vals])
        hi = np.array([v.max() for v in vals]); n = min(len(v) for v in vals)
        ax.fill_between(lams, lo, hi, color=COLORS[k], alpha=0.18, linewidth=0)
        ax.plot(lams, mean, '-o', color=COLORS[k], lw=2, ms=5, mec='white', mew=1,
                label=f'{NAMES[k]} ({n} seed{"s" if n > 1 else ""})')
        all_lam += list(lams); all_val += list(mean)
    # reference slope -1 through the largest error at the smallest lambda
    l0, l1 = min(all_lam), max(all_lam)
    v0 = max(all_val)
    ax.plot([l0, l1], [v0, v0 * l0 / l1], '--', color=TEXT2, lw=1)
    ax.text(l1, v0 * l0 / l1, r'  slope $-1$', color=TEXT2, fontsize=7, va='center')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r'penalty parameter $\lambda$ (final stage)')
    ax.set_ylabel(args.metric.replace('_rel', '') + ' relative error')
    ax.grid(True, which='major', color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7, loc='best')
    fig.tight_layout()
    save(fig, args.out)


# ------------------------------------------------------------------------------------------------
def fig_history(runs, args):
    picked = {}
    for r in runs:
        if r['cfg']['seed'] == args.seed and r['key'] in NAMES and os.path.exists(os.path.join(r['dir'], 'history.csv')):
            picked.setdefault(r['key'], r)
    keys = [k for k in ORDER if k in picked]
    if not keys:
        raise SystemExit(f'no runs with seed {args.seed}')
    fig, axes = plt.subplots(1, len(keys), figsize=(2.3 * len(keys), 2.5), squeeze=False, sharey=True)
    for ax, k in zip(axes[0], keys):
        with open(os.path.join(picked[k]['dir'], 'history.csv')) as fh:
            rows = list(csv.DictReader(fh))
        x = [float(r['time_s']) for r in rows]          # wall-clock time: Adam epochs and L-BFGS steps differ in cost
        y = [float(r['l2_rel']) for r in rows]
        ax.plot(x, y, color=COLORS[k], lw=2)
        prev, stages = None, []
        for xi, r in zip(x, rows):
            stage = (r['phase'], r['lambda'])
            if stage != prev:
                if prev is not None:
                    ax.axvline(xi, color=TEXT2, lw=0.6, ls=':')
                stages.append(f"{'Adam' if r['phase'] == 'adam' else 'L-BFGS'} $\\lambda$={float(r['lambda']):g}")
            prev = stage
        ax.text(0.97, 0.97, 'stages (dotted lines):\n' + '\n'.join(stages), transform=ax.transAxes, fontsize=6,
                color=TEXT2, ha='right', va='top')
        ax.set_yscale('log'); ax.set_title(NAMES[k], color=TEXT)
        ax.set_xlabel('training time (s)')
        ax.grid(True, which='major', color=GRID, lw=0.6); ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    axes[0, 0].set_ylabel(r'relative $L^2$ error (monitor grid)')
    fig.tight_layout()
    save(fig, args.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('kind', choices=['slices', 'lambda', 'history'])
    ap.add_argument('root')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--exact', default=None)
    ap.add_argument('--dim', type=int, default=None)
    ap.add_argument('--tag', default=None)
    ap.add_argument('--metric', default='L2_rel', help='lambda plot: any relative error in errors.json')
    args = ap.parse_args()
    runs = select(load_runs(args.root), args)
    {'slices': fig_slices, 'lambda': fig_lambda, 'history': fig_history}[args.kind](runs, args)


if __name__ == '__main__':
    main()
