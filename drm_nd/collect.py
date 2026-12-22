#!/usr/bin/env python
"""
Gather finished runs into tables.

  python collect.py runs/runA                 -> runs/runA/all_runs.csv, runs/runA/summary.csv
  python collect.py runs/regression --compare-old
        also prints the regression table: mean / min / max over seeds next to the Dec 2026 numbers.

summary.csv groups runs that differ only in the seed, and gives mean, std, min, max and the number of seeds
for each error.  Relative errors are defined in drm/metrics.py.
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np
import yaml

GROUP = ['problem', 'dim', 'exact', 'sampling', 'ch_constraint', 'final_lambda', 'dtype', 'n_int', 'n_bdry',
         'width', 'depth', 'weight_bound', 'tag']
METRICS = ['L2_rel', 'L2_meanfree_rel', 'H1semi_rel', 'H2semi_rel', 'lap_rel', 'H2_rel', 'H2sum_rel', 'star_rel',
           'star_with_mean_rel', 'energy_gap', 'penalized_gap', 'max_abs_weight', 'runtime_s']

# Dec 2026 numbers: Paper2-DRM_Fourth_Order_Neumann/figures/3D Experiments/P*/errors.csv
# (H2 for P1-P3 is ||e|| + |e|_1 + |e|_2 ('H2sum' here); for P4 it is sqrt of the sum of squares ('H2'))
OLD = {'clamped': (0.019010850704521003, 0.030899222302498922, 'H2sum_rel'),
       'simply_supported': (0.021716131622786853, 0.06908075226519995, 'H2sum_rel'),
       'cahn_hilliard': (0.36449992082963, 0.24361932600050917, 'H2sum_rel'),
       'neumann_type': (0.020257340212738163, 0.07236263908713643, 'H2_rel')}


def load(root):
    rows = []
    for dirpath, _, files in os.walk(root):
        if 'errors.json' in files and 'config.yaml' in files:
            with open(os.path.join(dirpath, 'errors.json')) as fh:
                e = json.load(fh)
            with open(os.path.join(dirpath, 'config.yaml')) as fh:
                c = yaml.safe_load(fh)
            row = {'run': os.path.relpath(dirpath, root), 'seed': c['seed'], 'status': e.get('status')}
            for k in GROUP:
                row[k] = c.get(k, '')
            row['final_lambda'] = c['lbfgs_stages'][-1][0] if c['lbfgs_stages'] else c.get('adam_lambda')
            if c['problem'] != 'cahn_hilliard':
                row['ch_constraint'] = ''
            if e.get('L2_rel'):
                e['L2_meanfree_rel'] = e['L2_meanfree'] * e['L2_rel'] / e['L2'] if e['L2'] else None
            for k in METRICS:
                row[k] = e.get(k)
            rows.append(row)
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in GROUP)].append(r)
    out = []
    for key, rs in sorted(groups.items(), key=lambda kv: [str(x) for x in kv[0]]):
        s = dict(zip(GROUP, key))
        s['n_seeds'] = len(rs)
        s['n_failed'] = sum(r['status'] != 'ok' for r in rs)
        for m in METRICS:
            vals = np.array([r[m] for r in rs if r[m] is not None], dtype=float)
            if vals.size:
                s[m + '_mean'], s[m + '_std'] = vals.mean(), vals.std(ddof=1) if vals.size > 1 else 0.0
                s[m + '_min'], s[m + '_max'] = vals.min(), vals.max()
        out.append(s)
    return out


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('root')
    ap.add_argument('--compare-old', action='store_true')
    args = ap.parse_args()
    rows = load(args.root)
    if not rows:
        raise SystemExit(f'no finished runs under {args.root}')
    summ = summarize(rows)
    write_csv(os.path.join(args.root, 'all_runs.csv'), rows)
    write_csv(os.path.join(args.root, 'summary.csv'), summ)
    print(f'{len(rows)} runs, {len(summ)} groups -> {args.root}/all_runs.csv, summary.csv')
    if args.compare_old:
        print(f"\n{'problem':18s} {'variant':16s} {'sampling':8s} {'seeds':>5s} | {'rel L2  old':>12s} {'new mean [min, max]':>28s} |"
              f" {'rel H2  old':>12s} {'new mean [min, max]':>28s}")
        for s in summ:
            if s['problem'] not in OLD or s['exact'] != 'sinprod' or s['dim'] != 3:
                continue                      # the old numbers are for sin sin sin / (2 pi^2) in 3D only
            l2_old, h2_old, h2key = OLD[s['problem']]
            fmt = lambda m: (f"{s[m + '_mean']:.3e} [{s[m + '_min']:.2e}, {s[m + '_max']:.2e}]"
                             if m + '_mean' in s else 'n/a')
            variant = '/'.join(x for x in (s['ch_constraint'], s['tag']) if x) or '-'
            print(f"{s['problem']:18s} {variant:16s} {s['sampling']:8s} {s['n_seeds']:5d} | {l2_old:12.3e} {fmt('L2_rel'):>28s} |"
                  f" {h2_old:12.3e} {fmt(h2key):>28s}")
            if s['problem'] == 'cahn_hilliard':
                print(f"{'':18s} {'':16s} {'':8s} {'':5s} | {'mean-free L2':>12s} {fmt('L2_meanfree_rel'):>28s} |")


if __name__ == '__main__':
    main()
