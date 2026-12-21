#!/usr/bin/env python
"""
Write the list of run.py commands for a sweep (one command per line), plus one shell file per worker so that
each GPU works through its own share in sequence.

Examples (run from the drm_nd folder)
  # Phase 2, regression check: every problem with its old settings, 3 seeds, 4 GPUs
  python make_runs.py --name regression --regression --seeds 0-2 --gpus 0,1,2,3

  # Run A: every problem, new exact solution, 5 seeds (Cahn-Hilliard with both constraints)
  python make_runs.py --name runA --problems clamped simply_supported cahn_hilliard neumann_type \
      --exacts gaussian --ch-constraints point mean --seeds 0-4 --gpus 0,1,2,3

  # Run B: error vs lambda; continuation 200 -> x4 -> final lambda
  python make_runs.py --name runB --problems simply_supported --exacts gaussian --seeds 0-2 \
      --final-lambdas 200,800,3200,12800,51200,204800 --continuation 200,4,50,400 --gpus 0,1

Then, e.g.:   for f in sweeps/runA/worker_*.sh; do bash $f & done
(each worker skips runs that already finished, so a sweep can be restarted after an interruption).
"""
import argparse
import itertools
import os
import shlex

PROBLEMS = ['clamped', 'simply_supported', 'cahn_hilliard', 'neumann_type']


def parse_seeds(s):
    out = []
    for part in s.split(','):
        if '-' in part:
            a, b = part.split('-'); out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def continuation(final, start, factor, steps, final_steps):
    """Stages start, start*factor, ... (each `steps` L-BFGS steps) below `final`, then `final` (final_steps)."""
    stages, lam = [], start
    while lam < final * (1 - 1e-9):
        stages.append(f'{lam:g}:{steps}'); lam *= factor
    stages.append(f'{final:g}:{final_steps}')
    return ','.join(stages)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--name', required=True, help='sweep name: commands go to sweeps/<name>/, results to runs/<name>/')
    ap.add_argument('--config', nargs='+', default=['config/base.yaml'])
    ap.add_argument('--regression', action='store_true',
                    help='use config/regression/<problem>.yaml for each problem (Phase 2)')
    ap.add_argument('--problems', nargs='+', default=PROBLEMS, choices=PROBLEMS)
    ap.add_argument('--dims', nargs='+', type=int, default=[3])
    ap.add_argument('--exacts', nargs='+', default=None, help='default: what the config says')
    ap.add_argument('--ch-constraints', nargs='+', default=['point'], help='for cahn_hilliard only')
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--schedules', nargs='+', default=None, help="L-BFGS stage lists, e.g. '200:50,3200:50,64000:400'")
    ap.add_argument('--final-lambdas', default=None, help='comma list; used with --continuation')
    ap.add_argument('--continuation', default='200,4,50,400', help='start,factor,steps,final_steps')
    ap.add_argument('--extra', default='', help='extra run.py options added to every command')
    ap.add_argument('--gpus', default='0', help="comma list of GPU ids, or 'cpu'")
    ap.add_argument('--jobs-per-gpu', type=int, default=1, help='runs in parallel on each GPU')
    ap.add_argument('--python', default='python')
    args = ap.parse_args()

    if args.final_lambdas:
        st, fa, se, fs = args.continuation.split(',')
        schedules = [continuation(float(l), float(st), float(fa), int(se), int(fs))
                     for l in args.final_lambdas.split(',')]
    else:
        schedules = args.schedules or [None]

    workers = (['cpu'] if args.gpus == 'cpu' else [f'cuda:{g}' for g in args.gpus.split(',')]) * args.jobs_per_gpu
    out_root = os.path.join('runs', args.name)
    cmds = []
    for problem, d, seed, sched in itertools.product(args.problems, args.dims, parse_seeds(args.seeds), schedules):
        configs = list(args.config)
        if args.regression:
            configs += ['config/regression/common.yaml', f'config/regression/{problem}.yaml']
        for exact in (args.exacts or [None]):
            for chc in (args.ch_constraints if problem == 'cahn_hilliard' else [None]):
                c = [args.python, 'run.py', '--config', *configs, '--problem', problem, '--dim', str(d),
                     '--seed', str(seed), '--out-root', out_root]
                if exact: c += ['--exact', exact]
                if chc: c += ['--ch-constraint', chc]
                if sched: c += ['--lbfgs-stages', sched]
                cmds.append(' '.join(shlex.quote(x) for x in c) + (' ' + args.extra if args.extra else ''))

    sweep_dir = os.path.join('sweeps', args.name)
    os.makedirs(sweep_dir, exist_ok=True)
    with open(os.path.join(sweep_dir, 'commands.txt'), 'w') as fh:
        fh.write('\n'.join(cmds) + '\n')
    for k, dev in enumerate(workers):
        mine = cmds[k::len(workers)]
        with open(os.path.join(sweep_dir, f'worker_{k}.sh'), 'w') as fh:
            fh.write(f'#!/bin/bash\n# {len(mine)} runs on {dev}; a failed run does not stop the others\n')
            fh.write('cd "$(dirname "$0")/../.."\n')
            for c in mine:
                fh.write(f'{c} --device {dev}\n')
    print(f'{len(cmds)} runs -> {sweep_dir}/commands.txt and {len(workers)} worker files '
          f'({", ".join(sorted(set(workers)))}); results in {out_root}/')


if __name__ == '__main__':
    main()
