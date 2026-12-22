#!/usr/bin/env python
"""
One Deep Ritz run.  Settings come from YAML files (later files override earlier ones), then from
command-line options (which override the files).  Every run writes to its own folder:

    <out_root>/<problem>_d<d>_<exact>_<sampling>[_<ch_constraint>]_lam<final lambda>[_<tag>]_seed<seed>/
        config.yaml      all settings actually used
        log.txt          training log
        history.csv      loss terms and relative L2 error during training
        errors.json      final errors (see drm/metrics.py), status, run time
        model_final.pt   final network weights
        slices.npz       exact and network values on a plane, for plotting

Examples
    python run.py --config config/base.yaml config/regression/clamped.yaml --seed 0 --device cuda:0
    python run.py --config config/base.yaml --problem cahn_hilliard --exact gaussian --ch-constraint mean \
                  --lbfgs-stages 200:50,3200:50,64000:400 --seed 3 --device cuda:1

A run whose folder already holds errors.json is skipped (use --overwrite to redo it), so a command list
can simply be started again after an interruption.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import yaml

from drm.exact import ExactSolution
from drm.metrics import evaluate, eval_points, slices
from drm.model import MLP
from drm.problems import PROBLEMS
from drm.sampling import make_training_points, gauss_interior

# option name -> type.  Every option can also be set in the YAML files (with '_' instead of '-').
OPTIONS = {
    'problem': str, 'dim': int, 'exact': str, 'exact_center': str, 'exact_width': float,
    'sampling': str, 'n_int': int, 'n_bdry': int, 'n_pairs': int, 'gauss_q': int,
    'width': int, 'depth': int, 'dtype': str, 'seed': int,
    'ch_constraint': str, 'ch_point': str, 'same_face_only': 'bool',
    'adam_epochs': int, 'adam_lr': float, 'adam_scheduler': str, 'plateau_factor': float,
    'plateau_patience': int, 'adam_lambda': float,
    'lbfgs_stages': str, 'lbfgs_max_iter': int, 'lbfgs_history': int, 'lbfgs_tol_grad': float,
    'lbfgs_tol_change': float, 'stop_on_stall': 'bool', 'lbfgs_converge_tol': float, 'init_model': str, 'weight_bound': float,
    'log_every': int, 'log_every_lbfgs': int,
    'eval_grid': str, 'eval_q': int, 'eval_res': int, 'eval_qb': int, 'eval_pairs': int, 'eval_seed': int,
    'slice_z': float, 'device': str, 'out_root': str, 'tag': str,
}


def parse_bool(s):
    return str(s).lower() in ('1', 'true', 'yes', 'y', 'on')


def parse_stages(s):
    """'200:50,3200:50,64000:400' -> [[200.0, 50], [3200.0, 50], [64000.0, 400]]"""
    if isinstance(s, list):
        return [[float(a), int(b)] for a, b in s]
    return [[float(a), int(b)] for a, b in (item.split(':') for item in s.split(','))]


def parse_floats(s):
    if isinstance(s, (list, tuple)):
        return [float(x) for x in s]
    return [float(x) for x in str(s).split(',')]


def build_config(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', nargs='+', default=['config/base.yaml'], help='YAML files, later ones override')
    ap.add_argument('--overwrite', action='store_true', help='redo a run whose errors.json already exists')
    for name, typ in OPTIONS.items():
        ap.add_argument('--' + name.replace('_', '-'), dest=name, default=None,
                        type=(parse_bool if typ == 'bool' else typ))
    args = ap.parse_args(argv)

    cfg = {}
    for path in args.config:
        with open(path) as fh:
            cfg.update(yaml.safe_load(fh) or {})
    for name in OPTIONS:
        if getattr(args, name) is not None:
            cfg[name] = getattr(args, name)

    cfg['lbfgs_stages'] = parse_stages(cfg['lbfgs_stages'])
    cfg['exact_center'] = parse_floats(cfg['exact_center'])
    d = cfg['dim']
    cfg['ch_point'] = parse_floats(cfg['ch_point']) if cfg.get('ch_point') else [0.5] * d
    if cfg['problem'] not in PROBLEMS:
        raise SystemExit(f"--problem must be one of {sorted(PROBLEMS)}")
    if cfg['problem'] != 'clamped':
        cfg['n_pairs'] = 0
    cfg['overwrite'] = args.overwrite
    return cfg


def run_name(cfg):
    final_lam = cfg['lbfgs_stages'][-1][0] if cfg['lbfgs_stages'] else cfg['adam_lambda']
    parts = [cfg['problem'], f"d{cfg['dim']}", cfg['exact'], cfg['sampling']]
    if cfg['problem'] == 'cahn_hilliard':
        parts.append(cfg['ch_constraint'])
    parts.append(f"lam{final_lam:g}")
    if cfg.get('tag'):
        parts.append(cfg['tag'])
    parts.append(f"seed{cfg['seed']}")
    return '_'.join(parts)


def main(argv=None):
    cfg = build_config(argv)
    out = os.path.join(cfg['out_root'], run_name(cfg))
    if os.path.exists(os.path.join(out, 'errors.json')) and not cfg['overwrite']:
        print(f"skip (already done): {out}")
        return
    os.makedirs(out, exist_ok=True)
    logfile = open(os.path.join(out, 'log.txt'), 'w')

    def log(msg):
        print(msg); logfile.write(msg + '\n'); logfile.flush()

    with open(os.path.join(out, 'config.yaml'), 'w') as fh:
        yaml.safe_dump({k: v for k, v in cfg.items() if k != 'overwrite'}, fh, sort_keys=True)

    dtype = {'float32': torch.float32, 'float64': torch.float64}[cfg['dtype']]
    device = torch.device(cfg['device'])
    torch.manual_seed(cfg['seed'])
    d = cfg['dim']
    log(f"run {out}\ndevice {device} ({torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'}), "
        f"dtype {cfg['dtype']}, torch {torch.__version__}")

    exact = ExactSolution(cfg['exact'], d, center=cfg['exact_center'], width=cfg['exact_width'])
    pts = make_training_points(cfg, d, cfg['seed'], dtype, device)
    problem = PROBLEMS[cfg['problem']](exact, pts, cfg)
    net = MLP(d, cfg['width'], cfg['depth']).to(device=device, dtype=dtype)
    if cfg.get('init_model'):
        net.load_state_dict(torch.load(cfg['init_model'], map_location=device))
        net.to(dtype=dtype)
        log(f"starting from the weights in {cfg['init_model']}")
    log(f"problem {cfg['problem']}, exact {cfg['exact']}, sampling {cfg['sampling']}: "
        + ', '.join(f"{k} {v['X'].shape[0]}" for k, v in pts.items()))

    from drm.training import train
    monitor = gauss_interior(12, d, dtype, device)
    t0 = time.time()
    history, status = train(net, problem, cfg, log, monitor, exact)
    runtime = time.time() - t0

    torch.save(net.state_dict(), os.path.join(out, 'model_final.pt'))
    max_w = max(float(p.detach().abs().max()) for p in net.parameters())
    if history:
        keys = sorted({k for row in history for k in row}, key=lambda k: (k not in ('phase', 'step', 'lambda'), k))
        with open(os.path.join(out, 'history.csv'), 'w', newline='') as fh:
            wr = csv.DictWriter(fh, fieldnames=keys)
            wr.writeheader(); wr.writerows(history)

    errors = evaluate(net, PROBLEMS[cfg['problem']], exact, cfg, d, dtype, device)
    errors.update({'status': status, 'runtime_s': runtime, 'max_abs_weight': max_w, 'final_loss': history[-1]['loss'] if history else None})
    with open(os.path.join(out, 'errors.json'), 'w') as fh:
        json.dump(errors, fh, indent=2)
    np.savez(os.path.join(out, 'slices.npz'), **slices(net, exact, d, dtype, device, z=cfg['slice_z']))
    log('final errors: ' + ', '.join(f"{k} {errors[k]:.3e}" for k in
                                     ('L2_rel', 'H1semi_rel', 'H2semi_rel', 'H2_rel', 'star_rel', 'energy_gap', 'penalized_gap')))
    log(f"done in {runtime:.0f}s")


if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
