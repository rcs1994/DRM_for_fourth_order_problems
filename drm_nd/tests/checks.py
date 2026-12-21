#!/usr/bin/env python
"""
Checks to run before any GPU run (CPU, a few minutes):

 1. Exact solutions: grad, Hessian, Laplacian and f = Delta^2 u from sympy agree with autograd applied to u.
 2. Every penalty term of every problem is ~0 when the 'network' is the exact solution u.
 3. First variation: d/dt L_lambda(u + t phi) at t = 0 is ~0 for directions phi satisfying the homogeneous
    essential conditions of the problem.  The exact u satisfies the PDE and the NATURAL boundary conditions,
    so this checks the signs and data of the natural boundary terms in each loss.  Integrals use
    Gauss-Legendre points so that quadrature error does not hide a wrong sign.
 4. Smoke run: each problem trains a few steps through run.py and writes its folder.

Usage:  python tests/checks.py            (from the drm_nd folder)
"""
import math
import os
import shutil
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from drm.exact import ExactSolution                      # noqa: E402
from drm.problems import PROBLEMS                         # noqa: E402
from drm import sampling                                  # noqa: E402

torch.set_default_dtype(torch.float64)
DT = torch.float64
FAIL = []


def check(name, value, tol):
    ok = value <= tol
    print(f"  [{'ok' if ok else 'FAIL'}] {name}: {value:.2e} (tol {tol:.0e})")
    if not ok:
        FAIL.append(name)


class FunctionNet(torch.nn.Module):
    def __init__(self, fn):
        super().__init__(); self.fn = fn

    def forward(self, X):
        return self.fn(X)


def autograd_derivs(fn, X):
    X = X.clone().requires_grad_(True)
    u = fn(X)
    g = torch.autograd.grad(u.sum(), X, create_graph=True)[0]
    H = torch.stack([torch.autograd.grad(g[:, i].sum(), X, create_graph=True)[0] for i in range(X.shape[1])], 1)
    lap = torch.diagonal(H, dim1=1, dim2=2).sum(1, keepdim=True)
    gl = torch.autograd.grad(lap.sum(), X, create_graph=True)[0]
    bil = sum(torch.autograd.grad(gl[:, i].sum(), X, create_graph=True)[0][:, i:i + 1] for i in range(X.shape[1]))
    return g, H, lap, bil


def rel(a, b):
    return float((a - b).abs().max() / (b.abs().max() + 1e-30))


cfg_base = {'ch_constraint': 'point', 'same_face_only': False}

for d in (2, 3):
    for name in ('sinprod', 'gaussian'):
        ex = ExactSolution(name, d)
        print(f"\n== exact {name}, d={d}")
        X = torch.rand(400, d)
        g, H, lap, bil = autograd_derivs(ex.u, X)
        check('grad vs autograd', rel(ex.grad(X), g), 1e-12)
        check('Hessian vs autograd', rel(ex.hess(X), H), 1e-12)
        check('Laplacian vs autograd', rel(ex.lap(X), lap), 1e-12)
        check('f = bilaplacian vs autograd', rel(ex.f(X), bil), 1e-10)

        # 2. penalties vanish at the exact solution
        rng = np.random.default_rng(0)
        pts = {'int': sampling.gauss_interior(8, d, DT, 'cpu'), 'bdry': sampling.gauss_boundary(8, d, DT, 'cpu'),
               'pair_x': sampling.random_boundary(2000, d, rng, DT, 'cpu'),
               'pair_y': sampling.random_boundary(2000, d, rng, DT, 'cpu')}
        unet = FunctionNet(ex.u)
        for pname, cls in PROBLEMS.items():
            for constraint in (['point', 'mean'] if pname == 'cahn_hilliard' else ['point']):
                cfg = dict(cfg_base, ch_constraint=constraint, ch_point=[0.5] * d)
                prob = cls(ex, pts, cfg)
                _, parts = prob.loss(unet, 1.0)
                pen = max(abs(float(v)) for k, v in parts.items() if k.startswith(('pen_', 'term_')))
                # mean constraint uses an 8^d Gauss rule for int v vs a 40^d rule for int u: allow that error
                check(f'{pname}{"/" + constraint if pname == "cahn_hilliard" else ""}: penalties at u', pen,
                      1e-10 if constraint == 'point' else 1e-8)

        # 3. first variation at u in admissible directions (Gauss rules, 24 points per direction)
        pts = {'int': sampling.gauss_interior(24 if d == 3 else 48, d, DT, 'cpu'),
               'bdry': sampling.gauss_boundary(24 if d == 3 else 48, d, DT, 'cpu'),
               'pair_x': sampling.random_boundary(2000, d, rng, DT, 'cpu'),
               'pair_y': sampling.random_boundary(2000, d, rng, DT, 'cpu')}
        p = lambda X: 1 + 0.3 * X[:, :1] - 0.7 * X[:, 1:2] ** 2 + 0.2 * X.prod(1, keepdim=True)     # generic smooth
        b1 = lambda X: (X * (1 - X)).prod(1, keepdim=True)                     # zero on dOmega, dn not zero
        dirs = {
            'clamped': lambda X: b1(X) ** 2 * p(X),                            # zero value and normal derivative
            'simply_supported': lambda X: b1(X) * p(X),                        # zero value only
            'neumann_type': lambda X: b1(X) * p(X),
            # dn phi = 0 on every face (each factor cos(k pi x_i) has zero derivative at x_i = 0, 1)
            'cahn_hilliard': lambda X: 1 + torch.cos(math.pi * X[:, :1]) + 0.5 * torch.cos(math.pi * X[:, 1:2])
                                       + 0.3 * torch.cos(2 * math.pi * X[:, :1]) * torch.cos(math.pi * X[:, 1:2]),
        }
        for pname, cls in PROBLEMS.items():
            for constraint in (['point', 'mean'] if pname == 'cahn_hilliard' else ['point']):
                cfg = dict(cfg_base, ch_constraint=constraint, ch_point=[0.5] * d)
                prob = cls(ex, pts, cfg)
                phi = dirs[pname]
                Lp, Pp = prob.loss(FunctionNet(lambda X: ex.u(X) + 1e-4 * phi(X)), 1.0)
                Lm, Pm = prob.loss(FunctionNet(lambda X: ex.u(X) - 1e-4 * phi(X)), 1.0)
                dL = float(Lp - Lm) / 2e-4
                # scale: size of the interior term's own variation, int f phi
                scale = float((pts['int']['w'] * ex.f(pts['int']['X']) * phi(pts['int']['X'])).sum().abs()) + 1.0
                label = f'{pname}{"/" + constraint if pname == "cahn_hilliard" else ""}'
                check(f'{label}: first variation / scale', abs(dL) / scale, 1e-4)
                if 'natural' in Pp:
                    # with the natural term's sign flipped the variation must be clearly nonzero
                    # (shows that this check can detect a wrong sign; skipped when the natural data vanish)
                    dN = float(Pp['natural'] - Pm['natural']) / 2e-4
                    if abs(dN) / scale > 1e-3:
                        check(f'{label}: flipped natural sign is detected (1/variation)',
                              scale / max(abs(dL - 2 * dN), 1e-300), 1e2)
                    else:
                        print(f"  [info] {label}: natural data vanish for this u, sign not testable here")

# 4. smoke runs
print('\n== smoke runs (tiny, CPU)')
import run  # noqa: E402
out = '/tmp/drm_nd_smoke'
shutil.rmtree(out, ignore_errors=True)
small = ['--n-int', '300', '--n-bdry', '300', '--n-pairs', '200', '--adam-epochs', '3', '--lbfgs-stages', '10:2,100:2',
         '--eval-q', '6', '--eval-qb', '6', '--eval-pairs', '500', '--out-root', out, '--log-every', '1']
for pname in PROBLEMS:
    for extra in ([['--ch-constraint', 'point'], ['--ch-constraint', 'mean']] if pname == 'cahn_hilliard' else [[]]):
        for d in ('2', '3'):
            argv = ['--config', 'config/base.yaml', '--problem', pname, '--dim', d] + small + extra
            run.main(argv)
for pname, cfgfile in [(p, f'config/regression/{p}.yaml') for p in PROBLEMS]:
    run.main(['--config', 'config/base.yaml', 'config/regression/common.yaml', cfgfile] + small
             + ['--gauss-q', '4', '--eval-res', '8'])
n_done = sum(os.path.exists(os.path.join(out, r, 'errors.json')) for r in os.listdir(out)) + \
         sum(os.path.exists(os.path.join(out, 'regression', r, 'errors.json'))
             for r in (os.listdir(os.path.join(out, 'regression')) if os.path.isdir(os.path.join(out, 'regression')) else []))
print(f'  run folders with errors.json: {n_done}')

print('\nALL CHECKS PASSED' if not FAIL else f'\nFAILED: {FAIL}')
sys.exit(1 if FAIL else 0)
