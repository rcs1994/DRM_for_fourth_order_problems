"""
Errors of a trained network against the exact solution.

Interior errors (e = u - v), on an evaluation point set with weights w (sum w = |Omega| = 1):
    L2        = ||e||_{L2}            H1semi = ||grad e||_{L2}          H2semi = ||D^2 e||_{L2} (Frobenius)
    lap       = ||Delta e||_{L2}
    H2        = sqrt(L2^2 + H1semi^2 + H2semi^2)      (the usual H^2 norm)
    H2sum     = L2 + H1semi + H2semi                  (the error used for P1-P3 in the current 3D text)
    H2sum_rel = H2sum / sqrt(||u||^2 + |u|_1^2 + |u|_2^2)   -- exactly as in the old P1-P3 solvers (a sum of
                error norms over a root-sum-of-squares norm of u); kept only to compare with the old numbers.
    L2_meanfree = ||e - mean(e)||_{L2}                (error up to an additive constant)
Each has a relative version  err / (same quantity for u).

The evaluation set is either
    'gauss'   : Gauss-Legendre, eval_q points per direction (accurate integrals for smooth functions), or
    'uniform' : the old validation grid np.arange(0,1,1/eval_res)^d with equal weights (for the regression check).

Problem-specific norm ||e||_* (the norm the main theorem bounds) is computed by `star_norm`, using the
problem's own boundary terms on separate boundary evaluation points.
"""
import math

import numpy as np
import torch

from . import sampling
from .model import derivatives


class ZeroNet(torch.nn.Module):
    """v = 0 (with a gradient graph), so that 'error' terms evaluated with it give the norms of u."""
    def forward(self, X):
        return 0.0 * (X ** 3).sum(1, keepdim=True)      # cubic so that 2nd derivatives keep a graph


def eval_points(cfg, d, dtype, device):
    if cfg['eval_grid'] == 'gauss':
        return sampling.gauss_interior(cfg['eval_q'], d, dtype, device)
    return sampling.uniform_grid(cfg['eval_res'], d, dtype, device)


def interior_errors(net, exact, P, chunk=8192):
    acc = {k: 0.0 for k in ('e2', 'g2', 'h2', 'l2', 'u2', 'ug2', 'uh2', 'ul2', 'e1', 'w')}
    for i in range(0, P['X'].shape[0], chunk):
        X, w = P['X'][i:i + chunk], P['w'][i:i + chunk]
        v, g, H = derivatives(net, X, create_graph=False)
        u, gu, Hu = exact.u(X), exact.grad(X), exact.hess(X)
        e, ge, He = u - v, gu - g, Hu - H
        le = torch.diagonal(He, dim1=1, dim2=2).sum(1, keepdim=True)
        lu = torch.diagonal(Hu, dim1=1, dim2=2).sum(1, keepdim=True)
        acc['e2'] += float((w * e ** 2).sum());            acc['u2'] += float((w * u ** 2).sum())
        acc['g2'] += float((w * (ge ** 2).sum(1, keepdim=True)).sum())
        acc['ug2'] += float((w * (gu ** 2).sum(1, keepdim=True)).sum())
        acc['h2'] += float((w * (He ** 2).sum((1, 2)).reshape(-1, 1)).sum())
        acc['uh2'] += float((w * (Hu ** 2).sum((1, 2)).reshape(-1, 1)).sum())
        acc['l2'] += float((w * le ** 2).sum());           acc['ul2'] += float((w * lu ** 2).sum())
        acc['e1'] += float((w * e).sum());                 acc['w'] += float(w.sum())
    mean_e = acc['e1'] / acc['w']
    err = {'L2': acc['e2'], 'H1semi': acc['g2'], 'H2semi': acc['h2'], 'lap': acc['l2']}
    ref = {'L2': acc['u2'], 'H1semi': acc['ug2'], 'H2semi': acc['uh2'], 'lap': acc['ul2']}
    out = {}
    for k in err:
        out[k] = math.sqrt(err[k]); out[k + '_rel'] = math.sqrt(err[k] / ref[k])
    out['H2'] = math.sqrt(err['L2'] + err['H1semi'] + err['H2semi'])
    out['H2_rel'] = out['H2'] / math.sqrt(ref['L2'] + ref['H1semi'] + ref['H2semi'])
    out['H2sum'] = out['L2'] + out['H1semi'] + out['H2semi']
    out['H2sum_rel'] = out['H2sum'] / math.sqrt(ref['L2'] + ref['H1semi'] + ref['H2semi'])
    # error up to an additive constant:  ||e - mean e||^2 = ||e||^2 - |Omega| mean(e)^2
    mf = max(acc['e2'] - acc['w'] * mean_e ** 2, 0.0)
    out['L2_meanfree'] = math.sqrt(mf)
    out['mean_error'] = mean_e
    return out


def star_norm(net, problem_cls, exact, cfg, d, dtype, device, interior):
    """||e||_* for the problem, with its relative version ||e||_* / ||u||_*. Uses `interior` from interior_errors."""
    rng = np.random.default_rng(cfg['eval_seed'])
    pts = {'int': sampling.gauss_interior(1, d, dtype, device),           # interior part not used here
           'bdry': sampling.gauss_boundary(cfg['eval_qb'], d, dtype, device)}
    if problem_cls.name == 'clamped':
        pts['pair_x'] = sampling.random_boundary(cfg['eval_pairs'], d, rng, dtype, device)
        pts['pair_y'] = sampling.random_boundary(cfg['eval_pairs'], d, rng, dtype, device)
    out = {}
    for which, model in (('err', net), ('ref', ZeroNet())):
        prob = problem_cls(exact, pts, cfg)
        _, parts = prob.loss(model, 0.0)
        p = {k: float(v.detach()) for k, v in parts.items()}
        r = {}
        if problem_cls.name == 'clamped':
            r['bdry_dirichlet_H32'] = math.sqrt(p['pen_dirichlet_H32'])
            r['bdry_neumann_H12'] = math.sqrt(p['pen_neumann_H12'])
        elif problem_cls.name in ('simply_supported', 'neumann_type'):
            r['bdry_dirichlet_L2'] = math.sqrt(p['pen_dirichlet_L2'])
        elif problem_cls.name == 'cahn_hilliard':
            r['bdry_neumann_L2'] = math.sqrt(p['pen_neumann_L2'])
            D = prob.data
            r['point_value'] = float((model(D['x0']) - D['u0']).abs().sum())
        out[which] = r
    lead = 'H2semi' if problem_cls.name == 'neumann_type' else 'lap'
    lead_ref = interior[lead] / interior[lead + '_rel'] if interior[lead + '_rel'] > 0 else 0.0
    res = {f'star_{k}': v for k, v in out['err'].items()}
    star = interior[lead] + sum(out['err'].values())
    star_ref = lead_ref + sum(out['ref'].values())
    if problem_cls.name == 'cahn_hilliard':
        # the paper's norm uses the point value (Sec. 4); the mean-value version replaces |e(x0)| by |int e|
        res['star_mean_value'] = abs(interior['mean_error'])
        star_mean = star - out['err']['point_value'] + abs(interior['mean_error'])
        star_mean_ref = star_ref - out['ref']['point_value'] + abs(exact.integral_u)
        res['star_with_mean'] = star_mean
        res['star_with_mean_rel'] = star_mean / star_mean_ref
    res['star'] = star
    res['star_rel'] = star / star_ref
    return res


class ExactNet(torch.nn.Module):
    """The exact solution used as a 'network' (autograd works through the sympy-generated torch functions)."""
    def __init__(self, exact):
        super().__init__(); self.exact = exact

    def forward(self, X):
        return self.exact.u(X)


def energy_gap(net, problem_cls, exact, cfg, d, dtype, device):
    """
    Energy (the loss without penalty terms, lambda = 0) of the network minus that of the exact solution,
    both with Gauss-Legendre rules (eval_q per direction inside, eval_qb on each face).  With the penalties
    near zero this is the optimization error in the energy; e.g. for cahn_hilliard and simply_supported
    E(v) - E(u) = 1/2 ||Delta e||^2 + (boundary terms that vanish when the boundary conditions hold).
    The energy gap can be NEGATIVE when the network violates the boundary conditions (dropping a constraint can
    lower the energy).  So the penalized gap  L_lam(v) - L_lam(u)  at the final lambda is reported as well; it is
    the quantity the optimizer actually decreases (it can be slightly negative too, by O(1/lambda), because the
    minimizer of L_lam is u_lam, not u).
    """
    rng = np.random.default_rng(cfg['eval_seed'])
    pts = {'int': sampling.gauss_interior(cfg['eval_q'], d, dtype, device),
           'bdry': sampling.gauss_boundary(cfg['eval_qb'], d, dtype, device)}
    if problem_cls.name == 'clamped':
        pts['pair_x'] = sampling.random_boundary(cfg['eval_pairs'], d, rng, dtype, device)
        pts['pair_y'] = sampling.random_boundary(cfg['eval_pairs'], d, rng, dtype, device)
    prob = problem_cls(exact, pts, cfg)
    lam = cfg['lbfgs_stages'][-1][0] if cfg['lbfgs_stages'] else cfg['adam_lambda']
    out = {}
    for key, l in (('energy', 0.0), ('penalized', lam)):
        a = float(prob.loss(net, l)[0].detach()); b = float(prob.loss(ExactNet(exact), l)[0].detach())
        out.update({f'{key}_net': a, f'{key}_exact': b, f'{key}_gap': a - b})
    return out


def evaluate(net, problem_cls, exact, cfg, d, dtype, device):
    P = eval_points(cfg, d, dtype, device)
    out = interior_errors(net, exact, P)
    out.update(star_norm(net, problem_cls, exact, cfg, d, dtype, device, out))
    out.update(energy_gap(net, problem_cls, exact, cfg, d, dtype, device))
    return out


def quick_l2_rel(net, exact, P):
    with torch.no_grad():
        e = exact.u(P['X']) - net(P['X'])
        return math.sqrt(float((P['w'] * e ** 2).sum()) / float((P['w'] * exact.u(P['X']) ** 2).sum()))


def slices(net, exact, d, dtype, device, z=0.3, res=101):
    """Exact and network values on the plane x_d = z (d = 3) or on the whole square (d = 2), for plotting."""
    t = np.linspace(0, 1, res)
    A, B = np.meshgrid(t, t, indexing='ij')
    cols = [A.ravel(), B.ravel()] + ([np.full(A.size, z)] if d == 3 else [])
    X = torch.tensor(np.stack(cols, 1), dtype=dtype, device=device)
    with torch.no_grad():
        v = net(X).cpu().numpy().reshape(res, res)
        u = exact.u(X).cpu().numpy().reshape(res, res)
    return {'x': t, 'u_exact': u, 'u_net': v, 'z': z}
