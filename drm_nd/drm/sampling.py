"""
Training and evaluation points on the unit cube (0,1)^d and its boundary.

Every point set is a dict with
    X : points (N,d)
    w : weights (N,1) such that sum(w * F(X)) approximates the integral of F
    n : outward unit normals (N,d)            (boundary sets only)

Random (Monte Carlo) sets: interior weights |Omega|/N = 1/N, boundary weights |dOmega|/M = 2d/M.
Gauss-Legendre sets: tensor-product rule with q points per direction (interior q^d points,
boundary q^(d-1) points on each of the 2d faces).
"""
import numpy as np
import torch


def boundary_area(d):
    return 2.0 * d                      # |dOmega| for the unit cube in R^d


def _put(arrays, dtype, device):
    return {k: torch.as_tensor(v, dtype=dtype, device=device) for k, v in arrays.items()}


def random_interior(n, d, rng, dtype, device):
    X = rng.random((n, d))
    return _put({'X': X, 'w': np.full((n, 1), 1.0 / n)}, dtype, device)


def random_boundary(m, d, rng, dtype, device):
    """Uniform on dOmega: pick a face uniformly (all faces have area 1), then a uniform point on it."""
    X = rng.random((m, d))
    axis = rng.integers(0, d, size=m)
    side = rng.integers(0, 2, size=m)
    X[np.arange(m), axis] = side
    n = np.zeros((m, d))
    n[np.arange(m), axis] = 2.0 * side - 1.0
    return _put({'X': X, 'n': n, 'w': np.full((m, 1), boundary_area(d) / m)}, dtype, device)


def _gauss_01(q):
    t, w = np.polynomial.legendre.leggauss(q)
    return 0.5 * (t + 1.0), 0.5 * w


def _tensor_rule(q, k):
    t, w = _gauss_01(q)
    if k == 0:
        return np.zeros((1, 0)), np.ones((1, 1))
    grids = np.meshgrid(*([t] * k), indexing='ij')
    pts = np.stack([g.ravel() for g in grids], 1)
    wts = np.prod(np.meshgrid(*([w] * k), indexing='ij'), axis=0).reshape(-1, 1)
    return pts, wts


def gauss_interior(q, d, dtype, device):
    X, w = _tensor_rule(q, d)
    return _put({'X': X, 'w': w}, dtype, device)


def gauss_boundary(q, d, dtype, device):
    face_pts, face_w = _tensor_rule(q, d - 1)
    Xs, ns, ws = [], [], []
    for axis in range(d):
        for side in (0.0, 1.0):
            X = np.insert(face_pts, axis, side, axis=1)
            n = np.zeros_like(X)
            n[:, axis] = 2.0 * side - 1.0
            Xs.append(X); ns.append(n); ws.append(face_w)
    return _put({'X': np.vstack(Xs), 'n': np.vstack(ns), 'w': np.vstack(ws)}, dtype, device)


def uniform_grid(res, d, dtype, device):
    """The grid used by the old validation code: np.arange(0, 1, 1/res) in each direction, equal weights."""
    t = np.arange(0, 1, 1.0 / res)
    grids = np.meshgrid(*([t] * d), indexing='ij')
    X = np.stack([g.ravel() for g in grids], 1)
    return _put({'X': X, 'w': np.full((X.shape[0], 1), 1.0 / X.shape[0])}, dtype, device)


def make_training_points(cfg, d, seed, dtype, device):
    """
    Build the fixed training sample for one run.
        cfg['sampling'] = 'random' : n_int interior points, n_bdry boundary points,
                                     and n_pairs independent pairs of boundary points (for fractional norms)
        cfg['sampling'] = 'gauss'  : Gauss-Legendre with gauss_q points per direction
    """
    rng = np.random.default_rng(seed)
    if cfg['sampling'] == 'random':
        pts = {'int': random_interior(cfg['n_int'], d, rng, dtype, device),
               'bdry': random_boundary(cfg['n_bdry'], d, rng, dtype, device)}
    elif cfg['sampling'] == 'gauss':
        pts = {'int': gauss_interior(cfg['gauss_q'], d, dtype, device),
               'bdry': gauss_boundary(cfg['gauss_q'], d, dtype, device)}
    else:
        raise ValueError(f"unknown sampling '{cfg['sampling']}'")
    if cfg.get('n_pairs', 0) > 0:
        pts['pair_x'] = random_boundary(cfg['n_pairs'], d, rng, dtype, device)
        pts['pair_y'] = random_boundary(cfg['n_pairs'], d, rng, dtype, device)
    return pts
