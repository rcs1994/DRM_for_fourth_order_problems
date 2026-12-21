"""
Exact solutions on the unit cube (0,1)^d.

Each exact solution u is written once as a sympy expression.  Everything the experiments need
(f = Delta^2 u, the gradient, the Hessian, Delta u, grad(Delta u), and from these all boundary data)
is derived from that one expression, so the data are always consistent with u.

The sympy expressions are turned into torch functions (lambdify), so they can be evaluated on
torch tensors on any device and in any precision.
"""
import math

import numpy as np
import sympy as sp
import torch

_TORCH_FUNCS = {'sin': torch.sin, 'cos': torch.cos, 'exp': torch.exp, 'sqrt': torch.sqrt,
                'log': torch.log, 'pi': math.pi, 'E': math.e}


def _to_torch(expr, xs):
    """Torch function X (N,d) -> (N,1) for a sympy expression in the symbols xs."""
    fn = sp.lambdify(xs, expr, modules=[_TORCH_FUNCS])

    def evaluate(X):
        out = fn(*[X[:, i] for i in range(X.shape[1])])
        if not torch.is_tensor(out):                    # expression was a constant
            out = torch.full((X.shape[0],), float(out), dtype=X.dtype, device=X.device)
        return out.reshape(-1, 1)
    return evaluate


def _expression(name, d, xs, center, width):
    if name == 'sinprod':
        # u = 1/(2 pi^2) prod_i sin(pi x_i)       (the solution used in the current paper draft)
        return sp.Mul(*[sp.sin(sp.pi * x) for x in xs]) / (2 * sp.pi**2)
    if name == 'gaussian':
        # u = exp(-a |x - c|^2)                   (all boundary data nonzero; see plan doc)
        c = [sp.nsimplify(ci) for ci in center[:d]]
        a = sp.nsimplify(width)
        return sp.exp(-a * sum((x - ci)**2 for x, ci in zip(xs, c)))
    raise ValueError(f"unknown exact solution '{name}'")


class ExactSolution:
    """
    Exact solution u on (0,1)^d with all derived quantities as torch functions of X (N,d):
        u, grad (N,d), hess (N,d,d), lap (N,1), grad_lap (N,d), f = Delta^2 u (N,1).
    """

    def __init__(self, name, d, center=(0.4, 0.5, 0.6), width=4):
        if d > len(center):
            raise ValueError(f"need a center with at least d={d} entries")
        self.name, self.d = name, d
        xs = sp.symbols(f'x0:{d}', real=True)
        u = _expression(name, d, xs, center, width)
        grad = [sp.diff(u, x) for x in xs]
        hess = [[sp.diff(g, y) for y in xs] for g in grad]
        lap = sum(hess[i][i] for i in range(d))
        grad_lap = [sp.diff(lap, x) for x in xs]
        f = sum(sp.diff(lap, x, 2) for x in xs)
        self.sym = dict(u=u, grad=grad, hess=hess, lap=lap, grad_lap=grad_lap, f=f, xs=xs)

        self._u = _to_torch(u, xs)
        self._grad = [_to_torch(g, xs) for g in grad]
        self._hess = [[_to_torch(h, xs) for h in row] for row in hess]
        self._lap = _to_torch(lap, xs)
        self._grad_lap = [_to_torch(g, xs) for g in grad_lap]
        self._f = _to_torch(f, xs)

        # integral of u over the cube (Gauss-Legendre, 40 points per direction, float64)
        t, w = np.polynomial.legendre.leggauss(40)
        t, w = 0.5 * (t + 1), 0.5 * w
        grids = np.meshgrid(*([t] * d), indexing='ij')
        X = torch.tensor(np.stack([g.ravel() for g in grids], 1), dtype=torch.float64)
        W = torch.tensor(np.prod(np.meshgrid(*([w] * d), indexing='ij'), axis=0).ravel(),
                         dtype=torch.float64).reshape(-1, 1)
        self.integral_u = float((W * self._u(X)).sum())

    # ---- interior quantities --------------------------------------------------------------
    def u(self, X):        return self._u(X)
    def f(self, X):        return self._f(X)
    def lap(self, X):      return self._lap(X)
    def grad(self, X):     return torch.cat([g(X) for g in self._grad], 1)
    def grad_lap(self, X): return torch.cat([g(X) for g in self._grad_lap], 1)

    def hess(self, X):
        return torch.stack([torch.cat([h(X) for h in row], 1) for row in self._hess], 1)

    # ---- boundary data (n = outward unit normal, shape (N,d)) -------------------------------
    def dn(self, X, n):        return (self.grad(X) * n).sum(1, keepdim=True)          # du/dn
    def dnn(self, X, n):       return torch.einsum('ni,nij,nj->n', n, self.hess(X), n).reshape(-1, 1)
    def dn_lap(self, X, n):    return (self.grad_lap(X) * n).sum(1, keepdim=True)      # d(Delta u)/dn

    def grad_tan(self, X, n):
        """Surface gradient of the trace of u: grad u - (grad u . n) n."""
        g = self.grad(X)
        return g - (g * n).sum(1, keepdim=True) * n
