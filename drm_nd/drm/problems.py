"""
Penalized Deep Ritz losses for Delta^2 u = f on (0,1)^d, one class per boundary condition.

Names (stable, independent of the paper's P-numbering, which is still changing):
  clamped           u = g0,  du/dn = g1               |Delta v|^2 energy, fractional boundary norms
  simply_supported  u = g0,  Delta u = g2             |Delta v|^2 energy, Delta u = g2 natural
  cahn_hilliard     du/dn = g1, d(Delta u)/dn = g3    |Delta v|^2 energy, d(Delta u)/dn natural,
                                                      constant fixed by a point value or by the mean
  neumann_type      u = g0,  d^2u/dn^2 = g2           |D^2 v|^2 energy, d^2u/dn^2 = g2 natural

The formulas are the ones in DRM_Codes_Dec2026/Codes_3D/*/pde.py (Dec 2026), written for any d.
All integrals are  sum(w * integrand)  over the point sets of sampling.py.

loss(net, lam) returns (total, parts); parts holds the separate terms (before multiplying by lam/2).
"""
import torch

from .model import derivatives, value_and_grad
from .sampling import boundary_area


def _wsum(w, F):
    return (w * F).sum()


class Problem:
    name = None
    energy = 'laplacian'            # 'laplacian': 1/2 |Delta v|^2,  'hessian': 1/2 |D^2 v|^2

    def __init__(self, exact, pts, cfg):
        self.exact, self.cfg, self.d = exact, cfg, exact.d
        self.data = self.prepare(pts)

    # interior part, common to all problems:  1/2 int |Delta v|^2 (or |D^2 v|^2) - int f v
    def prepare_interior(self, P):
        return {'X': P['X'], 'w': P['w'], 'f': self.exact.f(P['X'])}

    def interior_energy(self, net, D):
        v, g, H = derivatives(net, D['X'])
        if self.energy == 'laplacian':
            density = 0.5 * torch.diagonal(H, dim1=1, dim2=2).sum(1, keepdim=True) ** 2
        else:
            density = 0.5 * (H ** 2).sum((1, 2)).reshape(-1, 1)
        return _wsum(D['w'], density - D['f'] * v), v

    def prepare(self, pts):
        raise NotImplementedError

    def loss(self, net, lam, data=None):
        raise NotImplementedError


# ------------------------------------------------------------------------------------------------
class SimplySupported(Problem):
    """L = 1/2 int|Delta v|^2 - int f v - int_G g2 dv/dn + lam/2 ||v - g0||^2_{L2(G)},   g2 = Delta u."""
    name = 'simply_supported'

    def prepare(self, pts):
        B = pts['bdry']; e = self.exact
        return {'int': self.prepare_interior(pts['int']),
                'bdry': {'X': B['X'], 'n': B['n'], 'w': B['w'], 'g0': e.u(B['X']), 'g2': e.lap(B['X'])}}

    def loss(self, net, lam, data=None):
        D = data or self.data
        E_int, _ = self.interior_energy(net, D['int'])
        B = D['bdry']
        v, g = value_and_grad(net, B['X'])
        dn = (g * B['n']).sum(1, keepdim=True)
        natural = _wsum(B['w'], B['g2'] * dn)
        dirichlet = _wsum(B['w'], (v - B['g0']) ** 2)
        total = E_int - natural + 0.5 * lam * dirichlet
        return total, {'interior': E_int, 'natural': natural, 'pen_dirichlet_L2': dirichlet}


# ------------------------------------------------------------------------------------------------
class NeumannType(Problem):
    """L = 1/2 int|D^2 v|^2 - int f v - int_G g2 dv/dn + lam/2 ||v - g0||^2_{L2(G)},   g2 = d^2u/dn^2."""
    name = 'neumann_type'
    energy = 'hessian'

    def prepare(self, pts):
        B = pts['bdry']; e = self.exact
        return {'int': self.prepare_interior(pts['int']),
                'bdry': {'X': B['X'], 'n': B['n'], 'w': B['w'], 'g0': e.u(B['X']), 'g2': e.dnn(B['X'], B['n'])}}

    def loss(self, net, lam, data=None):
        D = data or self.data
        E_int, _ = self.interior_energy(net, D['int'])
        B = D['bdry']
        v, g = value_and_grad(net, B['X'])
        dn = (g * B['n']).sum(1, keepdim=True)
        natural = _wsum(B['w'], B['g2'] * dn)
        dirichlet = _wsum(B['w'], (v - B['g0']) ** 2)
        total = E_int - natural + 0.5 * lam * dirichlet
        return total, {'interior': E_int, 'natural': natural, 'pen_dirichlet_L2': dirichlet}


# ------------------------------------------------------------------------------------------------
class CahnHilliard(Problem):
    """
    L = 1/2 int|Delta v|^2 - int f v + int_G g3 v + lam/2 ||dv/dn - g1||^2_{L2(G)} + lam/2 C(v),
        g1 = du/dn,  g3 = d(Delta u)/dn,
        C(v) = |v(x0) - u(x0)|^2                       (constraint = 'point', as in the 3D code)
        C(v) = |int_Omega v - int_Omega u|^2           (constraint = 'mean'; int v from the interior points)
    """
    name = 'cahn_hilliard'

    def prepare(self, pts):
        B = pts['bdry']; e = self.exact
        x0 = torch.tensor([self.cfg['ch_point']], dtype=B['X'].dtype, device=B['X'].device)
        return {'int': self.prepare_interior(pts['int']),
                'bdry': {'X': B['X'], 'n': B['n'], 'w': B['w'],
                         'g1': e.dn(B['X'], B['n']), 'g3': e.dn_lap(B['X'], B['n'])},
                'x0': x0, 'u0': e.u(x0), 'int_u': e.integral_u}

    def constraint(self, net, D, v_int):
        if self.cfg['ch_constraint'] == 'point':
            return ((net(D['x0']) - D['u0']) ** 2).sum()
        if self.cfg['ch_constraint'] == 'mean':
            return (_wsum(D['int']['w'], v_int) - D['int_u']) ** 2
        raise ValueError(f"unknown ch_constraint '{self.cfg['ch_constraint']}'")

    def loss(self, net, lam, data=None):
        D = data or self.data
        E_int, v_int = self.interior_energy(net, D['int'])
        B = D['bdry']
        v, g = value_and_grad(net, B['X'])
        dn = (g * B['n']).sum(1, keepdim=True)
        natural = _wsum(B['w'], B['g3'] * v)
        neumann = _wsum(B['w'], (dn - B['g1']) ** 2)
        C = self.constraint(net, D, v_int)
        total = E_int + natural + 0.5 * lam * neumann + 0.5 * lam * C
        return total, {'interior': E_int, 'natural': natural, 'pen_neumann_L2': neumann,
                       f"pen_{self.cfg['ch_constraint']}": C}


# ------------------------------------------------------------------------------------------------
class Clamped(Problem):
    """
    L = 1/2 int|Delta v|^2 - int f v + lam/2 ||v - g0||^2_{H^{3/2}(G)} + lam/2 ||dv/dn - g1||^2_{H^{1/2}(G)}

      ||e||^2_{H^{3/2}(G)}   = ||e||^2_{L2} + ||grad_tan e||^2_{L2} + |grad_tan e|^2_{H^{1/2}}
      ||e||^2_{H^{1/2}(G)}   = ||e||^2_{L2} + |e|^2_{H^{1/2}}
      |F|^2_{H^{1/2}(G)}     = int_G int_G |F(x) - F(y)|^2 / |x - y|^{(d-1) + 1} dS_x dS_y

    G = dOmega has dimension d-1, so the kernel exponent is (d-1) + 2*(1/2) = d   (= 3 for d = 3, as in the 3D code).
    All boundary integrals use the n_pairs independent pairs (x_i, y_i) of uniform boundary points:
      L2 terms   ~ |G| * 0.5 * (mean F(x_i) + mean F(y_i)),   double integral ~ |G|^2 * mean K(x_i, y_i).
    """
    name = 'clamped'
    eps = 1e-8

    def _side(self, P):
        e = self.exact
        return {'X': P['X'], 'n': P['n'], 'g0': e.u(P['X']), 'g1': e.dn(P['X'], P['n']),
                'gt': e.grad_tan(P['X'], P['n'])}

    def prepare(self, pts):
        if 'pair_x' not in pts:
            raise ValueError("clamped needs boundary pairs: set n_pairs > 0")
        return {'int': self.prepare_interior(pts['int']), 'px': self._side(pts['pair_x']),
                'py': self._side(pts['pair_y'])}

    def _errors(self, net, S):
        v, g = value_and_grad(net, S['X'])
        n = S['n']
        dn = (g * n).sum(1, keepdim=True)
        g_tan = g - dn * n
        return v - S['g0'], g_tan - S['gt'], dn - S['g1']

    def boundary_terms(self, net, D):
        A = boundary_area(self.d)
        ex, etx, enx = self._errors(net, D['px'])
        ey, ety, eny = self._errors(net, D['py'])
        dist = torch.sqrt(((D['px']['X'] - D['py']['X']) ** 2).sum(1, keepdim=True) + self.eps)
        kernel = 1.0 / dist ** self.d
        kernel_tan = kernel
        if self.cfg.get('same_face_only', False):
            # as in the 3D code: only for the tangential-gradient term, whose two vectors lie in
            # different planes when x_i and y_i are on different faces
            kernel_tan = kernel * ((D['px']['n'] * D['py']['n']).sum(1, keepdim=True) > 0.5)
        t = {}
        t['dir_L2'] = A * 0.5 * ((ex ** 2).mean() + (ey ** 2).mean())
        t['dir_gradtan_L2'] = A * 0.5 * ((etx ** 2).sum(1).mean() + (ety ** 2).sum(1).mean())
        t['dir_gradtan_H12semi'] = A ** 2 * (((etx - ety) ** 2).sum(1, keepdim=True) * kernel_tan).mean()
        t['neu_L2'] = A * 0.5 * ((enx ** 2).mean() + (eny ** 2).mean())
        t['neu_H12semi'] = A ** 2 * (((enx - eny) ** 2) * kernel).mean()
        return t

    def loss(self, net, lam, data=None):
        D = data or self.data
        E_int, _ = self.interior_energy(net, D['int'])
        t = self.boundary_terms(net, D)
        dirichlet = t['dir_L2'] + t['dir_gradtan_L2'] + t['dir_gradtan_H12semi']
        neumann = t['neu_L2'] + t['neu_H12semi']
        total = E_int + 0.5 * lam * dirichlet + 0.5 * lam * neumann
        return total, {'interior': E_int, 'pen_dirichlet_H32': dirichlet, 'pen_neumann_H12': neumann,
                       **{f'term_{k}': v for k, v in t.items()}}


PROBLEMS = {c.name: c for c in (Clamped, SimplySupported, CahnHilliard, NeumannType)}
