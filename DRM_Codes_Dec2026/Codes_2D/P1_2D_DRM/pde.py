"""
Deep Ritz loss for the biharmonic problem  Delta^2 u = f  on Omega = (0,1)^2  with weakly enforced
Dirichlet and Neumann data:

  L_lambda(v) = 1/2 int_Omega |Delta v|^2 - int_Omega f v
              + lambda/2 * || v      - g_1 ||^2_{H^{3/2}(dOmega)}          g_1 = u|_{dOmega}
              + lambda/2 * || d_n v  - g_2 ||^2_{H^{1/2}(dOmega)}          g_2 = du/dn|_{dOmega}

  pdeloss            : 1/2 int |Delta v|^2 - int f v
  bdryloss_dirichlet : || v - g_1 ||^2_{H^{3/2}(dOmega)}
  bdryloss_neumann   : || d_n v - g_2 ||^2_{H^{1/2}(dOmega)}

(the factors lambda/2 are applied in solver_Adams.py:  bw_dir = bw_neu = lambda/2).

dOmega is the boundary of the unit square: a closed curve of length |dOmega| = 4, so its dimension is
n = 1.  For s = 1/2, p = 2 the Slobodeckij seminorm is

      |F|^2_{H^{1/2}(dOmega)} = int int |F(x)-F(y)|^2 / |x-y|^{n+s*p} ds_x ds_y ,   n + s*p = 2 .

All boundary integrals are Monte Carlo estimates.  With x_i, y_i independent and uniform on dOmega:
      int_G f ds                        ~  |G| * mean f(x_i)
      int_G int_G F(x,y) ds_x ds_y      ~  |G|^2 * mean F(x_i, y_i)
"""
import torch

mse_loss = torch.nn.MSELoss()

s = 1/2; n = 1;  p = 2; eps = 1e-8; area = 4     # H^s(dOmega), s = 1/2, dim dOmega = n = 1, p = 2, |dOmega| = 4


# ----------------------------------------------------------------------------------------------
# interior part:  1/2 int |Delta v|^2 - int f v
# ----------------------------------------------------------------------------------------------
def pde(x1, x2, net):
    """
    Compute the diagonal second derivatives u_xx, u_yy of the net
    at the points (x1, x2) via automatic differentiation.
    """
    u = net(x1, x2)

    u_x = torch.autograd.grad(u.sum(), x1, create_graph=True)[0]
    u_y = torch.autograd.grad(u.sum(), x2, create_graph=True)[0]

    u_xx = torch.autograd.grad(u_x.sum(), x1, create_graph=True)[0]
    u_yy = torch.autograd.grad(u_y.sum(), x2, create_graph=True)[0]

    return u_xx, u_yy


def pdeloss(net, intx1, intx2, pdedata):
    """1/2 int (Delta v)^2 - int f v      (|Omega| = 1, so mean = integral)."""
    out = net(intx1, intx2)
    u_xx, u_yy = pde(intx1, intx2, net)
    zero_vec = torch.zeros_like(u_xx)

    # the Laplacian is the SUM u_xx + u_yy, squared
    loss_int_laplacian = 0.5 * mse_loss(u_xx + u_yy, zero_vec)
    loss_int_f = torch.mean(out * pdedata)

    return loss_int_laplacian - loss_int_f


# ----------------------------------------------------------------------------------------------
# helpers for the boundary norms
# ----------------------------------------------------------------------------------------------
def _pair_distance(bdx1, bdx2, bdy1, bdy2):
    """|x_i - y_i|  (eps keeps 1/dist^2 finite)."""
    return torch.sqrt((bdx1 - bdy1)**2 + (bdx2 - bdy2)**2 + eps)


def _same_edge(nx1, nx2, ny1, ny2):
    """1.0 if x_i and y_i lie on the same edge of the square (n_x . n_y = 1), else 0.0.   Shape [N,1]."""
    return ((nx1*ny1 + nx2*ny2) > 0.5).float()


def _h12_seminorm_sq(diff_sq, dist, mask=None):
    """
    Monte Carlo estimate of   |F|^2_{H^{1/2}(dOmega)} = int int |F(x)-F(y)|^2 / |x-y|^{n+s*p} ds ds ,
    n + s*p = 1 + 1 = 2, where diff_sq[i] = |F(x_i) - F(y_i)|^2   (shape [N,1]).
    """
    integrand = diff_sq / dist**(s*p + n)
    if mask is not None:
        integrand = integrand * mask
    return area**2 * torch.mean(integrand)


# ----------------------------------------------------------------------------------------------
# Dirichlet part:   || v - g_1 ||^2_{H^{3/2}(dOmega)}
#    = ||e||^2_{L2} + ||d_s e||^2_{L2} + int int |d_s e(x) - d_s e(y)|^2 / |x-y|^2 ,
#      e = v - g_1 on dOmega,   d_s = derivative along the boundary curve (arclength)
# ----------------------------------------------------------------------------------------------
def _dirichlet_error(net, b1, b2, n1, n2, dirichlet_data, dtau_data):
    """
    Returns
      e   = v - g_1                                  [N,1]
      e_s = d_s e = d_s v - d_s g_1                  [N,1]

    The boundary is a curve, so the "surface gradient" is the scalar derivative along the curve.
    With the counter-clockwise unit tangent tau = (-n2, n1):
        d_s v = grad v . tau = -v_x n2 + v_y n1 .
    dtau_data = d_s g_1 (ground truth, from g_tr.data_gen_bdry_dirichlet_dtau).
    """
    u = net(b1, b2)
    e = u - dirichlet_data

    g = torch.autograd.grad(u.sum(), [b1, b2], create_graph=True)
    e_s = g[0]*(-n2) + g[1]*n1 - dtau_data
    return e, e_s


def bdryloss_dirichlet(net, bdx1, bdx2, bdy1, bdy2,
                       nx1, nx2, ny1, ny2,
                       bdrydata_diri_x, bdrydata_diri_y,
                       bdrydata_dirdtau_x, bdrydata_dirdtau_y,
                       same_edge_only=False):
    """
    || v - g_1 ||^2_{H^{3/2}(dOmega)} = ||e||^2_{L2} + ||d_s e||^2_{L2} + |d_s e|^2_{H^{1/2}}.

    same_edge_only=False : the double integral runs over ALL pairs (x_i, y_i)  (default, the formula above).
    same_edge_only=True  : only pairs on the same edge (a "broken" seminorm).  Try it if the loss is very
                           noisy: d_s v is the derivative along the CCW tangent, which jumps at the 4 corners
                           unless grad v = 0 there, so for x, y on different edges close to a corner the
                           integrand is O(1)/|x-y|^2 (log-divergent integral).
    """
    ex, ex_s = _dirichlet_error(net, bdx1, bdx2, nx1, nx2, bdrydata_diri_x, bdrydata_dirdtau_x)
    ey, ey_s = _dirichlet_error(net, bdy1, bdy2, ny1, ny2, bdrydata_diri_y, bdrydata_dirdtau_y)

    dist = _pair_distance(bdx1, bdx2, bdy1, bdy2)
    mask = _same_edge(nx1, nx2, ny1, ny2) if same_edge_only else None

    # ||e||^2_{L2(dOmega)}
    loss_l2 = area * 0.5 * (torch.mean(ex**2) + torch.mean(ey**2))

    # ||d_s e||^2_{L2(dOmega)}
    loss_grad = area * 0.5 * (torch.mean(ex_s**2) + torch.mean(ey_s**2))

    # |d_s e|^2_{H^{1/2}(dOmega)}
    loss_semi = _h12_seminorm_sq((ex_s - ey_s)**2, dist, mask)

    return loss_l2 + loss_grad + loss_semi


# ----------------------------------------------------------------------------------------------
# Neumann part:   || d_n v - g_2 ||^2_{H^{1/2}(dOmega)} = ||e||^2_{L2} + |e|^2_{H^{1/2}},  e = d_n v - g_2
# ----------------------------------------------------------------------------------------------
def _neumann_error(net, b1, b2, n1, n2, neumann_data):
    """e = d_n v - g_2 = grad v . n - g_2    [N,1]."""
    u = net(b1, b2)
    g = torch.autograd.grad(u.sum(), [b1, b2], create_graph=True)
    return g[0]*n1 + g[1]*n2 - neumann_data


def bdryloss_neumann(net, bdx1, bdx2, bdy1, bdy2,
                     nx1, nx2, ny1, ny2,
                     bdrydata_neumann_x, bdrydata_neumann_y,
                     same_edge_only=False):
    """|| d_n v - g_2 ||^2_{H^{1/2}(dOmega)} = ||e||^2_{L2} + int int |e(x)-e(y)|^2 / |x-y|^2
    (same_edge_only: see bdryloss_dirichlet; d_n v also jumps at the corners)."""
    ex = _neumann_error(net, bdx1, bdx2, nx1, nx2, bdrydata_neumann_x)
    ey = _neumann_error(net, bdy1, bdy2, ny1, ny2, bdrydata_neumann_y)

    dist = _pair_distance(bdx1, bdx2, bdy1, bdy2)
    mask = _same_edge(nx1, nx2, ny1, ny2) if same_edge_only else None

    loss_l2 = area * 0.5 * (torch.mean(ex**2) + torch.mean(ey**2))
    loss_semi = _h12_seminorm_sq((ex - ey)**2, dist, mask)

    return loss_l2 + loss_semi
