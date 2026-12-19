"""
Deep Ritz loss for the biharmonic problem  Delta^2 u = f  on Omega = (0,1)^3  with weakly enforced
Dirichlet and Neumann data:

  L_lambda(v) = 1/2 int_Omega |Delta v|^2 - int_Omega f v
              + lambda/2 * || v      - g_1 ||^2_{H^{3/2}(dOmega)}          g_1 = u|_{dOmega}
              + lambda/2 * || d_n v  - g_2 ||^2_{H^{1/2}(dOmega)}          g_2 = du/dn|_{dOmega}

  pdeloss            : 1/2 int |Delta v|^2 - int f v
  bdryloss_dirichlet : || v - g_1 ||^2_{H^{3/2}(dOmega)}
  bdryloss_neumann   : || d_n v - g_2 ||^2_{H^{1/2}(dOmega)}

(the factors lambda/2 are applied in solver_Adams.py:  bw_dir = bw_neu = lambda/2).

All boundary integrals are Monte Carlo estimates.  With x_i, y_i independent and uniform on dOmega
(|dOmega| = 6):
      int_G f dS                        ~  |G| * mean f(x_i)
      int_G int_G F(x,y) dS_x dS_y      ~  |G|^2 * mean F(x_i, y_i)
"""
import torch

mse_loss = torch.nn.MSELoss()

s = 1/2; n = 2;  p = 2; eps = 1e-8; area = 6     # H^s(dOmega), s = 1/2, dim dOmega = n = 2, p = 2, |dOmega| = 6


# ----------------------------------------------------------------------------------------------
# interior part:  1/2 int |Delta v|^2 - int f v
# ----------------------------------------------------------------------------------------------
def pde(x1, x2, x3, net):
    """
    Compute the diagonal second derivatives u_xx, u_yy, u_zz of the net
    at the points (x1, x2, x3) via automatic differentiation.
    """
    u = net(x1, x2, x3)

    u_x = torch.autograd.grad(u.sum(), x1, create_graph=True)[0]
    u_y = torch.autograd.grad(u.sum(), x2, create_graph=True)[0]
    u_z = torch.autograd.grad(u.sum(), x3, create_graph=True)[0]

    u_xx = torch.autograd.grad(u_x.sum(), x1, create_graph=True)[0]
    u_yy = torch.autograd.grad(u_y.sum(), x2, create_graph=True)[0]
    u_zz = torch.autograd.grad(u_z.sum(), x3, create_graph=True)[0]

    return u_xx, u_yy, u_zz


def pdeloss(net, intx1, intx2, intx3, pdedata):
    """1/2 int (Delta v)^2 - int f v      (|Omega| = 1, so mean = integral)."""
    out = net(intx1, intx2, intx3)
    u_xx, u_yy, u_zz = pde(intx1, intx2, intx3, net)
    zero_vec = torch.zeros_like(u_xx)

    # the Laplacian is the SUM u_xx + u_yy + u_zz, squared
    loss_int_laplacian = 0.5 * mse_loss(u_xx + u_yy + u_zz, zero_vec)
    loss_int_f = torch.mean(out * pdedata)

    return loss_int_laplacian - loss_int_f


# ----------------------------------------------------------------------------------------------
# helpers for the boundary norms
# ----------------------------------------------------------------------------------------------
def _pair_distance(bdx1, bdx2, bdx3, bdy1, bdy2, bdy3):
    """|x_i - y_i|  (eps keeps 1/dist^3 finite)."""
    return torch.sqrt((bdx1 - bdy1)**2 + (bdx2 - bdy2)**2 + (bdx3 - bdy3)**2 + eps)


def _same_face(nx1, nx2, nx3, ny1, ny2, ny3):
    """1.0 if x_i and y_i lie on the same cube face (n_x . n_y = 1), else 0.0.   Shape [N,1]."""
    return ((nx1*ny1 + nx2*ny2 + nx3*ny3) > 0.5).float()


def _h12_seminorm_sq(diff_sq, dist, mask=None):
    """
    Monte Carlo estimate of   |F|^2_{H^{1/2}(dOmega)} = int int |F(x)-F(y)|^2 / |x-y|^{n+s*p} dS dS ,
    n + s*p = 2 + 1 = 3, where diff_sq[i] = |F(x_i) - F(y_i)|^2  (F may be vector valued; shape [N,1]).
    """
    integrand = diff_sq / dist**(s*p + n)
    if mask is not None:
        integrand = integrand * mask
    return area**2 * torch.mean(integrand)


# ----------------------------------------------------------------------------------------------
# Dirichlet part:   || v - g_1 ||^2_{H^{3/2}(dOmega)}
#    = ||e||^2_{L2} + ||grad_tau e||^2_{L2} + int int |grad_tau e(x) - grad_tau e(y)|^2 / |x-y|^3 ,
#      e = v - g_1 on dOmega
# ----------------------------------------------------------------------------------------------
def _dirichlet_error(net, b1, b2, b3, n1, n2, n3, dirichlet_data, gradtau_data):
    """
    Returns
      e     = v - g_1                                     [N,1]
      e_tau = surface gradient of e = grad_tau v - grad_tau g_1   [N,3]

    The surface gradient of the trace of v is the tangential part of the 3D gradient:
        grad_tau v = grad v - (grad v . n) n .
    gradtau_data = grad_tau g_1 (ground truth, from g_tr.data_gen_bdry_dirichlet_gradtau).
    """
    u = net(b1, b2, b3)
    e = u - dirichlet_data

    gu = torch.cat(torch.autograd.grad(u.sum(), [b1, b2, b3], create_graph=True), dim=1)   # [N,3]
    nvec = torch.cat([n1, n2, n3], dim=1)                                                 # [N,3]
    gu_tau = gu - (gu * nvec).sum(dim=1, keepdim=True) * nvec     # remove the normal component
    e_tau = gu_tau - gradtau_data
    return e, e_tau


def bdryloss_dirichlet(net, bdx1, bdx2, bdx3, bdy1, bdy2, bdy3,
                       nx1, nx2, nx3, ny1, ny2, ny3,
                       bdrydata_diri_x, bdrydata_diri_y,
                       bdrydata_dirgradtau_x, bdrydata_dirgradtau_y,
                       same_face_only=False):
    """
    || v - g_1 ||^2_{H^{3/2}(dOmega)} = ||e||^2_{L2} + ||grad_tau e||^2_{L2} + |grad_tau e|^2_{H^{1/2}}.

    same_face_only=False : the double integral runs over ALL pairs (x_i, y_i)  (default, the formula above).
    same_face_only=True  : only pairs on the same cube face (a "broken" seminorm).  Try it if the loss is
                           very noisy: for pairs on two different faces, grad_tau e(x) and grad_tau e(y)
                           lie in different planes, and unless the field matches across the edge the
                           integrand is O(1)/|x-y|^3 near the edge.
    """
    ex, ex_tau = _dirichlet_error(net, bdx1, bdx2, bdx3, nx1, nx2, nx3,
                                  bdrydata_diri_x, bdrydata_dirgradtau_x)
    ey, ey_tau = _dirichlet_error(net, bdy1, bdy2, bdy3, ny1, ny2, ny3,
                                  bdrydata_diri_y, bdrydata_dirgradtau_y)

    dist = _pair_distance(bdx1, bdx2, bdx3, bdy1, bdy2, bdy3)
    mask = _same_face(nx1, nx2, nx3, ny1, ny2, ny3) if same_face_only else None

    # ||e||^2_{L2(dOmega)}
    loss_l2 = area * 0.5 * (torch.mean(ex**2) + torch.mean(ey**2))

    # ||grad_tau e||^2_{L2(dOmega)}
    loss_grad = area * 0.5 * (torch.mean(ex_tau.pow(2).sum(dim=1)) +
                              torch.mean(ey_tau.pow(2).sum(dim=1)))

    # |grad_tau e|^2_{H^{1/2}(dOmega)}   (vector valued: Euclidean norm of the difference of the 3-vectors)
    diff_sq = (ex_tau - ey_tau).pow(2).sum(dim=1, keepdim=True)          # [N,1]
    loss_semi = _h12_seminorm_sq(diff_sq, dist, mask)

    return loss_l2 + loss_grad + loss_semi


# ----------------------------------------------------------------------------------------------
# Neumann part:   || d_n v - g_2 ||^2_{H^{1/2}(dOmega)} = ||e||^2_{L2} + |e|^2_{H^{1/2}},  e = d_n v - g_2
# ----------------------------------------------------------------------------------------------
def _neumann_error(net, b1, b2, b3, n1, n2, n3, neumann_data):
    """e = d_n v - g_2 = grad v . n - g_2    [N,1]."""
    u = net(b1, b2, b3)
    g = torch.autograd.grad(u.sum(), [b1, b2, b3], create_graph=True)
    return g[0]*n1 + g[1]*n2 + g[2]*n3 - neumann_data


def bdryloss_neumann(net, bdx1, bdx2, bdx3, bdy1, bdy2, bdy3,
                     nx1, nx2, nx3, ny1, ny2, ny3,
                     bdrydata_neumann_x, bdrydata_neumann_y):
    """|| d_n v - g_2 ||^2_{H^{1/2}(dOmega)} = ||e||^2_{L2} + int int |e(x)-e(y)|^2 / |x-y|^3."""
    ex = _neumann_error(net, bdx1, bdx2, bdx3, nx1, nx2, nx3, bdrydata_neumann_x)
    ey = _neumann_error(net, bdy1, bdy2, bdy3, ny1, ny2, ny3, bdrydata_neumann_y)

    dist = _pair_distance(bdx1, bdx2, bdx3, bdy1, bdy2, bdy3)

    loss_l2 = area * 0.5 * (torch.mean(ex**2) + torch.mean(ey**2))
    loss_semi = _h12_seminorm_sq((ex - ey)**2, dist)

    return loss_l2 + loss_semi
