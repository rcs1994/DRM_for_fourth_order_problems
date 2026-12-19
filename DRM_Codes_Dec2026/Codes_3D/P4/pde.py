"""
Deep Ritz loss for the biharmonic problem on Omega = (0,1)^3

      Delta^2 u = f  in Omega,     u = g_1  and  d^2u/dn^2 = g_2  on dOmega.

  L_lambda(v) = 1/2 int_Omega |D^2 v|^2 - int_Omega f v
              - int_dOmega g_2 (dv/dn)
              + lambda/2 * int_dOmega (v - g_1)^2

  pdeloss            : 1/2 int_Omega |D^2 v|^2 - int_Omega f v
  bdryloss           : int_dOmega (v - g_1)^2          (multiplied by lambda/2 in solver_Adams.py)
                       int_dOmega g_2 (dv/dn)          (enters the loss with a MINUS sign)

D^2 v is the full Hessian and |D^2 v|^2 its Frobenius norm,
      |D^2 v|^2 = v_xx^2 + v_yy^2 + v_zz^2 + 2 (v_xy^2 + v_xz^2 + v_yz^2).

It must NOT be replaced by (Delta v)^2: the two energies have different natural boundary conditions
(d^2u/dn^2 = g_2 for |D^2 v|^2, but Delta u = g_2 for (Delta v)^2).

All integrals are computed with the quadrature points x_i and weights w_i from data.py:
      int F  ~  sum_i w_i F(x_i)
"""
import torch


def _grad(f, var):
    """Gradient of f w.r.t. each tensor in var (f[i] depends only on the i-th point)."""
    return torch.autograd.grad(f.sum(), var, create_graph=True)


# ----------------------------------------------------------------------------------------------
# interior part:  1/2 int |D^2 v|^2 - int f v
# ----------------------------------------------------------------------------------------------
def pde(x1, x2, x3, net):
    """Return v and the six distinct entries of its Hessian, each of shape [N,1]."""
    u = net(x1, x2, x3)

    u_x, u_y, u_z = _grad(u, [x1, x2, x3])

    u_xx, u_xy, u_xz = _grad(u_x, [x1, x2, x3])
    u_yy, u_yz = _grad(u_y, [x2, x3])
    u_zz = _grad(u_z, [x3])[0]

    return u, u_xx, u_yy, u_zz, u_xy, u_xz, u_yz


def pdeloss(net, intx1, intx2, intx3, pdedata, weight_int):
    """1/2 int_Omega |D^2 v|^2 - int_Omega f v."""
    u, u_xx, u_yy, u_zz, u_xy, u_xz, u_yz = pde(intx1, intx2, intx3, net)

    hess_sq = u_xx**2 + u_yy**2 + u_zz**2 + 2.0*(u_xy**2 + u_xz**2 + u_yz**2)

    return torch.sum(weight_int*(0.5*hess_sq - pdedata*u))


# ----------------------------------------------------------------------------------------------
# boundary part
# ----------------------------------------------------------------------------------------------
def bdryloss(net, bdx1, bdx2, bdx3, nx1, nx2, nx3, bdrydata_g1, bdrydata_g2, weight_bdry):
    """
    Returns
      loss_dir = int_dOmega (v - g_1)^2
      loss_neu = int_dOmega g_2 (dv/dn)
    (both from a single evaluation of the net on the boundary points).
    """
    u = net(bdx1, bdx2, bdx3)
    u_x, u_y, u_z = _grad(u, [bdx1, bdx2, bdx3])
    dudn = u_x*nx1 + u_y*nx2 + u_z*nx3

    loss_dir = torch.sum(weight_bdry*(u - bdrydata_g1)**2)
    loss_neu = torch.sum(weight_bdry*bdrydata_g2*dudn)

    return loss_dir, loss_neu
