"""
Deep Ritz loss for the biharmonic problem with Dirichlet / Navier-type boundary data

      Delta^2 u = f   in Omega = (0,1)^3 ,      u = g_1  on dOmega ,      Delta u = g_2  on dOmega :

  L_lambda(v) = 1/2 int_Omega |Delta v|^2 - int_Omega f v - int_{dOmega} g_2 d_n v + lambda/2 * || v - g_1 ||^2_{L2(dOmega)}

  pdeloss  : 1/2 int |Delta v|^2 - int f v
  bdryloss : returns the two boundary pieces
                 || v - g_1 ||^2_{L2(dOmega)}       (to be multiplied by lambda/2 = bw_dir in solver_Adams.py)
                 int_{dOmega} g_2 d_n v             (enters the loss with a MINUS sign, weight 1)

  total loss  =  pdeloss  -  int g_2 d_n v  +  (lambda/2) ||v - g_1||^2_{L2(dOmega)}

(Delta = u_xx + u_yy + u_zz.)  Boundary integrals are Monte Carlo estimates with x_i uniform on dOmega
(|dOmega| = 6):   int_{dOmega} h dS  ~  6 * mean h(x_i).
"""
import torch

mse_loss = torch.nn.MSELoss()

area = 6     # |dOmega| for the unit cube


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
# boundary part
# ----------------------------------------------------------------------------------------------
def bdryloss(net, bd1, bd2, bd3, n1, n2, n3, dirichlet_data, g2_data):
    """
    Returns the pair
        loss_dir  = || v - g_1 ||^2_{L2(dOmega)}   ~ 6 * mean (v - g_1)^2
        loss_flux = int_{dOmega} g_2 d_n v          ~ 6 * mean (g_2 * grad v . n)

    bd1, bd2, bd3 : boundary points (must have requires_grad=True: d_n v is computed by autograd)
    n1, n2, n3    : outward unit normals at these points
    dirichlet_data, g2_data : g_1 = u|_{dOmega},  g_2 = Delta u|_{dOmega}   (constants, shape [N,1])

    The loss to minimise is   pdeloss - loss_flux + (lambda/2) * loss_dir .
    """
    u = net(bd1, bd2, bd3)

    g = torch.autograd.grad(u.sum(), [bd1, bd2, bd3], create_graph=True)
    dn_u = g[0]*n1 + g[1]*n2 + g[2]*n3                       # d_n v = grad v . n

    loss_dir = area * torch.mean((u - dirichlet_data)**2)
    loss_flux = area * torch.mean(g2_data * dn_u)

    return loss_dir, loss_flux
