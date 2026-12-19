import torch

mse_loss = torch.nn.MSELoss()

s = 1/2; n = 2;  p = 2; eps = 1e-8; area = 6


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
    """
    Deep Ritz energy for the biharmonic equation  Delta^2 u = f:
        J(u) = 1/2 * int (Delta u)^2 - int f u      (|Omega| = 1, so mean = integral)
    """
    out = net(intx1, intx2, intx3)
    u_xx, u_yy, u_zz = pde(intx1, intx2, intx3, net)
    zero_vec = torch.zeros_like(u_xx)

    # FIX: the Laplacian is the SUM u_xx+u_yy+u_zz, squared.
    # (The old code used u_xx^2 + u_yy^2 + u_zz^2, which is the operator
    #  d^4/dx^4 + d^4/dy^4 + d^4/dz^4, not the biharmonic operator.)
    loss_int_laplacian = 0.5 * mse_loss(u_xx + u_yy + u_zz, zero_vec)
    loss_int_f = torch.mean(out * pdedata)

    return loss_int_laplacian - loss_int_f


def bdryloss1(net, bdx1, bdx2, bdx3, bdy1, bdy2, bdy3, bdrydata_diri_x, bdrydata_diri_y):
    """||net - g||^2_{H^{1/2}(dOmega)} = L2^2 + |.|^2_{H^{1/2}} (Monte Carlo, pairs (x_i, y_i))."""
    bdrylossintegral_x = net(bdx1, bdx2, bdx3) - bdrydata_diri_x
    bdrylossintegral_y = net(bdy1, bdy2, bdy3) - bdrydata_diri_y

    dist = torch.sqrt((bdx1 - bdy1)**2 + (bdx2 - bdy2)**2 + (bdx3 - bdy3)**2 + eps)

    integrand = (bdrylossintegral_x - bdrylossintegral_y)**p / dist**(s*p + n)
    loss_h12_semi = area**2 * torch.mean(integrand)

    loss_l2 = area * 0.5 * (torch.mean(bdrylossintegral_x**p) +
                            torch.mean(bdrylossintegral_y**p))

    return loss_l2 + loss_h12_semi


def _neumann_error(net, b1, b2, b3, n1, n2, n3, neumann_data, gradtau_data):
    """
    Returns
      e     = du/dn(net) - neumann_data                       [N,1]
      e_tau = tangential gradient of e on the boundary         [N,3]

    e_tau = grad_tau( du/dn(net) ) - gradtau_data, where gradtau_data is the
    tangential gradient of the GROUND-TRUTH Neumann data (supplied by data.py).
    On each cube face n is constant, so grad(du/dn) = grad(n . grad u).
    """
    u = net(b1, b2, b3)
    g = torch.autograd.grad(u.sum(), [b1, b2, b3], create_graph=True)
    u_n = g[0]*n1 + g[1]*n2 + g[2]*n3
    e = u_n - neumann_data

    gn = torch.cat(torch.autograd.grad(u_n.sum(), [b1, b2, b3], create_graph=True), dim=1)  # [N,3]
    nvec = torch.cat([n1, n2, n3], dim=1)
    gn_tau = gn - (gn * nvec).sum(dim=1, keepdim=True) * nvec     # remove the normal component
    e_tau = gn_tau - gradtau_data
    return e, e_tau


def bdryloss2(net, bdx1, bdx2, bdx3, bdy1, bdy2, bdy3,
              nx1, nx2, nx3, ny1, ny2, ny3,
              bdrydata_neumann_x, bdrydata_neumann_y,
              bdrydata_gradtau_x, bdrydata_gradtau_y, same_face_only=False):
    """
    ||e||^2_{H^{3/2}(dOmega)} = ||e||^2_{L2} + ||grad_tau e||^2_{L2} + |grad_tau e|^2_{H^{1/2}},
    with  e = du/dn(net) - g_N,  and

        |grad_tau e|^2_{H^{1/2}} = int_G int_G |grad_tau e(x) - grad_tau e(y)|^2 / |x-y|^3 dS_x dS_y.

    Monte Carlo with the pairs (x_i, y_i), both uniform on dOmega:  |dOmega|^2 * mean(integrand).

    same_face_only=False : all pairs (x_i, y_i), exactly the formula above (default).
    same_face_only=True  : only pairs lying on the same cube face (a "broken" seminorm).
                           Use it if the loss is very noisy: for pairs on two different faces the
                           vectors grad_tau e(x), grad_tau e(y) lie in different planes and, unless the
                           field matches across the edge, the integrand is O(1)/|x-y|^3 near the edge.
    """
    ex, ex_tau = _neumann_error(net, bdx1, bdx2, bdx3, nx1, nx2, nx3,
                                bdrydata_neumann_x, bdrydata_gradtau_x)
    ey, ey_tau = _neumann_error(net, bdy1, bdy2, bdy3, ny1, ny2, ny3,
                                bdrydata_neumann_y, bdrydata_gradtau_y)

    dist = torch.sqrt((bdx1 - bdy1)**2 + (bdx2 - bdy2)**2 + (bdx3 - bdy3)**2 + eps)

    # |grad_tau e|^2_{H^{1/2}}   (vector valued: Euclidean norm of the difference of the 3-vectors)
    diff_tau = ex_tau - ey_tau                                              # [N,3]
    integrand = diff_tau.pow(2).sum(dim=1, keepdim=True) / dist**(s*p + n)   # [N,1]

    if same_face_only:
        nvec_x = torch.cat([nx1, nx2, nx3], dim=1)
        nvec_y = torch.cat([ny1, ny2, ny3], dim=1)
        same_face = ((nvec_x * nvec_y).sum(dim=1, keepdim=True) > 0.5).float()   # n_x . n_y = 1 only on the same face
        integrand = integrand * same_face

    loss_h12_semi = area**2 * torch.mean(integrand)

    # ||e||^2_{L2}
    loss_l2 = area * 0.5 * (torch.mean(ex**p) + torch.mean(ey**p))

    # ||grad_tau e||^2_{L2}
    loss_grad = area * 0.5 * (torch.mean(ex_tau.pow(2).sum(dim=1)) +
                              torch.mean(ey_tau.pow(2).sum(dim=1)))

    return loss_l2 + loss_grad + loss_h12_semi    # = ||e||^2_{H^{3/2}(dOmega)}
