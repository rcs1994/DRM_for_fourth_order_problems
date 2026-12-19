import torch

mse_loss = torch.nn.MSELoss()

s = 1/2; n = 2;  p = 2; eps = 1e-8; area = 6

def pde(x1, x2, x3, net):
    """
    Compute the second derivatives (Hessian entries) of u
    at the points (x1, x2, x3) via automatic differentiation.
    """
    # 1) forward pass
    u = net(x1, x2, x3)

    # 2) first derivatives
    u_x = torch.autograd.grad(u.sum(), x1, create_graph=True)[0]
    u_y = torch.autograd.grad(u.sum(), x2, create_graph=True)[0]
    u_z = torch.autograd.grad(u.sum(), x3, create_graph=True)[0]

    # 3) second derivatives
    u_xx = torch.autograd.grad(u_x.sum(), x1, create_graph=True)[0]
    u_yy = torch.autograd.grad(u_y.sum(), x2, create_graph=True)[0]
    u_zz = torch.autograd.grad(u_z.sum(), x3, create_graph=True)[0]

    # |D^2u|^2 = u_xx^2 + u_yy^2 + u_zz^2 + 2 u_xy^2 + 2 u_xz^2 + 2 u_yz^2

    return u_xx, u_yy, u_zz




def pdeloss(net, intx1, intx2, intx3, pdedata):
    out = net(intx1, intx2, intx3)
    u_xx, u_yy, u_zz = pde(intx1, intx2, intx3, net)
    zero_vec = torch.zeros([len(intx1), 1])
    loss_int_laplacian = 0.5 * mse_loss(u_xx + u_yy + u_zz, zero_vec)

    loss_int_f = torch.mean(out*pdedata)
    


    loss_int = loss_int_laplacian - loss_int_f


    return loss_int



def bdryloss1(net, bdx1, bdx2, bdx3, bdy1, bdy2, bdy3, bdrydata_diri_x, bdrydata_diri_y):
    bdrylossintegral_x = net(bdx1, bdx2, bdx3) - bdrydata_diri_x
    bdrylossintegral_y = net(bdy1, bdy2, bdy3) - bdrydata_diri_y
    
    dist = torch.sqrt((bdx1 - bdy1)**p + (bdx2 - bdy2)**p + (bdx3 - bdy3)**p + eps)
    
    integrand = (bdrylossintegral_x - bdrylossintegral_y)**p / dist**(s*p+n)
    
    loss_h12_semi = area**2 * torch.mean(integrand)

    loss_l2 = area * 0.5 * (torch.mean(bdrylossintegral_x**p) +
                            torch.mean(bdrylossintegral_y**p))

    loss_h12 = loss_l2 + loss_h12_semi
    
    return loss_h12


# need to compute H^{3/2}(\partial\Omega) norm of d/dn net - bdrydate_neumann

def bdryloss2(net, bdx1, bdx2, bdx3, bdy1, bdy2, bdy3, nx1, nx2, nx3, ny1, ny2, ny3, bdrydata_neumann_x, bdrydata_neumann_y):
    u_x1 = torch.autograd.grad(net(bdx1, bdx2, bdx3).sum(), bdx1, create_graph=True)[0]
    u_x2 = torch.autograd.grad(net(bdx1, bdx2, bdx3).sum(), bdx2, create_graph=True)[0]
    u_x3 = torch.autograd.grad(net(bdx1, bdx2, bdx3).sum(), bdx3, create_graph=True)[0]
    u_y1 = torch.autograd.grad(net(bdy1, bdy2, bdy3).sum(), bdy1, create_graph=True)[0]
    u_y2 = torch.autograd.grad(net(bdy1, bdy2, bdy3).sum(), bdy2, create_graph=True)[0]
    u_y3 = torch.autograd.grad(net(bdy1, bdy2, bdy3).sum(), bdy3, create_graph=True)[0]
    
    u_nx = u_x1 * nx1 + u_x2 * nx2 + u_x3 * nx3
    u_ny = u_y1 * ny1 + u_y2 * ny2 + u_y3 * ny3
    
    bdrylossintegral_x = u_nx - bdrydata_neumann_x
    bdrylossintegral_y = u_ny - bdrydata_neumann_y
    
    dist = torch.sqrt((bdx1 - bdy1)**p + (bdx2 - bdy2)**p + (bdx3 - bdy3)**p + eps)
    
    integrand = (bdrylossintegral_x - bdrylossintegral_y)**p / dist**(s*p+n)
    
    loss_h32_semi = area**2 * torch.mean(integrand)

    loss_l2 = area * 0.5 * (torch.mean(bdrylossintegral_x**p) +
                            torch.mean(bdrylossintegral_y**p))
    
    #compute gradient of  u_nx - bdrydata_neumann_x wtih respect to bdx1, bdx2, bdx3 CHECK THIS Part
    
    grad_u_nx = torch.autograd.grad(bdrylossintegral_x.sum(), [bdx1, bdx2, bdx3], create_graph=True)
    grad_u_ny = torch.autograd.grad(bdrylossintegral_y.sum(), [bdy1, bdy2, bdy3], create_graph=True)
    
    loss_H1_semi_norm_x = torch.mean(grad_u_nx[0]**2 + grad_u_nx[1]**2 + grad_u_nx[2]**2)
    loss_H1_semi_norm_y = torch.mean(grad_u_ny[0]**2 + grad_u_ny[1]**2 + grad_u_ny[2]**2)   
    
    loss_H1_semi_norm = 0.5 * (loss_H1_semi_norm_x + loss_H1_semi_norm_y)
    
    loss_h32 = loss_l2  + loss_H1_semi_norm + loss_h32_semi
    
    return loss_h32
    
    
    
    
     
     

    
    

