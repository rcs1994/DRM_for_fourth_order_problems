import numpy as np
from torch.autograd import Variable
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
from matplotlib.ticker import LinearLocator, FormatStrFormatter
import pickle as pkl
import json
import g_tr as gt
import tools

dtype = torch.float64      # same precision as in solver_Adams.py


resolution = 51      # grid 0, 0.02, ..., 1 (both end points, i.e. all six faces, are included)
val_x1=np.linspace(0,1,resolution).reshape(-1,1)
val_x2=np.linspace(0,1,resolution).reshape(-1,1)
val_x3=np.linspace(0,1,resolution).reshape(-1,1)
t_vx1 = Variable(torch.from_numpy(val_x1)).type(dtype)
t_vx2 = Variable(torch.from_numpy(val_x2)).type(dtype)
t_vx3 = Variable(torch.from_numpy(val_x3)).type(dtype)



#Generate grids to output graph
val_ms_x1, val_ms_x2, val_ms_x3 = np.meshgrid(val_x1, val_x2, val_x3)
plot_val_x1 = np.ravel(val_ms_x1).reshape(-1,1)
plot_val_x2 = np.ravel(val_ms_x2).reshape(-1,1)
plot_val_x3 = np.ravel(val_ms_x3).reshape(-1,1)

t_val_vx1,t_val_vx2,t_val_vx3 = tools.from_numpy_to_tensor([plot_val_x1,plot_val_x2,plot_val_x3],[False,False,False],dtype=dtype)

y_gt,f = gt.data_gen_interior(np.concatenate([plot_val_x1,plot_val_x2,plot_val_x3],axis=1))

t_ygt = tools.from_numpy_to_tensor([y_gt],[False,False,False,False],dtype=dtype)


def plot_3D(net,path,z0=0.5):
    # surface plot of the slice x3 = z0 (z0 is rounded to the nearest point of the grid 0, 0.02, ..., 1)
    k = min(max(int(round(z0*(resolution-1))), 0), resolution-1)
    data = net(t_val_vx1,t_val_vx2,t_val_vx3).detach().numpy().reshape([resolution,resolution,resolution])
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.set_title('slice x3 = {:.2f}'.format(val_x3[k,0]))
    surf = ax.plot_surface(val_ms_x1[:,:,k],val_ms_x2[:,:,k],data[:,:,k], cmap=cm.coolwarm,linewidth=0, antialiased=False)
    ax.zaxis.set_major_locator(LinearLocator(10))
    ax.zaxis.set_major_formatter(FormatStrFormatter('%.02f'))
    fig.colorbar(surf, shrink=0.5, aspect=5)

    plt.savefig(path)
    plt.close()


def compute_error(net):
    # Evaluate the network
    with torch.no_grad():
        pred = net(t_val_vx1, t_val_vx2, t_val_vx3).cpu().numpy().reshape([resolution, resolution, resolution])

    # Ground truth
    ms_ugt = y_gt.reshape([resolution, resolution, resolution])

    # Flatten
    ms_ugt_flat = ms_ugt.flatten()
    pred_flat = pred.flatten()

    # L² error and relative error
    l2_error = np.sqrt(np.mean((ms_ugt_flat - pred_flat)**2))
    l2_relative_error = l2_error / np.sqrt(np.mean(ms_ugt_flat**2))

    return l2_error, l2_relative_error


def compute_boundary_error(net, m=40):
    """
    Errors in the two boundary conditions on a uniform grid of the six faces (m x m midpoints per face):
        sqrt(mean |v - g_1|^2)   and   sqrt(mean |d^2v/dn^2 - g_2|^2).
    """
    t = (np.arange(m) + 0.5)/m
    a, b = [c.reshape(-1) for c in np.meshgrid(t, t)]
    pts, nor = [], []
    for axis in range(3):
        for side in (0.0, 1.0):
            pts.append(np.insert(np.stack([a, b], axis=1), axis, side, axis=1))
            normal = np.zeros((m*m, 3))
            normal[:, axis] = 2.0*side - 1.0
            nor.append(normal)
    pts, nor = np.concatenate(pts), np.concatenate(nor)
    g1, g2 = gt.data_gen_bdry(pts, nor)

    X = torch.from_numpy(pts).type(dtype).requires_grad_(True)
    n = torch.from_numpy(nor).type(dtype)
    v = net(X[:, 0:1], X[:, 1:2], X[:, 2:3])
    dvdn = (torch.autograd.grad(v.sum(), X, create_graph=True)[0]*n).sum(dim=1, keepdim=True)
    # n is constant on each face, so d/dn (dv/dn) = n^T (D^2 v) n
    d2vdn2 = (torch.autograd.grad(dvdn.sum(), X)[0]*n).sum(dim=1, keepdim=True)

    err_g1 = np.sqrt(np.mean((v.detach().numpy() - g1)**2))
    err_g2 = np.sqrt(np.mean((d2vdn2.numpy() - g2)**2))
    return err_g1, err_g2
