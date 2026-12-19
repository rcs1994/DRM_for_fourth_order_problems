from time import time
import numpy as np
import torch
from torch.utils.data import TensorDataset
import torch.optim as opt
import matplotlib.pyplot as plt
import torch.utils.data.dataset as Dataset
import torch.utils.data.dataloader as Dataloader
from torch.autograd import Variable
import pickle as pkl
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
from matplotlib.ticker import LinearLocator, FormatStrFormatter
import model,pde,data,tools,g_tr,validation
import csv
import os
os.environ['KMP_DUPLICATE_LIB_OK']='True'


# Double precision is essential: in float32 LBFGS can stop moving completely, because the decrease of
# the loss in one step is lost in round-off and the line search returns a step of length zero.
dtype = torch.float64
torch.set_default_dtype(dtype)
torch.manual_seed(0)           # reproducible initial weights; change the number to try another start

y = model.NN()
y.apply(model.init_weights)
dataname = data.dataname                      # always the file data.py just wrote (e.g. 'gauss_4096pts')
name = 'results/'

# Penalty parameter: increased in stages (continuation). Each stage starts from the network of the
# previous one. Starting directly with a large lambda leaves the network stuck near v = 0.
lambda_stages    = [1000, 8000, 64000]     # the last value is the lambda of the final loss
lbfgs_iterations = [  40,   60,   200]     # LBFGS iterations (of max 20 inner steps) in each stage

adam_epochs = 300                          # Adam is only a short warm-up, with lambda_stages[0]
adam_lr = 1e-3

z_slice = 0.3          # all pictures show the plane z = z_slice, i.e. the function u(x, y, z_slice)

if not os.path.exists(name):
    os.makedirs(name)

if not os.path.exists(name+"y_plot/"):
    os.makedirs(name+"y_plot/")


params = list(y.parameters())


with open("dataset/"+dataname,'rb') as pfile:
    int_col = pkl.load(pfile)
    bdry_col = pkl.load(pfile)
    normal_vec = pkl.load(pfile)
    weight_int = pkl.load(pfile)
    weight_bdry = pkl.load(pfile)

print(int_col.shape,bdry_col.shape,normal_vec.shape)

intx1,intx2,intx3 = np.split(int_col,3,axis=1)
bdx1,bdx2,bdx3 = np.split(bdry_col,3,axis=1)
nx1,nx2,nx3 = np.split(normal_vec,3,axis=1)

# Convert numpy arrays to PyTorch tensors (gradients are needed w.r.t. the points, not the normals)
tintx1,tintx2,tintx3 = tools.from_numpy_to_tensor([intx1,intx2,intx3],[True,True,True],dtype=dtype)
tbdx1,tbdx2,tbdx3 = tools.from_numpy_to_tensor([bdx1,bdx2,bdx3],[True,True,True],dtype=dtype)
tw_int,tw_bdry = tools.from_numpy_to_tensor([weight_int,weight_bdry],[False,False],dtype=dtype)
tnx1,tnx2,tnx3 = tools.from_numpy_to_tensor([nx1,nx2,nx3],[False,False,False],dtype=dtype)


with open("dataset/gt_on_{}".format(dataname),'rb') as pfile:
    y_gt = pkl.load(pfile)
    f_np = pkl.load(pfile)
    g1_np = pkl.load(pfile)      # g_1 = u          on dOmega
    g2_np = pkl.load(pfile)      # g_2 = d^2u/dn^2  on dOmega

f, y_gt = tools.from_numpy_to_tensor([f_np, y_gt],[False,False],dtype=dtype)
bdrydata_g1, bdrydata_g2 = tools.from_numpy_to_tensor([g1_np, g2_np],[False,False],dtype=dtype)


# Adam optimizer for the warm-up
optimizer_adam = opt.Adam(params, lr=adam_lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)


def new_lbfgs():
    """A fresh LBFGS optimizer (its curvature history is only valid for one value of lambda)."""
    return opt.LBFGS(params, lr=1.0, line_search_fn='strong_wolfe', max_iter=20, history_size=100,
                     tolerance_grad=1e-12, tolerance_change=1e-14)


def safe_plot(net, path):
    """Plot but never let a failed file write (e.g. Google Drive) kill the training."""
    try:
        validation.plot_3D(net, path, z0=z_slice)
    except OSError as err:
        print(f"  (plot skipped: {err})")

### BEGIN From HERE

def compute_loss(lam):
    """
    L_lambda(v) = 1/2 int|D^2 v|^2 - int f v - int_dOmega g_2 dv/dn + (lambda/2) int_dOmega (v - g_1)^2
    Uses all interior and all boundary quadrature points (full batch).
    """
    loss_int = pde.pdeloss(y, tintx1, tintx2, tintx3, f, tw_int)
    loss_dir, loss_neu = pde.bdryloss(y, tbdx1, tbdx2, tbdx3, tnx1, tnx2, tnx3, bdrydata_g1, bdrydata_g2, tw_bdry)
    loss = loss_int - loss_neu + 0.5*lam*loss_dir
    return loss, loss_int, loss_neu, loss_dir


def report(label, parts):
    """Print the loss terms and the errors."""
    loss, loss_int, loss_neu, loss_dir = parts
    print(f"{label} | Total loss: {loss:.8f} | Loss_int: {loss_int:.8f} | int g2*dv/dn: {loss_neu:.8f} | int (v-g1)^2: {loss_dir:.3e}")
    l2_error, l2_relative_error = validation.compute_error(y)
    err_g1, err_g2 = validation.compute_boundary_error(y)
    print(f"{label} | L2 Error: {l2_error:.8f} | Relative L2 Error: {l2_relative_error:.8f} | bdry error v-g1: {err_g1:.3e} | bdry error d2v/dn2-g2: {err_g2:.3e}")


def closure_adam():
    optimizer_adam.zero_grad()
    parts = compute_loss(lambda_stages[0])
    parts[0].backward()
    optimizer_adam.step()
    return [p.item() for p in parts]


losslist = []
t_start = time()

print("=" * 80)
print("PHASE 1: Warm-up with Adam Optimizer")
print("=" * 80)

# Phase 1: warm-up with Adam
for epoch in range(adam_epochs): 
    parts = closure_adam()
    losslist.append(parts[0])

    if epoch % 100 == 0:
        report(f"Epoch {epoch}", parts)
        safe_plot(y, name+"y_plot/"+'epoch{}'.format(epoch))

print("\n" + "=" * 80)
print("PHASE 2: Training with LBFGS Optimizer, lambda increased in stages")
print("=" * 80)

# Stores the latest loss components computed inside the LBFGS closure
last = {}


def params_vector():
    return torch.cat([p.detach().reshape(-1) for p in params]).clone()


# Phase 2: LBFGS for each value of lambda
for lam, n_iter in zip(lambda_stages, lbfgs_iterations):

    print(f"\n--- lambda = {lam} ---")
    optimizer_lbfgs = new_lbfgs()

    def closure_lbfgs():
        """Closure for LBFGS: computes loss over all data, returns total loss"""
        optimizer_lbfgs.zero_grad()
        parts = compute_loss(lam)
        parts[0].backward()
        last['parts'] = [p.item() for p in parts]
        return parts[0]

    for iteration in range(n_iter):
        before = params_vector()
        optimizer_lbfgs.step(closure_lbfgs)
        stalled = torch.equal(before, params_vector())

        parts = last['parts']
        losslist.append(parts[0])

        if (iteration + 1) % 20 == 0 or iteration == n_iter - 1 or stalled:
            report(f"lambda {lam} | LBFGS Iteration {iteration + 1} | {time() - t_start:.0f}s", parts)
        if stalled:
            print("  LBFGS can no longer change the parameters: going on to the next stage.")
            break

    safe_plot(y, name+"y_plot/"+'lambda{}'.format(lam))

print("\n" + "=" * 80)
print("Training Complete!")
print("=" * 80)


torch.save(y,name+'y.pt')

with open(name+"loss.pkl",'wb') as pfile:
    pkl.dump(losslist,pfile)


n_pts = 50   # was 200 in 2D

x_pts = np.linspace(0,1,n_pts)
y_pts = np.linspace(0,1,n_pts)
z_pts = np.linspace(0,1,n_pts)

ms_x, ms_y, ms_z = np.meshgrid(x_pts,y_pts,z_pts)

x_pts = np.ravel(ms_x).reshape(-1,1)
t_pts = np.ravel(ms_y).reshape(-1,1)
z_pts = np.ravel(ms_z).reshape(-1,1)

collocations = np.concatenate([x_pts,t_pts,z_pts], axis=1)

y_gt, y_gt_x, y_gt_y, y_gt_z, y_gt_xx, y_gt_yy, y_gt_zz, y_gt_xy, y_gt_xz, y_gt_yz = g_tr.error_data_gen_interior(collocations)


ms_ugt = y_gt.reshape(ms_x.shape)
ms_ugt_x = y_gt_x.reshape(ms_x.shape)
ms_ugt_y = y_gt_y.reshape(ms_x.shape)
ms_ugt_z = y_gt_z.reshape(ms_x.shape)
ms_ugt_xx = y_gt_xx.reshape(ms_x.shape)
ms_ugt_yy = y_gt_yy.reshape(ms_x.shape)
ms_ugt_zz = y_gt_zz.reshape(ms_x.shape)
ms_ugt_xy = y_gt_xy.reshape(ms_x.shape)
ms_ugt_xz = y_gt_xz.reshape(ms_x.shape)
ms_ugt_yz = y_gt_yz.reshape(ms_x.shape)

pt_x = Variable(torch.from_numpy(x_pts).to(dtype),requires_grad=True)
pt_t = Variable(torch.from_numpy(t_pts).to(dtype),requires_grad=True)
pt_z = Variable(torch.from_numpy(z_pts).to(dtype),requires_grad=True)

pt_y = y(pt_x,pt_t,pt_z)


def grad(f, var, create_graph=True):
    return torch.autograd.grad(
        f, var,
        grad_outputs=torch.ones_like(f),
        create_graph=create_graph,
        retain_graph=True
    )[0]

y_x = grad(pt_y, pt_x)
y_t = grad(pt_y, pt_t)
y_z = grad(pt_y, pt_z)

y_xx = grad(y_x, pt_x, create_graph=False)
y_tt = grad(y_t, pt_t, create_graph=False)
y_zz = grad(y_z, pt_z, create_graph=False)

y_xt = grad(y_x, pt_t, create_graph=False)
y_xz = grad(y_x, pt_z, create_graph=False)
y_tz = grad(y_t, pt_z, create_graph=False)


def to_np(f):
    return f.detach().cpu().numpy().reshape(ms_x.shape)

y_np = to_np(pt_y)
y_x_np = to_np(y_x)
y_t_np = to_np(y_t)
y_z_np = to_np(y_z)

y_xx_np = to_np(y_xx)
y_tt_np = to_np(y_tt)
y_zz_np = to_np(y_zz)
y_xt_np = to_np(y_xt)
y_xz_np = to_np(y_xz)
y_tz_np = to_np(y_tz)


#groudtruth
ms_ugt_flat = ms_ugt.flatten()

ms_ugt_x_flat = ms_ugt_x.flatten()
ms_ugt_y_flat = ms_ugt_y.flatten()
ms_ugt_z_flat = ms_ugt_z.flatten()

ms_ugt_xx_flat = ms_ugt_xx.flatten()
ms_ugt_yy_flat = ms_ugt_yy.flatten()
ms_ugt_zz_flat = ms_ugt_zz.flatten()
ms_ugt_xy_flat = ms_ugt_xy.flatten()
ms_ugt_xz_flat = ms_ugt_xz.flatten()
ms_ugt_yz_flat = ms_ugt_yz.flatten()


#computed solution
ms_ysol_flat = y_np.flatten()
ms_ysol_x_flat = y_x_np.flatten()
ms_ysol_y_flat = y_t_np.flatten()
ms_ysol_z_flat = y_z_np.flatten()
ms_ysol_xx_flat = y_xx_np.flatten()
ms_ysol_yy_flat = y_tt_np.flatten()
ms_ysol_zz_flat = y_zz_np.flatten()
ms_ysol_xy_flat = y_xt_np.flatten()
ms_ysol_xz_flat = y_xz_np.flatten()
ms_ysol_yz_flat = y_tz_np.flatten()


# Compute the L2 error
l2_error = np.sqrt(np.mean((ms_ugt_flat - ms_ysol_flat)**2))

h1_seminorm_error = np.sqrt(np.mean((ms_ugt_x_flat - ms_ysol_x_flat)**2)
                            + np.mean((ms_ugt_y_flat - ms_ysol_y_flat)**2)
                            + np.mean((ms_ugt_z_flat - ms_ysol_z_flat)**2))

h2_seminorm_error = np.sqrt(np.mean((ms_ugt_xx_flat - ms_ysol_xx_flat)**2)
                            + np.mean((ms_ugt_yy_flat - ms_ysol_yy_flat)**2)
                            + np.mean((ms_ugt_zz_flat - ms_ysol_zz_flat)**2)
                            + 2*np.mean((ms_ugt_xy_flat - ms_ysol_xy_flat)**2)
                            + 2*np.mean((ms_ugt_xz_flat - ms_ysol_xz_flat)**2)
                            + 2*np.mean((ms_ugt_yz_flat - ms_ysol_yz_flat)**2))

# full H2 norm of the error, defined in the same way as h2_norm below
h2_error = np.sqrt(l2_error**2 + h1_seminorm_error**2 + h2_seminorm_error**2)

h2_norm = np.sqrt(np.mean(ms_ugt_flat**2)
                  + np.mean(ms_ugt_x_flat**2) + np.mean(ms_ugt_y_flat**2) + np.mean(ms_ugt_z_flat**2)
                  + np.mean(ms_ugt_xx_flat**2) + np.mean(ms_ugt_yy_flat**2) + np.mean(ms_ugt_zz_flat**2)
                  + 2*np.mean(ms_ugt_xy_flat**2) + 2*np.mean(ms_ugt_xz_flat**2) + 2*np.mean(ms_ugt_yz_flat**2))

l2_realtiveError = l2_error / (np.sqrt(np.mean((ms_ugt_flat)**2)))

h2_relativeError = h2_error / h2_norm

print(f"L2 Error: {l2_error}")
print(f"L2relativeError : {l2_realtiveError}")
print(f"h2 Error: {h2_error}")
print(f"h2 relative Error: {h2_relativeError}")

# Save errors to CSV
csv_path = name+'errors.csv'
os.makedirs(os.path.dirname(csv_path), exist_ok=True)

with open(csv_path, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['Metric', 'Value'])
    writer.writerow(['L2 Error', l2_error])
    writer.writerow(['L2 Relative Error', l2_realtiveError])
    writer.writerow(['H2 Error', h2_error])
    writer.writerow(['H2 Relative Error', h2_relativeError])

print(f"Errors saved to {csv_path}")

print("Current directory:", os.getcwd())

# Plots use the slice z = z_slice.
# The network and the exact solution are evaluated directly on an (x, y) grid with z fixed,
# so z_slice does not have to be one of the 50 grid values (0.3 is not: the grid z-values are k/49).
sl_x, sl_y = np.meshgrid(np.linspace(0, 1, n_pts), np.linspace(0, 1, n_pts))
sl_z = np.full_like(sl_x, z_slice)

with torch.no_grad():
    sl_ysol = y(torch.from_numpy(sl_x.reshape(-1,1)).to(dtype),
                torch.from_numpy(sl_y.reshape(-1,1)).to(dtype),
                torch.from_numpy(sl_z.reshape(-1,1)).to(dtype)).numpy().reshape(sl_x.shape)
sl_ugt = g_tr.ldy(sl_x, sl_y, sl_z)

vmin, vmax = sl_ugt.min(), sl_ugt.max()     # same color scale for the network and the exact solution
tag = '_z{}'.format(z_slice)

fig_1 = plt.figure(1, figsize=(6, 5))
plt.pcolor(sl_x,sl_y,sl_ysol, cmap='jet', shading='auto', vmin=vmin, vmax=vmax)
h=plt.colorbar()
h.ax.tick_params(labelsize=20)
plt.xticks([])
plt.yticks([])
plt.savefig(name+'NNsolution'+tag+'.png',bbox_inches='tight')
plt.close()

fig_2 = plt.figure(2, figsize=(6, 5))
plt.pcolor(sl_x,sl_y,sl_ugt, cmap='jet', shading='auto', vmin=vmin, vmax=vmax)
h=plt.colorbar()
h.ax.tick_params(labelsize=20)
plt.xticks([])
plt.yticks([])
plt.savefig(name+'GTsolution'+tag+'.jpg',bbox_inches='tight')
plt.close()

fig_3 = plt.figure(3, figsize=(6, 5))
plt.pcolor(sl_x,sl_y,abs(sl_ugt-sl_ysol), cmap='jet', shading='auto')
h=plt.colorbar()
h.ax.tick_params(labelsize=20)
plt.xticks([])
plt.yticks([])
plt.savefig(name+'Error'+tag+'.jpg',bbox_inches='tight')
plt.close()

fig = plt.figure(4,figsize=(6, 5))
ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_surface(sl_x, sl_y, sl_ysol, cmap='jet', edgecolor='none', vmin=vmin, vmax=vmax)
h = fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10)
h.ax.tick_params(labelsize=20)
ax.set_xticks([])
ax.set_yticks([])
ax.set_zticks([])
plt.savefig(name+'NNsolution1'+tag+'.png', bbox_inches='tight')
plt.close()

fig = plt.figure(5,figsize=(6, 5))
ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_surface(sl_x, sl_y, sl_ugt, cmap='jet', edgecolor='none', vmin=vmin, vmax=vmax)
h = fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10)
h.ax.tick_params(labelsize=20)
ax.set_xticks([])
ax.set_yticks([])
ax.set_zticks([])
plt.savefig(name+'GTsol1'+tag+'.png', bbox_inches='tight')
plt.close()
