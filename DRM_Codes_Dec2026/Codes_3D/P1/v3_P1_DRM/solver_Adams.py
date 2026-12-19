from time import time
from tracemalloc import start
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
from time import time
import csv
import os
os.environ['KMP_DUPLICATE_LIB_OK']='True'


torch.set_default_dtype(torch.float32)

y = model.NN()
y.apply(model.init_weights)
dataname = data.dataname                      # always the file data.py just wrote (e.g. '10000pts')
name = 'results/'

lambda_parameter = 8000

z_slice = 0.3          # all pictures show the plane z = z_slice, i.e. the function u(x, y, z_slice)

bw_dir = 0.5 * lambda_parameter     # lambda/2 in front of ||v - g_1||^2_{H^{3/2}(dOmega)}
bw_neu = 0.5 * lambda_parameter     # lambda/2 in front of ||d_n v - g_2||^2_{H^{1/2}(dOmega)}

if not os.path.exists(name):
    os.makedirs(name)

if not os.path.exists(name+"y_plot/"):
    os.makedirs(name+"y_plot/")


params = list(y.parameters())


with open("dataset/"+dataname,'rb') as pfile:
    int_col = pkl.load(pfile)
    bdry_colx = pkl.load(pfile)
    bdry_coly = pkl.load(pfile)
    normal_vecx = pkl.load(pfile)
    normal_vecy = pkl.load(pfile)

print(int_col.shape,bdry_colx.shape,bdry_coly.shape,normal_vecx.shape,normal_vecy.shape)

intx1,intx2,intx3 = np.split(int_col,3,axis=1)
bdx1,bdx2,bdx3 = np.split(bdry_colx,3,axis=1)
nx1,nx2,nx3 = np.split(normal_vecx,3,axis=1)
bdy1,bdy2,bdy3 = np.split(bdry_coly,3,axis=1)
ny1,ny2,ny3 = np.split(normal_vecy,3,axis=1)

# Convert numpy arrays to PyTorch tensors
#tintx1,tintx2,tintx3,tbdx1,tbdx2,tbdx3,tnx1,tnx2,tnx3,tbdy1,tbdy2,tbdy3,tny1,tny2,tny3 = tools.from_numpy_to_tensor([intx1,intx2,intx3,bdx1,bdx2,bdx3,nx1,nx2,nx3,bdy1,bdy2,bdy3,ny1,ny2,ny3],[True,True,True,True,True,True,True,True,True,True,True,True,True,True,True],dtype=torch.float32)

tintx1,tintx2,tintx3  = tools.from_numpy_to_tensor([intx1,intx2,intx3],[True,True,True],dtype=torch.float32)
tbdx1,tbdx2,tbdx3,tnx1,tnx2,tnx3 = tools.from_numpy_to_tensor([bdx1,bdx2,bdx3,nx1,nx2,nx3],[True,True,True,True,True,True],dtype=torch.float32)
tbdy1,tbdy2,tbdy3,tny1,tny2,tny3 = tools.from_numpy_to_tensor([bdy1,bdy2,bdy3,ny1,ny2,ny3],[True,True,True,True,True,True],dtype=torch.float32)




with open("dataset/gt_on_{}".format(dataname),'rb') as pfile:
    y_gt = pkl.load(pfile)
    f_np = pkl.load(pfile)
    dirichlet_datax_np = pkl.load(pfile)
    neumann_datax_np = pkl.load(pfile)
    dirichlet_datay_np = pkl.load(pfile)
    neumann_datay_np = pkl.load(pfile)
    dir_gradtau_datax_np = pkl.load(pfile)     # tangential gradient of the Dirichlet data g_1 = u|_{dOmega}
    dir_gradtau_datay_np = pkl.load(pfile)

#f,bdrydatax_dirichlet,bdrydatax_neumann,bdrydatay_dirichlet,bdrydatay_neumann,ygt = tools.from_numpy_to_tensor([f_np,dirichlet_datax_np,neumann_datax_np,dirichlet_datay_np,neumann_datay_np,y_gt],[False,False,True,False,True,False],dtype=torch.float32)
f, y_gt = tools.from_numpy_to_tensor([f_np, y_gt],[False,False],dtype=torch.float32)
# boundary data are constants (no gradients needed w.r.t. them)
bdrydatax_dirichlet, bdrydatax_neumann = tools.from_numpy_to_tensor([dirichlet_datax_np, neumann_datax_np],[False,False],dtype=torch.float32)
bdrydatay_dirichlet, bdrydatay_neumann = tools.from_numpy_to_tensor([dirichlet_datay_np, neumann_datay_np],[False,False],dtype=torch.float32)
bdrydatax_dirgradtau, bdrydatay_dirgradtau = tools.from_numpy_to_tensor([dir_gradtau_datax_np, dir_gradtau_datay_np],[False,False],dtype=torch.float32)




# Adam optimizer for initial training
optimizer_adam = opt.Adam(params, lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)

# It reduces the learning rate by factor=0.1 if the loss hasn't improved for 100 epochs
scheduler = opt.lr_scheduler.ReduceLROnPlateau(optimizer_adam, mode='min', factor=0.1, patience=500)

# Alternatively, you can use MultiStepLR to decay the learning rate at specific milestones

# Learning rate will decay by gamma at 10000 and 13000 iterations
#scheduler = opt.lr_scheduler.MultiStepLR(optimizer_adam, milestones=[8000, 12000], gamma=0.1)

# LBFGS optimizer for fine-tuning (will be used after Adam)
optimizer_lbfgs = opt.LBFGS(params, line_search_fn='strong_wolfe', max_iter=20, tolerance_grad=1e-10, tolerance_change=1e-10)



mse_loss = torch.nn.MSELoss()

# NOTE: this "loader" yields ONE batch = all interior points (x1, x2, x3 stacked).
# shuffle must be False: with shuffle=True the three coordinate arrays get permuted
# each epoch, which silently mismatches the points with f (harmless only because f is symmetric).
loader = torch.utils.data.DataLoader([intx1,intx2,intx3],batch_size = 2000,shuffle = False)

def safe_plot(net, path):
    """Plot but never let a failed file write (e.g. Google Drive) kill the training."""
    try:
        validation.plot_3D(net, path, z0=z_slice)
    except OSError as err:
        print(f"  (plot skipped: {err})")

### BEGIN From HERE

def closure_adam():
    tot_loss = 0
    tot_loss_int = 0

    for i, subquad in enumerate(loader):
        optimizer_adam.zero_grad()
        ttintx1 = Variable(subquad[0].float(), requires_grad=True)
        ttintx2 = Variable(subquad[1].float(), requires_grad=True)
        ttintx3 = Variable(subquad[2].float(), requires_grad=True)
        
        loss_int = pde.pdeloss(y, ttintx1, ttintx2, ttintx3, f)
        # ||v - g_1||^2_{H^{3/2}(dOmega)}   and   ||d_n v - g_2||^2_{H^{1/2}(dOmega)}
        loss_dir = pde.bdryloss_dirichlet(y, tbdx1, tbdx2, tbdx3, tbdy1, tbdy2, tbdy3, tnx1, tnx2, tnx3, tny1, tny2, tny3,
                                          bdrydatax_dirichlet, bdrydatay_dirichlet, bdrydatax_dirgradtau, bdrydatay_dirgradtau)
        loss_neu = pde.bdryloss_neumann(y, tbdx1, tbdx2, tbdx3, tbdy1, tbdy2, tbdy3, tnx1, tnx2, tnx3, tny1, tny2, tny3,
                                        bdrydatax_neumann, bdrydatay_neumann)

        # L_lambda(v) = 1/2 int|Lap v|^2 - int f v + (lambda/2)||v-g1||^2_{H^{3/2}} + (lambda/2)||d_n v-g2||^2_{H^{1/2}}
        loss = loss_int + bw_dir*loss_dir + bw_neu*loss_neu

        loss.backward()
        optimizer_adam.step()

        tot_loss += loss.detach()
        tot_loss_int += loss_int.detach()



    nploss = tot_loss.detach().numpy()
    nploss_int = tot_loss_int.detach().numpy()


    scheduler.step(nploss)       #if schedular is ReduceLROnPlateau, then scheduler.step(nploss)

    #if schedular is MultistepLR, then scheduler.step()
    return nploss, nploss_int





  

losslist = []

print("=" * 80)
print("PHASE 1: Training with Adam Optimizer")
print("=" * 80)

# Phase 1: Train with Adam optimizer
adam_epochs = 300
for epoch in range(adam_epochs): 
    loss, loss_int = closure_adam()
    losslist.append(loss)

    if epoch % 100 == 0:
        print(f"Epoch {epoch} | Total loss: {loss:.8f} | Loss_int: {loss_int:.8f}")
        safe_plot(y, name+"y_plot/"+'epoch{}'.format(epoch))
        # Compute and print L2 error
        l2_error, l2_relative_error = validation.compute_error(y)
        print(f"Epoch {epoch} | L2 Error: {l2_error:.8f} | Relative L2 Error: {l2_relative_error:.8f}")

print("\n" + "=" * 80)
print("PHASE 2: Fine-tuning with LBFGS Optimizer")
print("=" * 80)

# Stores the latest loss components computed inside the LBFGS closure
last = {}







def closure_lbfgs():
    """Closure for LBFGS: computes loss over all data, returns total loss"""
    optimizer_lbfgs.zero_grad()

    tot_loss = 0
    tot_loss_int = 0


    for i, subquad in enumerate(loader):
        ttintx1 = Variable(subquad[0].float(), requires_grad=True)
        ttintx2 = Variable(subquad[1].float(), requires_grad=True)
        ttintx3 = Variable(subquad[2].float(), requires_grad=True)

        loss_int = pde.pdeloss(y, ttintx1, ttintx2, ttintx3, f)
        # ||v - g_1||^2_{H^{3/2}(dOmega)}   and   ||d_n v - g_2||^2_{H^{1/2}(dOmega)}
        loss_dir = pde.bdryloss_dirichlet(y, tbdx1, tbdx2, tbdx3, tbdy1, tbdy2, tbdy3, tnx1, tnx2, tnx3, tny1, tny2, tny3,
                                          bdrydatax_dirichlet, bdrydatay_dirichlet, bdrydatax_dirgradtau, bdrydatay_dirgradtau)
        loss_neu = pde.bdryloss_neumann(y, tbdx1, tbdx2, tbdx3, tbdy1, tbdy2, tbdy3, tnx1, tnx2, tnx3, tny1, tny2, tny3,
                                        bdrydatax_neumann, bdrydatay_neumann)

        # L_lambda(v) = 1/2 int|Lap v|^2 - int f v + (lambda/2)||v-g1||^2_{H^{3/2}} + (lambda/2)||d_n v-g2||^2_{H^{1/2}}
        loss = loss_int + bw_dir*loss_dir + bw_neu*loss_neu

        # backward per batch: same gradient as summing first, but frees each graph
        loss.backward()

        tot_loss += loss.detach()
        tot_loss_int += loss_int.detach()

    last['loss'] = tot_loss.numpy()
    last['int'] = tot_loss_int.numpy()


    return tot_loss


# Phase 2: Fine-tune with LBFGS optimizer
lbfgs_iterations = 100
for iteration in range(lbfgs_iterations):

    optimizer_lbfgs.step(closure_lbfgs)

    loss_val = last['loss']
    loss_int_val = last['int']
    losslist.append(loss_val)

    if iteration % 100 == 0 or iteration == lbfgs_iterations - 1:
        print(f"LBFGS Iteration {iteration} | Total loss: {loss_val:.8f} | Loss_int: {loss_int_val:.8f}")
        safe_plot(y, name+"y_plot/"+'lbfgs_iter{}'.format(iteration))
        # Compute and print L2 error
        l2_error, l2_relative_error = validation.compute_error(y)
        print(f"LBFGS Iteration {iteration} | L2 Error: {l2_error:.8f} | Relative L2 Error: {l2_relative_error:.8f}")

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

pt_x = Variable(torch.from_numpy(x_pts).float(),requires_grad=True)
pt_t = Variable(torch.from_numpy(t_pts).float(),requires_grad=True)
pt_z = Variable(torch.from_numpy(z_pts).float(),requires_grad=True)

pt_y = y(pt_x,pt_t,pt_z)


def grad(f, var):
    return torch.autograd.grad(
        f, var,
        grad_outputs=torch.ones_like(f),
        create_graph=True,
        retain_graph=True
    )[0]

y_x = grad(pt_y, pt_x)
y_t = grad(pt_y, pt_t)
y_z = grad(pt_y, pt_z)

y_xx = grad(y_x, pt_x)
y_tt = grad(y_t, pt_t)
y_zz = grad(y_z, pt_z)

y_xt = grad(y_x, pt_t)
y_xz = grad(y_x, pt_z)
y_tz = grad(y_t, pt_z)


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

h2_error = l2_error + h1_seminorm_error + h2_seminorm_error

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
    sl_ysol = y(torch.from_numpy(sl_x.reshape(-1,1)).float(),
                torch.from_numpy(sl_y.reshape(-1,1)).float(),
                torch.from_numpy(sl_z.reshape(-1,1)).float()).numpy().reshape(sl_x.shape)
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







