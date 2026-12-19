from time import time
import numpy as np
import torch
from torch.utils.data import TensorDataset
import torch.optim as opt
import matplotlib.pyplot as plt
from torch.autograd import Variable
import pickle as pkl
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
import model,pde,data,tools,g_tr,validation
import csv
import os
os.environ['KMP_DUPLICATE_LIB_OK']='True'


torch.set_default_dtype(torch.float32)

# Omega = (0,1)^2.   Minimise
#   L_lambda(v) = 1/2 int |Delta v|^2 - int f v + (lambda/2)||v-g1||^2_{H^{3/2}(dOmega)} + (lambda/2)||d_n v-g2||^2_{H^{1/2}(dOmega)}

y = model.NN()
# load weights if available
y.apply(model.init_weights)
dataname = data.dataname                      # always the file data.py just wrote (e.g. '10000pts_2D')
name = 'results/'   # local folder OUTSIDE Google Drive (Drive blocks writes: Errno 89)

lambda_parameter = 8000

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

intx1,intx2 = np.split(int_col,2,axis=1)
bdx1,bdx2 = np.split(bdry_colx,2,axis=1)
nx1,nx2 = np.split(normal_vecx,2,axis=1)
bdy1,bdy2 = np.split(bdry_coly,2,axis=1)
ny1,ny2 = np.split(normal_vecy,2,axis=1)

# Convert numpy arrays to PyTorch tensors
tintx1,tintx2  = tools.from_numpy_to_tensor([intx1,intx2],[True,True],dtype=torch.float32)
tbdx1,tbdx2,tnx1,tnx2 = tools.from_numpy_to_tensor([bdx1,bdx2,nx1,nx2],[True,True,True,True],dtype=torch.float32)
tbdy1,tbdy2,tny1,tny2 = tools.from_numpy_to_tensor([bdy1,bdy2,ny1,ny2],[True,True,True,True],dtype=torch.float32)




with open("dataset/gt_on_{}".format(dataname),'rb') as pfile:
    y_gt = pkl.load(pfile)
    f_np = pkl.load(pfile)
    dirichlet_datax_np = pkl.load(pfile)
    neumann_datax_np = pkl.load(pfile)
    dirichlet_datay_np = pkl.load(pfile)
    neumann_datay_np = pkl.load(pfile)
    dir_dtau_datax_np = pkl.load(pfile)     # d_s g_1: derivative of the Dirichlet data g_1 = u|_{dOmega} along the boundary
    dir_dtau_datay_np = pkl.load(pfile)

f, y_gt = tools.from_numpy_to_tensor([f_np, y_gt],[False,False],dtype=torch.float32)
# boundary data are constants (no gradients needed w.r.t. them)
bdrydatax_dirichlet, bdrydatax_neumann = tools.from_numpy_to_tensor([dirichlet_datax_np, neumann_datax_np],[False,False],dtype=torch.float32)
bdrydatay_dirichlet, bdrydatay_neumann = tools.from_numpy_to_tensor([dirichlet_datay_np, neumann_datay_np],[False,False],dtype=torch.float32)
bdrydatax_dirdtau, bdrydatay_dirdtau = tools.from_numpy_to_tensor([dir_dtau_datax_np, dir_dtau_datay_np],[False,False],dtype=torch.float32)




# Adam optimizer for initial training
optimizer_adam = opt.Adam(params, lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)

# It reduces the learning rate by factor=0.1 if the loss hasn't improved for 500 epochs
scheduler = opt.lr_scheduler.ReduceLROnPlateau(optimizer_adam, mode='min', factor=0.1, patience=500)

# LBFGS optimizer for fine-tuning (will be used after Adam)
optimizer_lbfgs = opt.LBFGS(params, line_search_fn='strong_wolfe', max_iter=20, tolerance_grad=1e-10, tolerance_change=1e-10)



mse_loss = torch.nn.MSELoss()

# NOTE: this "loader" yields ONE batch = all interior points (x1, x2 stacked).
# shuffle must be False: with shuffle=True the coordinate arrays get permuted
# each epoch, which silently mismatches the points with f.
loader = torch.utils.data.DataLoader([intx1,intx2],batch_size = 2000,shuffle = False)

def safe_plot(net, path):
    """Plot but never let a failed file write (e.g. Google Drive) kill the training."""
    try:
        validation.plot_2D(net, path)
    except OSError as err:
        print(f"  (plot skipped: {err})")

# Set True to restrict the boundary double integrals to pairs on the SAME edge of the square
# (see pde.bdryloss_dirichlet); try it if the loss is very noisy.
same_edge_only = False

def boundary_losses():
    # ||v - g_1||^2_{H^{3/2}(dOmega)}   and   ||d_n v - g_2||^2_{H^{1/2}(dOmega)}
    loss_dir = pde.bdryloss_dirichlet(y, tbdx1, tbdx2, tbdy1, tbdy2, tnx1, tnx2, tny1, tny2,
                                      bdrydatax_dirichlet, bdrydatay_dirichlet, bdrydatax_dirdtau, bdrydatay_dirdtau,
                                      same_edge_only=same_edge_only)
    loss_neu = pde.bdryloss_neumann(y, tbdx1, tbdx2, tbdy1, tbdy2, tnx1, tnx2, tny1, tny2,
                                    bdrydatax_neumann, bdrydatay_neumann,
                                    same_edge_only=same_edge_only)
    return loss_dir, loss_neu

### BEGIN From HERE

def closure_adam():
    tot_loss = 0
    tot_loss_int = 0

    for i, subquad in enumerate(loader):
        optimizer_adam.zero_grad()
        ttintx1 = Variable(subquad[0].float(), requires_grad=True)
        ttintx2 = Variable(subquad[1].float(), requires_grad=True)
        
        loss_int = pde.pdeloss(y, ttintx1, ttintx2, f)
        loss_dir, loss_neu = boundary_losses()

        # L_lambda(v) = 1/2 int|Lap v|^2 - int f v + (lambda/2)||v-g1||^2_{H^{3/2}} + (lambda/2)||d_n v-g2||^2_{H^{1/2}}
        loss = loss_int + bw_dir*loss_dir + bw_neu*loss_neu

        loss.backward()
        optimizer_adam.step()

        tot_loss += loss.detach()
        tot_loss_int += loss_int.detach()



    nploss = tot_loss.detach().numpy()
    nploss_int = tot_loss_int.detach().numpy()


    scheduler.step(nploss)       #if schedular is ReduceLROnPlateau, then scheduler.step(nploss)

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

        loss_int = pde.pdeloss(y, ttintx1, ttintx2, f)
        loss_dir, loss_neu = boundary_losses()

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






n_pts = 200

x_pts = np.linspace(0,1,n_pts)
y_pts = np.linspace(0,1,n_pts)

ms_x, ms_y = np.meshgrid(x_pts,y_pts)

x_pts = np.ravel(ms_x).reshape(-1,1)
t_pts = np.ravel(ms_y).reshape(-1,1)

collocations = np.concatenate([x_pts,t_pts], axis=1)

y_gt, y_gt_x, y_gt_y, y_gt_xx, y_gt_yy, y_gt_xy = g_tr.error_data_gen_interior(collocations)


ms_ugt = y_gt.reshape(ms_x.shape)
ms_ugt_x = y_gt_x.reshape(ms_x.shape)
ms_ugt_y = y_gt_y.reshape(ms_x.shape)
ms_ugt_xx = y_gt_xx.reshape(ms_x.shape)
ms_ugt_yy = y_gt_yy.reshape(ms_x.shape)
ms_ugt_xy = y_gt_xy.reshape(ms_x.shape)

pt_x = Variable(torch.from_numpy(x_pts).float(),requires_grad=True)
pt_t = Variable(torch.from_numpy(t_pts).float(),requires_grad=True)

pt_y = y(pt_x,pt_t)


def grad(f, var):
    return torch.autograd.grad(
        f, var,
        grad_outputs=torch.ones_like(f),
        create_graph=True,
        retain_graph=True
    )[0]

y_x = grad(pt_y, pt_x)
y_t = grad(pt_y, pt_t)

y_xx = grad(y_x, pt_x)
y_tt = grad(y_t, pt_t)

y_xt = grad(y_x, pt_t)


def to_np(f):
    return f.detach().cpu().numpy().reshape(ms_x.shape)

y_np = to_np(pt_y)
y_x_np = to_np(y_x)
y_t_np = to_np(y_t)

y_xx_np = to_np(y_xx)
y_tt_np = to_np(y_tt)
y_xt_np = to_np(y_xt)


#groudtruth
ms_ugt_flat = ms_ugt.flatten()

ms_ugt_x_flat = ms_ugt_x.flatten()
ms_ugt_y_flat = ms_ugt_y.flatten()

ms_ugt_xx_flat = ms_ugt_xx.flatten()
ms_ugt_yy_flat = ms_ugt_yy.flatten()
ms_ugt_xy_flat = ms_ugt_xy.flatten()


#computed solution
ms_ysol_flat = y_np.flatten()
ms_ysol_x_flat = y_x_np.flatten()
ms_ysol_y_flat = y_t_np.flatten()
ms_ysol_xx_flat = y_xx_np.flatten()
ms_ysol_yy_flat = y_tt_np.flatten()
ms_ysol_xy_flat = y_xt_np.flatten()


# Compute the L2 error
l2_error = np.sqrt(np.mean((ms_ugt_flat - ms_ysol_flat)**2))

h1_seminorm_error = np.sqrt(np.mean((ms_ugt_x_flat - ms_ysol_x_flat)**2)
                            + np.mean((ms_ugt_y_flat - ms_ysol_y_flat)**2))

h2_seminorm_error = np.sqrt(np.mean((ms_ugt_xx_flat - ms_ysol_xx_flat)**2)
                            + np.mean((ms_ugt_yy_flat - ms_ysol_yy_flat)**2)
                            + 2*np.mean((ms_ugt_xy_flat - ms_ysol_xy_flat)**2))

h2_error = l2_error + h1_seminorm_error + h2_seminorm_error

h2_norm = np.sqrt(np.mean(ms_ugt_flat**2)
                  + np.mean(ms_ugt_x_flat**2) + np.mean(ms_ugt_y_flat**2)
                  + np.mean(ms_ugt_xx_flat**2) + np.mean(ms_ugt_yy_flat**2)
                  + 2*np.mean(ms_ugt_xy_flat**2))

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

# Plots over the whole square (0,1)^2: network, exact solution, pointwise error.
ysol = y_np                                   # network on the n_pts x n_pts grid, shape ms_x.shape
ugt = ms_ugt                                  # exact solution on the same grid

vmin, vmax = ugt.min(), ugt.max()     # same color scale for the network and the exact solution

fig_1 = plt.figure(1, figsize=(6, 5))
plt.pcolor(ms_x,ms_y,ysol, cmap='jet', shading='auto', vmin=vmin, vmax=vmax)
h=plt.colorbar()
h.ax.tick_params(labelsize=20)
plt.xticks([])
plt.yticks([])
plt.savefig(name+'NNsolution.png',bbox_inches='tight')
plt.close()

fig_2 = plt.figure(2, figsize=(6, 5))
plt.pcolor(ms_x,ms_y,ugt, cmap='jet', shading='auto', vmin=vmin, vmax=vmax)
h=plt.colorbar()
h.ax.tick_params(labelsize=20)
plt.xticks([])
plt.yticks([])
plt.savefig(name+'GTsolution.jpg',bbox_inches='tight')
plt.close()

fig_3 = plt.figure(3, figsize=(6, 5))
plt.pcolor(ms_x,ms_y,abs(ugt-ysol), cmap='jet', shading='auto')
h=plt.colorbar()
h.ax.tick_params(labelsize=20)
plt.xticks([])
plt.yticks([])
plt.savefig(name+'Error.jpg',bbox_inches='tight')
plt.close()

fig = plt.figure(4,figsize=(6, 5))
ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_surface(ms_x, ms_y, ysol, cmap='jet', edgecolor='none', vmin=vmin, vmax=vmax)
h = fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10)
h.ax.tick_params(labelsize=20)
ax.set_xticks([])
ax.set_yticks([])
ax.set_zticks([])
plt.savefig(name+'NNsolution1.png', bbox_inches='tight')
plt.close()

fig = plt.figure(5,figsize=(6, 5))
ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_surface(ms_x, ms_y, ugt, cmap='jet', edgecolor='none', vmin=vmin, vmax=vmax)
h = fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10)
h.ax.tick_params(labelsize=20)
ax.set_xticks([])
ax.set_yticks([])
ax.set_zticks([])
plt.savefig(name+'GTsol1.png', bbox_inches='tight')
plt.close()
