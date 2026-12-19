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


# ---- precision -------------------------------------------------------------------------------
# float64 is essential: with a large penalty lambda the loss is very stiff and L-BFGS stalls in float32.
# (also set  dtype = torch.float64  in validation.py)
DTYPE = torch.float64
torch.set_default_dtype(DTYPE)

y = model.NN()
y.apply(model.init_weights)
dataname = data.dataname                      # always the file data.py just wrote (e.g. '10000pts')
name = 'results/'

lambda_parameter = 64000     # final lambda (= last stage of lambda_schedule below)

z_slice = 0.3          # all pictures show the plane z = z_slice, i.e. the function u(x, y, z_slice)

# Loss:  L_lambda(v) = 1/2 int|Lap v|^2 - int f v + int_{dOmega} g_2 v + (lambda/2) ||d_n v - g_1||^2_{L2(dOmega)} + (lambda/2) |v(x_0) - u(x_0)|^2
#        g_1 = du/dn|_{dOmega},   g_2 = d(Lap u)/dn|_{dOmega},   x_0 = (0.5, 0.5, 0.5)
# current penalty weights lambda/2 (both penalty terms use the same lambda); changed by the lambda continuation
weights = {'dn': 0.5 * lambda_parameter,     # lambda/2 in front of ||d_n v - g_1||^2_{L2(dOmega)}
           'pt': 0.5 * lambda_parameter}     # lambda/2 in front of |v(x_0) - u(x_0)|^2

def set_lambda(lam):
    weights['dn'] = 0.5 * lam
    weights['pt'] = 0.5 * lam

if not os.path.exists(name):
    os.makedirs(name)

if not os.path.exists(name+"y_plot/"):
    os.makedirs(name+"y_plot/")


params = list(y.parameters())


with open("dataset/"+dataname,'rb') as pfile:
    int_col = pkl.load(pfile)
    bdry_col = pkl.load(pfile)
    normal_vec = pkl.load(pfile)
    x0_np = pkl.load(pfile)                 # the point x_0, shape (1,3)

print(int_col.shape,bdry_col.shape,normal_vec.shape,x0_np.shape)

intx1,intx2,intx3 = np.split(int_col,3,axis=1)
bd1,bd2,bd3 = np.split(bdry_col,3,axis=1)
n1,n2,n3 = np.split(normal_vec,3,axis=1)

# Convert numpy arrays to PyTorch tensors
tintx1,tintx2,tintx3  = tools.from_numpy_to_tensor([intx1,intx2,intx3],[True,True,True],dtype=DTYPE)
# boundary points need requires_grad=True: the normal derivative d_n v is computed by autograd
tbd1,tbd2,tbd3 = tools.from_numpy_to_tensor([bd1,bd2,bd3],[True,True,True],dtype=DTYPE)
# normals are constants
tn1,tn2,tn3 = tools.from_numpy_to_tensor([n1,n2,n3],[False,False,False],dtype=DTYPE)


with open("dataset/gt_on_{}".format(dataname),'rb') as pfile:
    y_gt = pkl.load(pfile)
    f_np = pkl.load(pfile)
    g1_data_np = pkl.load(pfile)            # g_1 = du/dn on dOmega
    g2_data_np = pkl.load(pfile)            # g_2 = d(Laplace u)/dn on dOmega
    u0_np = pkl.load(pfile)                 # u(x_0), shape (1,1)

f, y_gt = tools.from_numpy_to_tensor([f_np, y_gt],[False,False],dtype=DTYPE)
# boundary data are constants (no gradients needed w.r.t. them)
bdrydata_g1, bdrydata_g2 = tools.from_numpy_to_tensor([g1_data_np, g2_data_np],[False,False],dtype=DTYPE)
# the point x_0 and the value u(x_0)
tp1,tp2,tp3 = tools.from_numpy_to_tensor([x0_np[:,0:1],x0_np[:,1:2],x0_np[:,2:3]],[False,False,False],dtype=DTYPE)
tu0, = tools.from_numpy_to_tensor([u0_np],[False],dtype=DTYPE)




# Adam: short warm-up with a CONSTANT learning rate (ReduceLROnPlateau removed: on this stiff, slowly decreasing
# loss it cut the learning rate by 10x every ~500 epochs and froze the training).
optimizer_adam = opt.Adam(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)

# L-BFGS does the real work (full batch, deterministic loss).  Each .step() performs up to max_iter=20 iterations.
# (a fresh L-BFGS optimizer is created for every lambda stage, see below)
optimizer_lbfgs = opt.LBFGS(params, line_search_fn='strong_wolfe', max_iter=20, history_size=50,
                            tolerance_grad=1e-12, tolerance_change=1e-14)

mse_loss = torch.nn.MSELoss()

def safe_plot(net, path):
    """Plot but never let a failed file write (e.g. Google Drive) kill the training."""
    try:
        validation.plot_3D(net, path, z0=z_slice)
    except OSError as err:
        print(f"  (plot skipped: {err})")

def total_loss():
    """L_lambda(v) on ALL interior / boundary points (full batch, one pass)."""
    loss_int = pde.pdeloss(y, tintx1, tintx2, tintx3, f)
    # ||d_n v - g_1||^2_{L2(dOmega)}   and   int_{dOmega} g_2 v
    loss_dn, loss_g2 = pde.bdryloss(y, tbd1, tbd2, tbd3, tn1, tn2, tn3, bdrydata_g1, bdrydata_g2)
    # |v(x_0) - u(x_0)|^2
    loss_pt = pde.pointloss(y, tp1, tp2, tp3, tu0)
    # L_lambda(v) = 1/2 int|Lap v|^2 - int f v + int g_2 v + (lambda/2)||d_n v-g_1||^2 + (lambda/2)|v(x_0)-u(x_0)|^2
    loss = loss_int + loss_g2 + weights['dn']*loss_dn + weights['pt']*loss_pt
    return loss, loss_int, loss_dn


def closure_adam():
    optimizer_adam.zero_grad()
    loss, loss_int, loss_dn = total_loss()
    loss.backward()
    optimizer_adam.step()
    return loss.detach().numpy(), loss_int.detach().numpy()


losslist = []

# ---- lambda continuation -------------------------------------------------------------------------
# With a large lambda the problem is very stiff and Adam / L-BFGS started from a random network crawl.  We therefore
# solve a sequence of problems with increasing lambda, each warm-started from the previous one; only the LAST stage
# uses the final lambda.
# (lambda, last global L-BFGS step of that stage):
#   steps 1-100 -> 200,  101-200 -> 800,  201-300 -> 3200,  301-400 -> 12800,  401-1000 -> 64000
lambda_schedule = [(200, 50), (800, 50), (3200, 50), (12800, 100), (64000, 300)]
assert lambda_schedule[-1][0] == lambda_parameter, "the last stage must use lambda_parameter"

print("=" * 80)
print("PHASE 1: Training with Adam Optimizer (lambda = %g)" % lambda_schedule[0][0])
print("=" * 80)

# Phase 1: short Adam warm-up (constant learning rate) at the first (smallest) lambda
set_lambda(lambda_schedule[0][0])
adam_epochs = 3000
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
print("PHASE 2: L-BFGS with lambda continuation")
print("=" * 80)

# Stores the latest loss components computed inside the LBFGS closure
last = {}


def closure_lbfgs():
    """Closure for LBFGS: computes loss over all data, returns total loss"""
    optimizer_lbfgs.zero_grad()
    loss, loss_int, loss_dn = total_loss()
    loss.backward()
    last['loss'] = loss.detach().numpy()
    last['int'] = loss_int.detach().numpy()
    last['dn'] = loss_dn.detach().numpy()
    return loss


global_step = 0                 # counts L-BFGS steps over all stages
stage_start = 0
for stage_lambda, stage_end in lambda_schedule:
    final_stage = (stage_lambda == lambda_parameter)
    set_lambda(stage_lambda)
    n_steps = stage_end - stage_start
    # fresh L-BFGS memory for every stage (the loss function changes with lambda)
    optimizer_lbfgs = opt.LBFGS(params, line_search_fn='strong_wolfe', max_iter=20, history_size=50,
                                tolerance_grad=1e-12, tolerance_change=1e-14)
    stage_losses = []
    print(f"--- lambda = {stage_lambda}: L-BFGS steps {stage_start + 1}-{stage_end} ---")

    for iteration in range(n_steps):

        optimizer_lbfgs.step(closure_lbfgs)
        global_step += 1

        loss_val = last['loss']
        loss_int_val = last['int']
        losslist.append(loss_val)
        stage_losses.append(float(loss_val))

        # final stage only: stop when the loss has stopped changing (relative change < 1e-9 over the last 20 steps)
        if final_stage and iteration >= 20 and abs(stage_losses[-21] - stage_losses[-1]) < 1e-9 * max(1.0, abs(stage_losses[-1])):
            print(f"LBFGS stopped at step {global_step}: loss no longer changes")
            break

        if iteration % 10 == 0 or iteration == n_steps - 1:
            print(f"lambda {stage_lambda} | LBFGS step {global_step} | Total loss: {loss_val:.8f} | Loss_int: {loss_int_val:.8f} | ||dnv-g1||^2_L2: {last['dn']:.3e}")
            if final_stage and (iteration % 50 == 0 or iteration == n_steps - 1):
                safe_plot(y, name+"y_plot/"+'lbfgs_step{}'.format(global_step))
            # Compute and print L2 error
            l2_error, l2_relative_error = validation.compute_error(y)
            print(f"lambda {stage_lambda} | LBFGS step {global_step} | L2 Error: {l2_error:.8f} | Relative L2 Error: {l2_relative_error:.8f}")
    stage_start = stage_end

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

def grad(f, var):
    return torch.autograd.grad(
        f, var,
        grad_outputs=torch.ones_like(f),
        create_graph=True,
        retain_graph=True
    )[0]

def eval_chunk(xa, ta, za):
    """Network value, first and second derivatives at a chunk of points (numpy in, numpy out)."""
    pt_x = Variable(torch.from_numpy(xa).to(DTYPE),requires_grad=True)
    pt_t = Variable(torch.from_numpy(ta).to(DTYPE),requires_grad=True)
    pt_z = Variable(torch.from_numpy(za).to(DTYPE),requires_grad=True)
    pt_y = y(pt_x,pt_t,pt_z)
    y_x = grad(pt_y, pt_x); y_t = grad(pt_y, pt_t); y_z = grad(pt_y, pt_z)
    y_xx = grad(y_x, pt_x); y_tt = grad(y_t, pt_t); y_zz = grad(y_z, pt_z)
    y_xt = grad(y_x, pt_t); y_xz = grad(y_x, pt_z); y_tz = grad(y_t, pt_z)
    return [q.detach().cpu().numpy().reshape(-1) for q in (pt_y, y_x, y_t, y_z, y_xx, y_tt, y_zz, y_xt, y_xz, y_tz)]

# evaluate in chunks (second derivatives with create_graph need a lot of memory for all 50^3 points at once)
chunks = [eval_chunk(x_pts[i:i+5000], t_pts[i:i+5000], z_pts[i:i+5000]) for i in range(0, x_pts.shape[0], 5000)]
(y_np, y_x_np, y_t_np, y_z_np, y_xx_np, y_tt_np, y_zz_np, y_xt_np, y_xz_np, y_tz_np) = \
    [np.concatenate([c[k] for c in chunks]).reshape(ms_x.shape) for k in range(10)]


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
    sl_ysol = y(torch.from_numpy(sl_x.reshape(-1,1)).to(DTYPE),
                torch.from_numpy(sl_y.reshape(-1,1)).to(DTYPE),
                torch.from_numpy(sl_z.reshape(-1,1)).to(DTYPE)).numpy().reshape(sl_x.shape)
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







