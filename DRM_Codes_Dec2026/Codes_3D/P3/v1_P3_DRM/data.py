import pickle as pkl
from scipy.stats import uniform
import numpy as np
import os
import g_tr as gt


N = 10000          # interior points
Nb = 20000         # boundary points
dataname = f'{N}pts_cahn'        # new name: the file layout differs from the earlier data sets

# the point x_0 in the interior at which the value u(x_0) is imposed (fixes the additive constant)
x0 = np.array([[0.5, 0.5, 0.5]])



domain_data_x = uniform.rvs(size=N)
domain_data_y = uniform.rvs(size=N)
domain_data_z = uniform.rvs(size=N)

domain_data = np.array([domain_data_x,domain_data_y,domain_data_z]).T
print(domain_data.shape)




def generate_random_bdry(Nb):
    """
    Generate Nb uniformly distributed random points
    on the boundary of the unit cube [0, 1]^3.
    """
    bdry_col = np.random.rand(Nb, 3)

    # Select one coordinate for each point
    randind = np.random.randint(0, 3, size=Nb)
    rows = np.arange(Nb)

    # Set the selected coordinate to 0 or 1
    bdry_col[rows, randind] = np.random.randint(0, 2, size=Nb)

    return bdry_col






def compute_normals(bdry_col, eps=1e-8):
    """
    Compute outward unit normals for boundary points of the
    3D unit cube [0,1]^3.

    Parameters
    ----------
    bdry_col : ndarray, shape (Nb, 3)
        Boundary points on the unit cube.
    eps : float
        Tolerance for identifying boundary faces.

    Returns
    -------
    n1, n2, n3 : ndarray, each of shape (Nb, 1)
        Components of the outward unit normal vectors.
    """
    x = bdry_col[:, 0]
    y = bdry_col[:, 1]
    z = bdry_col[:, 2]

    n1 = np.zeros_like(x)
    n2 = np.zeros_like(y)
    n3 = np.zeros_like(z)

    # Faces x = 0 and x = 1
    mask = np.isclose(x, 0.0, atol=eps)
    n1[mask] = -1.0

    mask = np.isclose(x, 1.0, atol=eps)
    n1[mask] = 1.0

    # Faces y = 0 and y = 1
    mask = np.isclose(y, 0.0, atol=eps)
    n2[mask] = -1.0

    mask = np.isclose(y, 1.0, atol=eps)
    n2[mask] = 1.0

    # Faces z = 0 and z = 1
    mask = np.isclose(z, 0.0, atol=eps)
    n3[mask] = -1.0

    mask = np.isclose(z, 1.0, atol=eps)
    n3[mask] = 1.0

    return (
        n1.reshape(-1, 1),
        n2.reshape(-1, 1),
        n3.reshape(-1, 1)
    )


# Generate boundary points (a single set: the boundary terms are plain L2(dOmega) integrals)
bdry_col = generate_random_bdry(Nb)

# Compute normal components
n1_np, n2_np, n3_np = compute_normals(bdry_col)

# Construct the normal vector array
normal_vec = np.hstack([n1_np, n2_np, n3_np])

print("Boundary points shape:", bdry_col.shape)
print("Normal vector shape:", normal_vec.shape)








if not os.path.exists('dataset/'):
    os.makedirs('dataset/')
with open('dataset/'+dataname,'wb') as pfile:
    pkl.dump(domain_data,pfile)
    pkl.dump(bdry_col,pfile)
    pkl.dump(normal_vec,pfile)
    pkl.dump(x0,pfile)


ygt,fgt = gt.data_gen_interior(domain_data)
g1_data, g2_data = gt.data_gen_bdry(bdry_col, normal_vec)   # g_1 = du/dn,  g_2 = d(Delta u)/dn   on dOmega
u0 = gt.data_gen_point(x0)                                  # u(x_0)


with open("dataset/gt_on_{}".format(dataname),'wb') as pfile:
    pkl.dump(ygt,pfile)
    pkl.dump(fgt,pfile)
    pkl.dump(g1_data,pfile)
    pkl.dump(g2_data,pfile)
    pkl.dump(u0,pfile)
