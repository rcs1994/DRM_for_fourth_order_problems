import pickle as pkl
from scipy.stats import uniform
import numpy as np
import os
import g_tr as gt


N = 10000
Nb = 8000
dataname = f'{N}pts_2D'



domain_data_x = uniform.rvs(size=N)
domain_data_y = uniform.rvs(size=N)

domain_data = np.array([domain_data_x,domain_data_y]).T
print(domain_data.shape)




def generate_random_bdry(Nb):
    """
    Generate Nb uniformly distributed random points
    on the boundary of the unit square [0, 1]^2
    (all four edges have length 1, so choosing the edge uniformly and the
    position on it uniformly gives the uniform distribution on the perimeter).
    """
    bdry_col = np.random.rand(Nb, 2)

    # Select one coordinate for each point
    randind = np.random.randint(0, 2, size=Nb)
    rows = np.arange(Nb)

    # Set the selected coordinate to 0 or 1
    bdry_col[rows, randind] = np.random.randint(0, 2, size=Nb)

    return bdry_col






def compute_normals(bdry_col, eps=1e-8):
    """
    Compute outward unit normals for boundary points of the
    2D unit square [0,1]^2.

    Parameters
    ----------
    bdry_col : ndarray, shape (Nb, 2)
        Boundary points on the unit square.
    eps : float
        Tolerance for identifying boundary edges.

    Returns
    -------
    n1, n2 : ndarray, each of shape (Nb, 1)
        Components of the outward unit normal vectors.
    """
    x = bdry_col[:, 0]
    y = bdry_col[:, 1]

    n1 = np.zeros_like(x)
    n2 = np.zeros_like(y)

    # Edges x = 0 and x = 1
    mask = np.isclose(x, 0.0, atol=eps)
    n1[mask] = -1.0

    mask = np.isclose(x, 1.0, atol=eps)
    n1[mask] = 1.0

    # Edges y = 0 and y = 1
    mask = np.isclose(y, 0.0, atol=eps)
    n2[mask] = -1.0

    mask = np.isclose(y, 1.0, atol=eps)
    n2[mask] = 1.0

    return (
        n1.reshape(-1, 1),
        n2.reshape(-1, 1)
    )


# Generate boundary points
bdry_colx = generate_random_bdry(Nb)
bdry_coly = generate_random_bdry(Nb)

dist = np.linalg.norm(bdry_colx - bdry_coly, axis=1)
ok = dist > 0.0

bdry_colx = bdry_colx[ok]
bdry_coly = bdry_coly[ok]

print("Number of valid boundary point pairs:", np.sum(ok)) # number of valid boundary point pairs 


# Compute normal components
n1_npx, n2_npx = compute_normals(bdry_colx)
n1_npy, n2_npy = compute_normals(bdry_coly)

# Construct the normal vector array
normal_vecx = np.hstack([n1_npx, n2_npx])
normal_vecy = np.hstack([n1_npy, n2_npy])

print("Boundary pointsx shape:", bdry_colx.shape)
print("Normal vectorx shape:", normal_vecx.shape)
print("Boundary pointsy shape:", bdry_coly.shape)
print("Normal vectory shape:", normal_vecy.shape)








if not os.path.exists('dataset/'):
    os.makedirs('dataset/')
with open('dataset/'+dataname,'wb') as pfile:
    pkl.dump(domain_data,pfile)
    pkl.dump(bdry_colx,pfile)
    pkl.dump(bdry_coly,pfile)
    pkl.dump(normal_vecx,pfile)
    pkl.dump(normal_vecy,pfile)


ygt,fgt = gt.data_gen_interior(domain_data)
dirichlet_datax, Neumann_datax = gt.data_gen_bdry(bdry_colx,normal_vecx)
dirichlet_datay, Neumann_datay = gt.data_gen_bdry(bdry_coly,normal_vecy)

# derivative along the boundary (CCW tangent) of the ground-truth DIRICHLET data g_1 = u|_{dOmega}
# (needed for the H^{3/2}(dOmega) norm of  v - g_1 ,  which contains  d_s (v - g_1) )
dir_dtau_datax = gt.data_gen_bdry_dirichlet_dtau(bdry_colx,normal_vecx)
dir_dtau_datay = gt.data_gen_bdry_dirichlet_dtau(bdry_coly,normal_vecy)



with open("dataset/gt_on_{}".format(dataname),'wb') as pfile:
    pkl.dump(ygt,pfile)
    pkl.dump(fgt,pfile)
    pkl.dump(dirichlet_datax,pfile)
    pkl.dump(Neumann_datax,pfile)
    pkl.dump(dirichlet_datay,pfile)
    pkl.dump(Neumann_datay,pfile)
    pkl.dump(dir_dtau_datax,pfile)
    pkl.dump(dir_dtau_datay,pfile)
