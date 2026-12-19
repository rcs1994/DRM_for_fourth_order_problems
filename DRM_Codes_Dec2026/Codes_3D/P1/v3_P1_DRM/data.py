import pickle as pkl
from scipy.stats import uniform
import numpy as np
import os
import g_tr as gt


N = 10000
Nb = 8000
dataname = f'{N}pts'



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


# Generate boundary points
bdry_colx = generate_random_bdry(Nb)
bdry_coly = generate_random_bdry(Nb)

dist = np.linalg.norm(bdry_colx - bdry_coly, axis=1)
ok = dist > 0.0

bdry_colx = bdry_colx[ok]
bdry_coly = bdry_coly[ok]

print("Number of valid boundary point pairs:", np.sum(ok)) # number of valid boundary point pairs 


# Compute normal components
n1_npx, n2_npx, n3_npx = compute_normals(bdry_colx)
n1_npy, n2_npy, n3_npy = compute_normals(bdry_coly)

# Construct the normal vector array
normal_vecx = np.hstack([n1_npx, n2_npx, n3_npx])
normal_vecy = np.hstack([n1_npy, n2_npy, n3_npy])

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

# tangential gradient of the ground-truth DIRICHLET data g_1 = u|_{dOmega}
# (needed for the H^{3/2}(dOmega) norm of  v - g_1 ,  which contains  grad_tau (v - g_1) )
dir_gradtau_datax = gt.data_gen_bdry_dirichlet_gradtau(bdry_colx,normal_vecx)
dir_gradtau_datay = gt.data_gen_bdry_dirichlet_gradtau(bdry_coly,normal_vecy)



with open("dataset/gt_on_{}".format(dataname),'wb') as pfile:
    pkl.dump(ygt,pfile)
    pkl.dump(fgt,pfile)
    pkl.dump(dirichlet_datax,pfile)
    pkl.dump(Neumann_datax,pfile)
    pkl.dump(dirichlet_datay,pfile)
    pkl.dump(Neumann_datay,pfile)
    pkl.dump(dir_gradtau_datax,pfile)
    pkl.dump(dir_gradtau_datay,pfile)
