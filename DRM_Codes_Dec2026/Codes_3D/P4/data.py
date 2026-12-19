import pickle as pkl
import numpy as np
import os
import g_tr as gt


# Gauss-Legendre quadrature (instead of random Monte Carlo points): m points per direction,
# m^3 points in the cube and m^2 points on each of the six faces. For the smooth functions
# integrated here it is far more accurate than the same number of random points.
m = 16
N = m**3
Nb = 6*m**2
dataname = f'gauss_{N}pts'


def gauss_01(m):
    """Gauss-Legendre points and weights on [0, 1]."""
    t, w = np.polynomial.legendre.leggauss(m)
    return 0.5*(t + 1.0), 0.5*w


def generate_interior(m):
    """Points (m^3, 3) and weights (m^3, 1) in the unit cube; the weights sum to |Omega| = 1."""
    t, w = gauss_01(m)
    pts = np.stack([c.ravel() for c in np.meshgrid(t, t, t, indexing='ij')], axis=1)
    weights = np.einsum('i,j,k->ijk', w, w, w).reshape(-1, 1)
    return pts, weights


def generate_bdry(m):
    """
    Points (6m^2, 3), outward unit normals (6m^2, 3) and weights (6m^2, 1) on the six faces
    of the unit cube; the weights sum to |dOmega| = 6.
    """
    t, w = gauss_01(m)
    face = np.stack([c.ravel() for c in np.meshgrid(t, t, indexing='ij')], axis=1)
    face_w = np.outer(w, w).reshape(-1, 1)

    pts, normals, weights = [], [], []
    for axis in range(3):
        for side in (0.0, 1.0):
            pts.append(np.insert(face, axis, side, axis=1))
            n = np.zeros((m*m, 3))
            n[:, axis] = 2.0*side - 1.0       # -1 on the face {0}, +1 on the face {1}
            normals.append(n)
            weights.append(face_w)
    return np.concatenate(pts), np.concatenate(normals), np.concatenate(weights)


domain_data, weight_int = generate_interior(m)
bdry_col, normal_vec, weight_bdry = generate_bdry(m)

print("Interior points shape:", domain_data.shape, " sum of weights:", weight_int.sum())
print("Boundary points shape:", bdry_col.shape, " sum of weights:", weight_bdry.sum())


if not os.path.exists('dataset/'):
    os.makedirs('dataset/')
with open('dataset/'+dataname,'wb') as pfile:
    pkl.dump(domain_data,pfile)
    pkl.dump(bdry_col,pfile)
    pkl.dump(normal_vec,pfile)
    pkl.dump(weight_int,pfile)
    pkl.dump(weight_bdry,pfile)


ygt,fgt = gt.data_gen_interior(domain_data)
g1_data, g2_data = gt.data_gen_bdry(bdry_col,normal_vec)     # g_1 = u,  g_2 = d^2u/dn^2

with open("dataset/gt_on_{}".format(dataname),'wb') as pfile:
    pkl.dump(ygt,pfile)
    pkl.dump(fgt,pfile)
    pkl.dump(g1_data,pfile)
    pkl.dump(g2_data,pfile)
