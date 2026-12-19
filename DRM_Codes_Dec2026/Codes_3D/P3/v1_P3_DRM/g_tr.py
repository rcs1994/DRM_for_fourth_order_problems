import numpy as np
from sympy import symbols, diff, sin, pi, lambdify

# Define symbols
x1, x2, x3 = symbols('x1 x2 x3')

# Exact solution
y_sym = (1 / (2 * pi**2)) * sin(pi*x1) * sin(pi*x2) * sin(pi*x3)

# Laplacian and biharmonic operator
laplacian_y = (
    diff(y_sym, x1, 2)
    + diff(y_sym, x2, 2)
    + diff(y_sym, x3, 2)
)

bilaplacian_y = (
    diff(laplacian_y, x1, 2)
    + diff(laplacian_y, x2, 2)
    + diff(laplacian_y, x3, 2)
)

# Source term: f = Δ²u
f_sym = bilaplacian_y

# First derivatives
y_x_sym = diff(y_sym, x1)
y_y_sym = diff(y_sym, x2)
y_z_sym = diff(y_sym, x3)

# Second derivatives
y_xx_sym = diff(y_sym, x1, 2)
y_yy_sym = diff(y_sym, x2, 2)
y_zz_sym = diff(y_sym, x3, 2)

y_xy_sym = diff(y_sym, x1, x2)
y_xz_sym = diff(y_sym, x1, x3)
y_yz_sym = diff(y_sym, x2, x3)

# Lambdify
ldy = lambdify((x1, x2, x3), y_sym, 'numpy')
ldf = lambdify((x1, x2, x3), f_sym, 'numpy')
ldlap = lambdify((x1, x2, x3), laplacian_y, 'numpy')      # Delta u
# gradient of Delta u  (needed for g_2 = d(Delta u)/dn)
ldlap_x = lambdify((x1, x2, x3), diff(laplacian_y, x1), 'numpy')
ldlap_y = lambdify((x1, x2, x3), diff(laplacian_y, x2), 'numpy')
ldlap_z = lambdify((x1, x2, x3), diff(laplacian_y, x3), 'numpy')

ldy_x = lambdify((x1, x2, x3), y_x_sym, 'numpy')
ldy_y = lambdify((x1, x2, x3), y_y_sym, 'numpy')
ldy_z = lambdify((x1, x2, x3), y_z_sym, 'numpy')

ldy_xx = lambdify((x1, x2, x3), y_xx_sym, 'numpy')
ldy_yy = lambdify((x1, x2, x3), y_yy_sym, 'numpy')
ldy_zz = lambdify((x1, x2, x3), y_zz_sym, 'numpy')

ldy_xy = lambdify((x1, x2, x3), y_xy_sym, 'numpy')
ldy_xz = lambdify((x1, x2, x3), y_xz_sym, 'numpy')
ldy_yz = lambdify((x1, x2, x3), y_yz_sym, 'numpy')


def from_seq_to_array(items):
    out = []
    for item in items:
        out.append(np.array(item).reshape(-1, 1))

    if len(out) == 1:
        return out[0]

    return out


def data_gen_interior(collocations):
    """
    collocations: array-like of shape (N, 3), containing (x, y, z).
    Returns:
        u and f, each of shape (N, 1).
    """
    y_gt = [ldy(x, y, z) for x, y, z in collocations]
    f_gt = [ldf(x, y, z) for x, y, z in collocations]

    return from_seq_to_array([y_gt, f_gt])


def error_data_gen_interior(collocations):
    """
    collocations: array-like of shape (N, 3).

    Returns:
        u, u_x, u_y, u_z,
        u_xx, u_yy, u_zz,
        u_xy, u_xz, u_yz.
    All outputs have shape (N, 1).
    """
    y_gt = [ldy(x, y, z) for x, y, z in collocations]

    y_gt_x = [ldy_x(x, y, z) for x, y, z in collocations]
    y_gt_y = [ldy_y(x, y, z) for x, y, z in collocations]
    y_gt_z = [ldy_z(x, y, z) for x, y, z in collocations]

    y_gt_xx = [ldy_xx(x, y, z) for x, y, z in collocations]
    y_gt_yy = [ldy_yy(x, y, z) for x, y, z in collocations]
    y_gt_zz = [ldy_zz(x, y, z) for x, y, z in collocations]

    y_gt_xy = [ldy_xy(x, y, z) for x, y, z in collocations]
    y_gt_xz = [ldy_xz(x, y, z) for x, y, z in collocations]
    y_gt_yz = [ldy_yz(x, y, z) for x, y, z in collocations]

    return from_seq_to_array([
        y_gt,
        y_gt_x, y_gt_y, y_gt_z,
        y_gt_xx, y_gt_yy, y_gt_zz,
        y_gt_xy, y_gt_xz, y_gt_yz
    ])


def data_gen_bdry(collocations, normal_vec):
    """
    collocations: array-like of shape (Nb, 3), boundary points (x, y, z).
    normal_vec:   array-like of shape (Nb, 3), outward unit normals (n1, n2, n3).

    Returns, each of shape (Nb, 1):
        g_1 = du/dn        = grad u . n          (Neumann-type datum)
        g_2 = d(Delta u)/dn = grad(Delta u) . n   (Cahn-Hilliard datum),   Delta = u_xx + u_yy + u_zz
    """
    g1 = []
    g2 = []
    for (x, y, z), (n1, n2, n3) in zip(collocations, normal_vec):
        g1.append(ldy_x(x, y, z)*n1 + ldy_y(x, y, z)*n2 + ldy_z(x, y, z)*n3)
        g2.append(ldlap_x(x, y, z)*n1 + ldlap_y(x, y, z)*n2 + ldlap_z(x, y, z)*n3)

    return from_seq_to_array([g1, g2])


def data_gen_point(x0):
    """
    x0: array-like of shape (1, 3), the point x_0 inside the domain.
    Returns u(x_0) as an array of shape (1, 1).
    """
    return from_seq_to_array([[ldy(x, y, z) for x, y, z in x0]])
