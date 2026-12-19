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

    Returns:
        u(x,y,z) and ∇u · n, each of shape (Nb, 1).
    """
    ybdry_vals = []
    neumann_vals = []

    for (x, y, z), (n1, n2, n3) in zip(collocations, normal_vec):

        # Function value
        ybdry_vals.append(ldy(x, y, z))

        # First derivatives
        u_x = ldy_x(x, y, z)
        u_y = ldy_y(x, y, z)
        u_z = ldy_z(x, y, z)

        # Outward normal derivative: ∇u · n
        neumann_vals.append(
            u_x * n1
            + u_y * n2
            + u_z * n3
        )

    return from_seq_to_array([ybdry_vals, neumann_vals])


def data_gen_bdry_gradtau(collocations, normal_vec):
    """
    Tangential gradient of the ground-truth Neumann data  g_N = n . grad(u_gt)  on the boundary.

    On each cube face n is constant, so grad(g_N) = H n  (H = Hessian of u_gt),
    and the tangential part is  H n - ((H n) . n) n.

    Returns an array of shape (Nb, 3).
    """
    out = []
    for (x, y, z), (n1, n2, n3) in zip(collocations, normal_vec):
        h1 = ldy_xx(x, y, z)*n1 + ldy_xy(x, y, z)*n2 + ldy_xz(x, y, z)*n3
        h2 = ldy_xy(x, y, z)*n1 + ldy_yy(x, y, z)*n2 + ldy_yz(x, y, z)*n3
        h3 = ldy_xz(x, y, z)*n1 + ldy_yz(x, y, z)*n2 + ldy_zz(x, y, z)*n3
        hn = h1*n1 + h2*n2 + h3*n3
        out.append([h1 - hn*n1, h2 - hn*n2, h3 - hn*n3])

    return np.array(out, dtype=float).reshape(-1, 3)
