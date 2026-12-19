import numpy as np
from sympy import symbols, diff, sin, pi, lambdify

# Define symbols
x1, x2 = symbols('x1 x2')

# Exact solution on Omega = (0,1)^2
y_sym = (1 / (2 * pi**2)) * sin(pi*x1) * sin(pi*x2)

# Laplacian and biharmonic operator
laplacian_y = (
    diff(y_sym, x1, 2)
    + diff(y_sym, x2, 2)
)

bilaplacian_y = (
    diff(laplacian_y, x1, 2)
    + diff(laplacian_y, x2, 2)
)

# Source term: f = Δ²u
f_sym = bilaplacian_y

# First derivatives
y_x_sym = diff(y_sym, x1)
y_y_sym = diff(y_sym, x2)

# Second derivatives
y_xx_sym = diff(y_sym, x1, 2)
y_yy_sym = diff(y_sym, x2, 2)
y_xy_sym = diff(y_sym, x1, x2)

# Lambdify
ldy = lambdify((x1, x2), y_sym, 'numpy')
ldf = lambdify((x1, x2), f_sym, 'numpy')

ldy_x = lambdify((x1, x2), y_x_sym, 'numpy')
ldy_y = lambdify((x1, x2), y_y_sym, 'numpy')

ldy_xx = lambdify((x1, x2), y_xx_sym, 'numpy')
ldy_yy = lambdify((x1, x2), y_yy_sym, 'numpy')
ldy_xy = lambdify((x1, x2), y_xy_sym, 'numpy')


def from_seq_to_array(items):
    out = []
    for item in items:
        out.append(np.array(item).reshape(-1, 1))

    if len(out) == 1:
        return out[0]

    return out


def data_gen_interior(collocations):
    """
    collocations: array-like of shape (N, 2), containing (x, y).
    Returns:
        u and f, each of shape (N, 1).
    """
    y_gt = [ldy(x, y) for x, y in collocations]
    f_gt = [ldf(x, y) for x, y in collocations]

    return from_seq_to_array([y_gt, f_gt])


def error_data_gen_interior(collocations):
    """
    collocations: array-like of shape (N, 2).

    Returns:
        u, u_x, u_y,
        u_xx, u_yy,
        u_xy.
    All outputs have shape (N, 1).
    """
    y_gt = [ldy(x, y) for x, y in collocations]

    y_gt_x = [ldy_x(x, y) for x, y in collocations]
    y_gt_y = [ldy_y(x, y) for x, y in collocations]

    y_gt_xx = [ldy_xx(x, y) for x, y in collocations]
    y_gt_yy = [ldy_yy(x, y) for x, y in collocations]

    y_gt_xy = [ldy_xy(x, y) for x, y in collocations]

    return from_seq_to_array([
        y_gt,
        y_gt_x, y_gt_y,
        y_gt_xx, y_gt_yy,
        y_gt_xy
    ])


def data_gen_bdry(collocations, normal_vec):
    """
    collocations: array-like of shape (Nb, 2), boundary points (x, y).
    normal_vec:   array-like of shape (Nb, 2), outward unit normals (n1, n2).

    Returns:
        Dirichlet data g_1 = u        on the boundary,
        Neumann   data g_2 = ∇u · n   on the boundary,
    each of shape (Nb, 1).
    """
    ybdry_vals = []
    neumann_vals = []

    for (x, y), (n1, n2) in zip(collocations, normal_vec):

        # Function value
        ybdry_vals.append(ldy(x, y))

        # First derivatives
        u_x = ldy_x(x, y)
        u_y = ldy_y(x, y)

        # Outward normal derivative: ∇u · n
        neumann_vals.append(u_x * n1 + u_y * n2)

    return from_seq_to_array([ybdry_vals, neumann_vals])


def data_gen_bdry_dirichlet_dtau(collocations, normal_vec):
    """
    Derivative of the Dirichlet data  g_1 = u_gt|_{dOmega}  along the boundary curve (arclength s):

        d_s g_1 = grad u_gt . tau ,      tau = (-n2, n1)   (counter-clockwise unit tangent).

    In 2D the boundary is a curve, so the "surface gradient" is this single scalar derivative.
    (Bottom n=(0,-1): tau=(1,0);  right n=(1,0): tau=(0,1);  top n=(0,1): tau=(-1,0);  left n=(-1,0): tau=(0,-1).)

    collocations: (Nb, 2) boundary points,  normal_vec: (Nb, 2) outward unit normals.
    Returns an array of shape (Nb, 1).
    """
    out = []
    for (x, y), (n1, n2) in zip(collocations, normal_vec):
        out.append(ldy_x(x, y) * (-n2) + ldy_y(x, y) * n1)

    return np.array(out, dtype=float).reshape(-1, 1)
