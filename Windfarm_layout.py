import numpy as np
import matplotlib.pyplot as plt

def basic_layout(d_min, side):
    N = side // d_min
    x , y = np.meshgrid(d_min * np.arange(0,N,1), d_min * np.arange(0,N,1))
    x = x.flatten()
    y = y.flatten()
    return x, y, N   

def optimal_layout_angle_rhombus(d_min, side, fmodel):
    """
    Calculate the optimal angle for turbine placement in a square area to maximize the total power output.

    Parameters:
    d_min (float): Minimum distance between turbines.
    side (float): Length of the side of the square area.
    fmodel (FlorisModel): An instance of the FlorisModel class on whose basis the optimal layout is calculated.

    Returns:
    optimal_angle (float): The angle (in degrees) that maximizes the total power output.
    angles (ndarray): Array of angles tested.
    aeps (ndarray): Array of total power outputs corresponding to each angle.
    """
    # initial rhombus (rotationangle = 0°)
    rhombus_acute_angle = 60  # degrees
    alpha = np.radians(rhombus_acute_angle)/2
    x = np.array([side/2 - d_min*np.cos(alpha), side/2                      , side/2+ d_min*np.cos(alpha), side/2 ])
    y = np.array([side/2                      , side/2 + d_min*np.sin(alpha), side/2                     , side/2 - d_min*np.sin(alpha)])

    angles = np.arange(0, 180, 5)
    aeps = []
    for theta in angles:
        rotation_matrix = np.array([[np.cos(np.radians(theta)), -np.sin(np.radians(theta))], 
                                    [np.sin(np.radians(theta)), np.cos(np.radians(theta))]])
        rotated_coords = rotation_matrix @ np.vstack((x - side/2, y - side/2))
        x_rotated = rotated_coords[0, :] + side/2
        y_rotated = rotated_coords[1, :] + side/2

        fmodel.set(layout_x=x_rotated, layout_y=y_rotated)
        # Calculate the total power output for this layout
        fmodel.run()
        aeps.append(fmodel.get_farm_AEP())

    aeps = np.array(aeps)
    optimal_angle = angles[np.argmax(aeps)]
    return optimal_angle, angles, aeps / 1e9

def rhombus_points(theta_deg, d_min, side):
    """4 sommets du losange (ordre : gauche, haut, droite, bas) tourné de theta autour du centre."""
    alpha = np.radians(60) / 2
    c = side / 2
    x = np.array([c - d_min*np.cos(alpha), c, c + d_min*np.cos(alpha), c])
    y = np.array([c, c + d_min*np.sin(alpha), c, c - d_min*np.sin(alpha)])
    t = np.radians(theta_deg)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    xr, yr = R @ np.vstack((x - c, y - c))
    return xr + c, yr + c

def lattice_from_angle(theta_deg, d_min, side):
    """Prolonge les côtés du losange tourné de theta : une turbine tous les d_min, dans tout le carré."""
    xr, yr = rhombus_points(theta_deg, d_min, side)
    bas = np.array([xr[3], yr[3]])
    b1 = np.array([xr[1], yr[1]]) - bas        # côté bas -> haut
    b2 = np.array([xr[2], yr[2]]) - bas        # côté bas -> droite
    K = int(np.ceil(2 * side / d_min))
    i, j = np.meshgrid(np.arange(-K, K + 1), np.arange(-K, K + 1))
    pts = bas + i.reshape(-1, 1) * b1 + j.reshape(-1, 1) * b2
    eps = 1e-6                                  # la bordure est autorisée
    inside = ((pts >= -eps) & (pts <= side + eps)).all(axis=1)
    return pts[inside, 0], pts[inside, 1]

def optimized_layout_rhombus(d_min, side, fmodel, angle=None):
    """
    Generate an optimized layout of wind turbines within a square area.

    Parameters:
    d_min (float): Minimum distance between turbines.
    side (float): Length of the side of the square area.
    fmodel (FlorisModel): An instance of the FlorisModel class on whose basis the optimal layout is calculated.
    angle (float, optional): If provided, this angle will be used for the layout instead of calculating the optimal angle (0-180 degrees).

    Returns:
    x (ndarray): x-coordinates of the turbines.
    y (ndarray): y-coordinates of the turbines.
    N (int): Number of turbines in one row/column.
    """
    if angle is None:
        optimal_angle, angles, aeps = optimal_layout_angle_rhombus(d_min, side, fmodel)
    else:
        optimal_angle = angle
    x, y = lattice_from_angle(optimal_angle, d_min, side)
    N = len(x)  # Number of turbines
    return x, y, N

def plot_layout(x, y, side, d_min):
    x = np.asarray(x).ravel()      # marche pour un meshgrid ou une liste
    y = np.asarray(y).ravel()

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, side, side, 0, 0], [0, 0, side, side, 0], "r-", lw=2)   # bordure
    ax.scatter(x, y, c="tab:blue", edgecolor="k")
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"Agencement du parc éolien ({len(x)} turbines, d_min={d_min:.1f} m)")
    plt.show()