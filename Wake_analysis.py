from floris import FlorisModel
import matplotlib.pyplot as plt
from floris.flow_visualization import visualize_cut_plane
import floris.layout_visualization as layoutviz


def aep_par_turbine(N, fmodel: FlorisModel):
    """
    Compute the AEP of each turbine with and without wake effects.
    Parameters:
    x (ndarray): Coordonnées x des turbines.
    y (ndarray): Coordonnées y des turbines.
    fmodel (FlorisModel): Modèle FLORIS.
    Returns:
    aep_w (ndarray): AEP de chaque turbine avec sillages.
    aep_f (ndarray): AEP de chaque turbine en vent libre.
    """
    # recuparation of frequency 
    freq = fmodel.wind_data.unpack_freq()                 # (1800,)
    # Run the model with wake effects
    fmodel.run()
    P = fmodel.get_turbine_powers().reshape(-1, N)      # (1800, N) reshape pour que chaque colonne corresponde à une turbine
    aep_w = (P * freq[:, None]).sum(axis=0) * 8760.0      # 
    # Run the model without wake effects
    fmodel.run_no_wake()
    P0 = fmodel.get_turbine_powers().reshape(-1, N)     # (1800, N)
    aep_f = (P0 * freq[:, None]).sum(axis=0) * 8760.0
    return aep_w, aep_f

def plot_loss_per_turbine(x, y, loss_turb, side):
    fig_loss, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, side, side, 0, 0], [0, 0, side, side, 0], "k-", lw=1)
    sc = ax.scatter(x, y, c=loss_turb*100, cmap="RdYlGn_r", s=90, edgecolor="k")
    plt.colorbar(sc, label="Perte d'AEP due aux sillages [%]")
    ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.set_title("Perte par turbine (sillages)")
    plt.tight_layout()
    plt.show()

def plot_flow_field_dominant_direction(z_hub,x,y,dom_dir,U_dom,side):
    fmodel_ff = FlorisModel("gch.yaml") # Instanciation du modèle avec le fichier Gauss-Curl Hybrid 
    fmodel_ff.set(reference_wind_height=z_hub, turbine_type=["nrel_5MW"], layout_x=x, layout_y=y,
                wind_directions=[dom_dir], wind_speeds=[U_dom], turbulence_intensities=[0.06])
    plane = fmodel_ff.calculate_horizontal_plane(height=z_hub, x_resolution=300, y_resolution=300,
                                                x_bounds=(-400, side+400), y_bounds=(-400, side+400))
    fig_flow, ax = plt.subplots(figsize=(8, 7))
    visualize_cut_plane(plane, ax=ax, min_speed=3, max_speed=U_dom+0.5, color_bar=True, label_contours=False)
    layoutviz.plot_turbine_rotors(fmodel_ff, ax=ax)
    ax.set_title(f"Vitesse à {z_hub:.0f} m – vent de {dom_dir:.0f}°, U = {U_dom:.1f} m/s")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    plt.tight_layout()
    plt.show()

def plot_sillage_losses_against_spacing_and_turbine_count(spacings_D, WL_sp, N_sp, AEP_sp):
    """
    Plot the wake losses against spacing and turbine count.
    Parameters:
    spacings_D (ndarray): Array of spacings in diameters.
    WL_sp (ndarray): Array of wake losses corresponding to the spacings.
    N_sp (ndarray): Array of turbine counts corresponding to the spacings.
    AEP_sp (ndarray): Array of AEP values corresponding to the spacings.
    """
    fig_wl, axs = plt.subplots(1, 2, figsize=(16, 4.5))
    axs[0].plot(spacings_D, WL_sp, "o-")
    axs[0].set(xlabel="Espacement [D]", ylabel="Pertes de sillage [%]", title="Pertes vs espacement")
    axs[1].plot(N_sp, AEP_sp, "d-g")
    axs[1].set(xlabel="Nombre de turbines (parcelle 3x3 km)", ylabel="AEP [GWh]", title="AEP vs N")
    for a in axs: a.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_LCOE_vs_spacing(spacings_D, LCOE_sp, N_sp):
    fig_lcoe, ax = plt.subplots(figsize=(8, 5))
    ax.plot(spacings_D, LCOE_sp, "o-")
    for i in range(len(spacings_D)):
        ax.annotate(f"N={N_sp[i]}", (spacings_D[i], LCOE_sp[i]), textcoords="offset points", xytext=(0, 10), ha='center')
    ax.set(xlabel="Espacement [D]", ylabel="LCOE [€/MWh]", title="LCOE vs espacement")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()