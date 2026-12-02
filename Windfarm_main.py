import numpy as np
import matplotlib.pyplot as plt
from floris import (
    FlorisModel,
    TimeSeries,
    WindRose,
)
from floris.flow_visualization import visualize_cut_plane
import floris.layout_visualization as layoutviz

from Windfarm_layout import optimized_layout_rhombus, optimal_layout_angle_rhombus, plot_layout, lattice_from_angle
from Wind_data_V1 import build_floris_wind_rose, get_A_k,U_mean,U_mean_global,plot_weibull, sectors_12, f

# =====================================================================
# Paramètres du parc éolien et du modèle FLORIS
# =====================================================================

z_hub = 90.0 # hauteur du moyeu en mètres
R = 126.0 # rotor diameter in meters
d_min = 4*R # minimum distance between turbines
side = 3000.0  # Parcelle de 3x3 km
A_90, k_90 = get_A_k(z_hub)  # Récupération des paramètres interpolés à 90 m
# ---------------------------------------------------------------------
# Création de la WindRose à résolution 5°
wind_rose_5deg, wind_directions, wind_speeds, freq_table = build_floris_wind_rose(sectors_12, f, A_90, k_90, d_theta=5.0)

# =====================================================================
# CONFIGURATION DU PARC ET DU MODÈLE FLORIS
# =====================================================================
fmodel = FlorisModel("gch.yaml") # Instanciation du modèle avec le fichier Gauss-Curl Hybrid
fmodel.set(reference_wind_height=z_hub, wind_data=wind_rose_5deg, turbine_type=["nrel_5MW"])

# Création de la grille de positions
theta_opt, _, _ = optimal_layout_angle_rhombus(d_min, side, fmodel)
x , y , N = optimized_layout_rhombus(d_min, side, fmodel=fmodel, angle=theta_opt) # Fonction pour générer un agencement optimisé dans la parcelle
fmodel.set(layout_x=x,layout_y=y,)


# =====================================================================
# EXÉCUTION DE LA SIMULATION ET CALCUL DE L'AEP
# =====================================================================
fmodel.run()

# Récupération de l'AEP (Annual Energy Production)
aep_wh = fmodel.get_farm_AEP()
aep_gwh = aep_wh / 1e9

# =====================================================================
# CALCUL DU LCOE
# =====================================================================
# Paramètres financiers du devoir
c_cap = 1.3e6  # 1.3 M€ / MW
C_fix = 20e6   # 20 M€
c_OM = 40e3    # 40 k€ / MW / an
r = 0.06       # Taux d'actualisation (6%)
n = 25         # Durée de vie (25 ans)

# Puissance installée
n_turbines = N 
P_farm = n_turbines * 5.0  # Turbines NREL de 5 MW
P_turb = 5.0 # Puissance d'une turbine en MW

# Facteur de récupération du capital (CRF)
CRF = r / (1 - (1 + r)**(-n))

def lcoe_func(P_MW, aep_MWh, Cfix=C_fix):
    """LCOE [€/MWh] ; accepte des scalaires ou des tableaux (utilisée aussi en partie 4)."""
    return (CRF * (Cfix + c_cap * P_MW) + c_OM * P_MW) / aep_MWh

# Calcul du LCOE (€ / MWh)
# On convertit l'AEP de Wh en MWh pour la formule
aep_mwh = aep_wh / 1e6
lcoe = lcoe_func(P_farm, aep_mwh)






# =====================================================================
# 3. WAKE INTERFERENCE ANALYSIS
# =====================================================================

def aep_par_turbine(xs, ys):
    """AEP [Wh/an] de chaque turbine, avec sillages et en vent libre."""
    fmodel.set(layout_x=xs, layout_y=ys)
    freq = fmodel.wind_data.unpack_freq()                 # (1800,)
    n_t = len(xs)
    fmodel.run()
    P = fmodel.get_turbine_powers().reshape(-1, n_t)      # (1800, N)
    aep_w = (P * freq[:, None]).sum(axis=0) * 8760.0
    fmodel.run_no_wake()
    P0 = fmodel.get_turbine_powers().reshape(-1, n_t)     # (1800, N)
    aep_f = (P0 * freq[:, None]).sum(axis=0) * 8760.0
    return aep_w, aep_f

# --- 3a. Pertes par turbine : quelles turbines perdent le plus ? -------
aep_w, aep_f = aep_par_turbine(x, y)
loss_turb = 1.0 - aep_w / aep_f                           # perte de chaque turbine
wake_loss_farm = 1.0 - aep_w.sum() / aep_f.sum()          # perte globale du parc
cap_factor = (aep_w.sum() / 1e6) / (P_farm * 8760.0)      # facteur de charge

order = np.argsort(loss_turb)[::-1]
print("--- 3a. PERTES PAR TURBINE ---")
print(f"Pertes de sillage du parc : {wake_loss_farm*100:.1f} % | Facteur de charge : {cap_factor*100:.1f} %")
print(f"Perte moyenne par turbine : {loss_turb.mean()*100:.1f} % (min {loss_turb.min()*100:.1f} %, max {loss_turb.max()*100:.1f} %)")
for i in order[:5]:
    print(f"  turbine {i:3d} (x={x[i]:.0f} m, y={y[i]:.0f} m) : perte {loss_turb[i]*100:.1f} %")

fig_loss, ax = plt.subplots(figsize=(7, 6))
ax.plot([0, side, side, 0, 0], [0, 0, side, side, 0], "k-", lw=1)
sc = ax.scatter(x, y, c=loss_turb*100, cmap="RdYlGn_r", s=90, edgecolor="k")
plt.colorbar(sc, label="Perte d'AEP due aux sillages [%]")
ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
ax.set_title("Perte par turbine (sillages)")
plt.tight_layout()

# --- 3b. Champ d'écoulement pour la direction dominante ----------------
dom_dir = wind_directions[np.argmax(freq_table.sum(axis=1))]                 # direction de fréquence max (vent venant de)
sec = np.argmin(np.abs(((sectors_12 - dom_dir + 180) % 360) - 180))          # secteur 12 le plus proche (écart angulaire circulaire)
U_dom = float(U_mean(A_90[sec], k_90[sec]))                                  # vitesse moyenne de Weibull de ce secteur
print(f"\n--- 3b. CHAMP D'ÉCOULEMENT --- direction dominante : {dom_dir:.0f}° | U = {U_dom:.1f} m/s")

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

# --- 3c. Pertes de sillage vs espacement et vs nombre de turbines ------
# (i) Espacement variable (angle fixé) : N diminue quand l'espacement augmente
spacings_D = np.arange(4.0, 10.5, 0.5)                # espacement en diamètres [D]
N_sp, AEP_sp, WL_sp = [], [], []
for s in spacings_D:
    xs, ys = lattice_from_angle(theta_opt, s*R, side)
    aw, af = aep_par_turbine(xs, ys)
    N_sp.append(len(xs)); AEP_sp.append(aw.sum()/1e9); WL_sp.append((1 - aw.sum()/af.sum())*100)
N_sp, AEP_sp, WL_sp = np.array(N_sp), np.array(AEP_sp), np.array(WL_sp)


fig_wl, axs = plt.subplots(1, 3, figsize=(16, 4.5))
axs[0].plot(spacings_D, WL_sp, "o-")
axs[0].set(xlabel="Espacement [D]", ylabel="Pertes de sillage [%]", title="Pertes vs espacement")
axs[2].plot(N_sp, AEP_sp, "d-g")
axs[2].set(xlabel="Nombre de turbines (parcelle 3x3 km)", ylabel="AEP [GWh]", title="AEP vs N")
for a in axs: a.grid(alpha=0.3)
plt.tight_layout()

# =====================================================================
# 4. CRITICAL VIEW : sensibilité de l'optimum au coût fixe Cfix
# =====================================================================
# Seul le coût change : on réutilise l'AEP calculé dans le balayage d'espacement (pas de nouvelle simulation)
print("\n--- 4. SENSIBILITÉ À Cfix ---")
fig_cv, ax = plt.subplots(figsize=(8, 5))
for Cf in [0, 10e6, 20e6, 40e6, 80e6]:
    L_cf = lcoe_func(N_sp*P_turb, AEP_sp*1e3, Cfix=Cf)   # AEP en MWh = GWh*1e3
    i_opt = np.argmin(L_cf)
    ax.plot(spacings_D, L_cf, "o-", label=f"Cfix = {Cf/1e6:.0f} M€ (opt : {spacings_D[i_opt]:.1f} D, N={N_sp[i_opt]})")
    ax.plot(spacings_D[i_opt], L_cf[i_opt], "k*", ms=14)
    print(f"Cfix = {Cf/1e6:4.0f} M€ -> espacement optimal {spacings_D[i_opt]:.1f} D, N = {N_sp[i_opt]}, LCOE = {L_cf[i_opt]:.2f} €/MWh")
ax.set(xlabel="Espacement [D]", ylabel="LCOE [€/MWh]", title="Influence de Cfix sur l'optimum (angle fixé)")
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()





# =====================================================================
# AFFICHAGE DES RÉSULTATS
# =====================================================================

print(f"--- RÉSULTATS À HAUTEUR DU MOYEU (90 m) ---")
print(f"Vitesse moyenne globale à 90 m : {U_mean_global(A_90, k_90, f):.2f} m/s")
wind_rose_5deg.plot()
plot_weibull(A_90, k_90, f, wind_speeds, freq_table) # Visualisation de la distribution de Weibull

plot_layout(x, y, side, d_min) # Visualisation de l'agencement
print(f"Nombre de turbines : {n_turbines}")
print(f"Production annuelle d'énergie (AEP) : {aep_gwh:.2f} GWh")
print(f"LCOE estimé : {lcoe:.2f} €/MWh")