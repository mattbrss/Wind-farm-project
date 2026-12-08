import numpy as np
from floris import FlorisModel
from pathlib import Path

from Wind_data import build_floris_wind_rose, get_A_k,U_mean,U_mean_global,plot_weibull, read_gwa_lib, read_gwa_manual
from Windfarm_layout import optimized_layout_rhombus, optimal_layout_angle_rhombus, plot_layout, lattice_from_angle
from Wake_analysis import aep_par_turbine, plot_loss_per_turbine, plot_flow_field_dominant_direction, plot_sillage_losses_against_spacing_and_turbine_count
from Cost_analysis import plot_fixed_cost_sensivity

# =====================================================================
# Paramètres du parc éolien et du modèle FLORIS
# =====================================================================
LIB_FILE = Path(__file__).parent / "gwc_point_1.lib" 
Z0_TARGET = 0.03 # roughness
sectors_12, f, HEIGHTS, A_TAB, K_TAB, Z0_USED = read_gwa_manual(Z0_TARGET) # lecture du fichier .lib exporté depuis GWA
z_hub = 90.0 # hauteur du moyeu en mètres
R = 126.0 # rotor diameter in meters
d_min = 4*R # minimum distance between turbines
side = 3000.0  # Parcelle de 3x3 km
A_90, k_90 = get_A_k(z_hub,HEIGHTS, A_TAB, K_TAB)  # Récupération des paramètres interpolés à 90 m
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

# --- 3a. Pertes par turbine : quelles turbines perdent le plus ? -------
aep_w, aep_f = aep_par_turbine(N, fmodel) # AEP avec et sans sillages
loss_turb = 1.0 - aep_w / aep_f                           # perte de chaque turbine
wake_loss_farm = 1.0 - aep_w.sum() / aep_f.sum()          # perte globale du parc
cap_factor = (aep_w.sum() / 1e6) / (P_farm * 8760.0)      # facteur de charge

order = np.argsort(loss_turb)[::-1]
print("--- 3a. PERTES PAR TURBINE ---")
print(f"Pertes de sillage du parc : {wake_loss_farm*100:.1f} % | Facteur de charge : {cap_factor*100:.1f} %")
print(f"Perte moyenne par turbine : {loss_turb.mean()*100:.1f} % (min {loss_turb.min()*100:.1f} %, max {loss_turb.max()*100:.1f} %)")
for i in order[:5]:
    print(f"  turbine {i:3d} (x={x[i]:.0f} m, y={y[i]:.0f} m) : perte {loss_turb[i]*100:.1f} %")

# Plot of losses per turbine
plot_loss_per_turbine(x, y, loss_turb, side)

# --- 3b. Champ d'écoulement pour la direction dominante ----------------
dom_dir = wind_directions[np.argmax(freq_table.sum(axis=1))]                 # direction de fréquence max (vent venant de)
sec = np.argmin(np.abs(((sectors_12 - dom_dir + 180) % 360) - 180))          # secteur 12 le plus proche (écart angulaire circulaire)
U_dom = float(U_mean(A_90[sec], k_90[sec]))                                  # vitesse moyenne de Weibull de ce secteur
print(f"\n--- 3b. CHAMP D'ÉCOULEMENT --- direction dominante : {dom_dir:.0f}° | U = {U_dom:.1f} m/s")

# Plot of the flow field for the dominant wind direction
plot_flow_field_dominant_direction(z_hub, x, y, dom_dir, U_dom, side)

# --- 3c. Pertes de sillage vs espacement et vs nombre de turbines ------
# Espacement variable (angle fixé) : N diminue quand l'espacement augmente
spacings_D = np.arange(4.0, 10.5, 0.5)                # espacement en diamètres [D]
# Compute 
N_sp, AEP_sp, WL_sp = [], [], [] # Initialize lists to store number of turbines in the layout, AEP and wake loss for each spacing
for s in spacings_D:
    x_T, y_T = lattice_from_angle(theta_opt, s*R, side) # Generate the turbine layout for the given spacing
    fmodel.set(layout_x=x_T, layout_y=y_T)
    AEP_wake, AEP_no_wake = aep_par_turbine(len(x_T), fmodel)                  # Compute AEP with and without wake effects for the layout
    N_sp.append(len(x_T))                               # 
    AEP_sp.append(AEP_wake.sum()/1e9)
    WL_sp.append((1 - AEP_wake.sum()/AEP_no_wake.sum())*100)
N_sp, AEP_sp, WL_sp = np.array(N_sp), np.array(AEP_sp), np.array(WL_sp)
fmodel.set(layout_x=x, layout_y=y) # Reset the layout to the original one

# Plot of wake losses against spacing and turbine count
plot_sillage_losses_against_spacing_and_turbine_count(spacings_D, WL_sp, N_sp, AEP_sp)

# =====================================================================
# 4. CRITICAL VIEW : sensibilité de l'optimum au coût fixe Cfix
# =====================================================================
# Seul le coût change : on réutilise l'AEP calculé dans le balayage d'espacement (pas de nouvelle simulation)
print("\n--- 4. SENSIBILITÉ À Cfix ---")

plot_fixed_cost_sensivity(spacings_D, N_sp, AEP_sp, lcoe_func, P_turb)


# =====================================================================
# AFFICHAGE DES RÉSULTATS
# =====================================================================

print(f"--- RÉSULTATS À HAUTEUR DU MOYEU (90 m) ---")
print(f"Vitesse moyenne globale à 90 m : {U_mean_global(A_90, k_90, f):.2f} m/s")
wind_rose_5deg.plot()
plot_weibull(A_90, k_90, f, wind_speeds, freq_table, sectors_12) # Visualisation de la distribution de Weibull

plot_layout(x, y, side, d_min) # Visualisation de l'agencement
print(f"Nombre de turbines : {n_turbines}")
print(f"Production annuelle d'énergie (AEP) : {aep_gwh:.2f} GWh")
print(f"LCOE estimé : {lcoe:.2f} €/MWh")