import numpy as np
from floris import FlorisModel
from pathlib import Path

from Wind_data import build_floris_wind_rose, get_A_k,U_mean,U_mean_global,plot_weibull, read_gwa_lib, read_gwa_manual
from Windfarm_layout import optimized_layout_rhombus, optimal_layout_angle_rhombus, plot_layout, lattice_from_angle
from Wake_analysis import aep_par_turbine, plot_loss_per_turbine, plot_flow_field_dominant_direction, plot_sillage_losses_against_spacing_and_turbine_count, plot_LCOE_vs_spacing
from Cost_analysis import plot_fixed_cost_sensivity, plot_lcoe_and_aep_vs_N
from Parametric_analysis import intensity_turbulence_analysis, power_of_turbine_analysis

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
# 0. PARAMÈTRES GÉNÉRAUX (GÉOMÉTRIE, TURBINE ET MODÈLE DE COÛT)
# =====================================================================
# Caractéristiques de la parcelle et de la turbine NREL 5 MW
z_hub = 90.0      # Hauteur du moyeu [m]
R = 126.0         # Diamètre du rotor D [m]
d_min = 4 * R     # Distance minimale imposée entre deux turbines (4D) [m]
side = 3000.0     # Côté de la parcelle carrée (3 km x 3 km) [m]
P_turb = 5.0      # Puissance nominale d'une turbine [MW]

# Paramètres financiers de l'énoncé
c_cap = 1.3e6     # Coût d'investissement variable [€/MW] (1.3 M€/MW)
C_fix = 20e6      # Coûts fixes de raccordement et développement [€] (20 M€)
c_OM = 40e3       # Coûts d'opération et maintenance [€/MW/an] (40 k€/MW/an)
r = 0.06          # Taux d'actualisation (6 %)
n = 25            # Durée de vie du parc [ans]

# Facteur de récupération du capital (CRF) et fonction de calcul du LCOE
CRF = r / (1 - (1 + r)**(-n))

def lcoe_func(P_MW, aep_MWh, Cfix=C_fix):
    """Calcule le LCOE [€/MWh] à partir de la puissance installée [MW] et de l'AEP [MWh]."""
    return (CRF * (Cfix + c_cap * P_MW) + c_OM * P_MW) / aep_MWh


# =====================================================================
# 1. RESSOURCE EN VENT (CONTEXTE & WINDROSE)
# =====================================================================
# Interpolation verticale des paramètres de Weibull (A, k) à 90 m
A_90, k_90 = get_A_k(z_hub, HEIGHTS, A_TAB, K_TAB)  # Récupération des paramètres interpolés à 90 m

# Construction de la rose des vents FLORIS avec interpolation angulaire à 5°
wind_rose_5deg, wind_directions, wind_speeds, freq_table = build_floris_wind_rose(
    sectors_12, f, A_90, k_90, d_theta=5.0
)

# Affichage de la vitesse moyenne et des graphiques de la ressource en vent
print("--- 1. RESSOURCE EN VENT À HAUTEUR DU MOYEU (90 m) ---")
print(f"Vitesse moyenne globale à 90 m : {U_mean_global(A_90, k_90, f):.2f} m/s")
wind_rose_5deg.plot()
# plot_weibull(A_90, k_90, f, wind_speeds, freq_table, sectors_12)


# =====================================================================
# 2. CONFIGURATION FLORIS & DESIGN INITIAL (ESPACEMENT MINIMAL 4D)
# =====================================================================
# Initialisation du modèle de sillage Gauss-Curl Hybrid (GCH)
fmodel = FlorisModel("gch.yaml")
fmodel.set(
    reference_wind_height=z_hub,
    wind_data=wind_rose_5deg,
    turbine_type=["nrel_5MW"]
)

# Recherche de l'angle optimal du motif en losange, puis pavage de la parcelle à 4D
theta_opt, _, _ = optimal_layout_angle_rhombus(d_min, side, fmodel)
x, y, N = optimized_layout_rhombus(d_min, side, fmodel=fmodel, angle=theta_opt)
fmodel.set(layout_x=x, layout_y=y)

# Simulation complète et calcul des performances économiques initiales
fmodel.run()
aep_wh = fmodel.get_farm_AEP()
aep_mwh = aep_wh / 1e6
aep_gwh = aep_wh / 1e9

n_turbines = N
P_farm = n_turbines * P_turb
lcoe = lcoe_func(P_farm, aep_mwh)

print("\n--- 2. RÉSULTATS DU DESIGN INITIAL (4D) ---")
print(f"Nombre de turbines : {n_turbines}")
print(f"Production annuelle d'énergie (AEP) : {aep_gwh:.2f} GWh")
print(f"LCOE estimé : {lcoe:.2f} €/MWh")
# plot_layout(x, y, side, d_min)


# =====================================================================
# 3. ANALYSE DES EFFETS DE SILLAGE (WAKE INTERFERENCE)
# =====================================================================

# --- 3a. Pertes par turbine (design initial 4D) ---
aep_w, aep_f = aep_par_turbine(N, fmodel)             # AEP avec et sans sillages
loss_turb = 1.0 - aep_w / aep_f                       # Perte relative par turbine
wake_loss_farm = 1.0 - aep_w.sum() / aep_f.sum()      # Perte globale du parc
cap_factor = (aep_w.sum() / 1e6) / (P_farm * 8760.0)  # Facteur de charge

order = np.argsort(loss_turb)[::-1]
print("\n--- 3a. PERTES PAR TURBINE (4D) ---")
print(f"Pertes de sillage du parc : {wake_loss_farm*100:.1f} % | Facteur de charge : {cap_factor*100:.1f} %")
print(f"Perte moyenne par turbine : {loss_turb.mean()*100:.1f} % (min {loss_turb.min()*100:.1f} %, max {loss_turb.max()*100:.1f} %)")
for i in order[:5]:
    print(f"  turbine {i:3d} (x={x[i]:.0f} m, y={y[i]:.0f} m) : perte {loss_turb[i]*100:.1f} %")

plot_loss_per_turbine(x, y, loss_turb, side)

# --- 3b. Champ d'écoulement pour la direction dominante (design initial 4D) ---
dom_dir = wind_directions[np.argmax(freq_table.sum(axis=1))]             # Direction de fréquence max
sec = np.argmin(np.abs(((sectors_12 - dom_dir + 180) % 360) - 180))      # Secteur GWA le plus proche
U_dom = float(U_mean(A_90[sec], k_90[sec]))                              # Vitesse moyenne de ce secteur

print(f"\n--- 3b. CHAMP D'ÉCOULEMENT --- direction dominante : {dom_dir:.0f}° | U = {U_dom:.1f} m/s")
plot_flow_field_dominant_direction(z_hub, x, y, dom_dir, U_dom, side)

# --- 3c. Balayage de l'espacement (4D à 10D à angle fixé) ---
# Plus l'espacement augmente, plus le nombre de turbines N diminue dans la parcelle
spacings_D = np.arange(4.0, 10.5, 0.5)
N_sp, AEP_sp, WL_sp = [], [], []

for s in spacings_D:
    x_T, y_T = lattice_from_angle(theta_opt, s * R, side)
    fmodel.set(layout_x=x_T, layout_y=y_T)
    AEP_wake, AEP_no_wake = aep_par_turbine(len(x_T), fmodel)

    N_sp.append(len(x_T))
    AEP_sp.append(AEP_wake.sum() / 1e9)
    WL_sp.append((1 - AEP_wake.sum() / AEP_no_wake.sum()) * 100)

N_sp, AEP_sp, WL_sp = np.array(N_sp), np.array(AEP_sp), np.array(WL_sp)
fmodel.set(layout_x=x, layout_y=y)  # Restauration du layout initial

plot_sillage_losses_against_spacing_and_turbine_count(spacings_D, WL_sp, N_sp, AEP_sp)


# =====================================================================
# 4. OPTIMISATION DU LCOE & SENSIBILITÉ AU COÛT FIXE (Cfix)
# =====================================================================

# plot_LCOE_vs_spacing(spacings_D, lcoe_func(N_sp * P_turb, AEP_sp * 1e3), N_sp)

# --- 4a. Identification de l'espacement optimal pour Cfix = 20 M€ ---
LCOE_base = lcoe_func(N_sp * P_turb, AEP_sp * 1e3, Cfix=C_fix)
sp_opt = spacings_D[np.argmin(LCOE_base)]
d_opt = sp_opt * R

# --- 4b. Génération et visualisation du layout optimal ---
x_opt, y_opt = lattice_from_angle(theta_opt, d_opt, side)
N_opt = len(x_opt)

fmodel.set(layout_x=x_opt, layout_y=y_opt)
aep_w_opt, aep_f_opt = aep_par_turbine(N_opt, fmodel)
loss_turb_opt = 1.0 - aep_w_opt / aep_f_opt

plot_loss_per_turbine(x_opt, y_opt, loss_turb_opt, side)
plot_flow_field_dominant_direction(z_hub, x_opt, y_opt, dom_dir, U_dom, side)
fmodel.set(layout_x=x, layout_y=y)  # Restauration du layout initial

# --- 4b bis. Visualisation pour N = 22 turbines (espacement 5.5 D) ---
x_22, y_22 = lattice_from_angle(theta_opt, 5.5 * R, side)
N_22 = len(x_22)

fmodel.set(layout_x=x_22, layout_y=y_22)
aep_w_22, aep_f_22 = aep_par_turbine(N_22, fmodel)
loss_turb_22 = 1.0 - aep_w_22 / aep_f_22

plot_layout(x_22, y_22, side, 5.5 * R)
plot_loss_per_turbine(x_22, y_22, loss_turb_22, side)
plot_flow_field_dominant_direction(z_hub, x_22, y_22, dom_dir, U_dom, side)
fmodel.set(layout_x=x, layout_y=y)  # Restauration du layout initial

# --- 4c. Courbes LCOE/AEP vs N et sensibilité à Cfix ---
# On réutilise l'AEP calculé lors du balayage (aucune nouvelle simulation FLORIS requise)
print("\n--- 4. SENSIBILITÉ À Cfix ---")
plot_fixed_cost_sensivity(spacings_D, N_sp, AEP_sp, lcoe_func, P_turb)
plot_lcoe_and_aep_vs_N(spacings_D, N_sp, AEP_sp, lcoe_func, P_turb, Cfix=C_fix)
# =====================================================================
# 5. ANALYSE PARAMÉTRIQUE (INTENSITÉ DE TURBULENCE & PUISSANCE NOMINALE)
# =====================================================================
# On se place sur le layout optimal identifié à l'étape 4
fmodel.set(layout_x=x_opt, layout_y=y_opt)
P_farm_opt = N_opt * P_turb

print(f"--- RÉSULTATS À HAUTEUR DU MOYEU (90 m) ---")
print(f"Vitesse moyenne globale à 90 m : {U_mean_global(A_90, k_90, f):.2f} m/s")
wind_rose_5deg.plot()
plot_weibull(A_90, k_90, f, wind_speeds, freq_table, sectors_12) # Visualisation de la distribution de Weibull
ti_values = [0.04, 0.06, 0.08, 0.10, 0.12]
power_values = [10, 15]

power_values = [5, 10, 15]

TURBINE_MAP = {
    5: "nrel_5MW",
    10: "iea_10MW",
    15: "iea_15MW",
}
# --- 5a. Sensibilité à l'intensité de turbulence (TI) ---
print("\n--- 5a. ANALYSE PARAMÉTRIQUE : INTENSITÉ DE TURBULENCE (TI) ---")
loss_ti, wake_loss_ti, cf_ti, aep_ti = intensity_turbulence_analysis(fmodel, wind_rose_5deg, ti_values, P_farm_opt, N_opt)

# --- 5b. Sensibilité à la puissance nominale des turbines ---
print("\n--- 5b. ANALYSE PARAMÉTRIQUE : PUISSANCE NOMINALE DES TURBINES ---")
loss_pow, wake_loss_pow, cf_pow, aep_pow = power_of_turbine_analysis(fmodel,  N_opt, power_values, TURBINE_MAP)

# Restauration du modèle FLORIS (turbine de base et layout initial)
fmodel.set(turbine_type=["nrel_5MW"], layout_x=x, layout_y=y)
