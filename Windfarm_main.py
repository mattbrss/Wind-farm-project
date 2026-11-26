import numpy as np
from floris import FlorisModel
from Windfarm_layout import optimized_layout_rhombus, plot_layout
from Wind_data_V1 import build_floris_wind_rose, get_A_k,U_mean,U_mean_global,plot_weibull, sectors_12, f

z_hub = 90.0
side = 3000.0  # Parcelle de 3x3 km
A_90, k_90 = get_A_k(z_hub)  # Récupération des paramètres interpolés à 90 m
# ---------------------------------------------------------------------
# Création de la WindRose à résolution 5°
wind_rose_5deg, wind_directions, wind_speeds, freq_table = build_floris_wind_rose(sectors_12, f, A_90, k_90, d_theta=5.0)

# =====================================================================
# 5. CONFIGURATION DU PARC ET DU MODÈLE FLORIS
# =====================================================================
# Instanciation du modèle avec le fichier Gauss-Curl Hybrid demandé
fmodel = FlorisModel("gch.yaml") # Assurez-vous du bon chemin
fmodel.set(reference_wind_height=z_hub, wind_data=wind_rose_5deg, turbine_type=["nrel_5MW"])

# Définition de l'agencement (exemple avec 4 turbines en carré)
# Contraintes: Parcelle 3x3 km, distance minimale 4D = 4 * 126m = 504m
R = 126.0 # rotor diameter in meters
d_min = 4*R # minimum distance between turbines

# Création de la grille de positions
x , y , N = optimized_layout_rhombus(d_min, side, fmodel=fmodel) # Fonction pour générer un agencement optimisé dans la parcelle
fmodel.set(layout_x=x,layout_y=y,)

# =====================================================================
# 6. EXÉCUTION DE LA SIMULATION ET CALCUL DE L'AEP
# =====================================================================
fmodel.run()

# Récupération de l'AEP (Annual Energy Production)
# (Attention: la méthode exacte dépend de la version de FLORIS utilisée,
# se référer à 006_get_farm_aep.py comme suggéré dans l'énoncé)
aep_wh = fmodel.get_farm_AEP()
aep_gwh = aep_wh / 1e9


# =====================================================================
# 7. CALCUL DU LCOE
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

# Facteur de récupération du capital (CRF)
CRF = r / (1 - (1 + r)**(-n))

# Calcul du LCOE (€ / MWh)
# On convertit l'AEP de Wh en MWh pour la formule
aep_mwh = aep_wh / 1e6
lcoe = (CRF * (C_fix + c_cap * P_farm) + c_OM * P_farm) / aep_mwh

# =====================================================================
# 8. AFFICHAGE DES RÉSULTATS
# =====================================================================

print(f"--- RÉSULTATS À HAUTEUR DU MOYEU (90 m) ---")
print(f"Vitesse moyenne globale à 90 m : {U_mean_global(A_90, k_90, f):.2f} m/s")
wind_rose_5deg.plot()
plot_weibull(A_90, k_90, f, wind_speeds, freq_table) # Visualisation de la distribution de Weibull

plot_layout(x, y, side, d_min) # Visualisation de l'agencement
print(f"Nombre de turbines : {n_turbines}")
print(f"Production annuelle d'énergie (AEP) : {aep_gwh:.2f} GWh")
print(f"LCOE estimé : {lcoe:.2f} €/MWh")