import numpy as np
from scipy.special import gamma
from scipy.interpolate import interp1d
from floris import WindRose
import matplotlib.pyplot as plt

# =====================================================================
# 1. DONNÉES BRUTES EXTRAITES DU GWA (.lib) - RIGA (z0 = 0.03m) - 55.811592° N, 24.083576° E
# Secteurs : 0°, 30°, 60°, 90°, 120°, 150°, 180°, 210°, 240°, 270°, 300°, 330°
# =====================================================================
sectors_12 = np.arange(0, 360, 30) # directions des 12 secteurs (en degrés)

# Fréquences d'occurrence (identiques à 50m et 100m dans le modèle WAsP)
f = np.array([0.0561, 0.0514, 0.0495, 0.0572, 0.0751, 0.0929, 0.1116, 0.1202, 0.1436, 0.0992, 0.0676, 0.0757])

# Hauteur z = 50m
A_50 = np.array([6.12, 5.88, 5.95, 6.47, 7.27, 8.21, 8.65, 8.35, 8.35, 7.70, 7.37, 7.56])
k_50 = np.array([2.410, 2.865, 3.041, 3.174, 3.465, 2.942, 3.413, 3.395, 3.012, 3.023, 2.817, 1.983])

# Hauteur z = 100m
A_100 = np.array([7.16, 7.00, 7.19, 7.80, 8.66, 9.54, 10.05, 9.76, 9.77, 9.09, 8.66, 8.60])
k_100 = np.array([2.321, 2.760, 2.974, 3.123, 3.439, 3.003, 3.536, 3.541, 3.116, 3.080, 2.832, 2.021])
# =====================================================================
# 2. INTERPOLATION VERTICALE À LA HAUTEUR DU MOYEU (z = 90 m)
# =====================================================================



def get_A_k(z_hub):
    # Interpolation linéaire pour k et f
    w = (z_hub - 50.0) / (100.0 - 50.0) # poids = 0.8
    A_90 = A_50 + w * (A_100 - A_50)
    k_90 = k_50 + w * (k_100 - k_50)
    return A_90, k_90

def U_mean(A, k):
    """
    Calcule la vitesse moyenne du vent à partir des paramètres de Weibull A et k.

    Parameters:
    A (float or ndarray): Paramètre d'échelle de Weibull.
    k (float or ndarray): Paramètre de forme de Weibull.

    Returns:
    U_mean (float or ndarray): Vitesse moyenne du vent.
    """
    return A * gamma(1.0 + 1.0 / k)

def U_mean_global(A, k, f):
    """
    Calcule la vitesse moyenne globale du vent à partir des paramètres de Weibull A et k pour chaque secteur,
    pondérée par les fréquences d'occurrence f.

    Parameters:
    A (ndarray): Paramètres d'échelle de Weibull pour chaque secteur.
    k (ndarray): Paramètres de forme de Weibull pour chaque secteur.
    f (ndarray): Fréquences d'occurrence pour chaque secteur.

    Returns:
    U_mean_global (float): Vitesse moyenne globale du vent.
    """
    mean_U_sector = U_mean(A, k) # Espérance de la distribution de Weibull pour chaque secteur
    mean_U_global = np.sum(f * mean_U_sector)
    return mean_U_global

# =====================================================================
# 3. CONSTRUCTION DE LA WINDROSE FLORIS (AVEC INTERPOLATION ANGULAIRE)
# =====================================================================

def build_floris_wind_rose(dirs_12, f_12, A_12, k_12, d_theta=5.0, d_ws=1.0, ti=0.06):
    """
    Construit un objet WindRose FLORIS à partir des 12 secteurs Weibull
    en interpolant périodiquement à une résolution angulaire d_theta.
    Nécéssaire pour la simulation FLORIS qui requiert une wind rose complète (0-360°) avec des bins de vitesses.

    dirs_12 = np.array des directions (en degrés) pour les 12 secteurs
    f_12 = np.array des fréquences d'occurrence pour les 12 secteurs
    A_12 = np.array des paramètres d'échelle pour les 12 secteurs
    k_12 = np.array des paramètres de forme pour les 12 secteurs
    d_theta = résolution angulaire pour l'interpolation (en degrés)
    d_ws = largeur des bins de vitesses (en m/s)
    ti = intensité de turbulence (fixée à 6% dans l'énoncé)
    """
    # Extension périodique (ajout de 360° = 0°) pour l'interpolation.
    dirs_ext = np.append(dirs_12, 360.0)
    f_ext = np.append(f_12, f_12[0])
    A_ext = np.append(A_12, A_12[0])
    k_ext = np.append(k_12, k_12[0])

    # Nouvelles grilles de directions et de vitesses
    wind_directions = np.arange(0.0, 360.0, d_theta)
    wind_speeds = np.arange(1.0, 26.0, d_ws) # de 1 à 25 m/s

    # Interpolation périodique (cubic ou linear)
    # interp1d : https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.interp1d.html
    f_interp = interp1d(dirs_ext, f_ext, kind='linear')(wind_directions)
    A_interp = interp1d(dirs_ext, A_ext, kind='cubic')(wind_directions)
    k_interp = interp1d(dirs_ext, k_ext, kind='cubic')(wind_directions)

    # Renormalisation des fréquences directionnelles
    f_interp = f_interp / np.sum(f_interp)

    # Calcul de la table de fréquences 2D (n_directions x n_speeds) via la CDF de Weibull
    freq_table = np.zeros((len(wind_directions), len(wind_speeds))) #

    for i in range(len(wind_directions)):
        u_low = np.maximum(0.0, wind_speeds - d_ws / 2.0)
        u_high = wind_speeds + d_ws / 2.0

        # Probabilité dans chaque bin de vitesse [u_low, u_high]
        prob_ws = np.exp(-(u_low / A_interp[i]) ** k_interp[i]) - np.exp(-(u_high / A_interp[i]) ** k_interp[i]) # Weibull CDF
        prob_ws = prob_ws / np.sum(prob_ws) # Normalisation sur la plage de vitesses

        freq_table[i, :] = f_interp[i] * prob_ws # Chaque ligne correspond à la distribution de vitesses pour une direction donnée, pondérée par la fréquence directionnelle.

    # Matrice d'intensité de turbulence (fixée à 6% selon l'énoncé)
    ti_table = np.full_like(freq_table, ti)

    wind_rose = WindRose(
        wind_directions=wind_directions,
        wind_speeds=wind_speeds,
        freq_table=freq_table,
        ti_table=ti_table
    )
    return wind_rose, wind_directions, wind_speeds, freq_table

def plot_weibull(A_90, k_90, f, ws, freq_2d):
    fig = plt.figure(figsize=(8, 6))

    ax = fig.add_subplot(111)
    dom_idx = np.argmax(f)
    u_fine = np.linspace(0.1, 25, 200)
    pdf_dom = (k_90[dom_idx] / A_90[dom_idx]) * (u_fine / A_90[dom_idx])**(k_90[dom_idx] - 1) * np.exp(-(u_fine / A_90[dom_idx])**k_90[dom_idx])

    ax.bar(ws, np.sum(freq_2d, axis=0), width=0.8, alpha=0.6, color='steelblue', label="Distribution globale (tous secteurs)")
    ax.plot(u_fine, pdf_dom, 'r-', lw=2, label=f"Weibull secteur dominant ({sectors_12[dom_idx]}°: A={A_90[dom_idx]:.1f}, k={k_90[dom_idx]:.2f})")
    ax.axvline(U_mean_global(A_90, k_90, f), color='k', linestyle='--', label=f"Vitesse moyenne = {U_mean_global(A_90, k_90, f):.2f} m/s")
    ax.set_xlabel("Vitesse du vent U [m/s]")
    ax.set_ylabel("Probabilité / Fréquence [-]")
    ax.set_title("Distribution des vitesses de vent à 90 m")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()