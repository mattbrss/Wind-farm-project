"""
Wind_data.py : données de vent du site (Global Wind Atlas) -> WindRose FLORIS

Deux façons d'obtenir (fréquences f, Weibull A et k par secteur, à plusieurs hauteurs) :
  OPTION A (par défaut) : lecture du fichier .lib exporté depuis GWA (propre, reproductible)
  OPTION B              : valeurs recopiées à la main depuis le site GWA (bloc commenté plus bas)
Les deux remplissent les MÊMES variables (sectors_12, f, HEIGHTS, A_TAB, K_TAB)
"""
from pathlib import Path

import numpy as np
from scipy.special import gamma
from floris import WindRose
import matplotlib.pyplot as plt

# =====================================================================
# PARAMÈTRES
# =====================================================================
LIB_FILE = Path(__file__).parent / "gwc_point_1.lib"   # fichier exporté depuis GWA

# Rugosité z0 [m] de la classe du .lib à utiliser. ATTENTION : cela change fortement la ressource
# (vitesse moyenne à 100 m pour ce .lib : z0=0 -> 8.27 m/s ; 0.03 -> 7.58 ; 0.1 -> 7.09 ;
#  0.4 -> 6.40 ; 3.0 -> 4.99 m/s). Le site GWA (windSpeed.csv) donne ~7.2 m/s à 100 m, donc
# la classe 0.1 m (terrain ouvert, quelques obstacles) est la plus cohérente. z0 = 0 correspond à la mer.
Z0_TARGET = 0.1

# Calage optionnel de l'échelle A pour retrouver une vitesse moyenne connue du site :
# None = pas de calage ; sinon (vitesse moyenne [m/s], hauteur [m]), ex. (7.23, 100.0)
SPEED_CALIBRATION = None
# SPEED_CALIBRATION = (7.23, 100.0)


# =====================================================================
# OPTION A : lecture du fichier .lib de GWA
# =====================================================================
def read_gwa_lib(filepath, target_z0):
    """
    Lit un fichier GWC (.lib) de Global Wind Atlas.
    Format : ligne 2 = 'n_z0 n_h n_secteurs' ; ligne 3 = rugosités ; ligne 4 = hauteurs ;
    puis, pour chaque rugosité : 1 ligne de fréquences (%) puis, pour chaque hauteur, 1 ligne A [m/s] et 1 ligne k.

    Returns: secteurs [°], fréquences (somme = 1), hauteurs [m], A (n_h x n_sec), k (n_h x n_sec), z0 utilisé.
    """
    with open(filepath, "r", encoding="utf-8", errors="ignore") as fh:
        lines = [ln.strip() for ln in fh if ln.strip()]

    n_z0, n_h, n_sec = map(int, lines[1].split()[:3])   # nombre de rugosités, hauteurs, secteurs
    z0_list = np.array(lines[2].split(), dtype=float)   # liste des rugosités
    h_list = np.array(lines[3].split(), dtype=float)    # liste des hauteurs

    iz = int(np.argmin(np.abs(z0_list - target_z0)))          # classe de rugosité la plus proche
    start = 4 + iz * (1 + 2 * n_h)

    freqs = np.array(lines[start].split(), dtype=float)
    freqs = freqs / freqs.sum()                               # % -> fraction, somme = 1
    A = np.array([lines[start + 1 + 2 * ih].split() for ih in range(n_h)], dtype=float)
    k = np.array([lines[start + 2 + 2 * ih].split() for ih in range(n_h)], dtype=float)
    sectors = np.arange(0, 360, 360 / n_sec)
    return sectors, freqs, h_list, A, k, float(z0_list[iz])


sectors_12, f, HEIGHTS, A_TAB, K_TAB, Z0_USED = read_gwa_lib(LIB_FILE, Z0_TARGET)


# =====================================================================
# OPTION B : valeurs recopiées à la main depuis le site GWA (Riga)
# Pour l'utiliser : décommenter ce bloc ET commenter la ligne "read_gwa_lib" ci-dessus.
# =====================================================================
# Z0_USED = 0.03
# sectors_12 = np.arange(0, 360, 30)      # directions des 12 secteurs [°]
# f = np.array([0.0561, 0.0514, 0.0495, 0.0572, 0.0751, 0.0929, 0.1116, 0.1202, 0.1436, 0.0992, 0.0676, 0.0757])
# f = f / f.sum()
# HEIGHTS = np.array([50.0, 100.0])       # hauteurs des données [m]
# A_TAB = np.array([[6.12, 5.88, 5.95, 6.47, 7.27, 8.21, 8.65, 8.35, 8.35, 7.70, 7.37, 7.56],       # A à 50 m
#                   [7.16, 7.00, 7.19, 7.80, 8.66, 9.54, 10.05, 9.76, 9.77, 9.09, 8.66, 8.60]])     # A à 100 m
# K_TAB = np.array([[2.410, 2.865, 3.041, 3.174, 3.465, 2.942, 3.413, 3.395, 3.012, 3.023, 2.817, 1.983],   # k à 50 m
#                   [2.321, 2.760, 2.974, 3.123, 3.439, 3.003, 3.536, 3.541, 3.116, 3.080, 2.832, 2.021]])  # k à 100 m


# =====================================================================
# HAUTEUR : passage à la hauteur de moyeu
# =====================================================================
def _A_k_raw(z_hub):
    """A et k à la hauteur z_hub, entre les deux hauteurs encadrantes du tableau (sans calage)."""
    h = HEIGHTS
    if z_hub < h[0] or z_hub > h[-1]:
        raise ValueError(f"z_hub={z_hub} m hors de l'intervalle des données ({h[0]}-{h[-1]} m)")
    i1 = int(np.searchsorted(h, z_hub))
    if h[i1] == z_hub:                                        # hauteur présente telle quelle
        return A_TAB[i1].copy(), K_TAB[i1].copy()
    i0 = i1 - 1
    alpha = np.log(A_TAB[i1] / A_TAB[i0]) / np.log(h[i1] / h[i0])     # exposant de cisaillement par secteur
    A = A_TAB[i0] * (z_hub / h[i0]) ** alpha                          # loi de puissance
    w = (z_hub - h[i0]) / (h[i1] - h[i0])
    k = K_TAB[i0] + w * (K_TAB[i1] - K_TAB[i0])                       # k : interpolation linéaire
    return A, k


def U_mean(A, k):
    """Vitesse moyenne [m/s] d'une Weibull (A [m/s], k [-]) : A * Gamma(1 + 1/k)."""
    return A * gamma(1.0 + 1.0 / k)


def U_mean_global(A, k, f):
    """Vitesse moyenne globale [m/s] : moyenne des vitesses de secteur pondérée par les fréquences f."""
    return np.sum(f * U_mean(A, k))


# facteur de calage de A (1 si SPEED_CALIBRATION est None)
if SPEED_CALIBRATION is None:
    _CALIB = 1.0
else:
    _u_target, _h_ref = SPEED_CALIBRATION
    _CALIB = _u_target / U_mean_global(*_A_k_raw(_h_ref), f)


def get_A_k(z_hub):
    """Paramètres de Weibull A [m/s] et k [-] des 12 secteurs à la hauteur z_hub [m]."""
    A, k = _A_k_raw(z_hub)
    return A * _CALIB, k


# =====================================================================
# CONSTRUCTION DE LA WINDROSE FLORIS (avec interpolation angulaire périodique)
# =====================================================================
def build_floris_wind_rose(dirs_12, f_12, A_12, k_12, d_theta=5.0, d_ws=1.0, ti=0.06, ws_max=30.0):
    """
    Construit une WindRose FLORIS à partir des 12 secteurs Weibull, à la résolution angulaire d_theta.

    dirs_12 : directions des secteurs [°] ; f_12 : fréquences (somme = 1) ;
    A_12, k_12 : paramètres de Weibull par secteur ; d_theta : pas angulaire [°] ;
    d_ws : pas de vitesse [m/s] ; ti : intensité de turbulence [-] ; ws_max : vitesse max de la table [m/s].

    Vitesses de la table : d_ws, 2*d_ws, ... ws_max. La 1re classe regroupe [0, 1.5*d_ws] (calme compris)
    et la dernière [ws_max - d_ws/2, +inf[ : AUCUNE renormalisation, la somme vaut 1 par construction
    (les vents < 3 m/s et > 25 m/s restent dans la table, avec une puissance nulle).
    Returns: wind_rose, wind_directions, wind_speeds, freq_table (n_directions x n_vitesses)
    """
    wind_directions = np.arange(0.0, 360.0, d_theta)
    wind_speeds = np.arange(d_ws, ws_max + d_ws / 2, d_ws)

    # interpolation périodique (359° -> 0°) puis renormalisation de la fréquence directionnelle
    f_interp = np.interp(wind_directions, dirs_12, f_12, period=360.0)
    A_interp = np.interp(wind_directions, dirs_12, A_12, period=360.0)
    k_interp = np.interp(wind_directions, dirs_12, k_12, period=360.0)
    f_interp = f_interp / f_interp.sum()

    # probabilité Weibull de chaque classe de vitesse, via la fonction de répartition (CDF)
    edges = np.concatenate(([0.0], wind_speeds[:-1] + d_ws / 2.0, [np.inf]))
    cdf = 1.0 - np.exp(-(edges[None, :] / A_interp[:, None]) ** k_interp[:, None])
    prob_ws = np.diff(cdf, axis=1)                            # chaque ligne somme à 1

    freq_table = f_interp[:, None] * prob_ws                  # (directions x vitesses), somme = 1

    wind_rose = WindRose(
        wind_directions=wind_directions,
        wind_speeds=wind_speeds,
        freq_table=freq_table,
        ti_table=ti,
    )
    return wind_rose, wind_directions, wind_speeds, freq_table


# =====================================================================
# VISUALISATION
# =====================================================================
def plot_weibull(A_90, k_90, f, ws, freq_2d):
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111)
    dom_idx = np.argmax(f)
    u_fine = np.linspace(0.1, 25, 200)
    pdf_dom = (k_90[dom_idx] / A_90[dom_idx]) * (u_fine / A_90[dom_idx]) ** (k_90[dom_idx] - 1) \
        * np.exp(-(u_fine / A_90[dom_idx]) ** k_90[dom_idx])
    u_glob = U_mean_global(A_90, k_90, f)

    ax.bar(ws, np.sum(freq_2d, axis=0), width=0.8, alpha=0.6, color="steelblue",
           label="Distribution globale (tous secteurs)")
    ax.plot(u_fine, pdf_dom, "r-", lw=2,
            label=f"Weibull secteur dominant ({sectors_12[dom_idx]:.0f}°: A={A_90[dom_idx]:.1f}, k={k_90[dom_idx]:.2f})")
    ax.axvline(u_glob, color="k", linestyle="--", label=f"Vitesse moyenne = {u_glob:.2f} m/s")
    ax.set_xlabel("Vitesse du vent U [m/s]")
    ax.set_ylabel("Probabilité / Fréquence [-]")
    ax.set_title("Distribution des vitesses de vent à 90 m")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


# =====================================================================
# Test rapide : python Wind_data.py
# =====================================================================
if __name__ == "__main__":
    print(f"Source : {LIB_FILE.name} | classe de rugosité utilisée : z0 = {Z0_USED} m")
    for h in (50.0, 90.0, 100.0):
        A, k = get_A_k(h)
        print(f"U moyenne à {h:5.1f} m : {U_mean_global(A, k, f):.2f} m/s")
    A90, k90 = get_A_k(90.0)
    wr, wd, ws, tab = build_floris_wind_rose(sectors_12, f, A90, k90, d_theta=5.0)
    print(f"Table de fréquences {tab.shape}, somme = {tab.sum():.6f}")
