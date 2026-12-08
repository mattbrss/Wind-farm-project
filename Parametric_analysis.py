import numpy as np
import matplotlib.pyplot as plt
from Wake_analysis import aep_par_turbine
from floris import WindRose


def intensity_turbulence_analysis(fmodel, wind_rose, ti_values, P_farm, N):
    """
    Analyse de la production d'énergie annuelle (AEP) en fonction de l'intensité de turbulence (TI).
    """
    loss_per_turb_ti = np.zeros((len(ti_values), N))
    wake_loss_farm_ti = np.zeros(len(ti_values))
    cap_factor_ti = np.zeros(len(ti_values))
    aep_results = np.zeros(len(ti_values))

    for idx, ti in enumerate(ti_values):
        # Crée une nouvelle WindRose avec la TI souhaitée (sans écraser l'originale)
        wr_ti = WindRose(
            wind_directions=wind_rose.wind_directions,
            wind_speeds=wind_rose.wind_speeds,
            freq_table=wind_rose.freq_table,
            ti_table=ti
        )

        # Met à jour le modèle FLORIS
        fmodel.set(wind_data=wr_ti)

        # Lance la simulation et récupère l'AEP (en Wh -> diviser par 1e9 pour GWh)
        fmodel.run()
        aep = fmodel.get_farm_AEP() / 1e9
        aep_results[idx] = aep

        aep_w, aep_f = aep_par_turbine(N, fmodel)
        loss_per_turb_ti[idx] = 1.0 - aep_w / aep_f
        wake_loss_farm_ti[idx] = 1.0 - aep_w.sum() / aep_f.sum()
        cap_factor_ti[idx] = (aep_w.sum() / 1e6) / (P_farm * 8760.0)

        print(f"TI = {ti*100:.0f}% -> AEP = {aep:.2f} GWh")
        print(f"  Pertes de sillage du parc : {wake_loss_farm_ti[idx]*100:.1f} % | Facteur de charge : {cap_factor_ti[idx]*100:.1f} %")

    ti_pct = np.array(ti_values) * 100

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.plot(ti_pct, wake_loss_farm_ti * 100, "o-")
    plt.xlabel("Intensité de turbulence [%]")
    plt.ylabel("Pertes de sillage [%]")
    plt.title("Pertes de sillage vs TI")
    plt.grid(alpha=0.3)

    plt.subplot(1, 3, 2)
    plt.plot(ti_pct, cap_factor_ti * 100, "o-")
    plt.xlabel("Intensité de turbulence [%]")
    plt.ylabel("Facteur de charge [%]")
    plt.title("Facteur de charge vs TI")
    plt.grid(alpha=0.3)

    plt.subplot(1, 3, 3)
    plt.plot(ti_pct, aep_results, "o-")
    plt.xlabel("Intensité de turbulence [%]")
    plt.ylabel("AEP [GWh]")
    plt.title("AEP vs TI")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    return loss_per_turb_ti, wake_loss_farm_ti, cap_factor_ti, aep_results

def power_of_turbine_analysis(fmodel, N, power_values, TURBINE_MAP):
    """
    Analyse de la production d'énergie annuelle (AEP) en fonction de la puissance nominale des turbines.
    """
    loss_per_turb_power = np.zeros((len(power_values), N))
    wake_loss_farm_power = np.zeros(len(power_values))
    cap_factor_power = np.zeros(len(power_values))
    aep_results_power = np.zeros(len(power_values))

    for idx, power in enumerate(power_values):
        # Met à jour le modèle FLORIS avec la nouvelle puissance nominale
        fmodel.set(turbine_type=[TURBINE_MAP[int(power)]])

        # Lance la simulation et récupère l'AEP (en Wh -> diviser par 1e9 pour GWh)
        fmodel.run()
        aep = fmodel.get_farm_AEP() / 1e9
        aep_results_power[idx] = aep

        aep_w, aep_f = aep_par_turbine(N, fmodel)
        P_farm_current = N * power
        loss_per_turb_power[idx] = 1.0 - aep_w / aep_f
        wake_loss_farm_power[idx] = 1.0 - aep_w.sum() / aep_f.sum()
        cap_factor_power[idx] = (aep_w.sum() / 1e6) / (P_farm_current * 8760.0)

        print(f"Puissance nominale = {power:.1f} MW -> AEP = {aep:.2f} GWh")
        print(f"  Pertes de sillage du parc : {wake_loss_farm_power[idx]*100:.1f} % | Facteur de charge : {cap_factor_power[idx]*100:.1f} %")

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.plot(power_values, wake_loss_farm_power * 100, "o-")
    plt.xlabel("Puissance nominale [MW]")
    plt.ylabel("Pertes de sillage [%]")
    plt.title("Pertes de sillage vs puissance nominale")
    plt.grid(alpha=0.3)

    plt.subplot(1, 3, 2)
    plt.plot(power_values, cap_factor_power * 100, "o-")
    plt.xlabel("Puissance nominale [MW]")
    plt.ylabel("Facteur de charge [%]")
    plt.title("Facteur de charge vs puissance nominale")
    plt.grid(alpha=0.3)

    plt.subplot(1, 3, 3)
    plt.plot(power_values, aep_results_power, "o-")
    plt.xlabel("Puissance nominale [MW]")
    plt.ylabel("AEP [GWh]")
    plt.title("AEP vs puissance nominale")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    return loss_per_turb_power, wake_loss_farm_power, cap_factor_power, aep_results_power