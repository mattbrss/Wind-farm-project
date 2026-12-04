import numpy as np
import matplotlib.pyplot as plt
from Wake_analysis import aep_par_turbine

ti_values = [0.04, 0.06, 0.08, 0.10, 0.12]
power_values = [10,15]  

def intensity_turbulence_analysis(fmodel, wind_rose, ti_values, P_farm, N):
    """
    Analyse de la production d'énergie annuelle (AEP) en fonction de l'intensité de turbulence (TI).

    Parameters:
    fmodel (FlorisModel): Instance du modèle FLORIS.
    wind_rose (WindRose): Instance de la rose des vents.
    ti_values (list): Liste des valeurs d'intensité de turbulence à tester.
    P_farm (float): Puissance du parc éolien.
    N (int): Nombre de turbines.

    Returns:
    tuple: Les pertes de chaque turbine, les pertes de sillage du parc et le facteur de charge pour chaque valeur de TI.
    """

    loss_per_turb_ti = np.zeros((len(ti_values), N))
    wake_loss_farm_ti = np.zeros(len(ti_values))
    cap_factor_ti = np.zeros(len(ti_values))
    aep_results = []

    for ti in ti_values:
        # Crée une matrice de même dimension que freq_table remplie avec la valeur de TI
        ti_table = np.full_like(wind_rose.freq_table, ti)
        
        # Met à jour la rose des vents et le modèle FLORIS
        wind_rose.turbulence_intensities = ti_table
        fmodel.set(wind_data=wind_rose)
        
        # Lance la simulation et récupère l'AEP (en Wh -> diviser par 1e9 pour GWh)
        fmodel.run()
        aep = fmodel.get_farm_AEP() / 1e9
        aep_results.append(aep)

        aep_w, aep_f = aep_par_turbine(N, fmodel)
        loss_turb = 1.0 - aep_w / aep_f                           # perte de chaque turbine
        loss_per_turb_ti.append(loss_turb)
        wake_loss_farm = 1.0 - aep_w.sum() / aep_f.sum()          # perte globale du parc
        wake_loss_farm_ti.append(wake_loss_farm)
        cap_factor = (aep_w.sum() / 1e6) / (P_farm * 8760.0)      # facteur de charge
        cap_factor_ti.append(cap_factor)


        print(f"TI = {ti*100:.0f}% -> AEP = {aep:.2f} GWh")
        print(f"  Pertes de sillage du parc : {wake_loss_farm*100:.1f} % | Facteur de charge : {cap_factor*100:.1f} %") 


    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.plot(ti_values, wake_loss_farm_ti * 100, "o-")
    plt.xlabel("Intensité de turbulence [%]")
    plt.ylabel("Pertes de sillage [%]")
    plt.title("Pertes de sillage vs TI")
    plt.grid(alpha=0.3)
    plt.subplot(1, 3, 2)
    plt.plot(ti_values, cap_factor_ti * 100, "o-")
    plt.xlabel("Intensité de turbulence [%]")
    plt.ylabel("Facteur de charge [%]")
    plt.title("Facteur de charge vs TI")
    plt.grid(alpha=0.3)
    plt.subplot(1, 3, 3)
    plt.plot(ti_values, aep_results, "o-")
    plt.xlabel("Intensité de turbulence [%]")
    plt.ylabel("AEP [GWh]")
    plt.title("AEP vs TI")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    return loss_per_turb_ti, wake_loss_farm_ti, cap_factor_ti, aep_results




def power_of_turbine_analysis(fmodel, wind_rose, P_farm, N, power_values):
    """
    Analyse de la production d'énergie annuelle (AEP) en fonction de la puissance nominale des turbines.

    Parameters:
    fmodel (FlorisModel): Instance du modèle FLORIS.
    wind_rose (WindRose): Instance de la rose des vents.
    P_farm (float): Puissance du parc éolien.
    N (int): Nombre de turbines.

    Returns:
    tuple: Les pertes de chaque turbine, les pertes de sillage du parc et le facteur de charge pour chaque puissance nominale.
    """

    
    loss_per_turb_power = np.zeros((len(power_values), N))
    wake_loss_farm_power = np.zeros(len(power_values))
    cap_factor_power = np.zeros(len(power_values))
    aep_results_power = []

    for power in power_values:
        # Met à jour le modèle FLORIS avec la nouvelle puissance nominale
        fmodel.set(turbine_type=[f"nrel_{int(power)}MW"])
        
        # Lance la simulation et récupère l'AEP (en Wh -> diviser par 1e9 pour GWh)
        fmodel.run()
        aep = fmodel.get_farm_AEP() / 1e9
        aep_results_power.append(aep)

        aep_w, aep_f = aep_par_turbine(N)
        loss_turb = 1.0 - aep_w / aep_f                           # perte de chaque turbine
        loss_per_turb_power.append(loss_turb)
        wake_loss_farm = 1.0 - aep_w.sum() / aep_f.sum()          # perte globale du parc
        wake_loss_farm_power.append(wake_loss_farm)
        cap_factor = (aep_w.sum() / 1e6) / (P_farm * 8760.0)      # facteur de charge
        cap_factor_power.append(cap_factor)


        print(f"Puissance nominale = {power:.1f} MW -> AEP = {aep:.2f} GWh")
        print(f"  Pertes de sillage du parc : {wake_loss_farm*100:.1f} % | Facteur de charge : {cap_factor*100:.1f} %")
    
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

























