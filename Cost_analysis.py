import matplotlib.pyplot as plt
import numpy as np

def plot_fixed_cost_sensivity(spacings_D, N_sp, AEP_sp, lcoe_func, P_turb):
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
    plt.show()