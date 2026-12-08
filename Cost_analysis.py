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

def plot_lcoe_and_aep_vs_N(spacings_D, N_sp, AEP_sp, lcoe_func, P_turb, Cfix=20e6):
    """
    Trace l'évolution du LCOE et de l'AEP en fonction du nombre de turbines N
    pour les paramètres de l'énoncé, en mettant en évidence le LCOE minimal.
    """
    # Tri par nombre de turbines croissant (car spacings_D croissant => N décroissant)
    order = np.argsort(N_sp)
    N_sorted = np.asarray(N_sp)[order]
    AEP_sorted = np.asarray(AEP_sp)[order]
    sp_sorted = np.asarray(spacings_D)[order]

    # Calcul du LCOE (AEP convertie de GWh en MWh via * 1e3)
    LCOE_sorted = lcoe_func(N_sorted * P_turb, AEP_sorted * 1e3, Cfix=Cfix)

    # Identification de l'optimum (LCOE minimal)
    i_opt = np.argmin(LCOE_sorted)
    N_opt = N_sorted[i_opt]
    LCOE_opt = LCOE_sorted[i_opt]
    AEP_opt = AEP_sorted[i_opt]
    sp_opt = sp_sorted[i_opt]

    fig, ax1 = plt.subplots(figsize=(9, 5.5))

    # --- Axe gauche : LCOE ---
    color_lcoe = "tab:blue"
    l1 = ax1.plot(N_sorted, LCOE_sorted, "o-", color=color_lcoe, lw=2, label="LCOE [€/MWh]")
    ax1.set_xlabel("Nombre de turbines N (parcelle 3×3 km)")
    ax1.set_ylabel("LCOE [€/MWh]", color=color_lcoe)
    ax1.tick_params(axis="y", labelcolor=color_lcoe)
    ax1.grid(alpha=0.3)

    # Mise en évidence du LCOE minimum
    l_opt = ax1.plot(N_opt, LCOE_opt, "r*", ms=16, zorder=5,
                     label=f"Optimum : N={N_opt} ({sp_opt:.1f}D), LCOE={LCOE_opt:.2f} €/MWh")
    ax1.axvline(N_opt, color="red", linestyle="--", alpha=0.6)
    ax1.annotate(
        f"LCOE min = {LCOE_opt:.2f} €/MWh\nN = {N_opt} ({sp_opt:.1f} D)\nAEP = {AEP_opt:.1f} GWh",
        xy=(N_opt, LCOE_opt),
        xytext=(N_opt + 5, LCOE_opt + 3),
        arrowprops=dict(arrowstyle="->", color="red", lw=1.5),
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="red", alpha=0.9),
        fontsize=9
    )

    # --- Axe droit : AEP ---
    ax2 = ax1.twinx()
    color_aep = "tab:green"
    l2 = ax2.plot(N_sorted, AEP_sorted, "d--", color=color_aep, lw=2, label="AEP [GWh]")
    ax2.set_ylabel("AEP [GWh]", color=color_aep)
    ax2.tick_params(axis="y", labelcolor=color_aep)

    # Légende combinée pour les deux axes
    lines = l1 + l2 + l_opt
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper left")

    plt.title(f"Évolution du LCOE et de l'AEP en fonction de N (Cfix = {Cfix/1e6:.0f} M€)")
    plt.tight_layout()
    plt.show()