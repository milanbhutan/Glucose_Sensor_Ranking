
import pandas as pd
from pathlib import Path
import tissue_model.tissue_params as params
import matplotlib.pyplot as plt
import analysis.uncertainty_analysis as uncertain
import tissue_model.exp_data as exp

# ===============================================
# Plotting tissue spectra from 1000 - 1700nm
# ===============================================

fig_mu_a, axes_mu_a = plt.subplots(1, 3, layout = "constrained")
fig_mu_a.get_layout_engine().set(h_pad = 0.1, w_pad = 0.1)
fig_mu_a.suptitle("Absorption Spectra for Three-Layer Tissue Model", fontsize = 18)

for ax in axes_mu_a:
    ax.set_xlabel("Wavelength (nm)", fontsize = 18)
    ax.tick_params(axis = "both", labelsize = 18)
    ax.grid(True, alpha=0.3)


axes_mu_a[0].set_title("Epidermis", fontsize = 18)
axes_mu_a[1].set_title("Dermis", fontsize = 18)
axes_mu_a[2].set_title("Subcutaneous", fontsize = 18)


#Experimental Absorption from this works analytical model
axes_mu_a[0].set_ylabel(r"Absorption $\mu_a$ (mm$^{-1}$)", fontsize = 18)
axes_mu_a[0].plot(
    params.epi_mu_a_sim.loc[exp.wavelength_bound_3:exp.wavelength_bound_4],
    label = "Constituent-Based Model",
    color = "red"
)
# Epidermal absorption variability due to pigmentation
for spectrum in [
    params.epi_mu_a_sim_Jolivot_SPT_II,
    params.epi_mu_a_sim_Jolivot_SPT_III,
    params.epi_mu_a_sim_Jolivot_SPT_IV,
    params.epi_mu_a_sim_Jolivot_SPT_V,
    params.epi_mu_a_sim_Jolivot_SPT_VI
]:
    axes_mu_a[0].plot(
        spectrum.loc[
            exp.wavelength_bound_3:exp.wavelength_bound_4
        ],
        color="red",
        alpha=0.15,
        zorder=1
    )


axes_mu_a[1].plot(
    params.derm_mu_a_sim.loc[exp.wavelength_bound_3:exp.wavelength_bound_4],
    label = "Constituent-Based Model",
    color = "red"
)
# Dermal absorption uncertainty analysis
axes_mu_a[1].plot(
    uncertain.derm_mu_a_sim_df.loc[
        exp.wavelength_bound_3:exp.wavelength_bound_4
    ],
    color="red",
    alpha=0.02,
    zorder=1
)


axes_mu_a[2].plot(
    params.sub_mu_a_sim.loc[exp.wavelength_bound_3:exp.wavelength_bound_4],
    label = "Constituent-Based Model",
    color = "red"
)
# Subcutaneous absorption uncertainty analysis
axes_mu_a[2].plot(
    uncertain.sub_mu_a_sim_df.loc[
        exp.wavelength_bound_3:exp.wavelength_bound_4
    ],
    color="red",
    alpha=0.02,
    zorder=1
)

# Experimental absorption spectra from Iino 2003
axes_mu_a[0].plot(
    exp.Iino_epidermis_mu_a.loc[exp.wavelength_bound_3:exp.wavelength_bound_4],
    label="Iino 2003",
    linestyle="--",
    color="black"
)

axes_mu_a[1].plot(
    exp.Iino_dermis_mu_a.loc[exp.wavelength_bound_3:exp.wavelength_bound_4],
    label="Iino 2003",
    linestyle="--",
    color="black"
)

axes_mu_a[2].plot(
    exp.Iino_subcutaneous_mu_a.loc[exp.wavelength_bound_3:exp.wavelength_bound_4],
    label="Iino 2003",
    linestyle="--",
    color="black"
)

axes_mu_a[0].legend(fontsize = 14)


fig_mu_s, axes_mu_s = plt.subplots(1, 3, layout = "constrained")
fig_mu_s.get_layout_engine().set(h_pad = 0.1, w_pad = 0.1)
fig_mu_s.suptitle("Reduced Scattering Spectra for Three-Layer Tissue Model", fontsize = 18)

for ax in axes_mu_s:
    ax.set_xlabel("Wavelength (nm)", fontsize = 18)
    ax.tick_params(axis = "both", labelsize = 18)
    ax.grid(True, alpha=0.3)

axes_mu_s[0].set_title("Epidermis", fontsize = 18)
axes_mu_s[1].set_title("Dermis", fontsize = 18)
axes_mu_s[2].set_title("Subcutaneous", fontsize = 18)

#Experimental Scattering from Salomatina 2006, extrapolated between 1585 - 1700nm
axes_mu_s[0].set_ylabel(r"Reduced Scattering $\mu_s'$ (mm$^{-1}$)", fontsize = 18)
axes_mu_s[0].plot(exp.Salomatina_epidermis_mu_red_s.loc[exp.wavelength_bound_3:exp.wavelength_bound_4],
                  label = "Salomatina 2006",
                  linestyle = "--",
                  color = "black")

axes_mu_s[1].plot(exp.Salomatina_dermis_mu_red_s.loc[exp.wavelength_bound_3:exp.wavelength_bound_4],
                  label = "Salomatina 2006",
                  linestyle = "--",
                  color = "black")

axes_mu_s[2].plot(exp.Salomatina_subcutaneous_mu_red_s.loc[exp.wavelength_bound_3:exp.wavelength_bound_4],
                  label = "Salomatina 2006",
                  linestyle = "--",
                  color = "black")

axes_mu_s[0].legend(fontsize = 10)
axes_mu_s[1].legend(fontsize = 10)
axes_mu_s[2].legend(fontsize = 10)

plt.show()