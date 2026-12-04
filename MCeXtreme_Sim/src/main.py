import pandas as pd
import matplotlib.pyplot as plt
import tissue_model.layer_calc as calc
import tissue_model.tissue_params as params
import numpy as np
from paths import MCX_DIR
from paths import sim_results_DIR

## ======== HARDWARE VALUES ========
P_LED = 5e-3                                    # W
I_dark = 50e-9                                  # A
R = 10000                                       # ohms
T = 298.15            
bandwidth = 10                                  # Hz
k_fluc = [0, 1e-6, 1e-5, 1e-4, 1e-3]      # 0% to 0.1% LED Fluctuation assumption
responsivity =  (pd.read_csv(MCX_DIR / "Photodiodes" / "G10899-02K_responsivity.csv")
                  .set_index("wavelength_nm")
                  )     # A/W
q = 1.602176634e-19                             # Coloumb charge
kB = 1.380649e-23                               # Boltzmann constant


## ======== SIMULATION METRICS ======== 

mean_path_epi_df = pd.read_csv(MCX_DIR / sim_results_DIR / "mean_metrics"/ "Metric_Mean_mean_path_epi.csv", index_col = "Wavelength (nm)")
mean_path_derm_df = pd.read_csv(MCX_DIR / sim_results_DIR / "mean_metrics"/ "Metric_Mean_mean_path_derm.csv", index_col = "Wavelength (nm)")
mean_path_sub_df = pd.read_csv(MCX_DIR / sim_results_DIR / "mean_metrics"/ "Metric_Mean_mean_path_sub.csv", index_col = "Wavelength (nm)")

derm_dA_dmu_s = pd.read_csv(MCX_DIR / sim_results_DIR / "mean_metrics"/ "Metric_Mean_derm_dA_dmu_s.csv", index_col = "Wavelength (nm)")

dA_dmu_a_df = pd.read_csv(MCX_DIR / sim_results_DIR / "mean_metrics"/ "Metric_Mean_dA_dmu_a.csv", index_col = "Wavelength (nm)")
dA_dmu_s_df = pd.read_csv(MCX_DIR / sim_results_DIR / "mean_metrics"/ "Metric_Mean_dA_dmu_s.csv", index_col = "Wavelength (nm)")
dA_dCg_mu_a_df = pd.read_csv(MCX_DIR / sim_results_DIR / "mean_metrics"/ "Metric_Mean_dA_dCg_mu_a.csv", index_col = "Wavelength (nm)")
dA_dCg_mu_s_df = pd.read_csv(MCX_DIR / sim_results_DIR / "mean_metrics"/ "Metric_Mean_dA_dCg_mu_s.csv", index_col = "Wavelength (nm)")
dA_dCg_df = pd.read_csv(MCX_DIR / sim_results_DIR / "mean_metrics"/ "Metric_Mean_dA_dCg_total.csv", index_col = "Wavelength (nm)")
beta_derm_df = 100 * pd.read_csv(MCX_DIR / sim_results_DIR / "mean_metrics"/ "Metric_Mean_beta_derm.csv", index_col = "Wavelength (nm)")
power_dB_df = pd.read_csv(MCX_DIR / sim_results_DIR / "mean_metrics"/ "Metric_Mean_power_dB.csv", index_col = "Wavelength (nm)")

## ======= WATER INTEFERENCE ========
dW = 0.05
epi_dmu_a_dW = (
    - params.epi_mu_a_sim 
    + calc.layer(
        params.epi_Jacques["blood"], 
        params.epi_Jacques["oxygen_saturation"], 
        params.epi_Jacques["water"] + dW, 
        params.epi_Jacques["fat"], 
        params.epi_Jacques["melanosome"],
        params.baseline_epi,
        "epidermis"
    ).mu_a) / dW

derm_dmu_a_dW = (
    - params.derm_mu_a_sim 
    + calc.layer(
        params.derm_Jacques["blood"], 
        params.derm_Jacques["oxygen_saturation"], 
        params.derm_Jacques["water"] + dW, 
        params.derm_Jacques["fat"], 
        params.derm_Jacques["melanosome"],
        params.baseline_derm,
        "dermis"
    ).mu_a) / dW

sub_dmu_a_dW = (
    - params.sub_mu_a_sim 
    + calc.layer(
        params.sub_Ganesan["blood"], 
        params.sub_Ganesan["oxygen_saturation"], 
        params.sub_Ganesan["water"] + dW, 
        params.sub_Ganesan["fat"], 
        params.sub_Ganesan["melanosome"],
        0, # No baseline applied by Lapitan 2024
        "subcutaneous"
    ).mu_a) / dW

# chain rule: dA/dW = dA/dmu_a * dmu_a/dW
epi_dmu_a_dW = epi_dmu_a_dW.reindex(
    mean_path_epi_df.index
)

derm_dmu_a_dW = derm_dmu_a_dW.reindex(
    mean_path_derm_df.index
)

sub_dmu_a_dW = sub_dmu_a_dW.reindex(
    mean_path_sub_df.index
)

epi_dA_dW = mean_path_epi_df.mul(
    epi_dmu_a_dW,
    axis = 0)
derm_dA_dW = mean_path_derm_df.mul(
    derm_dmu_a_dW,
    axis = 0)
sub_dA_dW = mean_path_sub_df.mul(
    sub_dmu_a_dW,
    axis = 0)

dA_dW_df = epi_dA_dW + derm_dA_dW + sub_dA_dW

## ======= BLOOD INTERFERENCE ========
# Calculate Blood Interference per layer, following Ge 2025
# 50% increase in blood volume so multiply original blood fraction by 1.5
B_multiplier = 1.50

derm_dmu_a_dB = (
    - params.derm_mu_a_sim 
    + calc.layer(
        params.derm_Jacques["blood"] * B_multiplier, 
        params.derm_Jacques["oxygen_saturation"], 
        params.derm_Jacques["water"], 
        params.derm_Jacques["fat"], 
        params.derm_Jacques["melanosome"],
        params.baseline_derm,
        "dermis"
    ).mu_a) / (0.5 * params.derm_Jacques["blood"])


# From Ge 2025: dmu_s/dB = mu_s / B
derm_dmu_s_dB = params.derm_mu_s_sim / params.derm_Jacques["blood"]

plt.plot(params.derm_mu_s_sim)

# chain rule: dA/dB = (dA/dmu_a * dmu_a/dB) + (dA/dmu_s * dmu_s/dB)
derm_dmu_a_dB = derm_dmu_a_dB.reindex(
    mean_path_derm_df.index
)

derm_dmu_s_dB = derm_dmu_s_dB.reindex(
    derm_dA_dmu_s.index
)

derm_dA_dB_dmu_a = mean_path_derm_df.mul(
    derm_dmu_a_dB,
    axis = 0)

derm_dA_dB_dmu_s = derm_dA_dmu_s.mul(
    derm_dmu_s_dB,
    axis = 0)

dA_dB_df = derm_dA_dB_dmu_a + derm_dA_dB_dmu_s


## ======= GlUCOSE DETECTION LIMIT CALCULATION ========
P_det = P_LED * 10**(power_dB_df / 10)

responsivity = responsivity["responsivity_A_per_W"]
responsivity = responsivity.reindex(P_det.index)

I_det = P_det.mul(
    responsivity, 
    axis = 0)

i_thermal = np.sqrt(4 * kB * T * bandwidth / R)
i_dark = np.sqrt(2 * q * I_dark * bandwidth)
i_shot = np.sqrt(2 * q * I_det * bandwidth)

E_blood = (dA_dB_df * 0.001) / dA_dCg_df
E_water = (dA_dW_df * 0.01) / dA_dCg_df
#For different values of LED flucuations
C_gmin = []
C_gmin_tot = []
SNR_list = []

for k in k_fluc:
    i_noise = np.sqrt(i_thermal**2 + i_dark**2 + i_shot**2 + (k * I_det)**2) # Noise which accounts for a range of LED fluctation constants
    SNR = abs(I_det) / i_noise
    SNR_list.append(SNR)

    # Glucose Detection Limit w/o confounders
    C_gmin.append(1 / (abs(dA_dCg_df) * SNR))

    # Glucose Detection Limit w/ confouders
    C_gmin_tot.append(np.sqrt(C_gmin[-1]**2 + E_water**2 + E_blood**2))

## ============== PLOTTING ==============

fig_gluc = plt.figure(layout="constrained")
fig_gluc.get_layout_engine().set(
    hspace=0,
    h_pad=0.01
)
gs = fig_gluc.add_gridspec(4, 3)

axes_gluc = np.empty((2, 3), dtype=object)

axes_gluc[0, 0] = fig_gluc.add_subplot(gs[0:2, 0])
axes_gluc[0, 1] = fig_gluc.add_subplot(gs[0:2, 1])

axes_gluc[1, 0] = fig_gluc.add_subplot(gs[2:4, 0])
axes_gluc[1, 1] = fig_gluc.add_subplot(gs[2:4, 1])

axes_gluc[1, 2] = fig_gluc.add_subplot(gs[1:3, 2])

dA_dmu_a_df.plot(ax = axes_gluc[0, 0])
axes_gluc[0, 0].set_ylabel("$\delta A/\delta\mu_a$", fontsize = 18)
axes_gluc[0, 0].set_xlabel("")
axes_gluc[0, 0].tick_params(axis = "x", labelbottom = False)

dA_dmu_s_df.plot(ax = axes_gluc[1, 0], legend = False)
axes_gluc[1, 0].set_ylabel("$\delta A/\delta\mu_s$", fontsize = 18)
axes_gluc[1, 0].set_xlabel("Wavelength (nm)", fontsize = 18)

dA_dCg_mu_a_df.plot(ax = axes_gluc[0, 1], legend = False)
axes_gluc[0, 1].set_ylabel("$(\delta A/\delta\mu_a)*(d\mu_a /dC_g)$", fontsize = 18)
axes_gluc[0, 1].set_xlabel("")
axes_gluc[0, 1].tick_params(axis = "x", labelbottom = False)


dA_dCg_mu_s_df.plot(ax = axes_gluc[1, 1], legend = False)
axes_gluc[1, 1].set_ylabel("$(\delta A/\delta\mu_s)*(d\mu_s /dC_g)$", fontsize = 18)
axes_gluc[1, 1].set_xlabel("Wavelength (nm)", fontsize = 18)


dA_dCg_df.plot(ax = axes_gluc[1, 2], legend = False)
axes_gluc[1, 2].set_ylabel("$dA/dC_g$", fontsize = 18)
axes_gluc[1, 2].set_xlabel("Wavelength (nm)", fontsize = 18)


for ax in fig_gluc.axes:
    ax.tick_params(axis="both", labelsize=18)
    ax.grid(True)


fig_WPI = plt.figure(layout="constrained")
fig_WPI.get_layout_engine().set(
    hspace=0,
    h_pad=0.01
)
gs = fig_WPI.add_gridspec(4, 3)

ax_WPI = np.empty((2, 3), dtype=object)

ax_WPI[0, 0] = fig_WPI.add_subplot(gs[0:2, 0])
ax_WPI[0, 1] = fig_WPI.add_subplot(gs[0:2, 1])

ax_WPI[1, 0] = fig_WPI.add_subplot(gs[2:4, 0])
ax_WPI[1, 1] = fig_WPI.add_subplot(gs[2:4, 1])

ax_WPI[1, 2] = fig_WPI.add_subplot(gs[1:3, 2])

dA_dCg_df.plot(ax = ax_WPI[0, 0])
ax_WPI[0, 0].set_title("Glucose Sensitivity")
ax_WPI[0, 0].set_xlabel("")
ax_WPI[0, 0].set_ylabel("$dA/dC_g$", fontsize = 18)
ax_WPI[0, 0].tick_params(axis = "x", labelbottom = False)

beta_derm_df.plot(ax = ax_WPI[1, 0], legend = False)
ax_WPI[1, 0].set_title("Dermal Absorption Sensitivity")
ax_WPI[1, 0].set_xlabel("Wavelength (nm)", fontsize = 18)
ax_WPI[1, 0].set_ylabel("Dermal Path Fraction (%)", fontsize = 18)


power_dB_df.plot(ax = ax_WPI[0, 1], legend = False)
ax_WPI[0, 1].set_title("Detected Optical Power")
ax_WPI[0, 1].set_xlabel("")
ax_WPI[0, 1].set_ylabel("Power (dB)", fontsize = 18)
ax_WPI[0, 1].tick_params(axis = "x", labelbottom = False)


dA_dW_df.plot(ax = ax_WPI[1, 1], legend = False)
ax_WPI[1, 1].set_title("Water Interference")
ax_WPI[1, 1].set_xlabel("Wavelength (nm)", fontsize = 18)
ax_WPI[1, 1].set_ylabel("$dA/dW$", fontsize = 18)


dA_dB_df.plot(ax = ax_WPI[1, 2], legend = False)
ax_WPI[1, 2].set_title("Blood Interference")
ax_WPI[1, 2].set_xlabel("Wavelength (nm)", fontsize = 18)
ax_WPI[1, 2].set_ylabel("$dA/dB$", fontsize = 18)





for ax in fig_WPI.axes:
    ax.grid(True)
    ax.tick_params(axis = "both", labelsize = 18)

fig_fluc = plt.figure(layout="constrained")
fig_fluc.suptitle("Effect of LED Intensity Fluctuations", fontsize = 18)
fig_fluc.get_layout_engine().set(
    hspace=0,
    h_pad=0.01
)
gs = fig_fluc.add_gridspec(4, 3)

ax_fluc = np.empty((2, 3), dtype=object)

ax_fluc[0, 0] = fig_fluc.add_subplot(gs[0:2, 0])
ax_fluc[0, 1] = fig_fluc.add_subplot(gs[0:2, 1])

ax_fluc[1, 0] = fig_fluc.add_subplot(gs[2:4, 0])
ax_fluc[1, 1] = fig_fluc.add_subplot(gs[2:4, 1])

ax_fluc[1, 2] = fig_fluc.add_subplot(gs[1:3, 2])

C_gmin_tot[0].plot(ax = ax_fluc[0, 0])
ax_fluc[0, 0].set_title("K = 0", fontsize = 18)
ax_fluc[0, 0].set_xlabel("")
ax_fluc[0, 0].set_ylabel("$C_{g,min}$", fontsize = 18)
ax_fluc[0, 0].tick_params(axis = "x", labelbottom = False)

C_gmin_tot[1].plot(ax = ax_fluc[1, 0], legend = False)
ax_fluc[1, 0].set_title("K = 1e-6", fontsize = 18)
ax_fluc[1, 0].set_xlabel("Wavelength (nm)", fontsize = 18)
ax_fluc[1, 0].set_ylabel("$C_{g,min}$", fontsize = 18)



C_gmin_tot[2].plot(ax = ax_fluc[0, 1], legend = False)
ax_fluc[0, 1].set_title("K = 1e-5", fontsize = 18)
ax_fluc[0, 1].set_xlabel("")
ax_fluc[0, 1].tick_params(axis = "x", labelbottom = False)


C_gmin_tot[3].plot(ax = ax_fluc[1, 1], legend = False)
ax_fluc[1, 1].set_title("K = 1e-4", fontsize = 18)
ax_fluc[1, 1].set_xlabel("Wavelength (nm)", fontsize = 18)



C_gmin_tot[4].plot(ax = ax_fluc[1, 2], legend = False)
ax_fluc[1, 2].set_title("K = 1e-3", fontsize = 18)
ax_fluc[1, 2].set_xlabel("Wavelength (nm)", fontsize = 18)


for ax in fig_fluc.axes:
    ax.grid(True)
    ax.tick_params(axis = "both", labelsize = 18)
    ax.set_yscale("log")


C_gmin[0].plot()
plt.title("Glucose Detection Limit Without Confounders", fontsize = 18)
plt.xlabel("Wavelength (nm)", fontsize = 18)
plt.ylabel("$C_{g,min}$", fontsize = 18)
plt.yscale("log")
plt.tick_params(axis = "both", labelsize = 18)
plt.grid(visible = True)


C_gmin_tot[0].plot()
plt.title("Glucose Detection Limit With Confounders", fontsize = 30)
plt.xlabel("Wavelength (nm)", fontsize = 30)
plt.ylabel("$C_{g,min}$", fontsize = 30)
plt.legend(fontsize = 24)
plt.yscale("log")
plt.tick_params(axis = "both", labelsize = 30)
plt.grid(visible = True)

print("Glucose detection limit without confounders for various K values")
print("===============================")
for i, k in enumerate(k_fluc):

    df = C_gmin[i]

    wavelength, sds = df.stack().idxmin()
    min_cg = df.loc[wavelength, sds]

    snr = SNR_list[i].loc[wavelength, sds]
    glucose_sensitivity = dA_dCg_df.loc[wavelength, sds]
    blood_interference = dA_dB_df.loc[wavelength, sds]
    water_interference = dA_dW_df.loc[wavelength, sds]

    blood_absorption = derm_dA_dB_dmu_a.loc[wavelength, sds]
    blood_scattering = derm_dA_dB_dmu_s.loc[wavelength, sds]

    print(f"Best sensor configuration for K = {k}")
    print(f"Wavelength: {wavelength} nm")
    print(f"SDS: {sds}")
    print(f"Minimum glucose detection limit: {min_cg:.6f}")
    print(f"SNR: {snr:.6e}")
    print(f"Glucose sensitivity: {glucose_sensitivity:.6e}")
    print(f"Blood interference: {blood_interference:.6e}")
    print(f"Water interference: {water_interference:.6e}")
    
    print("===============================")

print("\nGlucose detection limit with confounders for various K values")
print("===============================")
for i, k in enumerate(k_fluc):

    df = C_gmin_tot[i]

    wavelength, sds = df.stack().idxmin()
    min_cg = df.loc[wavelength, sds]

    snr = SNR_list[i].loc[wavelength, sds]
    glucose_sensitivity = dA_dCg_df.loc[wavelength, sds]
    blood_interference = dA_dB_df.loc[wavelength, sds]
    water_interference = dA_dW_df.loc[wavelength, sds]

    blood_absorption = derm_dA_dB_dmu_a.loc[wavelength, sds]
    blood_scattering = derm_dA_dB_dmu_s.loc[wavelength, sds]
    
    print(f"Best sensor configuration for K = {k}")
    print(f"Wavelength: {wavelength} nm")
    print(f"SDS: {sds}")
    print(f"Minimum glucose detection limit: {min_cg:.6f}")
    print(f"SNR: {snr:.6e}")
    print(f"Glucose sensitivity: {glucose_sensitivity:.6e}")
    print(f"Blood interference: {blood_interference:.6e}")
    print(f"Water interference: {water_interference:.6e}")

    print("===============================")


plt.show()