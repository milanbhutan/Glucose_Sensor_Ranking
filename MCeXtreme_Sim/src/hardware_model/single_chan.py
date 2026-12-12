import pandas as pd
import matplotlib.pyplot as plt
import photon_sim.sim_metrics as metrics
import numpy as np
import hardware_model.hardware as hardware


## ======= GlUCOSE DETECTION LIMIT CALCULATION ========
P_det = hardware.P_LED * 10**(metrics.power_dB_df / 10)

responsivity = hardware.responsivity["responsivity_A_per_W"]
responsivity = responsivity.reindex(P_det.index)

I_det = P_det.mul(
    responsivity, 
    axis = 0)

i_thermal = np.sqrt(4 * hardware.kB * hardware.T * hardware.bandwidth / hardware.R)
i_dark = np.sqrt(2 * hardware.q * hardware.I_dark * hardware.bandwidth)
i_shot = np.sqrt(2 * hardware.q * I_det * hardware.bandwidth)

E_blood = (metrics.dA_dB_df * 0.001) / metrics.dA_dCg_df
E_water = (metrics.dA_dW_df * 0.01) / metrics.dA_dCg_df

#For different values of LED flucuations
C_gmin = []
C_gmin_tot = []
SNR_list = []

for k in hardware.k_fluc:
    i_noise = np.sqrt(i_thermal**2 + i_dark**2 + i_shot**2 + (k * I_det)**2) # Noise which accounts for a range of LED fluctation constants
    SNR = abs(I_det) / i_noise
    SNR_list.append(SNR)

    # Glucose Detection Limit w/o confounders
    C_gmin.append(1 / (abs(metrics.dA_dCg_df) * SNR))

    # Glucose Detection Limit w/ confouders
    C_gmin_tot.append(np.sqrt(C_gmin[-1]**2 + E_water**2 + E_blood**2))

## ============== PLOTTING ==============
if __name__ == "__main__":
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
for i, k in enumerate(hardware.k_fluc):

    df = C_gmin[i]

    wavelength, sds = df.stack().idxmin()
    min_cg = df.loc[wavelength, sds]

    snr = SNR_list[i].loc[wavelength, sds]
    glucose_sensitivity = metrics.dA_dCg_df.loc[wavelength, sds]
    blood_interference = metrics.dA_dB_df.loc[wavelength, sds]
    water_interference = metrics.dA_dW_df.loc[wavelength, sds]

    blood_absorption = metrics.derm_dA_dB_dmu_a.loc[wavelength, sds]
    blood_scattering = metrics.derm_dA_dB_dmu_s.loc[wavelength, sds]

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
for i, k in enumerate(hardware.k_fluc):

    df = C_gmin_tot[i]

    wavelength, sds = df.stack().idxmin()
    min_cg = df.loc[wavelength, sds]

    snr = SNR_list[i].loc[wavelength, sds]
    glucose_sensitivity = metrics.dA_dCg_df.loc[wavelength, sds]
    blood_interference = metrics.dA_dB_df.loc[wavelength, sds]
    water_interference = metrics.dA_dW_df.loc[wavelength, sds]

    blood_absorption = metrics.derm_dA_dB_dmu_a.loc[wavelength, sds]
    blood_scattering = metrics.derm_dA_dB_dmu_s.loc[wavelength, sds]
    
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