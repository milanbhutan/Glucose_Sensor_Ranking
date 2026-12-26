import pandas as pd
import tissue_model.tissue_params as params
import tissue_model.layer_calc as calc
import matplotlib.pyplot as plt
import numpy as np
from paths import hardware_DIR

mean_path_epi_df = pd.read_csv(hardware_DIR / "sensor_results" / "mean_metrics"/ "Metric_Mean_mean_path_epi.csv", index_col = "Wavelength (nm)")
mean_path_derm_df = pd.read_csv(hardware_DIR / "sensor_results"  / "mean_metrics"/ "Metric_Mean_mean_path_derm.csv", index_col = "Wavelength (nm)")
mean_path_sub_df = pd.read_csv(hardware_DIR / "sensor_results"  / "mean_metrics"/ "Metric_Mean_mean_path_sub.csv", index_col = "Wavelength (nm)")

derm_dA_dmu_s = pd.read_csv(hardware_DIR / "sensor_results"  / "mean_metrics"/ "Metric_Mean_derm_dA_dmu_s.csv", index_col = "Wavelength (nm)")

dA_dmu_a_df = pd.read_csv(hardware_DIR / "sensor_results"  / "mean_metrics"/ "Metric_Mean_dA_dmu_a.csv", index_col = "Wavelength (nm)")
dA_dmu_s_df = pd.read_csv(hardware_DIR / "sensor_results"  / "mean_metrics"/ "Metric_Mean_dA_dmu_s.csv", index_col = "Wavelength (nm)")
dA_dCg_mu_a_df = pd.read_csv(hardware_DIR / "sensor_results"  / "mean_metrics"/ "Metric_Mean_dA_dCg_mu_a.csv", index_col = "Wavelength (nm)")
dA_dCg_mu_s_df = pd.read_csv(hardware_DIR / "sensor_results"  / "mean_metrics"/ "Metric_Mean_dA_dCg_mu_s.csv", index_col = "Wavelength (nm)")
dA_dCg_df = pd.read_csv(hardware_DIR / "sensor_results"  / "mean_metrics"/ "Metric_Mean_dA_dCg_total.csv", index_col = "Wavelength (nm)")
beta_derm_df = 100 * pd.read_csv(hardware_DIR / "sensor_results"  / "mean_metrics"/ "Metric_Mean_beta_derm.csv", index_col = "Wavelength (nm)")
power_dB_df = pd.read_csv(hardware_DIR / "sensor_results"  / "mean_metrics"/ "Metric_Mean_power_dB.csv", index_col = "Wavelength (nm)")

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
        params.baseline_zero, # No baseline applied by Lapitan 2024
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

# Glucose equivalent detection error
E_blood = (dA_dB_df * 0.001) / dA_dCg_df
E_water = (dA_dW_df * 0.01) / dA_dCg_df

## ============== PLOTTING ==============
if __name__ == "__main__":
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


    fig_metric = plt.figure(layout="constrained")
    fig_metric.get_layout_engine().set(
        hspace=0,
        h_pad=0.01
    )
    gs = fig_metric.add_gridspec(4, 3)

    ax_metric = np.empty((2, 3), dtype=object)

    ax_metric[0, 0] = fig_metric.add_subplot(gs[0:2, 0])
    ax_metric[0, 1] = fig_metric.add_subplot(gs[0:2, 1])

    ax_metric[1, 0] = fig_metric.add_subplot(gs[2:4, 0])
    ax_metric[1, 1] = fig_metric.add_subplot(gs[2:4, 1])

    ax_metric[1, 2] = fig_metric.add_subplot(gs[1:3, 2])

    dA_dCg_df.plot(ax = ax_metric[0, 0])
    ax_metric[0, 0].set_title("Glucose Sensitivity")
    ax_metric[0, 0].set_xlabel("")
    ax_metric[0, 0].set_ylabel("$dA/dC_g$", fontsize = 18)
    ax_metric[0, 0].tick_params(axis = "x", labelbottom = False)

    beta_derm_df.plot(ax = ax_metric[1, 0], legend = False)
    ax_metric[1, 0].set_title("Dermal Absorption Sensitivity")
    ax_metric[1, 0].set_xlabel("Wavelength (nm)", fontsize = 18)
    ax_metric[1, 0].set_ylabel("Dermal Path Fraction (%)", fontsize = 18)


    power_dB_df.plot(ax = ax_metric[0, 1], legend = False)
    ax_metric[0, 1].set_title("Detected Optical Power")
    ax_metric[0, 1].set_xlabel("")
    ax_metric[0, 1].set_ylabel("Power (dB)", fontsize = 18)
    ax_metric[0, 1].tick_params(axis = "x", labelbottom = False)


    dA_dW_df.plot(ax = ax_metric[1, 1], legend = False)
    ax_metric[1, 1].set_title("Water Interference")
    ax_metric[1, 1].set_xlabel("Wavelength (nm)", fontsize = 18)
    ax_metric[1, 1].set_ylabel("$dA/dW$", fontsize = 18)


    dA_dB_df.plot(ax = ax_metric[1, 2], legend = False)
    ax_metric[1, 2].set_title("Blood Interference")
    ax_metric[1, 2].set_xlabel("Wavelength (nm)", fontsize = 18)
    ax_metric[1, 2].set_ylabel("$dA/dB$", fontsize = 18)


    for ax in fig_metric.axes:
        ax.grid(True)
        ax.tick_params(axis = "both", labelsize = 18)

    plt.show()