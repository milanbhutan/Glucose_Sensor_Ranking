import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import tissue_model.tissue_params as params
import tissue_model.layer_calc as calc
import tissue_model.exp_data as exp
import photon_sim.sim_config as config
from paths import hardware_DIR


def load_simulation_data(case_id="D"):
    case = config.n_cases[case_id]

    results_DIR = (
        hardware_DIR
        / "sensor_results_refractive_index"
        / f"epi_n_{case['epi_n']:.3f}_background_n_{case['background_n']:.1f}"
        / "mean_metrics"
    )

    return {
        key: pd.read_csv(
            results_DIR / f"Metric_Mean_{key}.csv",
            index_col="Wavelength (nm)"
        )
        for key in config.metric_names
    }


## ======= WATER INTERFERENCE ========
def water_interference_calc(case_id="D", *, data=None):
    # Pass the already-loaded data for this case to avoid reading CSVs again.
    if data is None:
        data = load_simulation_data(case_id)

    mean_path_epi_df = data["mean_path_epi"]
    mean_path_derm_df = data["mean_path_derm"]
    mean_path_sub_df = data["mean_path_sub"]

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
    return dA_dW_df

## ======= BLOOD INTERFERENCE ========
BLOOD_SCATTERING_MODELS = ("ge", "lapitan", "reduced_fixed_g")


def blood_scattering_derivative(scattering_model="ge"):
    """Local dermal scattering derivative at the existing baseline.

    Both mixture variants retain the simulated phase function. The reduced
    variant mixes transport scattering and converts using fixed dermal g.
    Neither is a validated model of changing anisotropy.
    """
    B = params.derm_Jacques["blood"]
    if not 0 < B < 1:
        raise ValueError("Expected a positive dermal blood fraction below one")
    mu_s = params.derm_mu_s_sim
    if scattering_model == "ge":
        return mu_s / B
    if scattering_model not in BLOOD_SCATTERING_MODELS:
        raise ValueError(f"Unknown blood scattering model: {scattering_model}")

    # Bosschaart 2014 compiled whole-blood scattering and anisotropy.
    blood = exp.df_Bosschaart_2014.set_index("wavelength_nm")
    mu_blood = blood["mu_s_compiled_oxy_mm-1"]
    if scattering_model == "reduced_fixed_g":
        mu_blood = mu_blood * (1 - blood["g_compiled_oxy"])
    mu_blood = (mu_blood.reindex(mu_blood.index.union(mu_s.index))
                .sort_index().interpolate(method="index", limit_area="inside")
                .reindex(mu_s.index))
    if scattering_model == "reduced_fixed_g":
        mu_blood = mu_blood / (1 - params.derm_g_sim.reindex(mu_s.index))
    if not np.isfinite(mu_blood).all():
        raise ValueError("Missing or invalid whole-blood scattering data")

    # Volume mixture, calibrated to the existing dermal baseline.
    return (mu_blood - mu_s) / (1 - B)


# The absorption step displaces residual tissue under every scattering law.
# 50% increase in blood volume so multiply original blood fraction by 1.5

def blood_interference_calc(case_id="D", *, data=None, scattering_model=None):
    if data is None:
        data = load_simulation_data(case_id)
    if scattering_model is None:
        scattering_model = data.get("blood_scattering_model", "ge")

    mean_path_derm_df = data["mean_path_derm"]
    derm_dA_dmu_s = data["derm_dA_dmu_s"]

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


    derm_dmu_s_dB = blood_scattering_derivative(scattering_model)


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
    return dA_dB_df

def load_case_metrics(case_id="D", *, scattering_model="ge"):
    data = load_simulation_data(case_id)
    data["dA_dW"] = water_interference_calc(case_id, data=data)
    data["dA_dB"] = blood_interference_calc(
        case_id, data=data, scattering_model=scattering_model)
    data["blood_scattering_model"] = scattering_model
    return data


def water_detection_error(delta_W, case_id="D", *, data=None):
    if data is None:
        data = load_simulation_data(case_id)
    if "dA_dW" in data:
        dA_dW_df = data["dA_dW"]
    else:
        dA_dW_df = water_interference_calc(case_id, data=data)
    return dA_dW_df * delta_W / data["dA_dCg_total"]


def blood_detection_error(delta_B, case_id="D", *, data=None,
                          scattering_model=None):
    if data is None:
        data = load_simulation_data(case_id)
    cached_model = data.get("blood_scattering_model", "ge")
    if scattering_model is None:
        scattering_model = cached_model
    if scattering_model not in BLOOD_SCATTERING_MODELS:
        raise ValueError(f"Unknown blood scattering model: {scattering_model}")
    if "dA_dB" in data and cached_model == scattering_model:
        dA_dB_df = data["dA_dB"]
    else:
        dA_dB_df = blood_interference_calc(
            case_id, data=data, scattering_model=scattering_model)
    return dA_dB_df * delta_B / data["dA_dCg_total"]


## ============== PLOTTING ==============
def plot_metrics(case_id="D", *, scattering_model="ge"):
    data = load_case_metrics(case_id, scattering_model=scattering_model)
    E_water = water_detection_error(0.01, case_id, data=data)
    E_blood = blood_detection_error(0.001, case_id, data=data)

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

    data["dA_dmu_a"].plot(ax = axes_gluc[0, 0])
    axes_gluc[0, 0].set_ylabel(r"$\delta A/\delta\mu_a$", fontsize = 18)
    axes_gluc[0, 0].set_xlabel("")
    axes_gluc[0, 0].tick_params(axis = "x", labelbottom = False)

    data["dA_dmu_s"].plot(ax = axes_gluc[1, 0], legend = False)
    axes_gluc[1, 0].set_ylabel(r"$\delta A/\delta\mu_s$", fontsize = 18)
    axes_gluc[1, 0].set_xlabel("Wavelength (nm)", fontsize = 18)

    data["dA_dCg_mu_a"].plot(ax = axes_gluc[0, 1], legend = False)
    axes_gluc[0, 1].set_ylabel(r"$(\delta A/\delta\mu_a)*(d\mu_a /dC_g)$", fontsize = 18)
    axes_gluc[0, 1].set_xlabel("")
    axes_gluc[0, 1].tick_params(axis = "x", labelbottom = False)


    data["dA_dCg_mu_s"].plot(ax = axes_gluc[1, 1], legend = False)
    axes_gluc[1, 1].set_ylabel(r"$(\delta A/\delta\mu_s)*(d\mu_s /dC_g)$", fontsize = 18)
    axes_gluc[1, 1].set_xlabel("Wavelength (nm)", fontsize = 18)


    data["dA_dCg_total"].plot(ax = axes_gluc[1, 2], legend = False)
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

    data["dA_dCg_total"].plot(ax = ax_metric[0, 0])
    ax_metric[0, 0].set_title("Glucose Sensitivity")
    ax_metric[0, 0].set_xlabel("")
    ax_metric[0, 0].set_ylabel("$dA/dC_g$", fontsize = 18)
    ax_metric[0, 0].tick_params(axis = "x", labelbottom = False)

    (100 * data["beta_derm"]).plot(ax = ax_metric[1, 0], legend = False)
    ax_metric[1, 0].set_title("Dermal Absorption Sensitivity")
    ax_metric[1, 0].set_xlabel("Wavelength (nm)", fontsize = 18)
    ax_metric[1, 0].set_ylabel("Dermal Path Fraction (%)", fontsize = 18)


    data["power_dB"].plot(ax = ax_metric[0, 1], legend = False)
    ax_metric[0, 1].set_title("Detected Optical Power")
    ax_metric[0, 1].set_xlabel("")
    ax_metric[0, 1].set_ylabel("Power (dB)", fontsize = 18)
    ax_metric[0, 1].tick_params(axis = "x", labelbottom = False)


    E_water.plot(ax=ax_metric[1, 1], legend=False)
    ax_metric[1, 1].set_title("Water Interference")
    ax_metric[1, 1].set_xlabel("Wavelength (nm)", fontsize=18)
    ax_metric[1, 1].set_ylabel("$E_{water}$", fontsize=18)


    E_blood.plot(ax=ax_metric[1, 2], legend=False)
    ax_metric[1, 2].set_title(f"Blood Interference ({scattering_model})")
    ax_metric[1, 2].set_xlabel("Wavelength (nm)", fontsize=18)
    ax_metric[1, 2].set_ylabel("$E_{blood}$", fontsize=18)


    for ax in fig_metric.axes:
        ax.grid(True)
        ax.tick_params(axis = "both", labelsize = 18)

    plt.show()

if __name__ == "__main__":
    plot_metrics("D")
