import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

import photon_sim.sim_metrics as metrics
import hardware_model.hardware as hardware


def single_channel_analysis(data, k):
    """Hardware-limited glucose metric and SNR for one dataset and K."""
    SNR = hardware.signal_to_noise(data, k)
    C_gmin = 1 / (abs(data["dA_dCg_total"]) * SNR)
    return C_gmin, SNR


def glucose_detection_limit(data, k):
    """Return the hardware-only metric DataFrame (used by param_sens.py)."""
    C_gmin, _ = single_channel_analysis(data, k)
    return C_gmin


def _best_configuration(df, SNR, data, k, confounders):
    candidates = df.where(np.isfinite(df) & (df > 0)).stack().dropna()
    if candidates.empty:
        raise ValueError(f"No valid sensor configuration for K={k:g}")
    wavelength, sds = candidates.idxmin()
    return {
        "K": k,
        "confounders": confounders,
        "wavelength_nm": wavelength,
        "SDS": sds,
        "C_gmin_mmol_L": candidates.loc[(wavelength, sds)],
        "SNR": SNR.loc[wavelength, sds],
        "S_G": data["dA_dCg_total"].loc[wavelength, sds],
        "S_B": data["dA_dB"].loc[wavelength, sds],
        "S_W": data["dA_dW"].loc[wavelength, sds],
    }


def plot_detection_limits(case_id, C_gmin, C_gmin_tot):
    """Display the LED sweep and the two reference-K detection spectra."""
    n = len(C_gmin_tot)
    fig, axes = plt.subplots(2, (n + 1) // 2, squeeze=False,
                            layout="constrained", figsize=(13, 7))
    fig.suptitle(f"Case {case_id}: Effect of LED intensity fluctuations")
    for i, (k, df) in enumerate(C_gmin_tot.items()):
        ax = axes.flat[i]
        df.plot(ax=ax, legend=(i == 0), logy=True)
        ax.set_title(f"K = {k:g}")
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel(r"$C_{g,\min}$ (mmol/L)")
        ax.grid(True)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)

    k_ref = 0 if 0 in C_gmin else next(iter(C_gmin))
    for title, df in [("Without confounders", C_gmin[k_ref]),
                      ("With confounders", C_gmin_tot[k_ref])]:
        _, ax = plt.subplots(layout="constrained")
        df.plot(ax=ax, logy=True)
        ax.set_title(f"Case {case_id}: {title} (K = {k_ref:g})")
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel(r"$C_{g,\min}$ (mmol/L)")
        ax.grid(True)


def run_single_channel(case_id="D", k_values=None, delta_W=0.01,
                       delta_B=0.001, show=True, *, scattering_model="ge"):
    """Load one case and report optimum configurations across selected K values."""
    data = metrics.load_case_metrics(case_id, scattering_model=scattering_model)
    k_values = list(hardware.k_fluc if k_values is None else k_values)
    if not k_values:
        raise ValueError("Supply at least one K value")

    E_water = metrics.water_detection_error(delta_W, case_id, data=data)
    E_blood = metrics.blood_detection_error(delta_B, case_id, data=data)
    C_gmin, C_gmin_tot, SNR_by_k = {}, {}, {}
    rows = []

    for k in k_values:
        C_gmin[k], SNR_by_k[k] = single_channel_analysis(data, k)
        C_gmin_tot[k] = np.sqrt(C_gmin[k]**2 + E_water**2 + E_blood**2)
        rows.append(_best_configuration(C_gmin[k], SNR_by_k[k], data, k, False))
        rows.append(_best_configuration(C_gmin_tot[k], SNR_by_k[k], data, k, True))

    summary = pd.DataFrame(rows).assign(scattering_model=scattering_model)
    for confounders in (False, True):
        label = "with" if confounders else "without"
        print(f"\nCase {case_id} ({scattering_model}): Optimal configurations {label} confounders")
        print(summary.loc[summary.confounders == confounders]
              .drop(columns="confounders").to_string(index=False))

    if show:
        plot_detection_limits(case_id, C_gmin, C_gmin_tot)
        plt.show()
    return {"summary": summary, "C_gmin": C_gmin,
            "C_gmin_tot": C_gmin_tot, "SNR": SNR_by_k}


if __name__ == "__main__":
    run_single_channel()
