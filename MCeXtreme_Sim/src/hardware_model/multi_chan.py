import numpy as np
import photon_sim.sim_metrics as metrics
import hardware_model.hardware as hardware


# Original three-wavelength combinations
wavelength_sets = [
    [1030, 1200, 1450],
    [1030, 1200, 1600],
    [1200, 1450, 1620],
]


def multi_channel_analysis(S):
    # Original method: unit glucose sensitivity, cancel blood and water.
    target = np.array([1, 0, 0])
    w = np.linalg.solve(S.T, target)
    S_combined = w.T @ S
    return w, S_combined


def combined_glucose_noise(w, snr):
    """Return per-channel absorbance RMS noise and combined glucose RMS noise.

    Assumes small signal fluctuations and uncorrelated channel noise.
    With unit combined glucose sensitivity, the output noise is in mmol/L.
    """
    w = np.asarray(w, dtype=float)
    snr = np.asarray(snr, dtype=float)
    if w.ndim != 1 or w.shape != snr.shape:
        raise ValueError("Weights and SNR must be matching one-dimensional arrays")
    if not np.all(np.isfinite(w)) or not np.all(np.isfinite(snr)) or np.any(snr <= 0):
        raise ValueError("Weights must be finite and SNR must be finite and positive")

    absorbance_noise = 1 / snr
    glucose_noise = np.linalg.norm(w * absorbance_noise)
    return absorbance_noise, glucose_noise


def run_multi_channel(case_id="D", wavelengths_list=None,
                      sds_values=("SDS_1.7mm", "SDS_2.3mm"), *, k=1e-4, scattering_model="ge"):
    """Evaluate three-channel cancellation and uncorrelated hardware noise."""
    if not np.isfinite(k) or k < 0:
        raise ValueError("K must be finite and nonnegative")
    data = metrics.load_case_metrics(case_id, scattering_model=scattering_model)
    snr_df = hardware.signal_to_noise(data, k)
    if wavelengths_list is None:
        wavelengths_list = wavelength_sets

    results = []
    for sds in sds_values:
        for wavelengths in wavelengths_list:
            S = np.column_stack([
                data["dA_dCg_total"].loc[wavelengths, sds],
                data["dA_dB"].loc[wavelengths, sds],
                data["dA_dW"].loc[wavelengths, sds],
            ])
            try:
                w, S_combined = multi_channel_analysis(S)
            except np.linalg.LinAlgError as exc:
                raise ValueError(
                    f"Cannot solve sensitivity matrix for Case {case_id}, "
                    f"{sds}, wavelengths {wavelengths}"
                ) from exc

            # Select SNR values in the same wavelength order as the weights.
            snr = snr_df.loc[wavelengths, sds].to_numpy()
            absorbance_noise, glucose_noise = combined_glucose_noise(w, snr)

            print(f"Case {case_id} ({scattering_model}), {sds}, K = {k:.2g}")
            print("Wavelengths:", wavelengths)
            print("Sensitivity matrix:\n", S)
            print("Weight vector:", w)
            print("Combined sensitivities:", S_combined)
            print("Channel SNR:", snr)
            print("Channel RMS absorbance noise:", absorbance_noise)
            print(f"Combined RMS glucose-equivalent noise: {glucose_noise:.6g} mmol/L")
            print("Assumption: uncorrelated channel noise")
            print()
            results.append({"scattering_model": scattering_model, "case": case_id, "SDS": sds,
                            "wavelengths": list(wavelengths), "S": S,
                            "weights": w, "S_combined": S_combined,
                            "k": k, "snr": snr,
                            "absorbance_noise": absorbance_noise,
                            "glucose_noise_mmol_L": glucose_noise})
    return results


if __name__ == "__main__":
    run_multi_channel()
