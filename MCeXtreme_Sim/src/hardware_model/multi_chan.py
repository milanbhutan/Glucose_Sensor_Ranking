import numpy as np
import photon_sim.sim_metrics as metrics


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


def run_multi_channel(case_id="D", wavelengths_list=None,
                      sds_values=("SDS_1.7mm", "SDS_2.3mm")):
    """Evaluate the three-channel cancellation model for one saved case."""
    data = metrics.load_case_metrics(case_id)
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

            print(f"Case {case_id}, {sds}")
            print("Wavelengths:", wavelengths)
            print("Sensitivity matrix:\n", S)
            print("Weight vector:", w)
            print("Combined sensitivities:", S_combined)
            print()
            results.append({"case": case_id, "SDS": sds,
                            "wavelengths": list(wavelengths), "S": S,
                            "weights": w, "S_combined": S_combined})
    return results


if __name__ == "__main__":
    run_multi_channel()
