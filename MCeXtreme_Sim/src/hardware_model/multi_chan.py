import pandas as pd
import matplotlib.pyplot as plt

import photon_sim.sim_metrics as metrics
import numpy as np
import hardware_model.hardware as hardware


def multi_channel_analysis(S):

    # Find weights that cancel blood and water
    target = np.array([1, 0, 0])
    w = np.linalg.solve(S.T, target)

    # Calculate combined sensitivities
    S_combined = w.T @ S


    return w, S_combined


wavelength_sets = [
    [1030, 1200, 1450],
    [1030, 1200, 1600],
    [1200, 1450, 1620]
]

sds = "SDS_1.7mm"
sds = "SDS_2.0mm"
sds = "SDS_2.3mm"

for wavelengths in wavelength_sets:

    S = np.column_stack([
        metrics.dA_dCg_df.loc[wavelengths, sds],
        metrics.dA_dB_df.loc[wavelengths, sds],
        metrics.dA_dW_df.loc[wavelengths, sds]
    ])

    w, S_combined = multi_channel_analysis(S)

    print("Wavelengths:", wavelengths)
    print("Sensitivity matrix:\n", S)
    print("Weight vector:", w)
    print("Combined sensitivities:", S_combined)
    print()