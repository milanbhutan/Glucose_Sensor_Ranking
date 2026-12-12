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
