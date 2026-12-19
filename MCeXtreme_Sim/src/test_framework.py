import pytest
import subprocess
import sys
import os
import pandas as pd
import numpy as np


from paths import SRC
from tissue_model import layer_calc as calc


def test_mu_a():
    baseline = pd.Series(0.2, index=range(600, 1701))

    result = calc.layer(0, 0, 0, 0, 0, baseline, "dermis")

    assert (result.mu_a == 0.2).all()

def test_nonfinite_absorption():
    baseline = pd.Series(0.2, index=range(600, 1701))
    baseline.loc[1000] = np.inf
    with pytest.raises(ValueError, match='Non-finite absorption coefficient'):
        calc.layer(0, 0, 0, 0, 0, baseline, 'dermis')

def test_pure_water():
    baseline = pd.Series(0.2, index=range(600, 1701))

    result = calc.layer(0, 0, 1, 0, 0, baseline, "dermis")

    expected = calc.exp.Fewell_2019_interp_ser.loc[600:1700]

    np.testing.assert_allclose(result.mu_a, expected)

    assert result.n == pytest.approx(1.33)

def test_multi_channel_weights():
    from hardware_model.multi_chan import multi_channel_analysis

    S = np.array([
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 1.0],
        [0.0, 0.0, 1.0]
    ])

    w, combined = multi_channel_analysis(S)

    np.testing.assert_allclose(w, [1.0, -1.0, 1.0])

    np.testing.assert_allclose(
        combined, [1.0, 0.0, 0.0], atol=1e-12
    )

def test_residual_fraction():
    baseline = pd.Series(0.2, index=range(600, 1701))

    with pytest.raises(ValueError, match="Residual tissue volume fraction"):
        calc.layer(0.2, 0.5, 0.9, 0.1, 0, baseline, "dermis")
        

# sim_gen.py regenerates simulation data and requires a GPU, so it will not be included yet
SCRIPTS = [
    "paths.py",
    "tissue_model/exp_data.py",
    "tissue_model/layer_calc.py",
    "tissue_model/tissue_params.py",
    "tissue_model/glucose_effects.py",
    "analysis/error_analysis.py",
    "analysis/uncertainty_analysis.py",
    "photon_sim/sim_config.py",
    "photon_sim/monte_carlo.py",
    "spectra_plots/600_1000nm.py",
    "spectra_plots/1000_1700nm.py",
    "spectra_plots/600_1700nm.py",
    "photon_sim/sim_metrics.py",
    "hardware_model/hardware.py",
    "hardware_model/single_chan.py",
    "hardware_model/multi_chan.py",
    "main.py",
]



# Smoke test
@pytest.mark.parametrize("script", SCRIPTS)
def test_script_runs(script):
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"  # Run plots without opening GUI windows.


    result = subprocess.run(
        [sys.executable, str(SRC / script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, (
        f"{script} exited with code {result.returncode}\n"
        f"STDOUT:\n{result.stdout}\n"
        f"STDERR:\n{result.stderr}"
    )
