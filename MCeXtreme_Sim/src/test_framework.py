import pytest
import subprocess
import sys
import os


from paths import SRC
from tissue_model import layer_calc as calc


# def test_mu_a:
#     baseline = pd.Series(0.2, index = (600, 1700))
#     with
        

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
