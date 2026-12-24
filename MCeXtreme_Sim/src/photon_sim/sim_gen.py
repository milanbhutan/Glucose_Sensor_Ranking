
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paths import MCX_DIR
from paths import sim_results_DIR
import tissue_model.tissue_params as params
import photon_sim.monte_carlo as mc
import photon_sim.sim_config as config
import tissue_model.glucose_effects as gluc


mean_metrics_path = MCX_DIR / sim_results_DIR / "mean_metrics"
mean_metrics_path.mkdir(parents = True, exist_ok = True)

error_metrics_path = MCX_DIR / sim_results_DIR / "error_metrics"
error_metrics_path.mkdir(parents = True, exist_ok = True)

checkpoint_dir = MCX_DIR / sim_results_DIR / "checkpoints"
checkpoint_dir.mkdir(parents=True, exist_ok=True)

wavelength_range = range(600, 1701, 10)
batches = 5
sds = config.sds_mm.keys()


batch_metrics = {
    "dA_dCg_total": [None] * batches,
    "dA_dmu_a": [None] * batches,
    "dA_dmu_s": [None] * batches,
    "dA_dCg_mu_a": [None] * batches,
    "dA_dCg_mu_s": [None] * batches,
    "mean_path_glass": [None] * batches,
    "mean_path_epi": [None] * batches,
    "mean_path_derm": [None] * batches,
    "mean_path_sub": [None] * batches,
    "mean_path_total": [None] * batches,
    "epi_dA_dmu_s": [None] * batches,
    "derm_dA_dmu_s": [None] * batches,
    "sub_dA_dmu_s": [None] * batches,
    "beta_glass": [None] * batches,
    "beta_epi": [None] * batches,
    "beta_derm": [None] * batches,
    "beta_sub": [None] * batches,
    "power_dB": [None] * batches,
}

mean_df = dict.fromkeys(batch_metrics, None)
stderr_df = dict.fromkeys(batch_metrics, None)

for batch in range(batches):
    # Create dataframes for one batch
    dA_dCg_total = pd.DataFrame(
        np.nan,
        index = wavelength_range,
        columns = sds
    )
    dA_dmu_a = pd.DataFrame(
        np.nan,
        index = wavelength_range,
        columns = sds
    )
    dA_dmu_s = pd.DataFrame(
        np.nan,
        index = wavelength_range,
        columns = sds
    )
    dA_dCg_mu_a = pd.DataFrame(
        np.nan,
        index = wavelength_range,
        columns = sds
    )
    dA_dCg_mu_s = pd.DataFrame(
        np.nan,
        index = wavelength_range,
        columns = sds
    )


    mean_path_glass = pd.DataFrame(
        np.nan,
        index = wavelength_range,
        columns = sds
    )
    mean_path_epi = pd.DataFrame(
        np.nan,
        index = wavelength_range,
        columns = sds
    )
    mean_path_derm = pd.DataFrame(
        np.nan,
        index = wavelength_range,
        columns = sds
    )
    mean_path_sub = pd.DataFrame(
        np.nan,
        index = wavelength_range,
        columns = sds
    )
    mean_path_total = pd.DataFrame(
        np.nan,
        index = wavelength_range,
        columns = sds
    )


    epi_dA_dmu_s = pd.DataFrame(
        np.nan,
        index = wavelength_range,
        columns = sds
    )
    derm_dA_dmu_s = pd.DataFrame(
        np.nan,
        index = wavelength_range,
        columns = sds
    )
    sub_dA_dmu_s = pd.DataFrame(
        np.nan,
        index = wavelength_range,
        columns = sds
    )


    beta_glass = pd.DataFrame(
        np.nan,
        index = wavelength_range,
        columns = sds
    )
    beta_epi = pd.DataFrame(
        np.nan,
        index = wavelength_range,
        columns = sds
    )
    beta_derm = pd.DataFrame(
        np.nan,
        index = wavelength_range,
        columns = sds
    )
    beta_sub = pd.DataFrame(
        np.nan,
        index = wavelength_range,
        columns = sds
    )


    power_dB = pd.DataFrame(
        np.nan,
        index = wavelength_range,
        columns = sds
    )

    # Map metric names to the existing DataFrames for this batch.
    batch_dfs = {
        "dA_dCg_total": dA_dCg_total,
        "dA_dmu_a": dA_dmu_a,
        "dA_dmu_s": dA_dmu_s,
        "dA_dCg_mu_a": dA_dCg_mu_a,
        "dA_dCg_mu_s": dA_dCg_mu_s,
        "mean_path_glass": mean_path_glass,
        "mean_path_epi": mean_path_epi,
        "mean_path_derm": mean_path_derm,
        "mean_path_sub": mean_path_sub,
        "mean_path_total": mean_path_total,
        "epi_dA_dmu_s": epi_dA_dmu_s,
        "derm_dA_dmu_s": derm_dA_dmu_s,
        "sub_dA_dmu_s": sub_dA_dmu_s,
        "beta_glass": beta_glass,
        "beta_epi": beta_epi,
        "beta_derm": beta_derm,
        "beta_sub": beta_sub,
        "power_dB": power_dB,
    }

    for sim_wavelength_nm in wavelength_range:
        checkpoint = checkpoint_dir / f"batch_{batch}_wl_{sim_wavelength_nm}.npz"

        # Restore completed work before deciding to skip the simulation.
        if checkpoint.exists():
            with np.load(checkpoint, allow_pickle=False) as saved:
                if set(saved.files) != set(batch_dfs):
                    raise ValueError(f"Unexpected metrics in {checkpoint}")
                for name, df in batch_dfs.items():
                    row = saved[name]
                    if row.shape != (len(sds),):
                        raise ValueError(f"Unexpected detector count in {checkpoint}: {name}")
                    df.loc[sim_wavelength_nm] = row
            print(f"Restored {sim_wavelength_nm} nm in batch {batch}")
            continue

        print(f"Simulating {sim_wavelength_nm} nm in batch {batch}")

        # Following Ge 2024 and Yao 2018 for computing dA/dCg
        baseline = mc.run_simulation(
            [
            params.glass_mu_a_sim,
            params.glass_mu_s_sim,
            params.glass_g_sim,
            params.glass_n_sim
            ],

            [
            params.epi_mu_a_sim[sim_wavelength_nm],
            params.epi_mu_s_sim[sim_wavelength_nm],
            params.epi_g_sim[sim_wavelength_nm],
            params.epi_n_sim
            ],

            [
            params.derm_mu_a_sim[sim_wavelength_nm],
            params.derm_mu_s_sim[sim_wavelength_nm],
            params.derm_g_sim[sim_wavelength_nm],
            params.derm_n_sim
            ],

            [
            params.sub_mu_a_sim[sim_wavelength_nm],
            params.sub_mu_s_sim[sim_wavelength_nm],
            params.sub_g_sim[sim_wavelength_nm],
            params.sub_n_sim
            ]
        )


        dA_dmu_a.loc[sim_wavelength_nm] = (
            baseline["mean_path"]["derm_mean_path"]
            +
            baseline["mean_path"]["sub_mean_path"]
            )

        dA_dmu_s.loc[sim_wavelength_nm] = (
            baseline["dA_dmu_s"]["derm_dA_dmu_s"]
            +
            baseline["dA_dmu_s"]["sub_dA_dmu_s"]
            )

        dA_dCg_mu_a.loc[sim_wavelength_nm] = (
            baseline["mean_path"]["derm_mean_path"] * gluc.dmu_a_dCg.loc[sim_wavelength_nm]
            +
            baseline["mean_path"]["sub_mean_path"] * gluc.dmu_a_dCg.loc[sim_wavelength_nm]
            )

        dA_dCg_mu_s.loc[sim_wavelength_nm] = (
            baseline["dA_dmu_s"]["derm_dA_dmu_s"] * gluc.dmu_s_dCg * params.derm_mu_s_sim[sim_wavelength_nm]
            +
            baseline["dA_dmu_s"]["sub_dA_dmu_s"] * gluc.dmu_s_dCg * params.sub_mu_s_sim[sim_wavelength_nm]
            )

        dA_dCg_total.loc[sim_wavelength_nm] = (
            dA_dCg_mu_a.loc[sim_wavelength_nm] + dA_dCg_mu_s.loc[sim_wavelength_nm]
            )


        # Mean photon path lengths
        mean_path_glass.loc[sim_wavelength_nm] = baseline["mean_path"]["glass_mean_path"]
        mean_path_epi.loc[sim_wavelength_nm] = baseline["mean_path"]["epi_mean_path"]
        mean_path_derm.loc[sim_wavelength_nm] = baseline["mean_path"]["derm_mean_path"]
        mean_path_sub.loc[sim_wavelength_nm] = baseline["mean_path"]["sub_mean_path"]
        mean_path_total.loc[sim_wavelength_nm] = baseline["mean_path"]["total_mean_path"]


        # Tissue scattering Jacobians
        epi_dA_dmu_s.loc[sim_wavelength_nm] = baseline["dA_dmu_s"]["epi_dA_dmu_s"]
        derm_dA_dmu_s.loc[sim_wavelength_nm] = baseline["dA_dmu_s"]["derm_dA_dmu_s"]
        sub_dA_dmu_s.loc[sim_wavelength_nm] = baseline["dA_dmu_s"]["sub_dA_dmu_s"]


        # Photon path fractions
        beta_glass.loc[sim_wavelength_nm] = baseline["sensitivity"]["glass_sensitivity"]
        beta_epi.loc[sim_wavelength_nm] = baseline["sensitivity"]["epi_sensitivity"]
        beta_derm.loc[sim_wavelength_nm] = baseline["sensitivity"]["derm_sensitivity"]
        beta_sub.loc[sim_wavelength_nm] = baseline["sensitivity"]["sub_sensitivity"]

        power_dB.loc[sim_wavelength_nm] = baseline["power_dB"]


        # Save all metrics for this wavelength only after they are computed.
        rows = {
            name: df.loc[sim_wavelength_nm].to_numpy()
            for name, df in batch_dfs.items()
        }
        temp_checkpoint = checkpoint.with_suffix(".tmp")

        # Passing an open file avoids NumPy appending an extra .npz suffix.
        with temp_checkpoint.open("wb") as f:
            np.savez(f, **rows)

        temp_checkpoint.replace(checkpoint)


    # Add wavelength sweep results as a batch entry
    batch_metrics["dA_dCg_total"][batch] = dA_dCg_total
    batch_metrics["dA_dmu_a"][batch] = dA_dmu_a
    batch_metrics["dA_dmu_s"][batch] = dA_dmu_s
    batch_metrics["dA_dCg_mu_a"][batch] = dA_dCg_mu_a
    batch_metrics["dA_dCg_mu_s"][batch] = dA_dCg_mu_s
    batch_metrics["mean_path_glass"][batch] = mean_path_glass
    batch_metrics["mean_path_epi"][batch] = mean_path_epi
    batch_metrics["mean_path_derm"][batch] = mean_path_derm
    batch_metrics["mean_path_sub"][batch] = mean_path_sub
    batch_metrics["mean_path_total"][batch] = mean_path_total
    batch_metrics["epi_dA_dmu_s"][batch] = epi_dA_dmu_s
    batch_metrics["derm_dA_dmu_s"][batch] = derm_dA_dmu_s
    batch_metrics["sub_dA_dmu_s"][batch] = sub_dA_dmu_s
    batch_metrics["beta_glass"][batch] = beta_glass
    batch_metrics["beta_epi"][batch] = beta_epi
    batch_metrics["beta_derm"][batch] = beta_derm
    batch_metrics["beta_sub"][batch] = beta_sub
    batch_metrics["power_dB"][batch] = power_dB


for key, value in batch_metrics.items():
    mean_df[key] = pd.DataFrame(
        data = np.average(value, axis = 0),
        index = wavelength_range,
        columns = sds
    )
    stderr_df[key] = pd.DataFrame(
        data = np.std(value, axis = 0, ddof = 1) / np.sqrt(batches),
        index = wavelength_range,
        columns = sds
    )


for metric, df in mean_df.items():
    df.to_csv(
        mean_metrics_path / f"Metric_Mean_{metric}.csv",
        index = True,
        index_label = "Wavelength (nm)"
    )

for metric, df in stderr_df.items():
    df.to_csv(
        error_metrics_path / f"Metric_Error_{metric}.csv",
        index = True,
        index_label = "Wavelength (nm)"
    )


plt.show()
