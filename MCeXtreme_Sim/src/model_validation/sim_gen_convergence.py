import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path


import tissue_model.tissue_params as params
import model_validation.tissue_params_Ge_2024 as params_Ge
import photon_sim.monte_carlo as mc
import photon_sim.sim_config as config
import tissue_model.glucose_effects as gluc


validation_DIR = Path(__file__).resolve().parent

config.background_n = 1.4  # Fixed for every photon count (Case B).

for i in range(2, 9):
    # Convergence test
    config.photon_count = 10**i
    print(config.photon_count)
    results_DIR = (
        validation_DIR
        / "convergence_results"
        / f"photons_{int(config.photon_count)}"
    )

    mean_metrics_path = results_DIR / "mean_metrics"
    error_metrics_path = results_DIR / "error_metrics"
    checkpoint_dir = results_DIR / "checkpoints"

    mean_metrics_path.mkdir(parents=True, exist_ok=True)
    error_metrics_path.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    wavelength_range = sorted(list(range(1000, 1701, 10)) + [1314])
    batches = 5
    # Follow Ge 2024 and only use the 5 SDS below
    sds = [
        "SDS_1.7mm",
        "SDS_2.0mm",
        "SDS_2.3mm",
        "SDS_2.6mm",
        "SDS_2.9mm"
    ]

    config.sds_mm = {
        name: config.sds_mm[name]
        for name in sds
    }

    config.ring_inner_rad = [
        value - config.ring_half_width_mm
        for value in config.sds_mm.values()
    ]

    config.ring_outer_rad = [
        value + config.ring_half_width_mm
        for value in config.sds_mm.values()
    ]

    batch_metrics = {

        # Yao 2018 method
        "dA_dmu_a_Yao": [None] * batches,
        "dA_dmu_s_Yao": [None] * batches,
        "dA_dCg_mu_a_Yao": [None] * batches,
        "dA_dCg_mu_s_Yao": [None] * batches,
        "dA_dCg_total_Yao": [None] * batches,


        "mean_path_glass": [None] * batches,
        "mean_path_epi": [None] * batches,
        "mean_path_derm": [None] * batches,
        "mean_path_total": [None] * batches,
        "mean_path_sub": [None] * batches,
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
        #Yao 2018
        dA_dCg_total_Yao = pd.DataFrame(
            np.nan,
            index = wavelength_range,
            columns = sds
        )
        dA_dmu_a_Yao = pd.DataFrame(
            np.nan,
            index = wavelength_range,
            columns = sds
        )
        dA_dmu_s_Yao = pd.DataFrame(
            np.nan,
            index = wavelength_range,
            columns = sds
        )
        dA_dCg_mu_a_Yao = pd.DataFrame(
            np.nan,
            index = wavelength_range,
            columns = sds
        )
        dA_dCg_mu_s_Yao = pd.DataFrame(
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
        mean_path_total = pd.DataFrame(
            np.nan,
            index = wavelength_range,
            columns = sds
        )
        mean_path_sub = pd.DataFrame(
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
            "dA_dmu_a_Yao": dA_dmu_a_Yao,
            "dA_dmu_s_Yao": dA_dmu_s_Yao,
            "dA_dCg_mu_a_Yao": dA_dCg_mu_a_Yao,
            "dA_dCg_mu_s_Yao": dA_dCg_mu_s_Yao,
            "dA_dCg_total_Yao": dA_dCg_total_Yao,

            "mean_path_glass": mean_path_glass,
            "mean_path_epi": mean_path_epi,
            "mean_path_derm": mean_path_derm,
            "mean_path_total": mean_path_total,
            "mean_path_sub": mean_path_sub,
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
        
            baseline = mc.run_simulation(
                [
                params_Ge.glass_mu_a_sim,
                params_Ge.glass_mu_s_sim,
                params_Ge.glass_g_sim,
                params_Ge.glass_n_sim
                ],

                [
                params_Ge.epi_mu_a_sim[sim_wavelength_nm], 
                params_Ge.epi_mu_s_sim[sim_wavelength_nm], 
                params_Ge.epi_g_sim[sim_wavelength_nm], 
                params_Ge.epi_n_sim
                ],

                [
                params_Ge.derm_mu_a_sim[sim_wavelength_nm], 
                params_Ge.derm_mu_s_sim[sim_wavelength_nm], 
                params_Ge.derm_g_sim[sim_wavelength_nm], 
                params_Ge.derm_n_sim
                ],

                [
                params_Ge.sub_mu_a_sim[sim_wavelength_nm], 
                params_Ge.sub_mu_s_sim[sim_wavelength_nm], 
                params_Ge.sub_g_sim[sim_wavelength_nm], 
                params_Ge.sub_n_sim
                ]
            )

            #Yao 2018 Method
            dA_dmu_a_Yao.loc[sim_wavelength_nm] = (
                baseline["mean_path"]["derm_mean_path"]
                + baseline["mean_path"]["sub_mean_path"]
            )

            dA_dmu_s_Yao.loc[sim_wavelength_nm] = (
                baseline["dA_dmu_s"]["derm_dA_dmu_s"]
                + baseline["dA_dmu_s"]["sub_dA_dmu_s"]
            )

            dA_dCg_mu_a_Yao.loc[sim_wavelength_nm] = (
                dA_dmu_a_Yao.loc[sim_wavelength_nm]
                * gluc.dmu_a_dCg.loc[sim_wavelength_nm]
            )

            dA_dCg_mu_s_Yao.loc[sim_wavelength_nm] = (
                baseline["dA_dmu_s"]["derm_dA_dmu_s"]
                * params_Ge.derm_mu_s_sim[sim_wavelength_nm]
                * gluc.dmu_s_dCg

                + baseline["dA_dmu_s"]["sub_dA_dmu_s"]
                * params_Ge.sub_mu_s_sim[sim_wavelength_nm]
                * gluc.dmu_s_dCg
            )

            dA_dCg_total_Yao.loc[sim_wavelength_nm] = (
                dA_dCg_mu_a_Yao.loc[sim_wavelength_nm] + dA_dCg_mu_s_Yao.loc[sim_wavelength_nm]
                )

            mean_path_glass.loc[sim_wavelength_nm] = baseline["mean_path"]["glass_mean_path"]
            mean_path_epi.loc[sim_wavelength_nm] = baseline["mean_path"]["epi_mean_path"]
            mean_path_derm.loc[sim_wavelength_nm] = baseline["mean_path"]["derm_mean_path"]
            mean_path_total.loc[sim_wavelength_nm] = baseline["mean_path"]["total_mean_path"]
            mean_path_sub.loc[sim_wavelength_nm] = baseline["mean_path"]["sub_mean_path"]

            epi_dA_dmu_s.loc[sim_wavelength_nm] = baseline["dA_dmu_s"]["epi_dA_dmu_s"]
            derm_dA_dmu_s.loc[sim_wavelength_nm] = baseline["dA_dmu_s"]["derm_dA_dmu_s"]
            sub_dA_dmu_s.loc[sim_wavelength_nm] = baseline["dA_dmu_s"]["sub_dA_dmu_s"]
            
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
            

        #Add wavelength sweep results as a batch entry
        batch_metrics["dA_dCg_total_Yao"][batch] = dA_dCg_total_Yao
        batch_metrics["dA_dmu_a_Yao"][batch] = dA_dmu_a_Yao
        batch_metrics["dA_dmu_s_Yao"][batch] = dA_dmu_s_Yao
        batch_metrics["dA_dCg_mu_a_Yao"][batch] = dA_dCg_mu_a_Yao
        batch_metrics["dA_dCg_mu_s_Yao"][batch] = dA_dCg_mu_s_Yao

        batch_metrics["mean_path_glass"][batch] = mean_path_glass
        batch_metrics["mean_path_epi"][batch] = mean_path_epi
        batch_metrics["mean_path_derm"][batch] = mean_path_derm
        batch_metrics["mean_path_total"][batch] = mean_path_total
        batch_metrics["mean_path_sub"][batch] = mean_path_sub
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
        df.to_csv(mean_metrics_path / f"Metric_Mean_{metric}.csv", index = True, index_label = "Wavelength (nm)")

    for metric, df in stderr_df.items():
        df.to_csv(error_metrics_path / f"Metric_Error_{metric}.csv", index = True, index_label = "Wavelength (nm)")


plt.show()