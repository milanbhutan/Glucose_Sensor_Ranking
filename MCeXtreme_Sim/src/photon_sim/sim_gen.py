
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from collections import namedtuple
from pathlib import Path

from paths import hardware_DIR
from paths import validation_DIR
import tissue_model.tissue_params as params
import model_validation.tissue_params_Ge_2024 as params_Ge
import photon_sim.monte_carlo as mc
import photon_sim.sim_config as config
import tissue_model.glucose_effects as gluc

OpticalParams = namedtuple(
    "OpticalParams", ["mu_a", "mu_s", "g", "n"]
)

TissueParams = namedtuple(
    "TissueParams", ["glass", "epi", "derm", "sub"]
)

def optical_properties(wavelength, epi_n, background_n, photon_count, tissue_model):

    config.background_n = background_n
    config.photon_count = photon_count

    # Select tissue model
    if tissue_model == "constituent":
        tissue = params
    elif tissue_model == "Ge":
        tissue = params_Ge
    else:
        raise ValueError("Invalid tissue model")

    return TissueParams(
        glass=OpticalParams(
            tissue.glass_mu_a_sim,
            tissue.glass_mu_s_sim,
            tissue.glass_g_sim,
            tissue.glass_n_sim
        ),
        epi=OpticalParams(
            tissue.epi_mu_a_sim.loc[wavelength],
            tissue.epi_mu_s_sim.loc[wavelength],
            tissue.epi_g_sim.loc[wavelength],
            epi_n
        ),
        derm=OpticalParams(
            tissue.derm_mu_a_sim.loc[wavelength],
            tissue.derm_mu_s_sim.loc[wavelength],
            tissue.derm_g_sim.loc[wavelength],
            tissue.derm_n_sim
        ),
        sub=OpticalParams(
            tissue.sub_mu_a_sim.loc[wavelength],
            tissue.sub_mu_s_sim.loc[wavelength],
            tissue.sub_g_sim.loc[wavelength],
            tissue.sub_n_sim
        )
    )

def generate_simulations(mode, tissue_model, test_dir=None, *, case_id=None):
    if tissue_model == "constituent":
        wavelength_range = range(600, 1701, 10)

    elif tissue_model == "Ge":
        wavelength_range = sorted(
            list(range(1000, 1701, 10)) + [1314]
        )

    else:
        raise ValueError("Invalid tissue model")
    
    if mode == "refractive_index":
        if case_id is not None and case_id not in config.n_cases:
            raise ValueError(f"Invalid refractive-index case: {case_id}")
        n_cases = (config.n_cases if case_id is None else
                   {case_id: config.n_cases[case_id]})
        log_photon = [7]

    elif mode == "convergence":
        if case_id not in (None, "B"):
            raise ValueError("Convergence uses Case B only")
        if tissue_model != "Ge" and test_dir is None:
            raise ValueError("Production convergence uses Ge only to protect existing results")
        # Existing convergence runs may use a different detector grid.
        # Do not overwrite or resume incompatible reference data.
        if test_dir is None:
            root = validation_DIR / "convergence_results"
            for path in root.glob("photons_*/mean_metrics/Metric_Mean_dA_dCg_total.csv"):
                saved_sds = list(pd.read_csv(path, index_col="Wavelength (nm)", nrows=0).columns)
                if saved_sds != list(config.sds_mm):
                    raise ValueError(
                        "Existing convergence results use a different SDS grid. "
                        "Restore the original grid or use a separate results directory."
                    )
        n_cases = {"B": config.n_cases["B"]}
        log_photon = range(2,9)
    
    else:
        raise ValueError("Invalid mode")
    #Simulation testing mode for pytest
    if test_dir is not None:

        wavelength_range = [1450]

        if mode == "convergence":
            log_photon = [4, 5]
        else:
            log_photon = [4]

        if mode == "refractive_index" and case_id is None:
            n_cases = {
                key: n_cases[key]
                for key in ["B", "E"]
            }

    for case in n_cases.values():
      
        for i in log_photon:
            photon_count = 10**i
            #Default directory to save results is hardware_DIR
            
            if test_dir is not None:
                results_DIR = (
                    Path(test_dir)
                    / mode
                    / tissue_model
                    / f"epi_n_{case['epi_n']:.3f}"
                    / f"background_n_{case['background_n']:.3f}"
                    / f"photons_{photon_count}"
                )
            elif mode == "convergence":
                results_DIR = (
                    validation_DIR
                    / "convergence_results"
                    / f"photons_{photon_count}"
                )
            elif mode == "refractive_index":
                
                if tissue_model == "constituent":
                    root_DIR = hardware_DIR / "sensor_results_refractive_index"
                else:
                    root_DIR = validation_DIR / "refractive_index_results_Ge"
                
                results_DIR = (
                    root_DIR
                    / f"epi_n_{case['epi_n']:.3f}_background_n_{case['background_n']:.1f}"
                ) 


            mean_metrics_path = results_DIR / "mean_metrics"
            mean_metrics_path.mkdir(parents = True, exist_ok = True)

            error_metrics_path = results_DIR / "error_metrics"
            error_metrics_path.mkdir(parents = True, exist_ok = True)

            checkpoint_dir = results_DIR / "checkpoints"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

            batches = 2 if test_dir is not None else 5
            sds = config.sds_mm.keys()

            batch_metrics = {
                key: [None] * batches
                for key in config.metric_names
            }

            mean_df = dict.fromkeys(batch_metrics, None)
            stderr_df = dict.fromkeys(batch_metrics, None)

            for batch in range(batches):

                batch_dfs = {
                    key: pd.DataFrame(
                        np.nan,
                        index=wavelength_range,
                        columns=sds
                    )
                    for key in batch_metrics
                }

                for sim_wavelength_nm in wavelength_range:
                    checkpoint = checkpoint_dir / f"batch_{batch}_wl_{sim_wavelength_nm}.npz"

                    # Restore completed work before deciding to skip the simulation.
                    if checkpoint.exists() and test_dir is None:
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

                    properties = optical_properties(
                        sim_wavelength_nm,
                        case["epi_n"],
                        case["background_n"],
                        photon_count,
                        tissue_model
                    )
                    
                    # Following Yao 2018 for computing dA/dCg
                    baseline = mc.run_simulation(
                        *[list(layer) for layer in properties]
                    )

                    batch_dfs["dA_dmu_a"].loc[sim_wavelength_nm] = (
                        baseline["mean_path"]["derm_mean_path"]
                        +
                        baseline["mean_path"]["sub_mean_path"]
                        )

                    batch_dfs["dA_dmu_s"].loc[sim_wavelength_nm] = (
                        baseline["dA_dmu_s"]["derm_dA_dmu_s"]
                        +
                        baseline["dA_dmu_s"]["sub_dA_dmu_s"]
                        )

                    batch_dfs["dA_dCg_mu_a"].loc[sim_wavelength_nm] = (
                        baseline["mean_path"]["derm_mean_path"] * gluc.dmu_a_dCg.loc[sim_wavelength_nm]
                        +
                        baseline["mean_path"]["sub_mean_path"] * gluc.dmu_a_dCg.loc[sim_wavelength_nm]
                        )

                    batch_dfs["dA_dCg_mu_s"].loc[sim_wavelength_nm] = (
                        baseline["dA_dmu_s"]["derm_dA_dmu_s"] * gluc.dmu_s_dCg * properties.derm.mu_s
                        +
                        baseline["dA_dmu_s"]["sub_dA_dmu_s"] * gluc.dmu_s_dCg * properties.sub.mu_s
                        )

                    batch_dfs["dA_dCg_total"].loc[sim_wavelength_nm] = (
                        batch_dfs["dA_dCg_mu_a"].loc[sim_wavelength_nm] + batch_dfs["dA_dCg_mu_s"].loc[sim_wavelength_nm]
                        )


                    # Mean photon path lengths
                    batch_dfs["mean_path_glass"].loc[sim_wavelength_nm] = baseline["mean_path"]["glass_mean_path"]
                    batch_dfs["mean_path_epi"].loc[sim_wavelength_nm] = baseline["mean_path"]["epi_mean_path"]
                    batch_dfs["mean_path_derm"].loc[sim_wavelength_nm] = baseline["mean_path"]["derm_mean_path"]
                    batch_dfs["mean_path_sub"].loc[sim_wavelength_nm] = baseline["mean_path"]["sub_mean_path"]
                    batch_dfs["mean_path_total"].loc[sim_wavelength_nm] = baseline["mean_path"]["total_mean_path"]


                    # Tissue scattering Jacobians
                    batch_dfs["epi_dA_dmu_s"].loc[sim_wavelength_nm] = baseline["dA_dmu_s"]["epi_dA_dmu_s"]
                    batch_dfs["derm_dA_dmu_s"].loc[sim_wavelength_nm] = baseline["dA_dmu_s"]["derm_dA_dmu_s"]
                    batch_dfs["sub_dA_dmu_s"].loc[sim_wavelength_nm] = baseline["dA_dmu_s"]["sub_dA_dmu_s"]


                    # Photon path fractions
                    batch_dfs["beta_glass"].loc[sim_wavelength_nm] = baseline["sensitivity"]["glass_sensitivity"]
                    batch_dfs["beta_epi"].loc[sim_wavelength_nm] = baseline["sensitivity"]["epi_sensitivity"]
                    batch_dfs["beta_derm"].loc[sim_wavelength_nm] = baseline["sensitivity"]["derm_sensitivity"]
                    batch_dfs["beta_sub"].loc[sim_wavelength_nm] = baseline["sensitivity"]["sub_sensitivity"]

                    batch_dfs["power_dB"].loc[sim_wavelength_nm] = baseline["power_dB"]


                    # Save all metrics for this wavelength only after they are computed.
                    rows = {
                        name: df.loc[sim_wavelength_nm].to_numpy()
                        for name, df in batch_dfs.items()
                    }
                    temp_checkpoint = checkpoint.with_suffix(".tmp")

                    # Passing an open file avoids NumPy appending an extra .npz suffix.
                    with temp_checkpoint.open("wb") as f:
                        np.savez_compressed(f, **rows)

                    temp_checkpoint.replace(checkpoint)


                # Add wavelength sweep results as a batch entry
                batch_metrics["dA_dCg_total"][batch] = batch_dfs["dA_dCg_total"]
                batch_metrics["dA_dmu_a"][batch] = batch_dfs["dA_dmu_a"]
                batch_metrics["dA_dmu_s"][batch] = batch_dfs["dA_dmu_s"]
                batch_metrics["dA_dCg_mu_a"][batch] = batch_dfs["dA_dCg_mu_a"]
                batch_metrics["dA_dCg_mu_s"][batch] = batch_dfs["dA_dCg_mu_s"]
                batch_metrics["mean_path_glass"][batch] = batch_dfs["mean_path_glass"]
                batch_metrics["mean_path_epi"][batch] = batch_dfs["mean_path_epi"]
                batch_metrics["mean_path_derm"][batch] = batch_dfs["mean_path_derm"]
                batch_metrics["mean_path_sub"][batch] = batch_dfs["mean_path_sub"]
                batch_metrics["mean_path_total"][batch] = batch_dfs["mean_path_total"]
                batch_metrics["epi_dA_dmu_s"][batch] = batch_dfs["epi_dA_dmu_s"]
                batch_metrics["derm_dA_dmu_s"][batch] = batch_dfs["derm_dA_dmu_s"]
                batch_metrics["sub_dA_dmu_s"][batch] = batch_dfs["sub_dA_dmu_s"]
                batch_metrics["beta_glass"][batch] = batch_dfs["beta_glass"]
                batch_metrics["beta_epi"][batch] = batch_dfs["beta_epi"]
                batch_metrics["beta_derm"][batch] = batch_dfs["beta_derm"]
                batch_metrics["beta_sub"][batch] = batch_dfs["beta_sub"]
                batch_metrics["power_dB"][batch] = batch_dfs["power_dB"]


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

