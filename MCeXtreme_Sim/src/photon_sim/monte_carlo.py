import pmcx
import numpy as np
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import tissue_model.tissue_params as config
import photon_sim.sim_config as config


Nx, Ny, Nz = config.vox_x, config.vox_y, config.vox_z

vol = np.zeros((Nx, Ny, Nz), dtype = np.uint8)
vol[:,
    :,
    0 : config.bot_glass_depth_vox
    ] = 1

vol[:,
    :,
    config.bot_glass_depth_vox : config.bot_epi_depth_vox
    ] = 2

vol[:,
    :,
    config.bot_epi_depth_vox : config.bot_derm_depth_vox
    ] = 3

vol[:,
    :,
    config.bot_derm_depth_vox : config.bot_sub_depth_vox
    ] = 4




def run_simulation(
        glass_optic_params, 
        epi_optic_params, 
        derm_optic_params, 
        sub_optic_params
        )-> dict:    
    # =========================================
    # MCeXtreme Simulation
    # =========================================

    # Format: [mu_a, mu_s, g, n]
    
    background_optic_params = [0.0, 0.0, 1.0, config.background_n]

    # Define simulation values
    prop = [
        background_optic_params,
        glass_optic_params,
        epi_optic_params,
        derm_optic_params,
        sub_optic_params
    ]


    sim_config_MCX = {
        "nphoton": config.photon_count, # 1e9: 57 seconds
        "vol": vol,
        "prop": prop,
        "srcpos": [config.src_x_vox, config.src_y_vox, config.src_z_vox],
        "srcdir": [0, 0, 1],
        "detpos": [
            [config.det_x_vox, config.det_y_vox, config.det_z_vox, config.det_r_vox], 
            ],
        "tstart": 0,
        "tend": 10e-9,
        "tstep": 10e-9,
        "unitinmm": config.vox_size_mm,
        "autopilot": 1,
        "gpuid": 1,
        "issrcfrom0": 1,
        "issavedet": 1,
        "issaveseed": 0,
        "issave2pt": 0,
        "maxdetphoton": config.photon_count,
        "seed": -1,
        "savedetflag" : "dspxv"
    }


    # Run simulation
    sim_out = pmcx.mcxlab(sim_config_MCX)

    detp = sim_out["detp"]
    positions = np.asarray(detp["p"]) * config.vox_size_mm
    paths = np.asarray(detp["ppath"]) * config.vox_size_mm
    directions = np.asarray(detp["v"])
    exit_angles = np.degrees(
    np.arccos(np.clip(-directions[:, 2], -1, 1))
    )

    dx = config.src_x_mm - positions[:, 0]
    dy = config.src_y_mm - positions[:, 1]
    r = np.sqrt(dx**2 + dy**2)
    weights = pmcx.detweight(detp)
    nscatter = np.asarray(detp["nscat"])

    rings = [
        (r >= inner) & (r <= outer) 
        for (inner, outer) in zip(config.ring_inner_rad, config.ring_outer_rad)
    ]
    num_rings = len(rings)

    metrics = {
        "absorbance": np.zeros(num_rings),
        "mean_path": 
            {
                "glass_mean_path": np.zeros(num_rings),
                "epi_mean_path": np.zeros(num_rings),
                "derm_mean_path": np.zeros(num_rings),
                "sub_mean_path": np.zeros(num_rings),
                "total_mean_path": np.zeros(num_rings),
            },
        "dA_dmu_s":
            {
                "epi_dA_dmu_s": np.zeros(num_rings),
                "derm_dA_dmu_s": np.zeros(num_rings),
                "sub_dA_dmu_s": np.zeros(num_rings),
            },
        "sensitivity": 
            {
                "glass_sensitivity": np.zeros(num_rings),
                "epi_sensitivity": np.zeros(num_rings),
                "derm_sensitivity": np.zeros(num_rings),
                "sub_sensitivity": np.zeros(num_rings),
            },
        "power_dB": np.zeros(num_rings)
        
    }

    metrics["photons"] = {
        "weights": [None] * num_rings,
        "exit_angles": [None] * num_rings,
        "positions_mm": [None] * num_rings,
        "directions": [None] * num_rings,
        "paths_mm": [None] * num_rings,
        "nscatter": [None] * num_rings
    }

    SDS_idx = 0
    for ring in rings:
        R = weights[ring].sum() / sim_config_MCX["nphoton"]
        power_dB = 10 * np.log10(R)
        A = -np.log(R)

        # From Yao 2018
        glass_mean_path = (weights[ring] * paths[ring, 0]).sum() / weights[ring].sum()
        epi_mean_path = (weights[ring] * paths[ring, 1]).sum() / weights[ring].sum()
        derm_mean_path = (weights[ring] * paths[ring, 2]).sum() / weights[ring].sum()
        sub_mean_path = (weights[ring] * paths[ring, 3]).sum() / weights[ring].sum()
        
        total_path = glass_mean_path + epi_mean_path + derm_mean_path + sub_mean_path

        epi_dA_dmu_s = epi_mean_path - ((weights[ring] * nscatter[ring, 1]).sum() / weights[ring].sum()) / epi_optic_params[1]
        derm_dA_dmu_s = derm_mean_path - ((weights[ring] * nscatter[ring, 2]).sum() / weights[ring].sum()) / derm_optic_params[1]
        sub_dA_dmu_s = sub_mean_path - ((weights[ring] * nscatter[ring, 3]).sum() / weights[ring].sum()) / sub_optic_params[1]

        glass_sensitivity = glass_mean_path / total_path
        epi_sensitivity = epi_mean_path / total_path
        derm_sensitivity = derm_mean_path / total_path
        sub_sensitivity = sub_mean_path / total_path

        metrics["absorbance"][SDS_idx] = A
        metrics["power_dB"][SDS_idx] = power_dB

        metrics["mean_path"]["glass_mean_path"][SDS_idx] = glass_mean_path
        metrics["mean_path"]["epi_mean_path"][SDS_idx] = epi_mean_path
        metrics["mean_path"]["derm_mean_path"][SDS_idx] = derm_mean_path
        metrics["mean_path"]["sub_mean_path"][SDS_idx] = sub_mean_path
        metrics["mean_path"]["total_mean_path"][SDS_idx] = total_path

        metrics["dA_dmu_s"]["epi_dA_dmu_s"][SDS_idx] = epi_dA_dmu_s
        metrics["dA_dmu_s"]["derm_dA_dmu_s"][SDS_idx] = derm_dA_dmu_s
        metrics["dA_dmu_s"]["sub_dA_dmu_s"][SDS_idx] = sub_dA_dmu_s

        metrics["sensitivity"]["glass_sensitivity"][SDS_idx] = glass_sensitivity
        metrics["sensitivity"]["epi_sensitivity"][SDS_idx] = epi_sensitivity
        metrics["sensitivity"]["derm_sensitivity"][SDS_idx] = derm_sensitivity
        metrics["sensitivity"]["sub_sensitivity"][SDS_idx] = sub_sensitivity

        metrics["photons"]["weights"][SDS_idx] = weights[ring]
        metrics["photons"]["exit_angles"][SDS_idx] = exit_angles[ring]
        metrics["photons"]["positions_mm"][SDS_idx] = positions[ring]
        metrics["photons"]["directions"][SDS_idx] = directions[ring]
        metrics["photons"]["paths_mm"][SDS_idx] = paths[ring]
        metrics["photons"]["nscatter"][SDS_idx] = nscatter[ring]

        SDS_idx += 1

    return metrics