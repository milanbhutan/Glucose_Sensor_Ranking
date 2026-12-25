import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import model_validation.tissue_params_Ge_2024 as params_Ge
import photon_sim.monte_carlo as mc
import photon_sim.sim_config as config
import tissue_model.glucose_effects as gluc

validation_DIR = Path(__file__).resolve().parent
results_DIR = validation_DIR / "refractive_index_results"
photon_count = 10**7
batches = 5
full_wavelength_range = sorted(list(range(1000, 1701, 10)) + [1314])
wavelength_range = full_wavelength_range.copy()  # Or [1314, 1450] for a quick test.
sds = ["SDS_1.7mm", "SDS_2.0mm", "SDS_2.3mm", "SDS_2.6mm", "SDS_2.9mm"]
# (epidermal n, background n); all other Iino optical properties stay fixed.
cases = {"A": (1.370, 1.0), "B": (1.370, 1.4),
         "C": (1.466, 1.0), "D": (1.466, 1.4),
         "E": (1.4, 1.4)}

metric_names = (
    "dA_dmu_a_Yao", "dA_dmu_s_Yao", "dA_dCg_mu_a_Yao",
    "dA_dCg_mu_s_Yao", "dA_dCg_total_Yao",
    "mean_path_glass", "mean_path_epi", "mean_path_derm", "mean_path_sub",
    "mean_path_total", "epi_dA_dmu_s", "derm_dA_dmu_s", "sub_dA_dmu_s",
    "beta_glass", "beta_epi", "beta_derm", "beta_sub", "power_dB",
)


def optical_properties(wavelength, epi_n):
    """Same optical properties as sim_gen_comparison.py, except epidermal n."""
    return [
        [params_Ge.glass_mu_a_sim, params_Ge.glass_mu_s_sim,
         params_Ge.glass_g_sim, params_Ge.glass_n_sim],
        [params_Ge.epi_mu_a_sim.loc[wavelength], params_Ge.epi_mu_s_sim.loc[wavelength],
         params_Ge.epi_g_sim.loc[wavelength], epi_n],
        [params_Ge.derm_mu_a_sim.loc[wavelength], params_Ge.derm_mu_s_sim.loc[wavelength],
         params_Ge.derm_g_sim.loc[wavelength], params_Ge.derm_n_sim],
        [params_Ge.sub_mu_a_sim.loc[wavelength], params_Ge.sub_mu_s_sim.loc[wavelength],
         params_Ge.sub_g_sim.loc[wavelength], params_Ge.sub_n_sim],
    ]


def calculate_metrics(baseline, wavelength):
    """Unchanged two-layer Yao sensitivity equations; all 18 existing metrics."""
    path = baseline["mean_path"]
    jac = baseline["dA_dmu_s"]
    beta = baseline["sensitivity"]
    absorption = path["derm_mean_path"] + path["sub_mean_path"]
    scattering = jac["derm_dA_dmu_s"] + jac["sub_dA_dmu_s"]
    glucose_abs = absorption * gluc.dmu_a_dCg.loc[wavelength]
    glucose_scat = (
        jac["derm_dA_dmu_s"] * params_Ge.derm_mu_s_sim.loc[wavelength] * gluc.dmu_s_dCg
        + jac["sub_dA_dmu_s"] * params_Ge.sub_mu_s_sim.loc[wavelength] * gluc.dmu_s_dCg
    )
    rows = {
        "dA_dmu_a_Yao": absorption,
        "dA_dmu_s_Yao": scattering,
        "dA_dCg_mu_a_Yao": glucose_abs,
        "dA_dCg_mu_s_Yao": glucose_scat,
        "dA_dCg_total_Yao": glucose_abs + glucose_scat,
        "mean_path_total": path["total_mean_path"],
        "power_dB": baseline["power_dB"],
    }
    for layer in ("glass", "epi", "derm", "sub"):
        rows[f"mean_path_{layer}"] = path[f"{layer}_mean_path"]
        rows[f"beta_{layer}"] = beta[f"{layer}_sensitivity"]
    for layer in ("epi", "derm", "sub"):
        rows[f"{layer}_dA_dmu_s"] = jac[f"{layer}_dA_dmu_s"]
    return validate_rows(rows)


def validate_rows(rows):
    if set(rows) != set(metric_names):
        raise ValueError("Unexpected metric names in simulation/checkpoint")
    result = {name: np.asarray(rows[name], dtype=float) for name in metric_names}
    for name, row in result.items():
        if row.shape != (len(sds),):
            raise ValueError(f"Unexpected detector count for {name}: {row.shape}")
    # Preserve nonfinite results rather than treating zero detected photons as zero sensitivity.
    return result


def check_geometry():
    expected = {"glass_thickness_mm": .2, "epi_thickness_mm": .1,
                "derm_thickness_mm": 1., "sub_thickness_mm": 10., "vox_size_mm": .1}
    for key, value in expected.items():
        if not np.isclose(getattr(config, key), value):
            raise ValueError(f"Expected {key}={value} for this Ge comparison; got {getattr(config, key)}")
    if not np.isclose(params_Ge.glass_n_sim, 1.4):
        raise ValueError("This experiment requires glass n=1.4")
    if not (np.isclose(params_Ge.derm_n_sim, 1.37) and np.isclose(params_Ge.sub_n_sim, 1.37)):
        raise ValueError("This experiment requires fixed Iino dermal and subcutaneous n=1.37")


def metadata(case, epi_n, background_n, photons, n_batches, wavelengths):
    # Capture inputs that would invalidate a resumed run if changed.
    geometry_keys = ("glass_thickness_mm", "epi_thickness_mm", "derm_thickness_mm",
                     "sub_thickness_mm", "vox_size_mm", "vox_x", "vox_y", "vox_z",
                     "bot_glass_depth_vox", "bot_epi_depth_vox", "bot_derm_depth_vox",
                     "bot_sub_depth_vox", "src_x_vox", "src_y_vox", "src_z_vox",
                     "det_x_vox", "det_y_vox", "det_z_vox", "det_r_vox", "ring_half_width_mm")
    return {
        "schema": 1, "case": case, "epidermis_n": epi_n, "background_n": background_n,
        "glass_n": float(params_Ge.glass_n_sim), "photons": photons, "batches": n_batches,
        "wavelengths_nm": wavelengths, "sds_mm": {k: float(config.sds_mm[k]) for k in sds},
        "geometry": {k: float(getattr(config, k)) for k in geometry_keys},
        "optical_properties": {str(w): [[float(x) for x in layer] for layer in optical_properties(w, epi_n)]
                               for w in wavelengths},
        "glucose_absorption": {str(w): float(gluc.dmu_a_dCg.loc[w]) for w in wavelengths},
        "relative_glucose_scattering": float(gluc.dmu_s_dCg),
        "monte_carlo_sha256": hashlib.sha256(Path(mc.__file__).read_bytes()).hexdigest(),
        "metrics": list(metric_names),
    }


def verify_metadata(folder, expected):
    path = folder / "config.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        # The previous driver recorded its own hash. Ignore that field so
        # editing the run settings or removing CLI options does not block resuming.
        saved.pop("driver_sha256", None)
        if saved != expected:
            raise ValueError(f"Configuration changed for {folder}. Preserve/rename that run before restarting.")
    else:
        if any(folder.iterdir()):
            raise ValueError(f"Existing results without configuration metadata: {folder}")
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(expected, indent=2), encoding="utf-8")
        temp.replace(path)


def run_case(case, photons, n_batches, wavelengths, root):
    epi_n, background_n = cases[case]
    config.photon_count = photons
    config.background_n = background_n  # read dynamically inside mc.run_simulation()
    folder = root / f"epi_n_{epi_n:.3f}_background_n_{background_n:.1f}" / f"photons_{photons}"
    if wavelengths != full_wavelength_range:
        folder /= "wavelengths_" + "_".join(map(str, wavelengths))
    folder.mkdir(parents=True, exist_ok=True)
    verify_metadata(folder, metadata(case, epi_n, background_n, photons, n_batches, wavelengths))
    mean_path, error_path, checkpoint_dir = (folder / p for p in ("mean_metrics", "error_metrics", "checkpoints"))
    for p in (mean_path, error_path, checkpoint_dir):
        p.mkdir(exist_ok=True)
    values = {name: np.full((n_batches, len(wavelengths), len(sds)), np.nan) for name in metric_names}
    print(f"\nCase {case}: epidermis n={epi_n}, background n={background_n}, N={photons:,}", flush=True)
    for batch in range(n_batches):
        for wi, w in enumerate(wavelengths):
            checkpoint = checkpoint_dir / f"batch_{batch}_wl_{w}.npz"
            if checkpoint.exists():
                with np.load(checkpoint, allow_pickle=False) as saved:
                    rows = validate_rows({name: saved[name] for name in saved.files})
                print(f"Restored batch {batch}, {w} nm", flush=True)
            else:
                print(f"Simulating batch {batch}, {w} nm", flush=True)
                baseline = mc.run_simulation(*optical_properties(w, epi_n))
                rows = calculate_metrics(baseline, w)
                if not all(np.isfinite(row).all() for row in rows.values()):
                    print(f"Warning: nonfinite metrics in batch {batch}, {w} nm", flush=True)
                temp = checkpoint.with_suffix(".tmp")
                with temp.open("wb") as f:
                    np.savez(f, **rows)
                temp.replace(checkpoint)
            for name, row in rows.items():
                values[name][batch, wi] = row
    for name, arr in values.items():
        # Same aggregation as sim_gen_comparison.py; invalid batches propagate.
        for dest, prefix, data in (
            (mean_path, "Mean", np.mean(arr, axis=0)),
            (error_path, "Error", np.std(arr, axis=0, ddof=1) / np.sqrt(n_batches)),
        ):
            path = dest / f"Metric_{prefix}_{name}.csv"
            temp = path.with_suffix(".tmp")
            pd.DataFrame(data, index=wavelengths, columns=sds).to_csv(temp, index_label="Wavelength (nm)")
            temp.replace(path)
    print(f"Completed {folder}", flush=True)


def main():
    wavelengths = sorted(set(wavelength_range))
    if photon_count < 1 or batches < 2 or not wavelengths or not all(1000 <= w <= 1700 for w in wavelengths):
        raise ValueError("Use positive photon count, at least two batches and wavelengths within 1000–1700 nm")
    check_geometry()
    # Keep the same five rings and collection radius as the existing comparison.
    original = {k: getattr(config, k) for k in ("sds_mm", "ring_inner_rad", "ring_outer_rad", "photon_count", "background_n")}
    try:
        config.sds_mm = {name: config.sds_mm[name] for name in sds}
        config.ring_inner_rad = [v - config.ring_half_width_mm for v in config.sds_mm.values()]
        config.ring_outer_rad = [v + config.ring_half_width_mm for v in config.sds_mm.values()]
        print(f"Requested {len(cases)*len(wavelengths)*batches} calls before checkpoint restoration")
        for case in cases:
            run_case(case, photon_count, batches, wavelengths, results_DIR)
    finally:
        for key, value in original.items():
            setattr(config, key, value)


if __name__ == "__main__":
    main()
