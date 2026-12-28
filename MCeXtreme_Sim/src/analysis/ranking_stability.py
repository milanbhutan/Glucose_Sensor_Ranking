"""Recompute restricted rankings from matching five-batch constituent checkpoints."""
import numpy as np
import pandas as pd
from paths import hardware_DIR
from photon_sim import sim_config as cfg, sim_metrics as metrics
from analysis.paper_metrics import output_folder, rank, compare, reference, verify_baseline

FIELDS = ("dA_dCg_total", "mean_path_epi", "mean_path_derm", "mean_path_sub",
          "derm_dA_dmu_s", "power_dB")


def load_batches(case_id):
    case = cfg.n_cases[case_id]
    name = "epi_n_%.3f_background_n_%.1f" % (case["epi_n"], case["background_n"])
    folder = hardware_DIR / "sensor_results_refractive_index" / name / "checkpoints"
    base = metrics.load_simulation_data(case_id)
    grid = base["dA_dCg_total"]
    arrays = {key: np.empty((5, *grid.shape)) for key in FIELDS}
    for batch in range(5):
        for i, nm in enumerate(grid.index):
            path = folder / f"batch_{batch}_wl_{nm}.npz"
            with np.load(path, allow_pickle=False) as record:
                for key in FIELDS:
                    vector = record[key]
                    if vector.shape != (grid.shape[1],) or not np.isfinite(vector).all():
                        raise ValueError(f"Incompatible {key} at {path}")
                    arrays[key][batch, i] = vector
    for key, array in arrays.items():
        np.testing.assert_allclose(array.mean(0), base[key], rtol=1e-10, atol=1e-12)
    return grid, arrays


def run(out, *, scattering_model="ge", baseline=None, batches=None):
    baseline = reference(scattering_model) if baseline is None else baseline
    variants = {"full": list(range(5))}
    variants.update({f"omit {b}": [i for i in range(5) if i != b] for b in range(5)})
    variants.update({f"batch {b}": [b] for b in range(5)})
    rows = {key: [] for key in variants}
    blood = []
    for case in cfg.n_cases:
        grid, arrays = load_batches(case) if batches is None else batches[case]
        for name, indices in variants.items():
            data = {k: pd.DataFrame(a[indices].mean(0), index=grid.index, columns=grid.columns)
                    for k, a in arrays.items()}
            data["blood_scattering_model"] = scattering_model
            data["dA_dB"] = metrics.blood_interference_calc(case, data=data, scattering_model=scattering_model)
            data["dA_dW"] = metrics.water_interference_calc(case, data=data)
            rows[name].extend(rank(case, data))
            if case == "D" and len(indices) == 1:
                blood.append(data["dA_dB"].loc[1110, "SDS_1.4mm"])
    result = {key: compare(pd.DataFrame(v), baseline) for key, v in rows.items()}
    verify_baseline(result["full"])
    summary = []
    for name, df in result.items():
        both = df.query("B > 0 and W > 0")
        summary.append([name, df.inside.sum(), df.same_pair.sum(), both.inside.sum(),
                        both.wavelength_nm.min(), both.wavelength_nm.max(),
                        both.SDS_mm.min(), both.SDS_mm.max()])
    table = pd.DataFrame(summary, columns="variant inside same_pair both_inside nm_min nm_max sds_min sds_max".split())
    table.to_csv(out / "stability.csv", index=False)
    pd.Series(blood, name="S_B").to_csv(out / "blood_D_1110_1p4.csv", index_label="batch")
    print(table.to_string(index=False))
    print("S_B mean and SE", np.mean(blood), np.std(blood, ddof=1)/np.sqrt(len(blood)))
    combined = pd.concat(result, names=["variant", "row"]).reset_index()
    combined.to_csv(out / "all_omissions.csv", index=False)
    return combined


if __name__ == "__main__":
    run(output_folder())
