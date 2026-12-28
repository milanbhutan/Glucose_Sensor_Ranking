"""Section V-B. Perturb only a copy of the absorption slope, holding transport fixed."""
import numpy as np
import pandas as pd
from tissue_model import glucose_effects
from photon_sim import sim_config, sim_metrics
from analysis.paper_metrics import rank, reference, compare, verify_baseline, output_folder

INTERVALS = [(940, 1050), (980, 1040), (940, 1100)]


def run(out, *, scattering_model="ge", baseline=None):
    baseline = reference(scattering_model) if baseline is None else baseline
    original = glucose_effects.dmu_a_dCg.copy(deep=True)
    slopes = {"original": original}
    for lo, hi in INTERVALS:
        trial = original.copy()
        trial.loc[lo:hi] = np.interp(original.loc[lo:hi].index, [lo, hi], original.loc[[lo, hi]])
        slopes[f"{lo}-{hi}"] = trial
    pd.DataFrame(slopes).to_csv(out / "absorption_slopes.csv")
    rows = {key: [] for key in slopes}
    for case in sim_config.n_cases:
        base = sim_metrics.load_case_metrics(case, scattering_model=scattering_model)
        jac = base["dA_dmu_a"]
        for key, slope in slopes.items():
            absorption = jac.mul(slope.loc[jac.index], axis=0)
            total = absorption + base["dA_dCg_mu_s"]
            if key == "original":
                np.testing.assert_allclose(total, base["dA_dCg_total"], atol=1e-12, rtol=1e-10)
            trial = dict(base, dA_dCg_total=total, dA_dCg_mu_a=absorption)
            rows[key].extend(rank(case, trial))
    results = {key: compare(pd.DataFrame(v), baseline) for key, v in rows.items()}
    verify_baseline(results["original"])
    pd.testing.assert_series_equal(original, glucose_effects.dmu_a_dCg)
    all_rows = pd.concat(results, names=["interval", "row"])
    all_rows.to_csv(out / "interpolation.csv")
    summary = all_rows.groupby(level=0)[["same_pair", "inside"]].sum()
    summary.to_csv(out / "interpolation_summary.csv")
    print(summary)
    return summary


if __name__ == "__main__":
    run(output_folder())
