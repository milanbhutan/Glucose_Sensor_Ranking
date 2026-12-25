"""Plot the results of sim_gen_refractive_index.py. Run directly in VS Code."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

results_DIR = Path(__file__).resolve().parent / "refractive_index_results"
photon_count = 10**7
sds = "SDS_2.9mm"
# Leave as None for the full wavelength sweep; use [1314, 1450] for that test.
wavelength_range = None
show_stderr = True

# (epidermal refractive index, background refractive index)
cases = {
    "A": (1.370, 1.0),
    "B": (1.370, 1.4),
    "C": (1.466, 1.0),
    "D": (1.466, 1.4),
    "E": (1.400, 1.4),
}

metrics = {
    "mean_path_glass": ("Glass mean path", "Path length (mm)"),
    "beta_glass": ("Glass path fraction", "Fraction of total path (%)"),
    "mean_path_derm": ("Dermal mean path", "Path length (mm)"),
    "mean_path_sub": ("Subcutaneous mean path", "Path length (mm)"),
    "dA_dmu_s_Yao": ("Scattering sensitivity", r"$\partial A/\partial\mu_s$ (mm)"),
    "dA_dCg_total_Yao": ("Total glucose sensitivity", r"$dA/dC_g$ (L/mmol)"),
}


def plot_refractive_index():
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True,
                             layout="constrained")
    handles = []
    expected_wavelengths = (sorted(list(range(1000, 1701, 10)) + [1314])
                            if wavelength_range is None else sorted(set(wavelength_range)))
    for i, (case, (epi_n, background_n)) in enumerate(cases.items()):
        folder = (results_DIR / f"epi_n_{epi_n:.3f}_background_n_{background_n:.1f}"
                  / f"photons_{photon_count}")
        if expected_wavelengths != sorted(list(range(1000, 1701, 10)) + [1314]):
            folder /= "wavelengths_" + "_".join(map(str, expected_wavelengths))
        # Only plot a case when all requested mean and error CSVs are present.
        mean_files = [folder / "mean_metrics" / f"Metric_Mean_{m}.csv" for m in metrics]
        error_files = [folder / "error_metrics" / f"Metric_Error_{m}.csv" for m in metrics]
        if not all(p.is_file() for p in mean_files + error_files):
            print(f"Case {case}: awaiting completed results in {folder}")
            continue
        means = [pd.read_csv(p, index_col="Wavelength (nm)").sort_index() for p in mean_files]
        errors = [pd.read_csv(p, index_col="Wavelength (nm)").sort_index() for p in error_files]
        if any(list(df.index) != expected_wavelengths or sds not in df.columns
               for df in means + errors):
            print(f"Case {case}: incompatible wavelength grid or SDS; skipped")
            continue
        label = f"{case}: epi n={epi_n:.3f}, background n={background_n:.1f}"
        for ax, metric, mean, error in zip(axes.flat, metrics, means, errors):
            scale = 100 if metric == "beta_glass" else 1
            x = mean.index.to_numpy(dtype=float)
            y = mean[sds].to_numpy(dtype=float) * scale
            se = error[sds].to_numpy(dtype=float) * scale
            y[~np.isfinite(y)] = np.nan
            se[(~np.isfinite(se)) | (se < 0)] = np.nan
            line, = ax.plot(x, y, color=f"C{i}", label=label, linewidth=1.7,
                            marker="o" if len(x) < 5 else None)
            if show_stderr:
                ax.fill_between(x, y - se, y + se, color=line.get_color(), alpha=0.13)
            if metric == next(iter(metrics)):
                handles.append(line)
        print(f"Case {case}: plotted {len(expected_wavelengths)} wavelengths")

    if not handles:
        plt.close(fig)
        print("No completed cases to plot. Run sim_gen_refractive_index.py first, "
              "or check photon_count and wavelength_range above.")
        return

    for ax, (metric, (title, ylabel)) in zip(axes.flat, metrics.items()):
        ax.set(title=title, ylabel=ylabel)
        ax.grid(alpha=0.25)
        if metric in ("dA_dmu_s_Yao", "dA_dCg_total_Yao"):
            ax.axhline(0, color="0.4", linewidth=0.8, linestyle=":")
        if metric == "beta_glass":
            ax.set_ylim(0, 100)
    for ax in axes[-1]:
        ax.set_xlabel("Wavelength (nm)")
    axes[0, 0].legend(handles=handles, fontsize=8)
    uncertainty = " | shading: +/- 1 SE" if show_stderr else ""
    fig.suptitle(f"Refractive index sensitivity | {sds} | N={photon_count:,} per batch"
                 f" | glass n=1.4{uncertainty}")
    plt.show()


if __name__ == "__main__":
    plot_refractive_index()
