"""Published benchmark for the Yao-only Ge reproduction (read-only analysis).

Copy this file and the three ge2024_fig*.csv files into model_validation/.
Run after sim_gen_comparison.py finishes the selected photon count.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

validation_DIR = Path(__file__).resolve().parent
results_DIR = validation_DIR / "convergence_results"
photon_count = None  # Auto-select highest completed full-spectrum run; or set an integer photon count here.
batches = 5
sds = "SDS_2.9mm"  # Figure 5 reference CSV was digitized at this SDS only.
sds_short, sds_long = "SDS_1.7mm", "SDS_2.0mm"
wl_col = "Wavelength (nm)"

methods = {
    "Yao": ("This model (Yao 2018)", "tab:orange", "--"),
}
metrics = [
    ("dA_dmu_a", r"$\partial A/\partial\mu_a$ (mm)", "(a) Absorption sensitivity"),
    ("dA_dmu_s", r"$\partial A/\partial\mu_s$ (mm)", "(b) Scattering sensitivity"),
    ("dA_dCg_mu_a", r"$S_{\mu_a}$ (L/mmol)", "(c) Glucose: absorption"),
    ("dA_dCg_mu_s", r"$S_{\mu_s}$ (L/mmol)", "(d) Glucose: scattering"),
    ("dA_dCg_total", r"$dA/dC_g$ (L/mmol)", "(e) Total glucose sensitivity"),
]


def select_photon_count(root, requested=None):
    """Only select a full-spectrum run with all five required mean CSVs.

    Do not use an incomplete high-count checkpoint directory or mix runs.
    """
    expected_wl = sorted(list(range(1000, 1701, 10)) + [1314])
    expected_sds = ["SDS_1.7mm", "SDS_2.0mm", "SDS_2.3mm", "SDS_2.6mm", "SDS_2.9mm"]
    candidates = []
    for folder in root.glob("photons_*"):
        if folder.is_dir() and folder.name.removeprefix("photons_").isdigit():
            candidates.append(int(folder.name.removeprefix("photons_")))
    if requested is not None:
        candidates = [requested]
    for n in sorted(candidates, reverse=True):
        valid = True
        for metric, _, _ in metrics:
            path = root / f"photons_{n}" / "mean_metrics" / f"Metric_Mean_{metric}_Yao.csv"
            if not path.is_file():
                valid = False
                break
            df = pd.read_csv(path, index_col=wl_col).sort_index()
            if (list(df.index) != expected_wl or list(df.columns) != expected_sds
                    or not np.isfinite(df.to_numpy(dtype=float)).all()):
                valid = False
                break
        if valid:
            print(f"Using completed full-spectrum run: N={n:,} in {root}")
            return n
        print(f"Skipping N={n:,}: missing/incomplete/nonfinite mean CSVs")
    raise FileNotFoundError(f"No completed full-spectrum Yao run in {root} for requested N={requested}")


def load_metric(metric, method):
    path = (results_DIR / f"photons_{photon_count}" / "mean_metrics"
            / f"Metric_Mean_{metric}_{method}.csv")
    if not path.is_file():
        print(f"Awaiting {path.name} at N={photon_count:,}")
        return None
    df = pd.read_csv(path, index_col=wl_col).sort_index()
    df.index = pd.to_numeric(df.index)
    if df.index.has_duplicates:
        raise ValueError(f"Duplicate wavelengths in {path}")
    return df.replace([np.inf, -np.inf], np.nan)


def interpolate(series, wavelengths):
    """Linear interpolation, no extrapolation or bridging NaN endpoints."""
    return np.interp(wavelengths, series.index.to_numpy(dtype=float),
                     series.to_numpy(dtype=float), left=np.nan, right=np.nan)


def errors(reference, estimate):
    reference, estimate = np.asarray(reference), np.asarray(estimate)
    valid = np.isfinite(reference) & np.isfinite(estimate)
    if not valid.any():
        return {"n": 0, "RMSE": np.nan, "NRMSE_percent": np.nan}
    rmse = np.sqrt(np.mean((estimate[valid] - reference[valid])**2))
    scale = np.sqrt(np.mean(reference[valid]**2))
    return {"n": int(valid.sum()), "RMSE": rmse,
            "NRMSE_percent": 100 * rmse / scale if scale > 0 else np.nan}


def plot_published_comparison():
    """Ge Figure 5: published and Yao curves at 2.9 mm, five matched quantities."""
    if sds != "SDS_2.9mm":
        raise ValueError("Figure 5 CSV is for 2.9 mm only.")
    ref = pd.read_csv(validation_DIR / "ge2024_fig5_sds29.csv", index_col=wl_col)
    fig = plt.figure(figsize=(14, 8), layout="constrained")
    gs = fig.add_gridspec(4, 3)
    axes = [fig.add_subplot(gs[0:2, 0]), fig.add_subplot(gs[2:4, 0]),
            fig.add_subplot(gs[0:2, 1]), fig.add_subplot(gs[2:4, 1]),
            fig.add_subplot(gs[1:3, 2])]
    stats = []
    for ax, (metric, ylabel, title) in zip(axes, metrics):
        ax.plot(ref.index, ref[metric], color="0.2", marker="o", ms=3,
                lw=1.1, label="Ge 2024 published MC (digitized)")
        missing = []
        for method, (label, color, style) in methods.items():
            df = load_metric(metric, method)
            if df is None:
                missing.append(method)
                continue
            ax.plot(df.index, df[sds], color=color, ls=style, lw=1.5, label=label)
            stats.append({"metric": metric, "method": method,
                          **errors(ref[metric], interpolate(df[sds], ref.index))})
        if missing:
            ax.text(.03, .03, "Awaiting: " + ", ".join(missing),
                    transform=ax.transAxes, color="0.4", fontsize=9)
        ax.set(title=title, ylabel=ylabel, xlabel="Wavelength (nm)", xlim=(1000, 1700))
        ax.grid(alpha=.25)
    for ax in (axes[0], axes[2]):
        ax.set_xlabel("")
        ax.tick_params(labelbottom=False)
    # Use a single legend outside the axes; labels come from the actual curves.
    axes[4].legend(loc="best", fontsize=8, framealpha=.9)
    fig.suptitle(f"Published simulation benchmark | SDS 2.9 mm | N={photon_count:,} per batch")
    if stats:
        print("\nFigure 5: errors vs digitized published MC at original marker wavelengths")
        print(pd.DataFrame(stats).to_string(index=False, float_format=lambda v: f"{v:.5g}"))
    return fig


def differential_batch_se(method, wavelengths, mean_df):
    """Compute paired SDS differences per independent batch, then their SE.

    Interpolate each batch before computing SE; preserves correlations between
    SDSs and the interpolation endpoints. Never subtract marginal SEs.
    Checkpoint columns follow sim_gen_comparison.py's five-SDS order.
    """
    expected = ["SDS_1.7mm", "SDS_2.0mm", "SDS_2.3mm", "SDS_2.6mm", "SDS_2.9mm"]
    if list(mean_df.columns) != expected:
        raise ValueError("Unexpected SDS order; verify checkpoint column mapping.")
    index = mean_df.index.to_numpy(dtype=float)
    folder = results_DIR / f"photons_{photon_count}" / "checkpoints"
    key = f"dA_dCg_total_{method}"
    per_batch = []
    for batch in range(batches):
        values = []
        for wavelength in index:
            path = folder / f"batch_{batch}_wl_{int(wavelength)}.npz"
            if not path.is_file():
                print(f"Paired SE unavailable: missing {path.name}")
                return None
            with np.load(path, allow_pickle=False) as saved:
                row = saved[key]
                if row.shape != (len(expected),):
                    raise ValueError(f"Unexpected checkpoint shape: {path}")
                values.append(row[1] - row[0])
        per_batch.append(interpolate(pd.Series(values, index=index), wavelengths))
    a = np.asarray(per_batch)
    target = interpolate(mean_df[sds_long] - mean_df[sds_short], wavelengths)
    if not np.allclose(a.mean(axis=0), target, rtol=1e-7, atol=1e-12, equal_nan=True):
        raise ValueError("Checkpoint and exported mean differ; verify run provenance.")
    return np.std(a, axis=0, ddof=1) / np.sqrt(batches)


def plot_experimental_comparison():
    """Ge Figure 6(f): differential absorbance sensitivity, not single SDS."""
    exp = pd.read_csv(validation_DIR / "ge2024_fig6f_experimental.csv", index_col=wl_col)
    published = pd.read_csv(validation_DIR / "ge2024_fig6f_mc.csv", index_col=wl_col)
    wavelengths = exp.index.to_numpy(dtype=float)
    ref = exp["experimental_mean"].to_numpy()
    fig, ax = plt.subplots(figsize=(9, 5.4), layout="constrained")
    ax.plot(published.index, published["published_MC"], color="0.45", ls=":",
            marker="s", ms=3, lw=1.5, label="Ge 2024 published MC (digitized)")
    # Published bar endpoints are digitized; their statistical definition is
    # not assumed. For 1314 and 1550 nm, the textual mean takes precedence.
    ax.errorbar(wavelengths, ref,
                yerr=[ref - exp["bar_lower"], exp["bar_upper"] - ref],
                color="black", fmt="o", ms=5, capsize=4, lw=1.2,
                label="Ge 2024 human measurements (reported/digitized bars)", zorder=5)
    table = pd.DataFrame({"Ge_experiment": ref, "Ge_MC": interpolate(published["published_MC"], wavelengths)}, index=exp.index)
    stats, missing = [], []
    for method, (label, color, style) in methods.items():
        df = load_metric("dA_dCg_total", method)
        if df is None:
            missing.append(method)
            continue
        diff = df[sds_long] - df[sds_short]
        at_exp = interpolate(diff, wavelengths)
        ax.plot(diff.index, diff, color=color, ls=style, lw=1.6, label=label)
        se = differential_batch_se(method, wavelengths, df)
        ax.errorbar(wavelengths, at_exp, yerr=se, color=color, fmt=".", ms=6,
                    capsize=3, lw=1, label="Model mean ± MC SE" if se is not None else "_nolegend_")
        table[method + "_mean"] = at_exp
        table[method + "_SE"] = se if se is not None else np.nan
        stats.append({"method": method, **errors(ref, at_exp)})
        print("Differential RMSE vs published MC:", errors(published["published_MC"], interpolate(diff, published.index)))
    if missing:
        ax.text(.03, .04, "Awaiting simulation CSVs: " + ", ".join(missing),
                transform=ax.transAxes, fontsize=9, color="0.4")
    ax.axhline(0, color="0.7", lw=.7)
    ax.set(xlabel="Wavelength (nm)", ylabel=r"$d[A(2.0)-A(1.7)]/dC_g$ (L/mmol)",
           title=f"Human-experiment benchmark | N={photon_count:,} per batch",
           xlim=(990, 1710))
    ax.grid(alpha=.25)
    ax.legend(fontsize=8, loc="best")
    print("\nFigure 6(f): values at the six nominal experimental wavelengths (L/mmol)")
    print(table.to_string(float_format=lambda v: f"{v:.6g}"))
    if stats:
        print("\nErrors vs human means (1314 nm is a calibration-consistency point)")
        print(pd.DataFrame(stats).to_string(index=False, float_format=lambda v: f"{v:.5g}"))
        mask = wavelengths != 1314
        print("\nErrors excluding 1314 nm:")
        for method in methods:
            if method + "_mean" in table:
                print(method, errors(ref[mask], table[method + "_mean"].to_numpy()[mask]))
    return fig


if __name__ == "__main__":
    photon_count = select_photon_count(results_DIR, photon_count)
    fig_published = plot_published_comparison()
    fig_experimental = plot_experimental_comparison()
    plt.show()
