from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

validation_DIR = Path(__file__).resolve().parent
results_DIR = validation_DIR / "convergence_results"
photon_counts = [10**i for i in range(2, 9)]
sds = "SDS_2.9mm"
metric = "dA_dCg_total"


def load_metric(root, photons, kind, selected_sds):
    folder, prefix = ("mean_metrics", "Mean") if kind == "mean" else ("error_metrics", "Error")
    path = root / f"photons_{photons}" / folder / f"Metric_{prefix}_{metric}.csv"
    if not path.is_file():
        return None
    df = pd.read_csv(path, index_col="Wavelength (nm)")
    df.index = pd.to_numeric(df.index)
    if df.index.has_duplicates:
        raise ValueError(f"Duplicate wavelengths: {path}")
    series = df[selected_sds].sort_index().replace([np.inf, -np.inf], np.nan)
    return series


def plot_convergence(root=results_DIR, selected_sds=sds):
    root = Path(root)

    fig, (ax_mean, ax_se) = plt.subplots(
        1, 2,
        figsize=(12, 5),
        layout="constrained"
    )

    means = {}
    sem_summary = []

    colors = plt.cm.tab10.colors

    for i, photons in enumerate(photon_counts):

        mean = load_metric(
            root, photons, "mean", selected_sds
        )

        sem = load_metric(
            root, photons, "error", selected_sds
        )

        if mean is None:
            continue

        means[photons] = mean

        # Plot 1: Overlaid glucose sensitivity curves
        if photons >= 10**3:
            ax_mean.plot(
                mean.index,
                mean,
                color=colors[i],
                linewidth=1.5,
                label=rf"$10^{{{i+2}}}$"
            )

        # Calculate standard error statistics
        if sem is not None:

            sem = sem.reindex(mean.index)

            valid = (
                mean.notna()
                & sem.notna()
                & (sem >= 0)
            )

            if valid.any():

                e = sem[valid].to_numpy()

                sem_summary.append((
                    photons,
                    np.median(e),
                    np.percentile(e, 90),
                    int(valid.sum())
                ))

    # =========================================
    # Plot 1: Glucose sensitivity convergence
    # =========================================

    ax_mean.set_title("Glucose Sensitivity Convergence")
    ax_mean.set_xlabel("Wavelength (nm)")
    ax_mean.set_ylabel(r"$dA/dC_g$ (L/mmol)")
    ax_mean.set_xlim(1000, 1700)
    ax_mean.grid(alpha=0.25)

    if means:
        ax_mean.legend(title="Photons/batch")

    # =========================================
    # Plot 2: Monte Carlo standard error
    # =========================================

    ax_se.set_title("Monte Carlo Standard Error")
    ax_se.set_xlabel("Photons per batch")
    ax_se.set_ylabel("Absolute SE (L/mmol)")
    ax_se.set_xscale("log")
    ax_se.set_yscale("log")
    ax_se.grid(alpha=0.25, which="both")

    if sem_summary:

        n, median, p90, counts = np.asarray(
            sem_summary
        ).T

        ax_se.plot(
            n,
            np.where(median > 0, median, np.nan),
            "o-",
            label="Median"
        )

        ax_se.plot(
            n,
            np.where(p90 > 0, p90, np.nan),
            "s--",
            label="90th percentile"
        )

        ax_se.legend()

        print("\nAbsolute standard error:")

        print(pd.DataFrame(
            sem_summary,
            columns=[
                "photons",
                "median_SE",
                "p90_SE",
                "finite_wavelengths"
            ]
        ).to_string(index=False))

    # =========================================
    # Compare convergence of mean values
    # =========================================

    if len(means) > 1:

        highest = max(means)
        rows = []

        for n, mean in means.items():

            aligned = pd.concat(
                [mean, means[highest]],
                axis=1,
                join="inner"
            ).dropna()

            diff = aligned.iloc[:, 0] - aligned.iloc[:, 1]

            rows.append((
                n,
                len(diff),
                np.sqrt(np.mean(diff**2))
                if len(diff) else np.nan
            ))

        print(f"\nMean stability vs N={highest:,}:")

        print(pd.DataFrame(
            rows,
            columns=[
                "photons",
                "common_finite_wavelengths",
                "RMSE_L_per_mmol"
            ]
        ).to_string(index=False))

    fig.suptitle(
        f"Photon-count convergence | "
        f"SDS {selected_sds.replace('SDS_', '')}"
    )

    return fig


if __name__ == "__main__":
    plot_convergence(results_DIR, sds)
    plt.show()
