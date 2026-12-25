from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

validation_DIR = Path(__file__).resolve().parent
results_DIR = validation_DIR / "convergence_results"
photon_counts = [10**i for i in range(2, 9)]
sds = "SDS_2.9mm"
metric = "dA_dCg_total_Yao"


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
    fig = plt.figure(figsize=(15, 8), layout="constrained")
    gs = fig.add_gridspec(2, 4)
    first_ax = None
    means, sem_summary = {}, []
    for i, photons in enumerate(photon_counts):
        ax = fig.add_subplot(gs[i // 4, i % 4], sharex=first_ax, sharey=first_ax)
        if first_ax is None:
            first_ax = ax
        mean = load_metric(root, photons, "mean", selected_sds)
        sem = load_metric(root, photons, "error", selected_sds)
        if mean is None:
            ax.text(.5, .5, "Awaiting results", transform=ax.transAxes,
                    ha="center", va="center", color="0.45")
        else:
            means[photons] = mean
            ax.plot(mean.index, mean, color="tab:orange", lw=1.6)
            finite = int(mean.notna().sum())
            if finite != len(mean):
                ax.text(.03, .96, f"Finite: {finite}/{len(mean)}", transform=ax.transAxes,
                        va="top", fontsize=8)
            if sem is not None:
                sem = sem.reindex(mean.index)
                valid = mean.notna() & sem.notna() & (sem >= 0)
                if valid.any():
                    e = sem[valid].to_numpy()
                    sem_summary.append((photons, np.median(e), np.percentile(e, 90), int(valid.sum())))
        ax.set_title(rf"$N=10^{{{i+2}}}$ photons/batch")
        ax.set_xlim(1000, 1700)
        ax.set_xticks([1000, 1200, 1400, 1600])
        ax.grid(alpha=.25)
        if i % 4 == 0:
            ax.set_ylabel(r"$dA/dC_g$ (L/mmol)")
        else:
            ax.tick_params(labelleft=False)
        if i // 4 == 1 or i == 3:
            ax.set_xlabel("Wavelength (nm)")
        else:
            ax.tick_params(labelbottom=False)

    ax = fig.add_subplot(gs[1, 3])
    ax.set(title="Monte Carlo standard error", xlabel="Photons per batch", ylabel="Absolute SE (L/mmol)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(alpha=.25, which="both")
    if sem_summary:
        n, median, p90, counts = np.asarray(sem_summary).T
        ax.plot(n, np.where(median > 0, median, np.nan), "o-", label="Median")
        ax.plot(n, np.where(p90 > 0, p90, np.nan), "s--", label="90th percentile")
        ax.legend(fontsize=8)
        print("\nAbsolute SE over finite wavelengths (zero values not drawn on log axis):")
        print(pd.DataFrame(sem_summary, columns=["photons", "median_SE", "p90_SE", "finite_wavelengths"]).to_string(index=False))
    else:
        ax.text(.5, .5, "Awaiting standard errors", transform=ax.transAxes, ha="center", color="0.45")
    if len(means) > 1:
        # Compare means only at shared finite wavelengths; the highest count is a reference, not ground truth.
        highest = max(means)
        rows = []
        for n, mean in means.items():
            aligned = pd.concat([mean, means[highest]], axis=1, join="inner").dropna()
            diff = aligned.iloc[:, 0] - aligned.iloc[:, 1]
            rows.append((n, len(diff), np.sqrt(np.mean(diff**2)) if len(diff) else np.nan))
        print(f"\nMean stability vs N={highest:,} (not ground truth):")
        print(pd.DataFrame(rows, columns=["photons", "common_finite_wavelengths", "RMSE_L_per_mmol"]).to_string(index=False))
    else:
        print("Need at least two completed photon counts in this same directory to assess mean stability.")
    fig.suptitle(f"Photon-count convergence | SDS {selected_sds.replace('SDS_', '')}")
    return fig


if __name__ == "__main__":
    plot_convergence(results_DIR, sds)
    plt.show()
