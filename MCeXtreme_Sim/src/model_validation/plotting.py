from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


comparison_DIR = Path(__file__).resolve().parent
results_DIR = comparison_DIR / "comparison_results"

comparison_photons = 10**7
photon_counts = [10**i for i in range(2, 8)]

sds = "SDS_2.9mm"
sds_label = sds.removeprefix("SDS_").replace("mm", " mm")

# Color and line style both distinguish the numerical method.
methods = {
    "Ge": ("Ge 2024 methodology", "-", "tab:blue"),
    "Yao": ("Yao 2018 methodology", "--", "tab:orange"),
}

metrics = [
    ("dA_dmu_a", r"$\partial A/\partial\mu_a$ (mm)", "Absorption sensitivity"),
    ("dA_dmu_s", r"$\partial A/\partial\mu_s$ (mm)", "Scattering sensitivity"),
    ("dA_dCg_mu_a", r"$(\partial A/\partial\mu_a)(d\mu_a/dC_g)$ (L/mmol)", "Glucose: absorption contribution"),
    ("dA_dCg_mu_s", r"$(\partial A/\partial\mu_s)(d\mu_s/dC_g)$ (L/mmol)", "Glucose: scattering contribution"),
    ("dA_dCg_total", r"$dA/dC_g$ (L/mmol)", "Total glucose sensitivity"),
]


def plot_metric(ax, metric, photons, ylabel, title):
    """Overlay both methods at the selected SDS, if their CSVs exist."""
    mean_metrics_path = results_DIR / f"photons_{photons}" / "mean_metrics"
    missing = []
    plotted = False

    for method, (label, linestyle, color) in methods.items():
        path = mean_metrics_path / f"Metric_Mean_{metric}_{method}.csv"

        if not path.is_file():
            missing.append(label)
            continue

        df = pd.read_csv(path, index_col="Wavelength (nm)").sort_index()
        df = df.loc[:, [sds]]  # Match the selected SDS by name, not position.

        # Preserve invalid values as gaps rather than substituting zeros.
        invalid = ~np.isfinite(df.to_numpy())
        if invalid.any():
            print(f"Warning: {path.name} ({photons:,} photons) "
                  f"contains {invalid.sum()} nonfinite values.")

        df = df.replace([np.inf, -np.inf], np.nan)

        if not df.notna().any().any():
            missing.append(f"{label}: no finite data")
            continue

        ax.plot(
            df.index,
            df[sds],
            color=color,
            linestyle=linestyle,
            linewidth=2,
        )
        plotted = True

    if missing:
        if not plotted:
            message = "Awaiting results" if all(
                label in [v[0] for v in methods.values()] for label in missing
            ) else "No plottable results"
            ax.text(0.5, 0.5, message, transform=ax.transAxes,
                    ha="center", va="center", color="0.45")
        else:
            ax.text(0.02, 0.98, "Unavailable: " + ", ".join(missing),
                    transform=ax.transAxes, ha="left", va="top",
                    fontsize=8, color="0.45")

    ax.set_title(title, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_xlim(1000, 1700)
    ax.set_xticks([1000, 1200, 1400, 1600, 1700])
    ax.grid(True, alpha=0.25)


def add_legend(fig):
    """One shared legend for the two numerical methods."""
    handles = [
        Line2D([0], [0], color=color, linestyle=linestyle,
               linewidth=2, label=label)
        for label, linestyle, color in methods.values()
    ]
    fig.legend(handles=handles, loc="upper center",
               bbox_to_anchor=(0.5, 0.94), ncol=2, frameon=False)


def plot_comparison():
    """Five sensitivity metrics at 10 million photons per batch."""
    fig = plt.figure(figsize=(15, 8))
    gs = fig.add_gridspec(4, 3)

    # Keep the layout of the original five-panel glucose sensitivity figure.
    axes = [
        fig.add_subplot(gs[0:2, 0]),  # Absorption
        fig.add_subplot(gs[2:4, 0]),  # Scattering
        fig.add_subplot(gs[0:2, 1]),  # Glucose absorption
        fig.add_subplot(gs[2:4, 1]),  # Glucose scattering
        fig.add_subplot(gs[1:3, 2]),  # Total glucose
    ]

    for ax, (metric, ylabel, title) in zip(axes, metrics):
        plot_metric(ax, metric, comparison_photons, ylabel, title)
        ax.set_xlabel("Wavelength (nm)")

    for ax in (axes[0], axes[2]):
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelbottom=False)

    fig.suptitle(rf"Numerical method comparison — SDS {sds_label}, $10^7$ photons per batch",
                 fontsize=16)
    add_legend(fig)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.09, top=0.85,
                        wspace=0.42, hspace=0.65)

    return fig


def plot_convergence():
    """Total glucose sensitivity at six photon counts."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)

    for ax, photons in zip(axes.flat, photon_counts):
        exponent = len(str(photons)) - 1
        plot_metric(
            ax, "dA_dCg_total", photons,
            r"$dA/dC_g$ (L/mmol)",
            rf"$N = 10^{{{exponent}}}$ photons per batch",
        )
        # With a shared y-axis, only the left panels need a y-label.
        if ax not in axes[:, 0]:
            ax.set_ylabel("")

    for ax in axes[-1, :]:
        ax.set_xlabel("Wavelength (nm)")

    fig.suptitle(f"Photon-count convergence — total glucose sensitivity (SDS {sds_label})",
                 fontsize=16)
    add_legend(fig)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.09, top=0.85,
                        wspace=0.17, hspace=0.30)

    return fig


if __name__ == "__main__":
    fig_comparison = plot_comparison()
    fig_convergence = plot_convergence()
    plt.show()
