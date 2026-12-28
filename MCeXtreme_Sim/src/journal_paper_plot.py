from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paths import SRC, MCX_DIR, validation_DIR, hardware_DIR, analysis_DIR
from photon_sim import sim_config as config
from model_validation.plotting_convergence import plot_convergence, load_metric
from analysis.param_sens import plot_winner_frequency

OUTPUT_DIR = SRC / "journal_figures"
SDS = "SDS_2.9mm"
GE_GRID = sorted(list(range(1000, 1701, 10)) + [1314])
CONSTITUENT_GRID = list(range(600, 1701, 10))
STYLE = {"font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8,
         "legend.fontsize": 8, "xtick.labelsize": 8,
         "ytick.labelsize": 8, "pdf.fonttype": 42,
         "axes.linewidth": .7, "lines.linewidth": 1.15,
         "savefig.facecolor": "white"}


def _save(fig, output_dir, filename):
    path = Path(output_dir) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf")
    plt.close(fig)
    print(f"Saved {path}")
    return path


def _read(path):
    df = pd.read_csv(path, index_col="Wavelength (nm)").sort_index()
    df.index = pd.to_numeric(df.index)
    if df.index.has_duplicates:
        raise ValueError(f"Duplicate wavelengths: {path}")
    return df


def _case_metric(model, case_id, metric, sds=SDS):
    """Read the exact production mean/SE CSVs for the selected case and SDS."""
    case = config.n_cases[case_id]
    if model == "Ge":
        root = validation_DIR / "refractive_index_results_Ge"
        expected = GE_GRID
    elif model == "constituent":
        root = hardware_DIR / "sensor_results_refractive_index"
        expected = CONSTITUENT_GRID
    else:
        raise ValueError(f"Unknown model: {model}")
    folder = root / f"epi_n_{case['epi_n']:.3f}_background_n_{case['background_n']:.1f}"
    mean = _read(folder / "mean_metrics" / f"Metric_Mean_{metric}.csv")
    se = _read(folder / "error_metrics" / f"Metric_Error_{metric}.csv")
    if list(mean.index) != expected or not mean.index.equals(se.index):
        raise ValueError(f"Unexpected wavelength grid: {folder}, {metric}")
    y, err = mean[sds], se[sds]
    if not np.isfinite(y).all() or not np.isfinite(err).all() or (err < 0).any():
        raise ValueError(f"Nonfinite/negative uncertainty: {folder}, {metric}, {sds}")
    return y, err


def _finish_axes(ax):
    ax.grid(alpha=.22, linewidth=.5)
    ax.spines[["top", "right"]].set_visible(False)


def _panel(ax, label):
    ax.set_title("")
    ax.set_title(label, loc="left", fontweight="bold")


def export_convergence_figure(output_dir=OUTPUT_DIR, root=None, selected_sds=SDS):
    """Use the framework's existing convergence calculation and plotting routine."""
    root = Path(root) if root is not None else validation_DIR / "convergence_results"
    # Do not publish a silently incomplete sweep; the low-count data can have NaNs.
    for n in (10**i for i in range(2, 9)):
        for kind in ("mean", "error"):
            data = load_metric(root, n, kind, selected_sds)
            if data is None or list(data.index) != GE_GRID:
                raise ValueError(f"Missing/incompatible convergence data: {n}, {kind}")
    with plt.rc_context(STYLE):
        fig = plot_convergence(root=root, selected_sds=selected_sds)
        fig.set_size_inches(7.1, 2.43)
        fig.suptitle("")
        ax, se = fig.axes
        _panel(ax, "(a) Mean glucose sensitivity")
        _panel(se, "(b) Absolute standard error")
        # Highlight the highest-count curve without changing its data.
        for line in ax.lines: line.set_linewidth(.9)
        ax.lines[-1].set_color("#072f4d")
        ax.lines[-1].set_linewidth(1.45)
        ax.legend(title="Photons/batch", ncols=2, fontsize=7.3, title_fontsize=7.5, loc="lower left", framealpha=.92, handlelength=1.4, columnspacing=1., borderpad=.25, labelspacing=.18)
        ax.lines[-1].set_zorder(5)
        se.legend(loc="upper right")
        for a in fig.axes:
            _finish_axes(a)
        return _save(fig, output_dir, "convergence_Ge.pdf")


def export_ge_benchmark_figure(output_dir=OUTPUT_DIR, case_id="B"):
    """Compare Ge-model production results with repository digitization of Ge Fig. 5.

    The reference is published simulation data, not an experimental validation.
    Same 10^7-photon sweep as the boundary sensitivity plot.
    """
    ref = _read(validation_DIR / "ge2024_fig5_sds29.csv")
    specs = [("dA_dmu_a", r"$\partial A/\partial\mu_a$ (mm)", "(a) Absorption Jacobian"),
             ("dA_dmu_s", r"$\partial A/\partial\mu_s$ (mm)", "(b) Scattering Jacobian"),
             ("dA_dCg_total", r"$dA/dC_g$ (L/mmol)", "(c) Glucose sensitivity")]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.38), layout="constrained")
        for ax, (metric, ylabel, title) in zip(axes, specs):
            y, se = _case_metric("Ge", case_id, metric)
            ax.plot(ref.index, ref[metric], "o--", color="0.25", ms=2.2,
                    lw=.9, label="Ge (2024)")
            line, = ax.plot(y.index, y, label=f"Case {case_id}")
            ax.fill_between(y.index, y-se, y+se, color=line.get_color(), alpha=.16,
                            linewidth=0)
            est = np.interp(ref.index, y.index, y, left=np.nan, right=np.nan)
            valid = np.isfinite(est) & np.isfinite(ref[metric])
            if not valid.any():
                raise ValueError(f"No shared benchmark wavelengths for {metric}")
            rmse = np.sqrt(np.mean((est[valid] - ref[metric][valid])**2))
            print(f"Ge Fig. 5, Case {case_id}, {metric}: RMSE={rmse:.6g}; n={valid.sum()}")
            ax.set(xlabel="Wavelength (nm)", ylabel=ylabel, xlim=(1000, 1700))
            ax.set_xticks([1000, 1300, 1600])
            _panel(ax, title)
            _finish_axes(ax)
        axes[0].legend(loc="best", framealpha=.9, fontsize=7.3, handlelength=1.4, borderpad=.26)
        return _save(fig, output_dir, "ge2024_benchmark.pdf")


def export_refractive_index_figure(output_dir=OUTPUT_DIR, selected_sds=SDS):
    """Five refractive-index cases for both models; shading is mean +/- one MC SE."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.7), layout="constrained")
        styles = ["-", "--", "-.", ":", (0, (5, 2, 1, 2))]
        for ax, model, title in zip(axes, ["Ge", "constituent"],
                                    ["(a) Iino spectra in Ge geometry", "(b) Constituent model"]):
            for i, (case_id, case) in enumerate(config.n_cases.items()):
                y, se = _case_metric(model, case_id, "dA_dCg_total", selected_sds)
                label = f"{case_id}: {case['epi_n']:.3f}, {case['background_n']:.1f}"
                line, = ax.plot(y.index, y, color=["#0764ad","#b44108","#16856e","#8e5298","#222222"][i],
                                ls=styles[i % len(styles)], label=label)
                ax.fill_between(y.index, y-se, y+se, color=line.get_color(),
                                alpha=.10, linewidth=0)
            ax.axhline(0, color="0.55", lw=.6, ls=":", zorder=0)
            ax.set(xlabel="Wavelength (nm)", ylabel=r"$dA/dC_g$ (L/mmol)")
            ax.set_xlim(1000 if model == "Ge" else 600, 1700)
            _panel(ax, title)
            _finish_axes(ax)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=3,
                   title=r"Case: $n_{epi}$, $n_{bg}$", title_fontsize=7, frameon=False)
        return _save(fig, output_dir, "refractive_index_sensitivity.pdf")


def export_parameter_sensitivity_figure(results_dir=None, output_dir=None,
                                        min_wavelength_nm=1000, top_n=10):
    """Keep existing public API; use existing analysis frequency plotting routine."""
    results_dir = (Path(results_dir) if results_dir is not None else
                   analysis_DIR / "parameter_sensitivity_results")
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    name = "full" if min_wavelength_nm is None else f"ge_{min_wavelength_nm:g}nm"
    counts = pd.read_csv(results_dir / f"winner_counts_{name}.csv")
    with plt.rc_context(STYLE):
        fig, ax = plot_winner_frequency(counts, top_n=top_n,
                                        figsize=(3.5, 2.55), compact=True)
        for bar in ax.patches: bar.set_facecolor("#126e70")
        ax.spines[["top", "right"]].set_visible(False)
        return _save(fig, output_dir, f"parameter_sensitivity_winner_frequency_{name}.pdf")


def export_optical_properties_figure(output_dir=OUTPUT_DIR):
    """Optional: same data/model and measured/extrapolated split as spectra_plots/600_1700nm.py."""
    import tissue_model.tissue_params as params
    layers = [("Epidermis", "epidermis", 1598, params.epi_mu_a_sim),
              ("Dermis", "dermis", 1584, params.derm_mu_a_sim),
              ("Subcutaneous", "subcutaneous_fat", 1585, params.sub_mu_a_sim)]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(7.1, 3.8), sharex=True, layout="constrained")
        for i, (label, slug, cutoff, absorption) in enumerate(layers):
            a = absorption.loc[600:1700]
            axes[0, i].plot(a.index, a, color="C0", label="Constituent model")
            axes[0, i].set_title(label)
            path = MCX_DIR / "Exp_Scattering" / f"salomatina_2006_{slug}_reduced_scattering_extended_1700nm.csv"
            scat = pd.read_csv(path, comment="#").set_index("wavelength_nm").sort_index()
            s = scat["mu_s_prime_mm^-1"].loc[600:1700]
            measured, extrapolated = s.loc[:cutoff], s.loc[cutoff:]
            axes[1, i].plot(measured.index, measured, color="0.15", label="Source")
            axes[1, i].plot(extrapolated.index, extrapolated, "--", color="0.15", label="Extrapolated")
            axes[1, i].set_xlabel("Wavelength (nm)")
            for ax in axes[:, i]:
                ax.set_xlim(600, 1700)
                ax.set_xticks([600, 1000, 1400, 1700])
                _finish_axes(ax)
        axes[0, 0].set_ylabel(r"$\mu_a$ (mm$^{-1}$)")
        axes[1, 0].set_ylabel(r"$\mu_s'$ (mm$^{-1}$)")
        axes[0, 0].legend(loc="best", fontsize=6.5)
        axes[1, 0].legend(loc="best", fontsize=6.5)
        return _save(fig, output_dir, "optical_properties_optional.pdf")


def export_graphical_abstract(output_dir=OUTPUT_DIR, results_dir=None):
    """Counts of selected designs in the restricted, both-perturbations-active subset."""
    folder = (Path(results_dir) if results_dir is not None else
              analysis_DIR / "parameter_sensitivity_results")
    df = pd.read_csv(folder / "scenario_winners_ge_1000nm.csv")
    keys = ["case", "K", "B", "W"]
    if df.duplicated(keys).any() or len(df) != 625 or df[keys + ["SDS_mm", "wavelength_nm"]].isna().any().any():
        raise ValueError("Expected one restricted result per scenario in the five-case study.")
    selected = df.loc[(df.B > 0) & (df.W > 0)].copy()
    selected["exterior"] = selected["case"].map(
        {k: v["background_n"] for k, v in config.n_cases.items()})
    if len(selected) != 400 or selected.exterior.isna().any():
        raise ValueError("Check the 400 scenarios with both perturbations active.")
    counts = selected.groupby(["wavelength_nm", "exterior"]).size().unstack(fill_value=0)
    colors = ["#086769", "#A6461B"]
    ink = "#162F42"
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(3.06, 1.88), sharey=True)
        fig.subplots_adjust(left=.184, right=.983, bottom=.221, top=.665, wspace=.16)
        fig.text(.5, .969, "Selected designs by exterior index", ha="center", va="top",
                 fontsize=10, color=ink, weight="bold")
        fig.text(.5, .88, f"{len(selected)} scenarios with blood and water changes",
                 ha="center", va="top", fontsize=7.75, color=ink)
        ymax = counts.to_numpy().max()
        for ax, ext, label, color in zip(axes, (1.0, 1.4), ("Air", "Matched"), colors):
            sub = selected.loc[selected.exterior == ext]
            if sub.SDS_mm.nunique() != 1:
                raise ValueError("This graphic requires a single selected spacing per exterior.")
            sds = sub.SDS_mm.iloc[0]
            vals = counts[ext].values
            rows = np.arange(len(vals))
            ax.barh(rows, vals, color=color, height=.62)
            for row, n in enumerate(vals):
                if n:
                    ax.text(n + .035*ymax, row, str(n), va="center", color=ink,
                            fontsize=8, weight="bold")
            ax.set_yticks(rows, [f"{v:g}" for v in counts.index])
            ax.tick_params(axis="y", length=0, pad=3, colors=ink, labelsize=8)
            ax.set_ylim(len(vals)-.5, -.5)
            ax.set_xlim(0, ymax * 1.30)
            ax.set_xticks([])
            ax.spines[["top", "right", "bottom"]].set_visible(False)
            ax.spines["left"].set_color("#91a7ad")
            ax.set_title(f"{label} ({ext:.1f})\n{sds:.1f} mm spacing", fontsize=8.1,
                         color=color, weight="bold", pad=3)
        fig.text(.106, .69, "nm", color=ink, ha="center", fontsize=8, weight="bold")
        fig.text(.5, .132, "Number of scenarios", color=ink,
                 ha="center", fontsize=7.6)
        fig.text(.5, .032, "1000–1700 nm search, selected pairs only", ha="center",
                 fontsize=7.3, color="#425563")
        return _save(fig, output_dir, "graphical_abstract.pdf")



def export_all_figures(output_dir=OUTPUT_DIR, *, include_optional=False):
    """Export proposed manuscript figures; missing data raise instead of fabricating plots."""
    paths = [export_graphical_abstract(output_dir), export_convergence_figure(output_dir),
             export_ge_benchmark_figure(output_dir),
             export_refractive_index_figure(output_dir),
             export_parameter_sensitivity_figure(output_dir=output_dir)]
    if include_optional:
        paths.extend([export_optical_properties_figure(output_dir),
                      export_parameter_sensitivity_figure(output_dir=output_dir, min_wavelength_nm=None)])
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--include-optional", action="store_true")
    args = parser.parse_args()
    export_all_figures(args.output_dir, include_optional=args.include_optional)


