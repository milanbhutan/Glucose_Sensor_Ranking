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


# Pairs and counts are always read from the same tagged, restricted sweep.
LAW_LABELS = {"ge": "Proportional", "lapitan": "Raw mixture",
              "reduced_fixed_g": "Reduced mixture"}
LAW_COLORS = ("#3A527B", "#00776B", "#A24219")


def _study_tables(results_dir=None):
    from analysis.paper_metrics import PAPER_RESULTS, KEY
    from analysis.param_sens import run_scattering_comparison
    import tempfile
    if results_dir is None:
        root = PAPER_RESULTS / "blood_study"
        marker = root / "COMPLETE.txt"
        if not marker.exists() or not marker.read_text().startswith("Completed"):
            # A standalone figure export needs only the saved means.
            with tempfile.TemporaryDirectory() as folder:
                run_scattering_comparison(output_dir=folder, show=False)
                return _study_tables(folder)
    else:
        root = Path(results_dir)
    table = pd.read_csv(root / "scenario_comparison.csv")
    if set(table.scattering_model) != set(LAW_LABELS):
        raise ValueError("Need the three restricted blood-law rankings")
    result = []
    for law in LAW_LABELS:
        f = table.loc[table.scattering_model == law].drop(columns="scattering_model")
        if len(f) != 625 or f.duplicated(KEY).any() or f.wavelength_nm.min() < 1000:
            raise ValueError(f"Unexpected restricted scenarios for {law}")
        if (root / law / "blood_model.txt").read_text().strip() != law:
            raise ValueError("Incompatible model directory")
        pd.testing.assert_frame_equal(f.reset_index(drop=True),
            pd.read_csv(root / law / "scenario_winners_ge_1000nm.csv"))
        if result:
            pd.testing.assert_frame_equal(f[KEY].reset_index(drop=True), result[0][KEY])
        result.append(f.reset_index(drop=True))
    return result


def export_graphical_abstract(output_dir=OUTPUT_DIR, results_dir=None):
    """Absolute counts for each law on the same doubly active scenario subset."""
    from matplotlib.colors import to_rgb
    tables = _study_tables(results_dir)
    groups = [d.query("B > 0 and W > 0") for d in tables]
    counts = pd.concat([d.SDS_mm.value_counts() for d in groups], axis=1).fillna(0).astype(int).sort_index()
    if not counts.sum().eq(400).all():
        raise ValueError("Expected 400 scenarios with both perturbations")
    ink = "#153646"
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(3.21, 1.89))
        fig.subplots_adjust(left=.342, right=.99, top=.71, bottom=.245)
        fig.text(.5, .90, "Which spacing minimizes the score?", ha="center",
                 color=ink, weight="bold", fontsize=9.6)
        fig.text(.5, .78, "400 scenarios with blood and water changes",
                 ha="center", fontsize=8.1, color=ink)
        rgb = np.asarray([to_rgb(c) for c in LAW_COLORS])[:, None, :]
        values = counts.to_numpy().T
        intensity = np.where(values == 0, .045, .28 + .72 * values / 400)
        ax.imshow(1 - (1-rgb)*intensity[:, :, None], aspect="auto")
        for (row, col), n in np.ndenumerate(values):
            ax.text(col, row, str(n) if n else "–", ha="center", va="center",
                    color="white" if intensity[row, col] > .59 else ink,
                    fontsize=8.7, weight="bold" if n else "normal")
        for i in range(1, len(counts)):
            ax.axvline(i-.5, color="white", lw=1.6)
        for i in (0.5, 1.5):
            ax.axhline(i, color="white", lw=1.6)
        ax.set_yticks(range(3), ["Proportional", "Raw mixture", "Reduced mix."])
        ax.set_xticks(range(len(counts)), [f"{s:.1f}" for s in counts.index])
        ax.tick_params(length=0, colors=ink, labelsize=8, pad=3)
        ax.spines[:].set_visible(False)
        fig.text(.5, .037, "Source–detector spacing (mm)", ha="center",
                 color=ink, fontsize=8.3, weight="bold")
        return _save(fig, output_dir, "graphical_abstract.pdf")


def export_blood_model_figure(output_dir=OUTPUT_DIR, results_dir=None):
    """Top four joint pairs per law on a common count scale."""
    tables = _study_tables(results_dir)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(3, 1, figsize=(3.47, 3.39), sharex=True)
        fig.subplots_adjust(left=.226, right=.96, top=.929, bottom=.132, hspace=.55)
        for ax, df, label, color in zip(axes, tables, LAW_LABELS.values(), LAW_COLORS):
            top = (df.groupby(["wavelength_nm", "SDS_mm"]).size().sort_values(
                ascending=False, kind="stable").head(4))
            y = np.arange(len(top))
            bars = ax.barh(y, top.values, color=color, height=.67)
            ax.bar_label(bars, padding=3, fontsize=8)
            ax.set_yticks(y, [f"{nm:g} / {mm:.1f}" for nm, mm in top.index], fontsize=8)
            ax.invert_yaxis()
            ax.set_title(label, loc="left", color=color, weight="bold", pad=3, fontsize=8.6)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#d7dfe4", linewidth=.55)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0)
        ax.set_xlim(0, max(a.dataLim.xmax for a in axes)*1.16)
        ax.set_xlabel("Selected scenarios (out of 625)", labelpad=2)
        fig.text(.20, .945, "nm / mm", ha="right", fontsize=8, weight="bold")
        return _save(fig, output_dir, "blood_model_winners.pdf")


def export_all_figures(output_dir=OUTPUT_DIR, *, include_optional=False, results_dir=None):
    """Export proposed manuscript figures; missing data raise instead of fabricating plots."""
    paths = [export_graphical_abstract(output_dir, results_dir), export_convergence_figure(output_dir),
             export_ge_benchmark_figure(output_dir),
             export_refractive_index_figure(output_dir),
             export_blood_model_figure(output_dir, results_dir)]
    if include_optional:
        paths.extend([export_optical_properties_figure(output_dir),
                      export_parameter_sensitivity_figure(output_dir=output_dir, min_wavelength_nm=None)])
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--include-optional", action="store_true")
    parser.add_argument("--results-dir", type=Path, help="Three-law study directory")
    args = parser.parse_args()
    export_all_figures(args.output_dir, include_optional=args.include_optional, results_dir=args.results_dir)


