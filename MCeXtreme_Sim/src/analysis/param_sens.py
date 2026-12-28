"""Rank saved simulations across refractive-index and noise scenarios."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paths import analysis_DIR

blood_values = [0, 0.0005, 0.001, 0.002, 0.005]
water_values = [0, 0.005, 0.01, 0.02, 0.05]


def summarize_winners(winners, output_dir, name, top_n=10):
    """Count joint wavelength/SDS winners (not independent histograms)."""
    counts = (winners.groupby(["wavelength_nm", "SDS_mm"])
              .size().rename("wins").reset_index()
              .sort_values(["wins", "wavelength_nm", "SDS_mm"],
                           ascending=[False, True, True]))
    counts["percentage"] = 100 * counts["wins"] / len(winners)
    counts.to_csv(output_dir / f"winner_counts_{name}.csv", index=False)
    winners.to_csv(output_dir / f"scenario_winners_{name}.csv", index=False)

    print(f"\n{name}: {len(winners)} scenarios")
    print(counts.head(top_n).to_string(index=False))
    return counts


def plot_winner_frequency(counts, top_n=10, *, title=None,
                          figsize=(8, 5), compact=False):
    """Create a frequency figure without displaying or saving it."""
    if counts.empty or top_n < 1:
        raise ValueError("Need at least one configuration and a positive top_n")
    total = int(counts["wins"].sum())
    top = counts.sort_values(["wins", "wavelength_nm", "SDS_mm"],
                             ascending=[False, True, True]).head(top_n).iloc[::-1]
    labels = [f"{w:g} / {s:g}" if compact else f"{w:g} nm / {s:g} mm"
              for w, s in zip(top.wavelength_nm, top.SDS_mm)]
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    bars = ax.barh(labels, top.wins)
    ax.bar_label(bars, padding=3)
    ax.set_xlim(0, top.wins.max() * 1.22)
    ax.set_xlabel(f"Number of scenarios won (out of {total})")
    if compact:
        ax.set_ylabel("Wavelength (nm) / SDS (mm)")
    if title:
        ax.set_title(title)
    return fig, ax


def candidate_region(winners, output_dir):
    """Bounding rectangle of winners when both perturbations are nonzero.

    Descriptive, post-hoc range; coverage is not a robustness guarantee.
    Input winners must already be ranked on the restricted wavelength grid.
    """
    both = winners[(winners.B > 0) & (winners.W > 0)]
    if both.empty:
        raise ValueError("No scenarios with both perturbations nonzero")
    w_min, w_max = both.wavelength_nm.min(), both.wavelength_nm.max()
    s_min, s_max = both.SDS_mm.min(), both.SDS_mm.max()
    inside = (winners.wavelength_nm.between(w_min, w_max)
              & winners.SDS_mm.between(s_min, s_max))
    groups = {
        "All scenarios": winners.index == winners.index,
        "Nonzero blood": winners.B > 0,
        "Nonzero blood and water": (winners.B > 0) & (winners.W > 0),
    }
    rows = []
    for label, mask in groups.items():
        n = int(mask.sum())
        hits = int((inside & mask).sum())
        rows.append(dict(group=label, wavelength_min_nm=w_min,
                         wavelength_max_nm=w_max, SDS_min_mm=s_min,
                         SDS_max_mm=s_max, inside=hits, total=n,
                         percentage=100 * hits / n if n else np.nan))
    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "candidate_region.csv", index=False)
    print(f"\nCandidate region: {w_min:g}-{w_max:g} nm, "
          f"{s_min:g}-{s_max:g} mm")
    print(summary[["group", "inside", "total", "percentage"]].to_string(index=False))
    return summary


def plot_heatmaps(winners, plot_k):
    """Create one heatmap per case; do not write image files."""
    figures = []
    selected = winners[winners.K == plot_k]
    if selected.empty:
        raise ValueError(f"No scenarios available for K={plot_k:g}")
    vmax = selected.score_mmol_L.max()
    for case_id, subset in selected.groupby("case", sort=False):
        heatmap = (subset.pivot(index="W", columns="B", values="score_mmol_L")
                   .reindex(index=water_values, columns=blood_values))
        fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
        im = ax.imshow(heatmap, cmap="viridis", origin="lower", aspect="auto",
                       vmin=0, vmax=vmax)
        for row in subset.itertuples(index=False):
            ax.text(blood_values.index(row.B), water_values.index(row.W),
                    f"{row.wavelength_nm:g} nm\n{row.SDS_mm:g} mm\n{row.score_mmol_L:.2f}",
                    ha="center", va="center", fontsize=10,
                    color="black" if row.score_mmol_L / vmax > .65 else "white")
        ax.set_xticks(range(len(blood_values)), blood_values)
        ax.set_yticks(range(len(water_values)), water_values)
        ax.set_xlabel("Blood volume fraction perturbation")
        ax.set_ylabel("Water volume fraction perturbation")
        ax.set_title(f"Case {case_id}: Modeled detection metric (K = {plot_k:g})")
        fig.colorbar(im, ax=ax, label="Glucose-equivalent metric (mmol/L)")
        figures.append(fig)
    return figures


def run_parameter_sensitivity(case_ids=None, k_values=None, plot_k=1e-4,
                              min_wavelength_nm=1000, output_dir=None,
                              top_n=10, show=True, detection_limit_fn=None):
    """Evaluate both grids, save numerical CSVs, optionally display figures.

    No PNG or PDF files are produced by this analysis module.
    """
    import photon_sim.sim_config as config
    import photon_sim.sim_metrics as metrics
    if detection_limit_fn is None:
        from hardware_model.single_chan import glucose_detection_limit
        detection_limit_fn = glucose_detection_limit
    if k_values is None:
        from hardware_model.hardware import k_fluc
        k_values = k_fluc
    k_values = list(k_values)
    case_ids = list(config.n_cases if case_ids is None else case_ids)
    if not case_ids or len(set(case_ids)) != len(case_ids):
        raise ValueError("Supply nonempty, unique case IDs")
    if not k_values or len(set(k_values)) != len(k_values) or any(
            not np.isfinite(k) or k < 0 for k in k_values):
        raise ValueError("Supply nonempty, unique, finite nonnegative K values")
    if plot_k is not None and plot_k not in k_values:
        raise ValueError("plot_k must be in k_values or None")
    if top_n < 1:
        raise ValueError("top_n must be positive")
    output_dir = Path(output_dir) if output_dir is not None else (
        analysis_DIR / "parameter_sensitivity_results")
    output_dir.mkdir(parents=True, exist_ok=True)
    full_rows, restricted_rows = [], []

    for case_id in case_ids:
        data = metrics.load_case_metrics(case_id)
        glucose = data["dA_dCg_total"]
        water_errors = {W: metrics.water_detection_error(W, case_id, data=data)
                        for W in water_values}
        blood_errors = {B: metrics.blood_detection_error(B, case_id, data=data)
                        for B in blood_values}
        for k in k_values:
            C_gmin = detection_limit_fn(data, k)
            if not C_gmin.index.equals(glucose.index) or not C_gmin.columns.equals(glucose.columns):
                raise ValueError(f"Hardware metric grid mismatch for Case {case_id}")
            valid = np.isfinite(glucose) & (glucose != 0) & np.isfinite(C_gmin) & (C_gmin > 0)
            for W in water_values:
                for B in blood_values:
                    C_total = np.sqrt(C_gmin**2 + water_errors[W]**2 + blood_errors[B]**2)
                    C_total = C_total.where(valid & np.isfinite(C_total))
                    # Re-optimize after restricting wavelengths; do not merely
                    # filter out short-wavelength winners of the full grid.
                    restricted = C_total.loc[C_total.index >= min_wavelength_nm]
                    for grid, rows in [(C_total, full_rows), (restricted, restricted_rows)]:
                        candidates = grid.stack().dropna()
                        if candidates.empty:
                            raise ValueError(f"No valid candidates: {case_id}, K={k}, W={W}, B={B}")
                        wavelength, sds = candidates.idxmin()
                        rows.append(dict(case=case_id, K=k, W=W, B=B,
                                         wavelength_nm=wavelength, SDS_mm=config.sds_mm[sds],
                                         score_mmol_L=candidates.loc[(wavelength, sds)]))

    full = pd.DataFrame(full_rows)
    restricted = pd.DataFrame(restricted_rows)
    counts_full = summarize_winners(full, output_dir, "full", top_n)
    counts_restricted = summarize_winners(restricted, output_dir, f"ge_{min_wavelength_nm:g}nm", top_n)
    region = candidate_region(restricted, output_dir)
    if show:
        plot_winner_frequency(
            counts_full, top_n, title="Most frequently optimal configurations (full spectrum)"
        )
        plot_winner_frequency(
            counts_restricted, top_n,
            title=f"Most frequently optimal configurations (>= {min_wavelength_nm:g} nm)"
        )
        if plot_k is not None:
            plot_heatmaps(full, plot_k)
        plt.show()
    return {"full": full, "restricted": restricted, "counts_full": counts_full,
            "counts_restricted": counts_restricted, "region": region}


if __name__ == "__main__":
    run_parameter_sensitivity()
