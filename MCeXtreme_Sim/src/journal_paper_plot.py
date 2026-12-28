"""Export selected manuscript figures from previously saved analysis results."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from paths import SRC, analysis_DIR
from analysis.param_sens import plot_winner_frequency


def export_parameter_sensitivity_figure(results_dir=None, output_dir=None,
                                        min_wavelength_nm=1000, top_n=10):
    """Export the joint winner-frequency chart as a single-column vector PDF.

    Use min_wavelength_nm=None to export the full-spectrum ranking instead.
    The input counts must come from run_parameter_sensitivity(), with the
    matching wavelength restriction. No simulations or rankings are rerun.
    """
    results_dir = (Path(results_dir) if results_dir is not None else
                   analysis_DIR / "parameter_sensitivity_results")
    output_dir = (Path(output_dir) if output_dir is not None else
                  SRC / "journal_figures")
    name = ("full" if min_wavelength_nm is None else
            f"ge_{min_wavelength_nm:g}nm")
    counts_path = results_dir / f"winner_counts_{name}.csv"
    if not counts_path.is_file():
        raise FileNotFoundError(
            f"Missing {counts_path}. Run parameter sensitivity first."
        )
    counts = pd.read_csv(counts_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / f"parameter_sensitivity_winner_frequency_{name}.pdf"

    # Keep manuscript styling local to this export; leave interactive plots alone.
    with plt.rc_context({"font.size": 8, "axes.labelsize": 8,
                         "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "pdf.fonttype": 42}):
        fig, ax = plot_winner_frequency(
            counts, top_n=top_n, figsize=(3.5, 3.15), compact=True
        )
        ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(pdf_path, format="pdf")
        plt.close(fig)

    print(f"Saved {pdf_path}")
    return pdf_path


if __name__ == "__main__":
    export_parameter_sensitivity_figure()
