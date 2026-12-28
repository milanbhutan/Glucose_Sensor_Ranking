"""Reproduce the blood-law comparison from saved constituent data only."""
from pathlib import Path
import json
import pandas as pd

from analysis import (exterior_selection, interpolation_sensitivity, param_sens,
                      ranking_stability, sensor_examples)
from analysis.paper_metrics import PAPER_RESULTS, PAIR, compare, verify_baseline, reference
from photon_sim import sim_config, sim_metrics
from tissue_model import tissue_params


def summarize(sweeps, out):
    """Evaluate every law against the same reference region and matched scenarios."""
    original = reference()
    rows = []
    for law, sweep in sweeps.items():
        frame = compare(sweep["restricted"], original)
        if law == "ge":
            verify_baseline(frame)
        # A zero blood perturbation must remove all dependence on the blood law.
        verify_baseline(frame.loc[frame.B == 0])
        active = frame.query("B > 0 and W > 0")
        if len(active) != 400:
            raise ValueError("Unexpected scenario grid")
        counts = active.groupby(PAIR).size().sort_values(ascending=False)
        counts.rename("wins").to_csv(out / law / "active_pairs.csv")
        rows.append(dict(scattering_model=law, full_below_1000=(sweep["full"].wavelength_nm < 1000).sum(),
                         fixed_region_625=frame.inside.sum(), same_as_ge_625=frame.same_pair.sum(),
                         fixed_region_400=active.inside.sum(), nm_min=active.wavelength_nm.min(),
                         nm_max=active.wavelength_nm.max(), mm_min=active.SDS_mm.min(),
                         mm_max=active.SDS_mm.max(), modal_nm=counts.index[0][0],
                         modal_mm=counts.index[0][1], modal_count=counts.iloc[0]))
    result = pd.DataFrame(rows)
    result.to_csv(out / "fixed_region_comparison.csv", index=False)
    print(result.to_string(index=False))


def run(output_dir=None, *, figures=True):
    """Write all three laws to separate folders. No simulation entry point is used."""
    out = PAPER_RESULTS / "blood_study" if output_dir is None else Path(output_dir)
    out.mkdir(parents=True, exist_ok=output_dir is None)
    marker = out / "COMPLETE.txt"
    marker.write_text("INCOMPLETE\n", encoding="utf8")
    laws = sim_metrics.BLOOD_SCATTERING_MODELS
    batches = {c: ranking_stability.load_batches(c) for c in sim_config.n_cases}
    sweeps = param_sens.run_scattering_comparison(laws, output_dir=out, show=False)
    summarize(sweeps, out)
    pd.DataFrame({m: sim_metrics.blood_scattering_derivative(m) for m in laws}).to_csv(
        out / "derivatives_per_fraction.csv", index_label="wavelength_nm")
    metadata = dict(models=laws, B0=tissue_params.derm_Jacques["blood"],
                    blood_columns=["mu_s_compiled_oxy_mm-1", "g_compiled_oxy"],
                    fixed_phase_function=True, reference_nm=[1020, 1110],
                    reference_sds_mm=[1.4, 1.7], omissions=list(range(5)),
                    cases=sim_config.n_cases, baseline="constituent", restricted_min_nm=1000)
    (out / "study.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
    for law, sweep in sweeps.items():
        target = out / law
        opts = dict(scattering_model=law, baseline=sweep["restricted"])
        sensor_examples.run(target, scattering_model=law, sweep=sweep)
        interpolation_sensitivity.run(target, **opts)
        variants = ranking_stability.run(target, batches=batches, **opts)
        exterior_selection.run(target, variants, **opts)
    for name in ("multichannel", "components", "stability", "interpolation_summary",
                 "spacing_distribution", "active_pairs"):
        pd.concat([pd.read_csv(out / m / (name + ".csv")).assign(scattering_model=m)
                   for m in laws], ignore_index=True).to_csv(out / (name + ".csv"), index=False)
    if figures:
        from journal_paper_plot import export_all_figures
        export_all_figures(out / "figures", results_dir=out)
    marker.write_text("Completed all three blood laws.\n", encoding="utf8")
    print(f"Saved study to {out.resolve()}")
    return out


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    run(parser.parse_args().output_dir)
