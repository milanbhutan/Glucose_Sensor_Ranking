"""Shared offline operations for the eight-page IEEE Sensors study."""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

from analysis.param_sens import blood_values, water_values
from hardware_model.hardware import k_fluc
from hardware_model.single_chan import glucose_detection_limit
from paths import analysis_DIR
from photon_sim import sim_config as cfg, sim_metrics as metrics

KEY = ["case", "K", "W", "B"]
PAIR = ["wavelength_nm", "SDS_mm"]
RESULTS = analysis_DIR / "parameter_sensitivity_results"


PAPER_RESULTS = analysis_DIR / "paper_results"


def prepare_output(output, module_name):
    """Use a repeatable default directory, or require a fresh custom directory."""
    folder = PAPER_RESULTS / module_name if output is None else Path(output)
    folder.mkdir(parents=True, exist_ok=(output is None))
    print(f"Writing analysis results to {folder.resolve()}")
    return folder


def output_folder():
    module_name = Path(sys.argv[0]).stem
    parser = argparse.ArgumentParser(description="Write derived paper results")
    parser.add_argument("output", nargs="?", type=Path,
                        help=f"Optional fresh output directory; default: {PAPER_RESULTS / module_name}")
    return prepare_output(parser.parse_args().output, module_name)


def reference(scattering_model="ge"):
    # Only the original law has authoritative precomputed reference rankings.
    if scattering_model == "ge":
        table = pd.read_csv(RESULTS / "scenario_winners_ge_1000nm.csv")
    else:
        table = pd.DataFrame(row for c in cfg.n_cases for row in rank(
            c, metrics.load_case_metrics(c, scattering_model=scattering_model)))
    if len(table) != 625 or table.duplicated(KEY).any():
        raise ValueError("Expected 625 unique saved scenarios")
    return table


def compare(frame, baseline):
    joined = frame.merge(baseline, on=KEY, suffixes=("", "_saved"), validate="1:1")
    if len(joined) != 625 or len(frame) != 625:
        raise ValueError("Mismatch in case, K, water or blood grid")
    joined["same_pair"] = (joined.wavelength_nm == joined.wavelength_nm_saved) & (
        joined.SDS_mm == joined.SDS_mm_saved)
    joined["inside"] = joined.wavelength_nm.between(1020, 1110) & joined.SDS_mm.between(1.4, 1.7)
    return joined


def verify_baseline(frame):
    if not frame.same_pair.all():
        raise ValueError("Recomputed baseline selections differ from saved results")
    np.testing.assert_allclose(frame.score_mmol_L, frame.score_mmol_L_saved, rtol=1e-10, atol=1e-12)


def rank(case, data):
    """Restricted param_sens search for injected metrics, without changing its disk loader."""
    g = data["dA_dCg_total"]
    if list(g.index) != list(range(600, 1701, 10)) or list(g.columns) != list(cfg.sds_mm):
        raise ValueError(f"Unexpected grid for {case}")
    water = {w: metrics.water_detection_error(w, case, data=data) for w in water_values}
    blood = {b: metrics.blood_detection_error(b, case, data=data) for b in blood_values}
    for k in k_fluc:
        h = glucose_detection_limit(data, k)
        for w, ew in water.items():
            for b, eb in blood.items():
                q = np.sqrt(h**2 + ew**2 + eb**2)
                valid = np.isfinite(g) & (g != 0) & np.isfinite(q) & (h > 0)
                values = q.where(valid).loc[1000:].to_numpy()
                if not np.isfinite(values).any():
                    raise ValueError(f"No finite candidates for {case, k, w, b}")
                i, j = np.unravel_index(np.nanargmin(values), values.shape)
                yield dict(case=case, K=k, W=w, B=b, wavelength_nm=q.loc[1000:].index[i],
                           SDS_mm=cfg.sds_mm[q.columns[j]], score_mmol_L=values[i, j])


if __name__ == "__main__":
    from analysis.param_sens import run_parameter_sensitivity
    out = output_folder()
    run_parameter_sensitivity(output_dir=out, show=False)
    for file in out.glob("*.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(file), pd.read_csv(RESULTS / file.name),
                                      check_exact=False, rtol=1e-10, atol=1e-12)
    print("Parameter tables agree with saved results.")
