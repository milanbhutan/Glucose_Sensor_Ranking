"""Section V-A and graphical abstract counts, optionally including batch omissions."""
import argparse
from pathlib import Path
import pandas as pd
from analysis.paper_metrics import (KEY, PAIR, reference, compare, verify_baseline,
                                   prepare_output, PAPER_RESULTS)
from photon_sim.sim_config import n_cases


def run(out, variants=None, *, scattering_model="ge", baseline=None):
    saved = reference(scattering_model) if baseline is None else baseline
    if variants is None:
        variants = saved.assign(variant="full")
    variants = variants.loc[:, ["variant", *KEY, *PAIR, "score_mmol_L"]]
    verify_baseline(compare(variants.query("variant == 'full'"), saved))
    groups = []
    for name, frame in variants.groupby("variant", sort=False):
        df = compare(frame, saved).query("W > 0 and B > 0").copy()
        df["exterior"] = df.case.map({c: x["background_n"] for c, x in n_cases.items()})
        if len(df) != 400 or df.exterior.isna().any():
            raise ValueError("Expected 400 active scenarios with known exteriors")
        df["variant"] = name
        groups.append(df)
    active = pd.concat(groups)
    full = active.query("variant == 'full'")
    # Compare each scenario to its own full-batch spacing, allowing several
    # spacings per exterior under the mixture laws.
    active["matches"] = active.SDS_mm == active.SDS_mm_saved
    active.groupby(["variant", "exterior", "SDS_mm"]).size().rename(
        "scenarios").to_csv(out / "spacing_distribution.csv")
    counts = active.groupby(["variant", "exterior", *PAIR]).size().rename("scenarios")
    counts.to_csv(out / "exterior_counts.csv")
    counts.loc["full"].to_csv(out / "abstract_counts.csv")
    active.groupby(["variant", "case", *PAIR]).size().to_csv(out / "case_counts.csv")
    split = active.groupby(["variant", "exterior"]).matches.agg(["sum", "size"])
    split.to_csv(out / "spacing.csv")
    stable = active.groupby(["variant", "case", "W", "B"])[PAIR].nunique().max(axis=1).eq(1)
    stable.groupby(level=0).sum().to_csv(out / "stable_across_K.csv", header=["unchanged"])
    print(counts.loc["full"], split, sep="\n")
    return split


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path,
                        help="Optional fresh output directory; default: analysis/paper_results/exterior_selection")
    parser.add_argument("--omissions", type=Path)
    args = parser.parse_args()
    out = prepare_output(args.output, "exterior_selection")
    omissions = args.omissions
    if omissions is None and args.output is None:
        default = PAPER_RESULTS / "ranking_stability" / "all_omissions.csv"
        if default.is_file():
            omissions = default
    if omissions is not None:
        print(f"Using batch-omission results: {omissions}")
    else:
        print("Baseline only. Run ranking_stability.py first to include batch omissions.")
    run(out, pd.read_csv(omissions) if omissions is not None else None)
