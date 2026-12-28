"""Command-line entry point for the optical glucose sensor design framework."""
import argparse
import math

from photon_sim import sim_config as config


def nonnegative(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative number")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Optical glucose sensor design framework",
        epilog="Run python main.py COMMAND --help for command-specific options."
    )
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    cases = list(config.n_cases)

    commands.add_parser("cases", help="List refractive-index cases")

    sim = commands.add_parser("simulate", help="Generate or resume GPU simulations (expensive)")
    sim.add_argument("--mode", choices=["refractive_index", "convergence"], required=True)
    sim.add_argument("--model", choices=["constituent", "Ge"], required=True)
    sim.add_argument("--case", choices=cases + ["all"],
                     help="Select one case or all (required for refractive_index)")

    rank = commands.add_parser("rank", help="Rank single-channel configurations")
    rank.add_argument("--case", choices=cases, default="D")
    rank.add_argument("--k", type=nonnegative, nargs="+", help="LED fluctuation values; default: all configured values")
    rank.add_argument("--water", type=nonnegative, default=0.01, help="Water fraction perturbation")
    rank.add_argument("--blood", type=nonnegative, default=0.001, help="Blood fraction perturbation")
    rank.add_argument("--no-show", action="store_true", help="Print results without plots")

    multi = commands.add_parser("multichannel", help="Calculate three-channel cancellation weights")
    multi.add_argument("--case", choices=cases, default="D")

    metric = commands.add_parser("metrics", help="Display optical metrics and interference plots")
    metric.add_argument("--case", choices=cases, default="D")

    sens = commands.add_parser("sensitivity", help="Run parameter sensitivity analysis")
    sens.add_argument("--case", choices=cases, nargs="+", help="Cases to analyze; default: all")
    sens.add_argument("--k", type=nonnegative, nargs="+", help="LED fluctuation values; default: all configured values")
    sens.add_argument("--min-wavelength", type=nonnegative, default=1000)
    sens.add_argument("--output-dir", help="Results directory (required for custom sweeps)")
    sens.add_argument("--no-show", action="store_true")

    convergence = commands.add_parser("convergence", help="Plot existing convergence results")
    convergence.add_argument("--sds", choices=list(config.sds_mm), default="SDS_2.9mm")
    commands.add_parser("boundary", help="Plot existing Ge refractive-index results")

    paper = commands.add_parser("paper", help="Export the manuscript model comparison or a custom ranking")
    paper.add_argument("--results-dir")
    paper.add_argument("--output-dir")
    paper.add_argument("--min-wavelength", type=nonnegative, default=1000)
    paper.add_argument("--full", action="store_true", help="Export full-spectrum rather than restricted ranking")

    for cmd in (rank, multi, metric, sens):
        cmd.add_argument("--scattering-model", choices=("ge", "lapitan", "reduced_fixed_g"),
                         default="ge", help="Dermal blood scattering law (legacy default: ge)")
    study = commands.add_parser("blood-study", help="Recompute all three manuscript models offline")
    study.add_argument("--output-dir", help="Fresh output folder, including publication figures")
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return

    # Import only the module needed for the requested operation.
    if args.command == "cases":
        for name, case in config.n_cases.items():
            print(f"{name}: epidermis n={case['epi_n']:.3f}, background n={case['background_n']:.1f}")

    elif args.command == "simulate":
        if args.mode == "refractive_index" and args.case is None:
            sim.error("choose --case A (or another listed case) or --case all explicitly")
        if args.mode == "convergence" and (args.model != "Ge" or args.case not in (None, "B")):
            sim.error("production convergence uses --model Ge and Case B only")
        from photon_sim.sim_gen import generate_simulations
        generate_simulations(args.mode, args.model,
                             case_id=None if args.case == "all" else args.case)

    elif args.command == "blood-study":
        from analysis.blood_model_study import run
        run(args.output_dir)

    elif args.command == "rank":
        from hardware_model.single_chan import run_single_channel
        run_single_channel(case_id=args.case, k_values=args.k,
                           scattering_model=args.scattering_model, delta_W=args.water, delta_B=args.blood, show=not args.no_show)

    elif args.command == "multichannel":
        from hardware_model.multi_chan import run_multi_channel
        run_multi_channel(case_id=args.case, scattering_model=args.scattering_model)

    elif args.command == "metrics":
        from photon_sim.sim_metrics import plot_metrics
        plot_metrics(case_id=args.case, scattering_model=args.scattering_model)

    elif args.command == "sensitivity":
        if (args.case is not None or args.k is not None or args.min_wavelength != 1000) and not args.output_dir:
            sens.error("provide --output-dir for a custom sweep to avoid replacing default results")
        from analysis.param_sens import run_parameter_sensitivity
        plot_k = 1e-4 if args.k is None or 1e-4 in args.k else None
        run_parameter_sensitivity(case_ids=args.case, k_values=args.k,
                                  plot_k=plot_k, scattering_model=args.scattering_model, min_wavelength_nm=args.min_wavelength,
                                  output_dir=args.output_dir, show=not args.no_show)

    elif args.command == "convergence":
        from model_validation.plotting_convergence import plot_convergence
        import matplotlib.pyplot as plt
        plot_convergence(selected_sds=args.sds)
        plt.show()

    elif args.command == "boundary":
        from model_validation.plotting_refractive_index import plot_refractive_index
        plot_refractive_index()

    elif args.command == "paper":
        if not args.full and args.min_wavelength == 1000:
            from pathlib import Path
            if args.results_dir is None or (Path(args.results_dir) / "scenario_comparison.csv").exists():
                from journal_paper_plot import export_blood_model_figure, OUTPUT_DIR
                return export_blood_model_figure(args.output_dir or OUTPUT_DIR, args.results_dir)
        from journal_paper_plot import export_parameter_sensitivity_figure
        export_parameter_sensitivity_figure(results_dir=args.results_dir,
                                            output_dir=args.output_dir,
                                            min_wavelength_nm=None if args.full else args.min_wavelength)


if __name__ == "__main__":
    main()
