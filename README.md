# Optical Glucose Sensor Design Framework

A Python framework for computational design and preliminary evaluation of non-invasive optical glucose sensors. The framework integrates literature-based tissue optical modeling, GPU-accelerated Monte Carlo photon transport (MCX/PMCX), physiological interference calculations, hardware noise modeling, and wavelength/source-detector spacing (SDS) selection.

The main design principle is to separate expensive photon transport from downstream sensor analysis. Compatible saved simulation results can be reused when evaluating different hardware noise assumptions or physiological perturbations, without repeating photon transport.

> **Research use only:** The calculated glucose-equivalent detection metrics are model-dependent design quantities, not clinically validated limits of detection or medical-device performance claims.

## Software architecture

<img width="2340" height="968" alt="AdobeExpressPhotos_79f3de16e3234e9ea7a2ac7d98e2c5e0_CopyEdited" src="https://github.com/user-attachments/assets/682eaf18-c600-4191-904f-bcd5d3f4bbb0" />

The workflow consists of four stages:

1. **Optical modeling:** Literature spectra and tissue composition define wavelength-dependent optical properties. An alternative Ge et al. (2024) tissue model supports literature benchmarking.
2. **Photon transport:** `sim_gen.py` coordinates wavelength sweeps, refractive-index cases and independent simulation batches; `monte_carlo.py` executes MCX/PMCX and extracts detected-photon metrics.
3. **Persistent data:** Batch checkpoints (`.npz`), batch-averaged metrics (`.csv`) and standard errors (`.csv`) are stored for reuse.
4. **Downstream analysis:** Case-specific data are loaded by `sim_metrics.py` and used for hardware noise, single-channel ranking, multichannel interference cancellation, parameter sensitivity, model comparisons and publication figures.

`main.py` provides a command-line interface (CLI). The scientific modules also expose Python functions for use in scripts and IDEs.

## Requirements and installation

- Python 3.12 (use a dedicated virtual environment).
- NumPy, pandas, SciPy, Matplotlib, scikit-learn and PMCX; pytest for testing.
- An MCX/PMCX-compatible NVIDIA CUDA GPU and driver for GPU simulations. Saved-result analysis and manuscript figure generation do not launch photon transport.
- A local copy of the repository's optical-property data and the saved simulation datasets required by the requested analysis.

Clone the repository and create an environment from the repository root:

```bash
git clone https://github.com/milanbhutan/Glucose_Sensor_Ranking.git
cd Glucose_Sensor_Ranking
python -m venv .MCVenv
```

Activate the environment in Windows PowerShell:

```powershell
.\.MCVenv\Scripts\Activate.ps1
```

Or on Linux/macOS with a compatible Python environment:

```bash
source .MCVenv/bin/activate
```

Install the framework in editable mode and install the test runner:

```bash
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install pytest
```

GPU support depends on the installed PMCX build, CUDA support and platform. Installing the Python package alone does not guarantee that GPU simulations will work. Consult [MCX](https://mcx.space/) for backend requirements.

## Quick start

The commands below assume the editable installation above and a terminal in `MCeXtreme_Sim/src/`:

```bash
cd MCeXtreme_Sim/src
python main.py --help
python main.py cases
```

Running `python main.py` without arguments displays help and exits; it does not launch a simulation. For command-specific options, use `python main.py COMMAND --help` (for example, `python main.py rank --help`).

You can also run the CLI from the repository root, without changing directories:

```bash
python MCeXtreme_Sim/src/main.py --help
```

### Analyze existing simulation results

These operations reuse the saved **constituent-model** simulation datasets. Case D is the default for individual sensor analyses; choose another case explicitly to compare modeling assumptions.

```bash
# Display optical metrics and physiological interference plots
python main.py metrics --case D

# Rank single-channel wavelength/SDS combinations for all configured K values
python main.py rank --case D

# Rank under a specified LED fluctuation coefficient and perturbation magnitudes
python main.py rank --case B --k 1e-4 --water 0.01 --blood 0.001 --no-show

# Calculate three-wavelength cancellation weights
python main.py multichannel --case D

# Run the full parameter sensitivity study and display its plots
python main.py sensitivity
```

For a custom parameter sensitivity study, specify a separate output directory to avoid replacing the default results:

```bash
python main.py sensitivity --case B D --k 1e-5 1e-4 --min-wavelength 1000 --output-dir custom_sensitivity --no-show
```

The multichannel analysis demonstrates algebraic cancellation of modeled blood and water sensitivity while retaining unit glucose sensitivity. It also calculates propagated RMS glucose-equivalent hardware noise under the assumption of uncorrelated channel noise. These are modeled quantities, not experimentally validated detection thresholds or interference rejection.

### Select a blood scattering model

The `metrics`, `rank`, `multichannel` and `sensitivity` commands accept `--scattering-model`:

| Option | Interpretation |
| --- | --- |
| `ge` | Ge-inspired proportional scattering (legacy default; stress test for the homogeneous dermis) |
| `lapitan` | Baseline-matched ordinary scattering mixture |
| `reduced_fixed_g` | Baseline-matched reduced scattering mixture converted to an ordinary scattering derivative at fixed dermal anisotropy |

All three use compatible constituent-model transport data; they change the assumed blood-induced scattering derivative, not the baseline optical properties or simulated phase function.

```bash
python main.py rank --case D --scattering-model lapitan --no-show
python main.py multichannel --case D --scattering-model reduced_fixed_g
python main.py sensitivity --scattering-model lapitan --no-show
```

### Use the framework from Python or an IDE

The same analysis functions can be called directly from Python. For example:

```python
from photon_sim.sim_metrics import load_case_metrics
from hardware_model.single_chan import glucose_detection_limit

data = load_case_metrics("D")
C_gmin = glucose_detection_limit(data, 1e-4)
print(C_gmin.stack().idxmin())
```

The result is the minimum **hardware-limited** wavelength/SDS pair, without physiological confounders. Use the `rank` command or the parameter sensitivity analysis for the combined metric.

In VS Code or PyCharm, select the virtual environment as your Python interpreter. Use the integrated terminal for the CLI, or run individual analysis scripts directly. Running an individual module uses its own default settings.

## Optical models and simulation configurations

| Model | Wavelength grid | Purpose |
| --- | --- | --- |
| `constituent` | 600–1700 nm, 10 nm increments (111 wavelengths) | Sensor design and physiological interference analysis |
| `Ge` | 1000–1700 nm, 10 nm increments, plus 1314 nm (72 wavelengths) | Literature-model comparison and boundary sensitivity |

The production refractive-index study uses 13 concentric detector-ring SDSs from 0.5 to 4.1 mm in increments of 0.3 mm, five batches per wavelength and 10^7 launched photons per batch. The simulation geometry and metric names are defined in `src/photon_sim/sim_config.py`; the photon-count sweep and wavelength grids are set in `sim_gen.py`.

| Case | Epidermal refractive index | Background refractive index |
| --- | ---: | ---: |
| A | 1.370 | 1.0 |
| B | 1.370 | 1.4 |
| C | 1.466 | 1.0 |
| D | 1.466 | 1.4 |
| E | 1.400 | 1.4 |

These are modeling scenarios, not verified universal tissue or sensor-interface parameters. Use `python main.py cases` to list the cases from the current configuration.

## Generate or resume photon transport simulations

**Warning:** Only run these commands if you need to generate or resume simulation data. A full production sweep can take several hours; runtime depends on your hardware and the simulation settings.

```bash
# Generate or resume a single constituent-model case
python main.py simulate --mode refractive_index --model constituent --case D

# Generate or resume all constituent-model cases
python main.py simulate --mode refractive_index --model constituent --case all

# Generate or resume the separate Ge-model datasets
python main.py simulate --mode refractive_index --model Ge --case all
```

The two models use separate output directories. Each refractive-index case has its own subdirectory, identified by the numerical epidermal and background indices, for example `epi_n_1.466_background_n_1.4/`.

### Checkpoint recovery and configuration changes

For each completed wavelength and batch, the generator writes a checkpoint containing the aggregate metric arrays. Rerunning a compatible sweep restores existing checkpoints and computes missing entries. It then regenerates the mean and standard-error CSVs. Checkpoints are aggregate metrics, not a complete archive of individual photon trajectories.

**Checkpoint compatibility is the user's responsibility.** The current checkpoint checks validate metric names and detector array sizes but do not comprehensively validate every simulation setting or detect all stale results. Photon count, optical model parameters and changes to metric calculations may not be encoded in the checkpoint filename.

| Change | Reuse existing transport results? |
| --- | --- |
| LED fluctuation coefficient, LED power or hardware noise assumptions | Yes, if the baseline optical model is unchanged |
| Blood or water perturbation magnitude in the existing first-order interference analysis | Yes |
| Refractive index | Only if a compatible dataset for that case already exists |
| Baseline tissue optical properties, geometry or detector configuration | No; regenerate |
| Photon count, batch configuration or changed metric definitions | Archive incompatible data and regenerate as needed |

Before regenerating incompatible results, **back up or move the affected result directory**, including its `checkpoints/`, `mean_metrics/` and `error_metrics/` folders. Do not delete the only copy of your reference datasets. After generating new transport results, rerun downstream analysis before exporting figures. Do not mix saved metrics from different simulation configurations.

## Numerical convergence and model comparison

The existing convergence reference dataset is based on the Ge model, Case B, five batches and photon counts from 10^2 through 10^8. It uses a legacy five-SDS grid (1.7, 2.0, 2.3, 2.6 and 2.9 mm), distinct from the current 13-SDS production configuration.

```bash
# Plot the existing reference convergence data (no new GPU simulation)
python main.py convergence --sds SDS_2.9mm

# Plot existing Ge-model refractive-index results
python main.py boundary
```

Production convergence generation currently supports the Ge model and Case B only. The CLI/generator deliberately reject incompatible convergence settings to protect the existing reference results. To generate a new Ge convergence study, first ensure the configured detector grid matches the intended reference study or archive the existing results. With compatible settings, the command is:

```bash
python main.py simulate --mode convergence --model Ge
```

Do not use the shared convergence results directory for a different tissue model. Constituent-model convergence is not currently exposed as a production CLI operation. Numerical convergence of glucose sensitivity under the investigated Ge settings does not establish convergence of all derived interference metrics or sensor rankings.

## Parameter sensitivity analysis

The default study evaluates a factorial grid of:

| Parameter | Values |
| --- | --- |
| Refractive-index case | A, B, C, D, E |
| LED fluctuation coefficient K | 0, 10^-6, 10^-5, 10^-4, 10^-3 |
| Absolute blood fraction perturbation | 0, 0.0005, 0.001, 0.002, 0.005 |
| Absolute water fraction perturbation | 0, 0.005, 0.01, 0.02, 0.05 |

For each of the 625 scenarios per blood scattering model, the framework selects the wavelength/SDS pair minimizing the combined modeled glucose-equivalent metric. The analysis independently ranks both the full wavelength grid and a restricted grid at wavelengths of at least 1000 nm, motivated by limited shorter-wavelength glucose optical-property data.

The module displays frequency bar charts of joint wavelength/SDS winners and, by default, one heatmap per case for K = 10^-4. It writes numerical CSVs, not image or PDF files, to `src/analysis/parameter_sensitivity_results/` for the default `ge` law and to model-specific subdirectories for the two mixtures (unless a custom output directory is supplied):

| Output | Description |
| --- | --- |
| `scenario_winners_full.csv` | Scenario-specific optima on the full grid |
| `scenario_winners_ge_1000nm.csv` | Scenario-specific optima on the restricted grid |
| `winner_counts_full.csv` | Frequencies of full-grid winning configurations |
| `winner_counts_ge_1000nm.csv` | Frequencies of restricted-grid winning configurations |
| `candidate_region.csv` | Candidate wavelength/SDS bounds and scenario coverage |

The candidate region is derived from the bounding ranges of restricted-grid winners when both blood and water perturbations are nonzero; coverage of that subset is therefore 100% by construction. Coverage over all scenarios is descriptive, not a probability of optimal patient performance or a guarantee that every fixed configuration in the region is robust.

## Reproduce the three-model manuscript study

From `MCeXtreme_Sim/src/`, run the following command with a new output directory:

```bash
python main.py blood-study --output-dir reproduced_results
```

This uses the supplied constituent-model means, batch checkpoints, reference ranking tables and benchmark data. No new GPU photon transport is launched. It evaluates 625 scenarios per blood scattering model (1,875 restricted-grid winners in total), compares fixed candidate regions, checks spectral interpolation and batch-omission stability, analyzes exterior refractive-index selection, calculates single- and multichannel examples, and exports figures.

Omitting `--output-dir` writes to `src/analysis/paper_results/blood_study/`. An explicitly specified directory must not already exist. Preserve the original saved Ge-law reference rankings in `analysis/parameter_sensitivity_results/`.

Key generated files in the study directory include:

| Output | Description |
| --- | --- |
| `scenario_comparison.csv` | Restricted-grid winners for all three models |
| `region_comparison.csv` | Model-specific candidate regions |
| `fixed_region_comparison.csv` | Comparison against the same reference region |
| `derivatives_per_fraction.csv` | Blood scattering slopes by wavelength and model |
| `stability.csv`, `interpolation_summary.csv` | Ranking stability and alternate spectral joins |
| `spacing_distribution.csv`, `active_pairs.csv` | Exterior-index and active-perturbation selection summaries |
| `components.csv`, `multichannel.csv` | Interference components and multichannel examples |
| `study.json`, `COMPLETE.txt` | Study settings and completion status |
| `figures/` | Generated vector PDFs |

Each scattering law also has a separate subdirectory with its own results. `COMPLETE.txt` reports completion of the full workflow, not independent physical validation.

## Reproduce manuscript figures

The complete study above also generates figures. To export them again from an existing study directory:

```bash
python journal_paper_plot.py --results-dir reproduced_results --output-dir reproduced_figures
```

Without `--output-dir`, the plotting module writes to `src/journal_figures/`. The current standard outputs are:

- `convergence_Ge.pdf`
- `refractive_index_sensitivity.pdf`
- `ge2024_benchmark.pdf`
- `blood_model_winners.pdf`
- `graphical_abstract.pdf` (a programmatically generated summary, not necessarily the author-supplied illustration in the manuscript)

Add `--include-optional` to export `optical_properties_optional.pdf` and `parameter_sensitivity_winner_frequency_full.pdf`. To export only the three-model winner-frequency figure, use `python main.py paper --results-dir reproduced_results --output-dir reproduced_figures` (or `python main.py paper --full` for the single-model full-spectrum ranking figure).

The benchmark uses the Ge-model Case B data and stored literature comparison values. The software architecture diagram is author-supplied and is not a quantitative plot generated by Python.

Additional optical spectra can be inspected directly:

```bash
python spectra_plots/600_1000nm.py
python spectra_plots/1000_1700nm.py
python spectra_plots/600_1700nm.py
```

## Repository layout

```text
Glucose_Sensor_Ranking/
├── README.md
├── LICENSE
├── pyproject.toml
└── MCeXtreme_Sim/
    ├── Blood_Absorption_Data/
    ├── Water_Absorption_Data/
    ├── Fat_Absorption_Data/
    ├── Glucose_Absorption_Data/
    ├── Exp_Absorption/
    ├── Exp_Scattering/
    ├── Photodiodes/
    └── src/
        ├── main.py                     # CLI
        ├── paths.py                    # Repository-relative paths
        ├── tissue_model/               # Spectral data and optical models
        ├── photon_sim/                 # Configuration, transport, generation, metrics
        ├── hardware_model/             # Noise, single/multichannel analysis
        │   └── sensor_results_refractive_index/
        ├── model_validation/           # Ge model and comparison plots
        │   ├── convergence_results/
        │   └── refractive_index_results_Ge/
        ├── analysis/                   # Parameter and optical uncertainty analyses
        │   ├── param_sens.py            # Factorial sensor ranking sweep
        │   ├── blood_model_study.py     # Three-law manuscript workflow
        │   ├── ranking_stability.py     # Batch-level ranking stability
        │   ├── interpolation_sensitivity.py # Alternate spectral joins
        │   ├── exterior_selection.py    # Exterior-index selection summaries
        │   ├── sensor_examples.py       # Manuscript-specific sensor examples
        │   ├── paper_metrics.py         # Shared ranking and comparison utilities
        │   ├── parameter_sensitivity_results/
        │   └── paper_results/           # Derived manuscript analysis outputs
        ├── spectra_plots/              # Optical property visualizations
        ├── journal_paper_plot.py       # Reproducible manuscript figure export
        ├── journal_figures/            # Generated vector PDFs
        ├── test_framework.py           # Numerical and execution tests
        ├── test_blood_models.py         # Blood-law and numerical regression tests
        └── gpu_test_results/           # Isolated GPU smoke-test output
```

This is a selective layout, not an exhaustive listing of every module or data file. Generated folders may be absent until the relevant operation is executed or saved datasets are supplied. Preserve the original optical data directory structure when cloning or transferring the repository.

## Software verification and tests

From `MCeXtreme_Sim/src/`, with the editable installation and pytest available:

```bash
# Numerical and script smoke tests, excluding explicit GPU simulations
python -m pytest -m "not gpu" -v

# GPU smoke tests only (requires a compatible GPU and PMCX)
python -m pytest -m gpu -v

# Entire suite
python -m pytest -v
```

The two test modules check optical absorption calculations, invalid inputs, blood-scattering derivatives and baseline consistency, multichannel cancellation weights and propagated noise, manuscript example regressions, and script execution. The commands above discover both test files; use `python -m pytest test_blood_models.py -v` for the focused blood-model tests. Script smoke tests use the noninteractive Matplotlib Agg backend; some require saved simulation data and installed PMCX even without launching GPU kernels. The GPU tests run reduced workloads for both tissue models and simulation modes and write to `gpu_test_results/`, separate from production data. A passing test suite does not establish numerical convergence or clinical accuracy.

## Limitations

- The tissue model assumes homogeneous optical properties within each layer and uses literature-derived, interpolated and extrapolated spectra.
- Glucose optical-property derivatives and physiological interference models rely on simplifying assumptions. The combined metric uses a root-sum-square expression, not an experimentally measured clinical error distribution.
- Optical boundary assumptions and Monte Carlo uncertainty can affect configuration rankings, especially where blood interference sensitivity is small relative to its numerical uncertainty.
- The current hardware model does not comprehensively represent motion, contact pressure, temperature, pigmentation variability, circuit response or correlated channel noise.
- Physical sensor experiments and independent validation are necessary before drawing conclusions about practical glucose monitoring performance.
