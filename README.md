# Differentially Private Smoothed Quantile Regression (DP-SQR-SR)

Replication package for the manuscript by Zhuo Li and Xiaochao Xia. The proposed screening-and-refitting procedure combines low-sensitivity rank-based variable screening with private convolution-smoothed quantile regression on the selected support.

## Scope and status

This package corresponds to the revised simulation protocol used in the current manuscript review draft (v1.4). The synthetic results in that draft are **preliminary: 10 Monte Carlo replications per configuration**. The public-data analyses use 300 paired splits. A new independent 300-replication synthetic study is planned; its results are not included here.

The package includes the archived individual-fit records needed to regenerate the principal numerical summaries without fitting models again. These records are from synthetic or public benchmark data. They are not a jointly differentially private release of confidential data.

## Installation

Use Python 3.12 (the original project environment), on macOS or Linux. A C++17 compiler available as `c++` is required by numerical kernels used in some public-data comparators. The parallel runners use POSIX file locking; Windows is not a verified platform.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements-locked.txt` records the original project's pinned dependency versions; exact numerical agreement across Python, NumPy, SciPy, BLAS and operating-system versions is not guaranteed. Fresh-environment installation was not re-tested in assembling this package.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/dpsqr/` | Core algorithms, privacy accounting, initialization, baseline methods and public-data utilities |
| `simulation_redesign/` | Revised complete-fit, support-update and supplementary simulation runners |
| `simulation_redesign/results/DPSQR_Experiment2_n30000_p36000_Pilot/` | Memory-efficient final screening study |
| `simulation_redesign/results/DPSQR_Experiment2_QuantileSpecific_Pilot/`, `.../DPSQR_Experiment2_Redesign_Pilot/` | Validated generator/scoring adapters and historical diagnostics used by the final screening runner |
| `simulation_redesign/results/DPSQR_Experiment2_HeavyTail_IQR_Pilot/` | Historical heavy-tailed-covariate diagnostic cited in the supplement |
| `calibration/` | Continuous theoretical-calibration runner and its separate source snapshot |
| `configs/`, `run.py`, `run_real.py` | Public benchmark configurations and entry points |
| `data/` | Public benchmark inputs and fixed variable schema |
| `review_data/` | Archived synthetic pilot measurements, screening records and certificate constants |
| `paper_results/` | Archived public-data fit measurements |
| `scripts/plot_figures.py` | Manuscript simulation figures |
| `scripts/plot_revision_1212.py` | Nonmonotone screening figure, Communities and Crime figure, and complete real-data tables |
| `scripts/plot_calibration.py`, `make_figures.py`, `make_tables.py` | Calibration trajectory, public-data plots and numerical summary CSVs |
| `Replication_Manifest.csv` | Manuscript-to-code correspondence |
| `THIRD_PARTY_NOTICES.md`, `licenses/` | Attribution and upstream license notices |

The historical directory names are preserved to avoid changing the validated relative import paths. They do not designate additional primary experiments. Do not run the old `dimension` or `allocation` grids for the revised paper.

## Quick verification

From the repository root:

```bash
python simulation_redesign/run_simulations.py --experiment main --mode smoke --config simulation_redesign/pilot_config_v12.json --output simulation_redesign/results/check_main --no-figures
python simulation_redesign/results/DPSQR_Experiment2_n30000_p36000_Pilot/run.py --verify-only --workers 1
python run.py plan --config real_crime
```

The first command is a reduced-size integration test, not a manuscript result. The second checks blockwise replay, tied ranks, score reductions and peeling against the existing reference routines. Use a fresh output directory or `--resume` for the first command if repeating it.

## Reconstruct numerical outputs from the archived records

```bash
python scripts/plot_figures.py
python scripts/plot_calibration.py
python scripts/plot_revision_1212.py --real-data paper_results/plot_sources --output-root outputs
python make_tables.py
python make_figures.py
```

The simulation and calibration figures are written under `figures/`; public benchmark figures are written under `outputs/figures/`; numerical summaries are written under `outputs/tables/`. The revision script regenerates the manuscript screening and crime figures, the full benchmark LaTeX tables, and the benchmark summary and paired-difference CSVs under `outputs/`. The other numerical CSVs supply the values for the remaining manuscript tables. `make_figures.py` generates the optional benchmark boxplots. The calibration plot is regenerated from the archived trajectories.

## Simulation studies

All retained synthetic experiments use the specified nominal privacy budgets and `delta = n**(-1.1)`. The actual stage allocations, selection and fitting rules are implemented in the code. The nominal privacy budget applies to each individual method fit, not the entire collection of reported fits.

### Experiment 1: high-dimensional heteroskedastic regression

Independent or correlated standardized uniform slopes with a latent Gaussian AR(1) copula, `n = 5000, 10000`, `p = 12000` (including intercept), retained size 12. The three quantiles are 0.25, 0.50, 0.75, and the budgets are 0.5 and 1.0. The complete grid has 24 configurations. Different comparator availability follows the manuscript protocol.

```bash
python simulation_redesign/run_simulations.py --experiment main --mode pilot --config simulation_redesign/pilot_config_v12.json --reps 10 --jobs 1
```

The config filename is retained for compatibility; the selected settings also govern the retained v1.3 complete-fit and support-update pilot results. It is not the configuration for the revised screening experiment.

### Experiment 2: screening statistics

The final screening designs use `n = 30000`, `p = 36000` including the forced intercept, and 11 selected slopes. Both compare rank supremum, integrated squared rank process and the clipped raw product, with private and nonprivate variants.

- 2A: independent uniform covariates and pure-scale effects with `a = 0.4, 0.8`; support is quantile-specific. The median has three active slopes, whereas the outer quartiles have five.
- 2B: nonmonotone marginal dependence with cancellation parameter `lambda = 0, 0.5, 1`; five active slopes. The raw-product population score of the first slope vanishes at `lambda = 1`.

Both use all three quantiles and both privacy budgets. The final grid contains 30 configurations (12 + 18). The blockwise implementation preserves stable sorting, exact score reductions and the original data-generator streams while avoiding a full design matrix.

```bash
python run_screening.py --mode pilot --workers 1 --output runs/screening_pilot
```

`quick` uses one replication per design-strength combination at the actual manuscript dimensions (five batches; this is still computationally substantial). `pilot` uses the original 10-replication seed namespace. Results and atomic checkpoints are written to the chosen output directory. Use the same mode and output directory to resume; do not mix incompatible versions.

### Experiment 3: support updates

`support_a` compares two complete update mechanisms from the same private initialization, with common remaining privacy budget. `support_b` evaluates controlled support reselection (`K=0,1,3,T`) for different initial support qualities.

```bash
python simulation_redesign/run_simulations.py --experiment support_a --mode pilot --config simulation_redesign/pilot_config_v12.json --reps 10 --jobs 1
python simulation_redesign/run_simulations.py --experiment support_b --mode pilot --config simulation_redesign/pilot_config_v12.json --reps 10 --jobs 1
```

### Experiment 4: continuous theoretical calibration

The separate calibration implementation uses `n = 100000`, `p = 120000`, no intercept, retained sizes 3 and 5, median regression and nominal epsilon 1. It employs the exact rank-walk bridge sampler for inactive predictors and reconstructs selected columns to preserve the same-sample dependence. Do not substitute the earlier unrelated theory-calibration runner.

```bash
python calibration/run_experiments.py calibration --profile paper --config calibration/configs/protocol.json --repeats 10 --workers 1 --out runs/calibration_pilot
```

The analytic certificate is computed separately by the runner; the archived observations do not establish the true coverage probability.

### Supplementary simulation studies

Run the Gaussian main experiment before the response-tail grid, because compatible Gaussian checkpoints are reused. Use the same mode, repetition count and source version.

```bash
python simulation_redesign/run_simulations.py --experiment tails --mode pilot --config simulation_redesign/pilot_config_v12.json --reps 10 --jobs 1 --main-output simulation_redesign/results/pilot/main
python simulation_redesign/run_simulations.py --experiment unbounded --mode pilot --config simulation_redesign/pilot_config_v12.json --reps 10 --jobs 1
python simulation_redesign/run_simulations.py --experiment weak --mode pilot --config simulation_redesign/pilot_config_v12.json --reps 10 --jobs 1
python simulation_redesign/run_simulations.py --experiment cancellation --mode pilot --config simulation_redesign/pilot_config_v12.json --reps 10 --jobs 1
python simulation_redesign/run_simulations.py --experiment suppressor --mode pilot --config simulation_redesign/pilot_config_v12.json --reps 10 --jobs 1
```

The older linear screening, variance-matched contaminated Gaussian, IQR-matched heavy-tail and smaller-scale screening comparisons are disclosed as historical exploratory diagnostics in the supplement. The corresponding raw rows, source adapters and configurations are included because those numerical results are cited. The original linear screening entry is `--experiment screening` using the retained v1.2 pilot config; it is **not** the final experiment 2.

For the historical contaminated-Gaussian/nonmonotone, quantile-specific and IQR-matched scripts, run `run_pilot.py population` followed by `run_pilot.py pilot` in the named directories (for the IQR experiment use `run_iqr.py`). Invoke them by path from the repository root. Use a separate disposable checkout if regenerating these historical files, as the original scripts write inside their own directories and may replace archived CSVs. The IQR Gaussian branch reuses the ten archived baseline checkpoints.

## Public benchmark applications

The California Housing and Communities and Crime Unnormalized benchmarks are supplied with their original preprocessing and fixed feature selection. See `docs/DATA.md` and `THIRD_PARTY_NOTICES.md` for data and method provenance. Housing uses log median house value; the community response is evaluated in violent crimes per 100,000 residents. Training-only preprocessing is used, with the transformations held fixed for the stated per-fit privacy accounting. The study uses 300 paired splits and the original public-data rule `delta = 10*n_train**(-1.1)`.

```bash
python run.py plan --config real_housing
python run.py plan --config real_crime
python run.py run --config real_housing --workers 1 --output runs/real_housing
python run.py run --config real_crime --workers 1 --output runs/real_crime
```

Housing uses Adapted DP-SGD and Adapted OPM at all three quantiles and DP-Huber-GD at the median. Communities and Crime uses DP-SQR-IHT at all three quantiles and DP-Huber-IHT at the median. Both benchmarks also include nonprivate reference fits. The archived rows retain the common split identifiers for paired check-loss comparisons. Smaller diagnostic configurations (`smoke_real_housing`, `smoke_real_crime`) are also included. Do not interpret these as the full benchmark results.

## Planned independent 300-replication study

Only after the protocol is approved, use `--mode formal --reps 300 --authorize-formal` for the retained simulation-redesign experiments, with a fresh output directory and the same selected config. For `tails`, use `--main-output simulation_redesign/results/formal/main` with compatible formal main checkpoints.

For the final screening and calibration experiments:

```bash
python run_screening.py --mode formal --authorize-formal --workers 1 --output runs/screening_formal
python calibration/run_experiments.py calibration --profile paper --config calibration/configs/formal_candidate.json --repeats 300 --authorize-formal --workers 1 --out runs/calibration_formal
```

The screening formal mode uses a newly assigned independent root seed `202612130041`, distinct from the historical pilot root `202612120499`. The existing complete-fit runner separates pilot and formal namespaces, and the calibration candidate config has a separate seed. The new screening root and all formal settings should be recorded and frozen before the full run; this package does not claim that the full formal seed ledger has already been audited.

## Computational considerations and reproducibility

Parallelism is configurable (`--jobs` or `--workers`); each worker limits BLAS threads. Choose worker counts according to available memory and CPU resources. Keep atomic checkpoints until a run is completed. Use new output directories after changing the source, configuration or mode. The screening runner uses blocks of 64 columns and does not allocate the entire `30000 x 36000` matrix. Its output will grow with replication count.

For a new set of completed runs, retain the original archived measurements separately. The current plotting and summary scripts read the documented archived paths: for an updated paper, prepare a separate working copy with matching new `raw.csv`, `trajectories.csv`, screening records and calibration records at those input paths. Do not overwrite the original review archive. The publication table layout and full final-result import workflow should be checked when formal results become available.

Assembly checks performed for this package include the main reduced-size integration run, screening replay/score/privacy preflight, real-data planning, regeneration of revised simulation figures, public-data plots and numerical CSVs. The full synthetic grids and real-data fitting were not rerun during packaging. See `VALIDATION.md`.

## Citation and attribution

Please cite the corresponding manuscript by Zhuo Li and Xiaochao Xia. The manuscript is under preparation; no publication DOI or acceptance status is asserted. Preserve the third-party notices and applicable upstream licenses. Confirm redistribution permissions for the included benchmark data before making this private repository public.
