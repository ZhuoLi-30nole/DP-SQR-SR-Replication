"""Run the DP-SQR simulations on synthetic data from the project root.

Use "pair" to record both update trajectories in a correlated high-dimensional
heteroskedastic design. "hetero" is the low-dimensional study.
"""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
import fcntl
import hashlib
from itertools import islice
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import time

# Set before any scientific libraries load, including in macOS spawn workers.
BLAS_LIMITS = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
)
for variable in BLAS_LIMITS:
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import norm
from threadpoolctl import threadpool_limits


QUANTILES = (.25, .5, .75)
HETERO_METHODS = ("sqr_gd", "sqr_gd_np", "tran_opm")
PAIR_SCALE_SLOPE = .5 / math.sqrt(3)
PAIR_BETA_LOCATION = (1., 1., 1., 1., 1., 1.)


def configure_project(project):
    sys.path.insert(0, str(Path(project) / "src"))
    threadpool_limits(limits=1)


def find_project(explicit_path):
    candidates = (explicit_path,) if explicit_path else (
        Path.cwd(), Path(__file__).resolve().parents[1],
    )
    for candidate in candidates:
        project = candidate.expanduser().resolve()
        if (project / "src" / "dpsqr" / "pipeline.py").is_file():
            return project
    raise ValueError("Run in the DP-SQR root or supply --project /path/to/DP-SQR.")


def pair_calibration(config, tau):
    from dpsqr.policy import parameters, total_delta
    from dpsqr.privacy import rho_from_eps_delta

    n, p, s = (config[name] for name in ("n", "p", "size"))
    rules = parameters("sqr_sr", n=n, p=p, s=s, regime="high", intercept=True)
    k, gamma_inf = s - 1, 1.
    epsilon, delta = config["epsilon"], total_delta(n)
    epsilon_screen, epsilon_init = epsilon * config["screen_fraction"], epsilon / 12
    epsilon_update = epsilon - epsilon_screen - epsilon_init
    stage_delta = delta / 3
    rho_screen = float(rho_from_eps_delta(epsilon_screen, stage_delta))
    rho_update = float(rho_from_eps_delta(epsilon_update, stage_delta))
    eta, steps, gamma_radial = rules["eta"], rules["steps"], rules["gamma"]
    c_tau = max(tau, 1 - tau)
    score_sensitivity = 2 * gamma_radial * c_tau / n
    gaussian_sd = score_sensitivity * math.sqrt(steps / (2 * rho_update))
    proposal_sensitivity = 2 * eta * gamma_inf * c_tau / n
    # Each update chooses k slopes (2 lambda / b each) and releases s
    # independent signed values (lambda / b each), including the intercept.
    laplace_scale = proposal_sensitivity * math.sqrt((4 * k + s) * steps / (2 * rho_update))
    return {
        "total": {"epsilon": epsilon, "delta": delta, "scope": "one branch per fit"},
        "screen": {"epsilon": epsilon_screen, "delta": stage_delta, "rho": rho_screen,
                   "rounds": k, "sensitivity": 1 / n,
                   "laplace_scale": math.sqrt(2 * k / rho_screen) / n},
        "initialization": {"epsilon": epsilon_init, "delta": stage_delta,
                           "scale_epsilon": epsilon_init / 4,
                           "output_epsilon": 3 * epsilon_init / 4},
        "update": {"epsilon": epsilon_update, "delta": stage_delta, "rho": rho_update},
        "fixed_update": {"radial_bound": gamma_radial, "score_sensitivity": score_sensitivity,
                         "gradient_gaussian_sd": gaussian_sd, "proposal_gaussian_sd": eta * gaussian_sd},
        "adaptive_update": {"coordinate_bound": gamma_inf, "proposal_sensitivity": proposal_sensitivity,
                            "selection_laplace_scale": laplace_scale, "value_laplace_scale": laplace_scale},
        "settings": {"tau": tau, "eta": eta, "steps": steps, "bandwidth": rules["h"],
                     "working_size": s, "forced_intercept": 0, "kernel": rules["kernel"]},
    }


def pair_sample(config, seed):
    """Unit-variance bounded slopes with a latent Gaussian AR(1) dependence."""
    rng = np.random.default_rng(seed)
    n, p, rho = config["n"], config["p"], config["correlation"]
    # Contiguous columns speed up screen sorting and the clipped score products.
    X = rng.standard_normal((p, n)).T
    X[:, 0] = 1.
    innovation_sd = math.sqrt(1 - rho**2)
    for column in range(2, p):
        X[:, column] *= innovation_sd
        X[:, column] += rho * X[:, column - 1]
    slopes = X[:, 1:]
    ndtr(slopes, out=slopes)
    slopes *= 2 * math.sqrt(3)
    slopes -= math.sqrt(3)
    beta = np.zeros(p)
    beta[:len(PAIR_BETA_LOCATION)] = PAIR_BETA_LOCATION
    scale = 1. + PAIR_SCALE_SLOPE * X[:, 1]
    y = X[:, :len(PAIR_BETA_LOCATION)] @ PAIR_BETA_LOCATION + scale * rng.standard_normal(n)
    return X, y, beta


def fixed_refit(X, y, support, initial_coef, calibration, seed, record):
    """Same Gaussian gradient steps as sqr_gd, with a passive trajectory recorder."""
    from dpsqr.core import radial_clip, score_with_multiplier

    design = X[:, support]
    coef = initial_coef.copy()
    rng = np.random.default_rng(seed)
    settings = calibration["settings"]
    tau, steps = settings["tau"], settings["steps"]
    gamma = calibration["fixed_update"]["radial_bound"]
    multiplier = radial_clip(design, gamma)
    mu = math.sqrt(2 * calibration["update"]["rho"])
    sigma = 2 * gamma * max(tau, 1 - tau) * np.sqrt(steps) / (len(y) * mu)
    for _ in range(steps):
        gradient = score_with_multiplier(design, y, coef, multiplier, tau=tau,
                                         h=settings["bandwidth"], kernel=settings["kernel"])
        coef -= settings["eta"] * (gradient + rng.normal(0., sigma, len(support)))
        record(support, coef)
    return coef


def adaptive_refit(X, y, design_multiplier, initial_support, initial_coef, calibration, rng, record):
    """SQR-IHT update with a forced intercept and independent noise on values."""
    from dpsqr.core import kernel_cdf
    from dpsqr.selection import peeling

    settings = calibration["settings"]
    update = calibration["adaptive_update"]
    support, coef = initial_support, initial_coef
    scale = update["value_laplace_scale"]
    candidates = np.arange(1, X.shape[1])
    for _ in range(settings["steps"]):
        # Zero-padded coefficients give the same predictor as this sparse product.
        residual = X[:, support] @ coef - y
        weights = kernel_cdf(residual / settings["bandwidth"], settings["kernel"]) - settings["tau"]
        proposal = -settings["eta"] * (design_multiplier.T @ weights) / len(y)
        proposal[support] += coef
        chosen = peeling(np.abs(proposal[candidates]), len(support) - 1,
                         update["selection_laplace_scale"], rng)
        support = np.r_[0, np.sort(candidates[chosen])]
        coef = proposal[support] + rng.laplace(0., scale, len(support))
        record(support, coef)
    return support, coef


def fit_pair(X, y, design_multiplier, truth, calibration, rep, fit_seed):
    from dpsqr.initialization import initialize_sqr
    from dpsqr.selection import peeling, supremum_rank_utilities

    settings, screen, init = (calibration[key] for key in ("settings", "screen", "initialization"))
    screen_seed, init_seed, fixed_seed, adaptive_seed = fit_seed.spawn(4)
    started = time.perf_counter()
    utilities = supremum_rank_utilities(X[:, 1:], y, settings["tau"])
    chosen = peeling(utilities, screen["rounds"], screen["laplace_scale"],
                     np.random.default_rng(screen_seed)) + 1
    initial_support = np.r_[0, np.sort(chosen)]
    initial = initialize_sqr(
        X[:, initial_support[1:]], y, q=settings["tau"],
        epsilon_initialization=init["epsilon"], delta_initialization=init["delta"],
        output_radius=None, rng=np.random.default_rng(init_seed),
        privacy_mode="uniform_gap", kernel=settings["kernel"], intercept=True,
    )
    warm_seconds = time.perf_counter() - started
    true_slopes = np.flatnonzero(truth[1:]) + 1

    def step_metrics(support, coef):
        error = -truth.copy()
        error[support] += coef
        return int(np.isin(true_slopes, support).all()), float(np.linalg.norm(error))

    shared_start = step_metrics(initial_support, initial.beta)
    trajectory = {"sr": [shared_start], "iht": [shared_start]}

    start_fixed = time.perf_counter()
    fixed_coef = fixed_refit(
        X, y, initial_support, initial.beta, calibration, fixed_seed,
        lambda support, coef: trajectory["sr"].append(step_metrics(support, coef)),
    )
    fixed_seconds = time.perf_counter() - start_fixed
    start_adaptive = time.perf_counter()
    final_support, final_coef = adaptive_refit(
        X, y, design_multiplier, initial_support, initial.beta, calibration,
        np.random.default_rng(adaptive_seed),
        lambda support, coef: trajectory["iht"].append(step_metrics(support, coef)),
    )
    adaptive_seconds = time.perf_counter() - start_adaptive

    fixed_error = -truth.copy()
    fixed_error[initial_support] += fixed_coef
    adaptive_error = -truth.copy()
    adaptive_error[final_support] += final_coef
    fixed_covered, fixed_l2 = trajectory["sr"][-1]
    adaptive_covered, adaptive_l2 = trajectory["iht"][-1]
    return {
        "tau": settings["tau"], "rep": rep, "initial_coverage": shared_start[0],
        "fixed_coverage": fixed_covered, "adaptive_coverage": adaptive_covered,
        "fixed_l2": fixed_l2, "adaptive_l2": adaptive_l2, "paired_l2_difference": fixed_l2 - adaptive_l2,
        "true_slope_x1": truth[1], "fixed_slope_x1": truth[1] + fixed_error[1],
        "adaptive_slope_x1": truth[1] + adaptive_error[1],
        "fixed_slope_abs_error_x1": abs(fixed_error[1]),
        "adaptive_slope_abs_error_x1": abs(adaptive_error[1]),
        "initial_support": initial_support.tolist(), "initial_coefficients": initial.beta.tolist(),
        "adaptive_support": final_support.tolist(), "initialization_gaussian_sd": initial.gaussian_sigma,
        "warm_seconds": warm_seconds, "fixed_update_seconds": fixed_seconds,
        "adaptive_update_seconds": adaptive_seconds,
        "trajectory": trajectory,
    }


def run_pair(config, rep):
    root = np.random.SeedSequence([config["seed"], 0, rep])
    data_seed, *fit_seeds = root.spawn(1 + len(config["taus"]))
    X, y, location = pair_sample(config, data_seed)
    # Coordinate clipping depends on X and the public bound, both shared across tau.
    bound = next(iter(config["calibration"].values()))["adaptive_update"]["coordinate_bound"]
    design_multiplier = np.clip(X, -bound, bound)
    rows = []
    for tau, fit_seed in zip(config["taus"], fit_seeds):
        truth = location.copy()
        q = norm.ppf(tau)
        truth[:2] += (q, PAIR_SCALE_SLOPE * q)
        rows.append(fit_pair(X, y, design_multiplier, truth, config["calibration"][str(tau)], rep, fit_seed))
    return rows


def hetero_sample(n, p, rng):
    """Gaussian location-scale regression; first slope changes by .5 Phi^-1(tau)."""
    X = rng.uniform(-1., 1., (n, p))
    X[:, 0] = 1.
    beta = np.r_[.5, .6 * np.where(np.arange(p - 1) % 2 == 0, 1., -1.)]
    y = X @ beta + (1. + .5 * X[:, 1]) * rng.standard_normal(n)
    return X, y, beta


def run_hetero(config, rep):
    from dpsqr.core import check_loss
    from dpsqr.pipeline import fit_pipeline
    from dpsqr.policy import parameters, total_delta
    from dpsqr.study import budget_check

    n, p = config["n"], config["p"]
    root = np.random.SeedSequence([config["seed"], 1, rep])
    train_seed, test_seed, fit_seeds = root.spawn(3)
    X, y, beta = hetero_sample(n, p, np.random.default_rng(train_seed))
    Xt, yt, _ = hetero_sample(config["test_n"], p, np.random.default_rng(test_seed))
    delta, rows = total_delta(n), []
    for tau, quantile_seed in zip(QUANTILES, fit_seeds.spawn(len(QUANTILES))):
        q = norm.ppf(tau)
        truth = beta.copy()
        truth[:2] += (q, .5 * q)
        oracle_loss = check_loss(yt - Xt @ truth, tau).mean()

        def fit(method, epsilon, seed):
            params = parameters(method, n=n, p=p, regime="low", intercept=True)
            result = fit_pipeline(method, X, y, params, epsilon=epsilon, delta=delta,
                                  tau=tau, seed=int(seed.generate_state(1)[0]))
            if not method.endswith("_np"):
                budget_check(result, epsilon, delta)
            return result

        reference_seed, *budget_seeds = quantile_seed.spawn(1 + len(config["epsilons"]))
        reference = fit("sqr_gd_np", config["epsilons"][0], reference_seed)
        for epsilon, budget_seed in zip(config["epsilons"], budget_seeds):
            private_seeds = iter(budget_seed.spawn(len(HETERO_METHODS) - 1))
            for method in HETERO_METHODS:
                result = reference if method.endswith("_np") else fit(method, epsilon, next(private_seeds))
                residuals = yt - Xt @ result.coef
                loss = check_loss(residuals, tau).mean()
                rows.append({
                    "rep": rep, "tau": tau, "epsilon": epsilon, "delta": delta, "method": method,
                    "true_slope_x1": truth[1], "slope_x1": result.coef[1],
                    "slope_error_x1": result.coef[1] - truth[1],
                    "slope_abs_error_x1": abs(result.coef[1] - truth[1]),
                    "l2_error": np.linalg.norm(result.coef - truth), "test_check_loss": loss,
                    "excess_check_loss": loss - oracle_loss, "test_coverage": np.mean(residuals <= 0),
                    "optimizer_success": result.metadata.get("optimizer_success"),
                })
    return rows


def run_job(config, job):
    if config["experiment"] == "pair":
        return run_pair(config, job[0])
    return run_hetero(config, job[0])


def pending_results(config, jobs, workers, project):
    if not jobs:
        return
    if workers == 1:
        for job in jobs:
            yield job, run_job(config, job)
        return

    pool = ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
        initializer=configure_project, initargs=(project,),
    )
    remaining = iter(jobs)
    running = {}
    try:
        for job in islice(remaining, workers):
            running[pool.submit(run_job, config, job)] = job
        while running:
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for task in finished:
                job = running.pop(task)
                yield job, task.result()
                next_job = next(remaining, None)
                if next_job is not None:
                    running[pool.submit(run_job, config, next_job)] = next_job
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def stats(values):
    n = len(values)
    return float(values.mean()) if n else None, float(values.sem()) if n > 1 else None


def summarize_pair(frame, output):
    rows = []
    for tau, group in frame.groupby("tau", sort=False):
        misses = group[group["initial_coverage"] == 0]
        hits = group[group["initial_coverage"] == 1]
        for stratum, sample in (("all", group), ("initial_full", hits), ("initial_miss", misses)):
            mean, se = stats(sample["paired_l2_difference"])
            rows.append({
                "tau": tau, "stratum": stratum, "n_reps": len(sample),
                "initial_full_n": len(hits), "initial_miss_n": len(misses),
                "initial_coverage": sample["initial_coverage"].mean(),
                "fixed_coverage": sample["fixed_coverage"].mean(),
                "adaptive_coverage": sample["adaptive_coverage"].mean(),
                "adaptive_recovery_rate_given_miss": misses["adaptive_coverage"].mean(),
                "adaptive_loss_rate_given_full": 1. - hits["adaptive_coverage"].mean(),
                "fixed_l2_mean": sample["fixed_l2"].mean(),
                "adaptive_l2_mean": sample["adaptive_l2"].mean(),
                "paired_fixed_minus_adaptive_l2": mean, "paired_se": se,
                "true_slope_x1": group["true_slope_x1"].iloc[0],
                "fixed_slope_x1_mean": sample["fixed_slope_x1"].mean(),
                "adaptive_slope_x1_mean": sample["adaptive_slope_x1"].mean(),
                "fixed_slope_abs_error_x1_mean": sample["fixed_slope_abs_error_x1"].mean(),
                "adaptive_slope_abs_error_x1_mean": sample["adaptive_slope_abs_error_x1"].mean(),
                "fixed_update_seconds_mean": sample["fixed_update_seconds"].mean(),
                "adaptive_update_seconds_mean": sample["adaptive_update_seconds"].mean(),
            })
    pd.DataFrame(rows).to_csv(output, index=False)


def write_trajectories(records, output):
    rows = []
    for result in records:
        paths = result["trajectory"]
        previous_coverage = paths["iht"][0][0]
        for step, (sr, iht) in enumerate(zip(paths["sr"], paths["iht"], strict=True)):
            sr_coverage, sr_error = sr
            iht_coverage, iht_error = iht
            rows.append({
                "tau": result["tau"], "rep": result["rep"], "step": step,
                "sr_full_support": sr_coverage, "iht_full_support": iht_coverage,
                "sr_l2_error": sr_error, "iht_l2_error": iht_error,
                "paired_sr_minus_iht_l2": sr_error - iht_error,
                "iht_lost_full_support": int(previous_coverage == 1 and iht_coverage == 0),
                "iht_recovered_full_support": int(previous_coverage == 0 and iht_coverage == 1),
            })
            previous_coverage = iht_coverage
    raw = pd.DataFrame(rows)
    raw.to_csv(output / "trajectory_raw.csv", index=False)
    summary = raw.groupby(["tau", "step"], sort=False).agg(
        n_reps=("rep", "size"),
        sr_full_count=("sr_full_support", "sum"),
        iht_full_count=("iht_full_support", "sum"),
        sr_mean_l2=("sr_l2_error", "mean"),
        iht_mean_l2=("iht_l2_error", "mean"),
        sr_l2_se=("sr_l2_error", "sem"),
        iht_l2_se=("iht_l2_error", "sem"),
        paired_mean_l2_difference=("paired_sr_minus_iht_l2", "mean"),
        paired_l2_se=("paired_sr_minus_iht_l2", "sem"),
        iht_lost_full_count=("iht_lost_full_support", "sum"),
        iht_recovered_full_count=("iht_recovered_full_support", "sum"),
    ).reset_index()
    summary.to_csv(output / "trajectory_summary.csv", index=False)
    plot_trajectories(summary, output)


def plot_trajectories(summary, output):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    quantiles = summary["tau"].unique()
    n_reps = int(summary["n_reps"].max())
    styles = (
        ("sr", "DP-SQR-SR", "#0072B2", "-"),
        ("iht", "DP-SQR-IHT", "#D55E00", "--"),
    )
    with mpl.rc_context({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }):
        fig, axes = plt.subplots(
            2, len(quantiles), squeeze=False, sharex=True, sharey="row",
            figsize=(max(3.5, 2.42 * len(quantiles)), 4.45), layout="constrained",
        )
        for column, tau in enumerate(quantiles):
            block = summary[summary["tau"] == tau].sort_values("step")
            count_axis, error_axis = axes[:, column]
            count_axis.set_title(rf"$\tau={tau:g}$")
            for prefix, label, color, linestyle in styles:
                mean = block[f"{prefix}_mean_l2"]
                se = block[f"{prefix}_l2_se"].fillna(0.)
                count_axis.plot(block["step"], block[f"{prefix}_full_count"],
                                label=label, color=color, linestyle=linestyle, linewidth=1.5)
                error_axis.plot(block["step"], mean, color=color, linestyle=linestyle, linewidth=1.5)
                error_axis.fill_between(block["step"], (mean - se).clip(lower=0.), mean + se,
                                        color=color, alpha=.14, linewidth=0.)
            count_axis.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
            error_axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
            error_axis.set_xlim(0, int(block["step"].max()))
            error_axis.set_xlabel("Iteration step")
            for axis in (count_axis, error_axis):
                axis.grid(axis="y", color="#E6E9EC", linewidth=.55)
                axis.set_axisbelow(True)
        axes[0, 0].set_ylabel("Full-support count")
        axes[0, 0].set_ylim(-.04 * n_reps, 1.08 * n_reps)
        axes[1, 0].set_ylabel(r"Mean parameter $\ell_2$ error")
        axes[1, 0].set_ylim(bottom=0.)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False,
                   title=f"{n_reps} paired replicates · error bands show ±1 MC SE")
        fig.savefig(output / "trajectory.pdf")
        fig.savefig(output / "trajectory.svg")
        fig.savefig(output / "trajectory.png", dpi=600)
        plt.close(fig)


def summarize_hetero(frame, output):
    metrics = ["slope_x1", "slope_error_x1", "slope_abs_error_x1", "l2_error",
               "test_check_loss", "excess_check_loss", "test_coverage"]
    summary = frame.groupby(["tau", "epsilon", "method"], sort=False).agg(
        n_reps=("rep", "size"), true_slope_x1=("true_slope_x1", "first"),
        **{f"{metric}_{stat}": (metric, stat) for metric in metrics for stat in ("mean", "sem")},
    )
    summary.rename(columns=lambda name: name.removesuffix("_sem") + "_se"
                   if name.endswith("_sem") else name).to_csv(output)


@contextmanager
def exclusive_output(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"An experiment is already writing to {output}.") from None
        yield


def run(config, project, output, workers):
    from dpsqr.study import atomic_json, source_digest

    runner_digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    identity = json.loads(json.dumps({
        "settings": config, "project_source_digest": source_digest(), "runner_sha256": runner_digest,
        "numpy": np.__version__, "pandas": pd.__version__,
    }))
    index = output / "manifest.json"
    if index.exists() and json.loads(index.read_text())["identity"] != identity:
        raise ValueError("Output uses different settings or code. Choose a different --output path.")
    atomic_json(index, {"identity": identity, "last_workers": workers, "blas_threads_per_worker": 1})
    if config["experiment"] == "pair":
        atomic_json(output / "privacy_ledger.json", config["calibration"])
    jobs = [(rep,) for rep in range(config["repeats"])]

    def checkpoint(job):
        return output / "checkpoints" / ("-".join(map(str, job)) + ".json")

    saved = {job: json.loads(checkpoint(job).read_text()) for job in jobs if checkpoint(job).exists()}
    pending = [job for job in jobs if job not in saved]
    print(f"{config['experiment']}: {len(saved)}/{len(jobs)} saved; {min(workers, len(pending))} workers",
          flush=True)
    started = time.perf_counter()
    try:
        for job, records in pending_results(config, pending, min(workers, len(pending)), project):
            atomic_json(checkpoint(job), records)
            saved[job] = records
            if len(saved) % 10 == 0 or len(saved) == len(jobs):
                print(f"{len(saved)}/{len(jobs)} done ({time.perf_counter() - started:.1f}s this session)",
                      flush=True)
    finally:
        if saved:
            records = [record for job in jobs if job in saved for record in saved[job]]
            frame = pd.DataFrame(records).drop(columns="trajectory", errors="ignore")
            frame.to_csv(output / "raw.csv", index=False)
            if config["experiment"] == "pair":
                summarize_pair(frame, output / "summary.csv")
                write_trajectories(records, output)
            else:
                summarize_hetero(frame, output / "summary.csv")
    print(f"Results: {output / 'summary.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, help="DP-SQR root. Defaults to the working directory.")
    subcommands = parser.add_subparsers(dest="experiment", required=True)
    pair = subcommands.add_parser("pair", help="Fixed refit versus IHT in correlated, heteroskedastic high dimensions.")
    hetero = subcommands.add_parser("hetero", help="Heteroskedastic quantile regression.")
    for command, n, p in ((pair, 8000, 10000), (hetero, 1000, 11)):
        command.add_argument("--n", type=int, default=n)
        command.add_argument("--p", type=int, default=p, help="Dimension including intercept.")
        command.add_argument("--repeats", type=int, default=300)
        command.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1),
                             help="Parallel processes, each with one BLAS thread.")
        command.add_argument("--seed", type=int, default=2026112301)
        command.add_argument("--output", type=Path)
    pair.add_argument("--size", type=int, default=12)
    pair.add_argument("--epsilon", type=float, default=1.)
    pair.add_argument("--correlation", type=float, default=.5, help="Latent Gaussian AR(1) correlation.")
    pair.add_argument("--taus", type=float, nargs="+", default=list(QUANTILES))
    pair.add_argument("--screen-fraction", type=float, default=.60)
    hetero.add_argument("--epsilons", type=float, nargs="+", default=[.5, .9])
    hetero.add_argument("--test-n", type=int, default=5000)
    args = parser.parse_args()
    config = vars(args).copy()
    workers = config.pop("workers")
    result_name = "revision_pair_trajectory" if args.experiment == "pair" else "revision_hetero_v3"
    output = (config.pop("output") or Path("results") / result_name).resolve()
    try:
        project = find_project(config.pop("project"))
        if args.n < 20 or args.repeats < 1 or workers < 1 or args.seed < 0:
            raise ValueError("Require n>=20, repeats>=1, workers>=1, and seed>=0.")
        configure_project(project)
        if args.experiment == "pair":
            if not (args.p > max(args.n, args.size) and args.size >= 10 and 0 < args.correlation < 1
                    and 0 < args.screen_fraction < 11 / 12
                    and math.isfinite(args.epsilon) and args.epsilon > 0
                    and len(args.taus) == len(set(args.taus))
                    and all(0 < tau < 1 for tau in args.taus)):
                raise ValueError("Require p>max(n,size), size>=10, 0<correlation<1, "
                                 "0<screen-fraction<11/12, epsilon>0, and distinct taus in (0,1).")
            config["data_design"] = {
                "slopes": "standardized uniform margins with a Gaussian AR(1) copula",
                "nonzero_location_coefficients": PAIR_BETA_LOCATION,
                "error_distribution": "standard Gaussian",
                "error_scale_intercept": 1.,
                "error_scale_slope_x1": PAIR_SCALE_SLOPE,
            }
            config["calibration"] = {str(tau): pair_calibration(config, tau) for tau in args.taus}
        elif not (args.n > args.p >= 2 and args.test_n >= 20
                  and len(args.epsilons) == len(set(args.epsilons))
                  and all(0 < epsilon <= 1 for epsilon in args.epsilons)):
            raise ValueError("Require n>p>=2, test-n>=20, and distinct epsilons in (0,1].")
        with exclusive_output(output):
            run(config, project, output, workers)
    except ValueError as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        print("Stopped. Rerun the same command to resume from saved checkpoints.", file=sys.stderr)
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
