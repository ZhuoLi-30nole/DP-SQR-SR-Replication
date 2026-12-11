"""Fit and evaluate one complete paired synthetic data replication."""
from dataclasses import dataclass
from functools import lru_cache
from math import ceil, log, sqrt
from time import perf_counter

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.stats import norm

from dpsqr.methods import sqr_gd
from dpsqr.pipeline import _initializer, fit_pipeline
from dpsqr.policy import allocation, parameters
from dpsqr.privacy import rho_from_eps_delta
from dpsqr.selection import peeling

from .design import (DISTRIBUTIONS, SQRT3, excess_loss, lower_rank_group,
                     predictor_rows, quantile_coefficients, rank_scores,
                     response, seed_for)
from .rank_bridge import NullColumns


@dataclass(frozen=True)
class Task:
    experiment: str
    n: int
    p: int
    rho: float
    rep: int

    @property
    def key(self):
        return f"n{self.n}-p{self.p}-rho{self.rho:g}-rep{self.rep:04d}"


def build_tasks(name, protocol, repeats, profile):
    block = protocol[name]
    n_values = block["n"] if name == "main" else [block["n"]]
    rho_values = block["rho"] if name == "main" else [block.get("rho", 0.)]
    p = block["p"]
    if profile == "smoke":
        n_values = [240]
        p = 360
        rho_values = [0.3 if name != "calibration" else 0.]
    return [
        Task(name, n, p, rho_value, rep)
        for rep in range(1, repeats + 1)
        for n in n_values
        for rho_value in rho_values
    ]


def select_rank(scores, n, size, epsilon, private, rng, intercept):
    stages = allocation("sqr_sr", epsilon, n**(-1.1), n)
    offset = int(intercept)
    rounds = size - offset
    scale = 0.
    if private:
        rho = rho_from_eps_delta(stages["eps_s"], stages["del_s"])
        scale = sqrt(2 * rounds / rho) / n
    slopes = peeling(scores[offset:], rounds, scale, rng) + offset
    support = np.sort(np.r_[0, slopes]) if intercept else np.sort(slopes)
    return support, stages, scale


def restricted_fit(x, y, tau, p, size, stages, private, init_rng, refit_rng,
                   intercept, trace=None):
    """Same initializer and Gaussian refit as the benchmark complete SR pipeline."""
    beta0, initialization = _initializer(
        x, y, "sqr", stages["eps_i"], stages["del_i"], tau, None,
        "uniform_gap", init_rng, private, 0 if intercept else None)
    fit = sqr_gd(
        x, y, tau=tau, beta0=beta0, h=(log(p * len(y)) / len(y))**.25,
        gamma=sqrt(size), eta=.4, steps=ceil(3 * log(len(y))),
        epsilon=stages["eps_m"] if private else None,
        delta=stages["del_m"] if private else None,
        private=private, seed=refit_rng, trace=trace)
    return beta0, initialization, fit


def record(task, tau, epsilon, size, noise, method, truth, support, coef, initial):
    active = np.flatnonzero(np.abs(truth) > 1e-12)
    if task.experiment != "calibration":
        active = active[active != 0]
    in_support = np.isin(active, support)
    in_initial = np.isin(active, initial)
    selected_error = float(np.sum((coef - truth[support])**2))
    omission_error = float(np.sum(truth[active[~in_support]]**2))
    # Include an omitted intercept in Euclidean error, but leave it out of slope Recall.
    if task.experiment != "calibration" and 0 not in support:
        omission_error += float(truth[0]**2)
    b1, b5 = (0, 0) if task.experiment == "calibration" else (1, 5)
    values = dict(zip(support.tolist(), coef.tolist()))
    return {
        "experiment": task.experiment, "n": task.n, "p": task.p,
        "rho": task.rho, "rep": task.rep, "s": size, "tau": tau,
        "epsilon": epsilon, "noise": noise, "method": method,
        "private": method in {"sqr_sr", "sqr_iht", "huber_iht"},
        "delta_reference": task.n**(-1.1),
        "true_support": active.tolist(), "initial_support": initial.tolist(),
        "selected_support": support.tolist(), "coefficients": coef.tolist(),
        "coverage": int(np.all(in_support)), "initial_coverage": int(np.all(in_initial)),
        "recall": float(np.mean(in_support)), "initial_recall": float(np.mean(in_initial)),
        "selected_sq_error": selected_error, "omission_sq_error": omission_error,
        "squared_error": selected_error + omission_error,
        "l2_error": sqrt(selected_error + omission_error),
        "beta1": values.get(b1, 0.), "true_beta1": float(truth[b1]),
        "beta5": values.get(b5, 0.) if task.experiment != "calibration" else None,
        "true_beta5": float(truth[b5]) if task.experiment != "calibration" else None,
        "x5_selected": int(b5 in values) if task.experiment != "calibration" else None,
    }


@lru_cache(maxsize=64)
def best_location_shift(tau, rho, noise):
    """Population constant residual quantile using 2D Gauss-Hermite quadrature."""
    if tau == .5:
        return 0.
    nodes, weights = np.polynomial.hermite.hermgauss(40)
    normal_nodes = sqrt(2) * nodes
    correlation = rho**4
    g1 = normal_nodes[:, None]
    g5 = correlation * g1 + sqrt(1 - correlation**2) * normal_nodes[None, :]
    sigma = 1 + .25 * (2 * ndtr(g1) - 1) + .5 * (2 * ndtr(g5) - 1)
    weights = np.outer(weights, weights) / np.pi
    dist = DISTRIBUTIONS[noise]
    scale = norm.ppf(.75) / dist.ppf(.75)
    return float(brentq(lambda c: np.sum(weights * dist.cdf(c / (scale * sigma))) - tau,
                         -10, 10))


def branches(name, block, main):
    if name == "working_size":
        return [(block["tau"], block["epsilon"], size, "sqr_sr") for size in block["s"]]
    return [
        (tau, epsilon, block["s"], method)
        for tau in block["tau"]
        for epsilon in block["epsilon"]
        for method in main["methods"]
        if method != "huber_iht" or tau == .5
    ]


def heteroskedastic(task, protocol):
    name = task.experiment
    block = protocol[name]
    master = protocol["seed"]
    labels = (task.n, task.p, task.rho, task.rep)
    competitors = block.get("competitors", ())
    corr = block.get("latent_correlation", 0.)
    data_seed = seed_for(master, "predictors", *labels)
    error_seed = seed_for(master, "errors", *labels)
    test_seed = seed_for(master, "test", *labels)
    x = predictor_rows(task.n, task.p, task.rho, np.random.default_rng(data_seed),
                       competitors, corr)
    u = np.random.default_rng(error_seed).random(task.n)
    tests_u = np.random.default_rng(seed_for(test_seed, "errors")).random(protocol["test_n"])
    plan = branches(name, block, protocol["main"])
    noises = block.get("noise", ["gaussian"])
    rows = []
    for noise in noises:
        y = response(x, u, noise)
        taus = sorted({tau for tau, _, _, _ in plan})
        scores = rank_scores(x, y, taus)
        true_coefs = {tau: quantile_coefficients(task.p, tau, noise) for tau in taus}
        nonprivate_cache = {}
        for tau, epsilon, size, method in plan:
            private = not method.endswith("_np")
            # Nonprivate results are shared across epsilon and labeled for pairing.
            fit_seed = seed_for(master, "fit", *labels, noise, tau, size, method,
                                epsilon if private else None, bool(competitors))
            cache_key = (tau, size, method)
            if not private and cache_key in nonprivate_cache:
                row = {**nonprivate_cache[cache_key], "epsilon": epsilon}
                rows.append(row)
                continue
            truth = true_coefs[tau]
            if method in {"sqr_sr", "sqr_sr_np"}:
                screen_rng, init_rng, refit_rng = [
                    np.random.default_rng(child) for child in np.random.SeedSequence(fit_seed).spawn(3)
                ]
                support, stages, scale = select_rank(scores[tau], task.n, size, epsilon,
                                                     private, screen_rng, intercept=True)
                local_x = x[:, support]
                _, init, fit = restricted_fit(local_x, y, tau, task.p, size, stages,
                                               private, init_rng, refit_rng, intercept=True)
                row = record(task, tau, epsilon, size, noise, method, truth,
                             support, fit.coef, support)
                row.update(
                    clip_fraction=float(np.mean(np.linalg.norm(local_x, axis=1) > sqrt(size))),
                    screen_noise_scale=scale,
                    init_bw=init.bandwidth,
                    init_gap_bound=init.metadata["uniform_gap_bound"],
                   init_gaussian_sd=init.gaussian_sigma,
                   refit_gaussian_sd=fit.privacy["gradient_sd"],
                   scale_ledger=init.metadata,
                    stage_budget=stages if private else None)
            else:
                settings = parameters(method, n=task.n, p=task.p, regime="high",
                                      s=size, intercept=True)
                fit = fit_pipeline(method, x, y, settings, epsilon=epsilon, delta=task.n**(-1.1),
                                   tau=tau, seed=fit_seed)
                support = fit.support
                row = record(task, tau, epsilon, size, noise, method, truth,
                             support, fit.coef[support],
                             np.array(fit.metadata["initialization_support"]))
                row.update(stage_budget=fit.privacy["stages"] if private else None)
                if private:
                    np.testing.assert_allclose(fit.privacy["actual_epsilon"], epsilon)
                    np.testing.assert_allclose(fit.privacy["actual_delta"], task.n**(-1.1), atol=1e-15)
            row.update(data_seed=data_seed, error_seed=error_seed,
                       test_seed=test_seed, fit_seed=fit_seed)
            if competitors:
                row.update(competitor_count=len(set(competitors).intersection(support)),
                           **{f"competitor_{j}_selected": int(j in support) for j in competitors})
            if not private:
                nonprivate_cache[cache_key] = row
            rows.append(row)
    del x
    test_x = predictor_rows(protocol["test_n"], task.p, task.rho,
                            np.random.default_rng(seed_for(test_seed, "predictors")),
                            competitors, corr)
    test_y = {noise: response(test_x, tests_u, noise) for noise in noises}
    predictions = {}
    for row in rows:
        key = row["noise"], row["tau"]
        if key not in predictions:
            truth = quantile_coefficients(task.p, key[1], key[0])
            predictions[key] = test_x[:, :6] @ truth[:6]
        test_fit = test_x[:, row["selected_support"]] @ np.asarray(row["coefficients"])
        row["excess_check_loss"] = excess_loss(test_y[key[0]], test_fit, predictions[key], key[1])
        if name == "main":
            location = test_x[:, :5] @ np.array([1, 1, 1, 1, -1])
            offset = best_location_shift(key[1], task.rho, key[0])
            row["location_oracle_excess"] = excess_loss(
                test_y[key[0]], location + offset, predictions[key], key[1])
    return rows


def calibrate(task, protocol, profile, engine):
    config = protocol["calibration"]
    from .theory import continuous_bounds
    certificates = {r["s"]: r for r in continuous_bounds(config)} if profile == "paper" else {}
    epsilon, tau = config["epsilon"], config["tau"]
    if tau != .5:
        raise ValueError("The continuous calibration generator uses tau=.5.")
    truth = np.zeros(task.p)
    truth[:len(config["beta"])] = config["beta"]
    master = seed_for(protocol["seed"], "calibration", task.n, task.p, task.rep)
    rng = np.random.default_rng(seed_for(master, "active-response"))
    active = rng.uniform(-SQRT3, SQRT3, (task.n, len(config["beta"])))
    y = active @ truth[:active.shape[1]] + rng.standard_normal(task.n)
    low = lower_rank_group(y, tau)
    nulls = NullColumns(task.n, task.p, active, y, low, master, engine)
    scores = np.r_[rank_scores(active, y, (.5,))[.5], nulls.scores()]
    supports = []
    for size in config["s"]:
        fit_seed = seed_for(master, "fit", size)
        screen_rng, init_rng, refit_rng = [
            np.random.default_rng(child) for child in np.random.SeedSequence(fit_seed).spawn(3)
        ]
        support, stages, scale = select_rank(scores, task.n, size, epsilon,
                                             True, screen_rng, intercept=False)
        supports.append((size, support, stages, scale, init_rng, refit_rng, fit_seed))
    rows = []
    for size, support, stages, scale, init_rng, refit_rng, fit_seed in supports:
        x = nulls.selected(support)
        distances = []
        selected_truth = truth[support]
        omitted_sq = float(np.sum(truth[~np.isin(np.arange(task.p), support)]**2))

        def save_distance(_, beta):
            distances.append(float(np.hypot(np.linalg.norm(beta - selected_truth), sqrt(omitted_sq))))

        _, init, fit = restricted_fit(x, y, tau, task.p, size, stages, True,
                                      init_rng, refit_rng, intercept=False, trace=save_distance)
        row = record(task, tau, epsilon, size, "gaussian", "sqr_sr",
                     truth, support, fit.coef, support)
        radius = config["local_radius"]
        entered = next((t for t, error in enumerate(distances) if error <= radius), None)
        matched = profile == "paper"
        certificate = certificates[size] if matched else None
        error_bound = certificate["error_upper"] if matched else None
        entry_bound = certificate["entry_upper"] if matched else None
        row.update(fit_seed=fit_seed, data_seed=master, engine=engine, stage_budget=stages,
                   screen_noise_scale=scale, init_bw=init.bandwidth,
                   init_gap_bound=init.metadata["uniform_gap_bound"],
                   init_gaussian_sd=init.gaussian_sigma,
                   refit_gaussian_sd=fit.privacy["gradient_sd"],
                   scale_ledger=init.metadata,
                   clip_fraction=float(np.mean(np.linalg.norm(x, axis=1) > sqrt(size))),
                   initial_l2_error=distances[0], l2_trajectory=distances,
                   entered_step=entered,
                   stayed_in_local_ball=int(all(d <= radius for d in distances[entered:]))
                   if entered is not None else 0,
                   target_error=error_bound, target_entry=entry_bound,
                   coverage_and_error=int(row["coverage"] and row["l2_error"] <= error_bound)
                   if matched else None,
                   joint_at_recomputed_bounds=int(row["coverage"] and entered is not None
                       and entered <= entry_bound and all(d <= radius for d in distances[entered:])
                       and row["l2_error"] <= error_bound) if matched else None,
                   coverage_and_entry=int(row["coverage"] and entered is not None
                                          and entered <= entry_bound)
                   if matched else None)
        rows.append(row)
    return rows


def simulate(task, protocol, profile, engine):
    start = perf_counter()
    rows = (calibrate(task, protocol, profile, engine) if task.experiment == "calibration"
            else heteroskedastic(task, protocol))
    return {"task": task.key, "seconds": perf_counter() - start, "rows": rows}
