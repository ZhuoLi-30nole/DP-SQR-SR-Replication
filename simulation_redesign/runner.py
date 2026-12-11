"""One paired batch per setting and repetition."""
import math
import resource
import sys
from time import perf_counter
import traceback

import numpy as np
from threadpoolctl import threadpool_limits

from dpsqr.policy import parameters
from dpsqr.study import digest
from simulation_redesign.design import sample, task_methods, truth
from simulation_redesign.fit import (budget, dynamic, fixed, initialize, metrics, paired_rank_scores, rules,
                                     schedule, screen, screening_scores, trajectory)


def seed(root, *parts):
    return int(digest([root, *parts])[:16], 16)


def data_id(setting):
    return {k: v for k, v in setting.items()
            if k not in {"allocation", "reuse_main", "noise", "s", "epsilon", "tau", "initial_hits"}} | {
        "noise": setting.get("noise", "gaussian")}


def rng(value, stage):
    return np.random.default_rng(seed(value, stage))


def memory_peak():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak*1024


def run_batch(task):
    with threadpool_limits(limits=1), np.errstate(over="raise", invalid="raise", divide="raise"):
        return fit_batch(task)


def fit_batch(task):
    scenario, experiment = task["scenario"], task["experiment"]
    config, rep, mode = task["config"], task["rep"], task["mode"]
    root = seed(config["seed"], mode, "data", data_id(scenario), rep)
    train_seed, test_seed = seed(root, "train"), seed(root, "test")
    started = perf_counter()
    X, y = sample(scenario, scenario["n"], train_seed)
    variants = task_methods(experiment, scenario, config, mode)
    needs_predictions = experiment != "screening" or any(v.endswith("_refit") for v in variants)
    # A screening-only batch uses no test-matrix values. The test seed is
    # still recorded and remains independently reproducible.
    Xt, yt = sample(scenario, scenario["test_n"], test_seed) if needs_predictions else (None, None)
    data_seconds = perf_counter()-started
    beta_star = truth(scenario)
    forced = int(scenario["intercept"])
    eps, tau = scenario["epsilon"], scenario["tau"]
    delta = scenario["n"]**(-config.get("delta_exponent", 2))
    active = np.flatnonzero(beta_star[forced:])+forced
    stage_root = seed(config["seed"], mode, "fit", experiment, scenario, rep)
    common = None
    utilities = {}
    rows = []
    for variant in variants:
        base, _, candidate = variant.partition(":")
        private = not base.endswith("_np")
        fit_seed = seed(stage_root, variant)
        t0 = perf_counter()
        row = dict(experiment_id=experiment, scenario_id=task["scenario_id"], rep_id=rep,
                   mode=mode, method=variant, n=scenario["n"], p=scenario["p"], s=scenario["s"],
                   rho=scenario["rho"], tau=tau, epsilon=eps, delta=delta,
                   test_n=scenario["test_n"], intercept=bool(forced),
                   noise=scenario.get("noise", "gaussian"), dgp=scenario.get("dgp", "main"),
                   distribution=scenario.get("distribution", "uniform" if forced else "normal_block"),
                   allocation=scenario.get("allocation"), initial_hits=scenario.get("initial_hits"),
                   train_seed=str(train_seed), test_seed=str(test_seed), method_seed=str(fit_seed),
                   config_hash=task["config_hash"], code_version=task["code_version"],
                   attempt=task["attempt"], data_seconds=data_seconds,
                   true_active=active.tolist(), true_nonzero={str(j): beta_star[j] for j in np.flatnonzero(beta_star)},
                   privacy_scope="fixed-size replace-one; one fitted branch; ideal arithmetic",
                   status="ok", error=None)
        score_cached = False
        score_computed = 0.
        trace = experiment in ("support_a", "support_b")
        try:
            local_config = config.copy()
            chosen_allocation = scenario.get("allocation")
            if candidate and base == "sr":
                chosen_allocation = candidate
            if candidate and base == "iht":
                local_config["iht_profile"] = candidate
            if candidate and base == "oracle_full":
                local_config["oracle_full_init_fraction"] = float(candidate)
            category = base.removesuffix("_np")
            method = category if category in ("iht", "huber", "oracle_matched", "oracle_full") else "sr"
            if experiment == "support_b":
                method = "controlled"
            stages = budget(eps, delta, method, local_config, chosen_allocation)
            opts = rules(scenario, local_config, method if experiment != "support_a" else "sr")
            if experiment == "screening":
                kind, operation = variant.split("_")
            else:
                kind = "product" if method in ("iht", "huber") else "rank"
                operation = "fit"

            if method.startswith("oracle"):
                initial = np.sort(np.r_[np.arange(forced), active])
                selection_ledger = []
            elif experiment == "support_b":
                hits = scenario["initial_hits"]
                if common is None:
                    # One random cyclic order balances each active slope over blocks of 5 reps.
                    permutation = rng(seed(config["seed"], mode, "balanced-active", data_id(scenario)),
                                      "active-order").permutation(active)
                    picked = np.roll(permutation, rep % len(active))[:hits]
                    null = np.setdiff1d(np.arange(forced, scenario["p"]), active)
                    noise_slopes = rng(stage_root, "controlled-null").choice(
                        null, size=scenario["s"]-forced-hits, replace=False)
                    initial = np.sort(np.r_[np.arange(forced), picked, noise_slopes])
                else:
                    initial = common[0]
                selection_ledger = []
            elif experiment == "support_a" and common is not None:
                initial, _, selection_ledger, _, _ = common
            else:
                screen_seed = stage_root if experiment == "support_a" else fit_seed
                score_cached = kind in utilities
                if not score_cached:
                    clock = perf_counter()
                    if experiment == "screening" and kind in ("rank", "integrated"):
                        paired = paired_rank_scores(X, y, tau)
                        score_computed = perf_counter()-clock
                        utilities.update({name: (value, score_computed/2) for name, value in paired.items()})
                    else:
                        value = screening_scores(kind, X, y, tau)
                        score_computed = perf_counter()-clock
                        utilities[kind] = value, score_computed
                score_data, score_seconds = utilities[kind]
                clock = perf_counter()
                initial, ledger_entry = screen(kind, X, y, scenario, stages["screen"],
                                               rng(screen_seed, "screen"), private,
                                               common=experiment == "screening", prepared=score_data)
                row.update(score_seconds=score_seconds, peeling_seconds=perf_counter()-clock)
                selection_ledger = [ledger_entry]
                if experiment in ("screening", "main", "weak", "cancellation", "suppressor") and kind == "rank":
                    scores = score_data[0]
                    weakest = int(active[np.argmin(scores[active])])
                    row["active_ranks"] = {str(j+1-forced): int(1+np.count_nonzero(
                        scores[forced:] > scores[j])) for j in active}
                    row["weakest_rank"] = row["active_ranks"][str(weakest+1-forced)]
                    row["weakest_rank_score"] = float(scores[weakest])
                elif experiment == "screening":
                    scores = score_data[0]
                    row["active_ranks"] = {str(j+1-forced): int(1+np.count_nonzero(
                        scores[forced:] > scores[j])) for j in active}
                    row["weakest_rank"] = max(row["active_ranks"].values())

            ledger = list(selection_ledger)
            estimate = None
            support = initial
            if operation not in {"np", "private"}:
                init_seed = stage_root if trace else fit_seed
                if trace and common is not None:
                    _, initial_coef, _, init_ledger, init_compute_seconds = common
                    row["shared_stage_seconds"] = init_compute_seconds
                else:
                    initial_coef, init_ledger = initialize(
                        X, y, initial, scenario, stages["init"], rng(init_seed, "init"),
                        private, family=method if method == "huber" else "sqr")
                    if trace:
                        init_compute_seconds = perf_counter()-t0
                        common = (initial, initial_coef, selection_ledger, init_ledger, init_compute_seconds)
                ledger.extend(init_ledger)
                record = None
                if trace:
                    states, events, record = trajectory(beta_star, forced, initial, initial_coef)
                if category in ("iht", "huber", "shared_iht") or experiment == "support_b":
                    if category == "shared_iht":
                        opts["gamma"] = 1.
                    threshold = None
                    if method == "huber":
                        huber = parameters("huber_iht", n=len(y), p=X.shape[1], s=scenario["s"], regime="high")
                        opts.update(eta=huber["lr"], gamma=huber["B"])
                        threshold = .04*init_ledger[-1]["scale"]*math.sqrt(
                            len(y)*eps/(scenario["s"]*math.log(X.shape[1])+math.log(len(y))))
                    chosen_steps = schedule(opts["steps"], variant if experiment == "support_b" else "K=T")
                    support, values, update = dynamic(
                        X, y, initial, initial_coef, opts, scenario, stages["update"],
                        rng(fit_seed, "update"), private, chosen_steps, record, threshold)
                else:
                    if method.startswith("oracle"):
                        opts["gamma"] = math.sqrt(len(support))
                    values, update = fixed(X, y, support, initial_coef, opts, tau, stages["update"],
                                           rng(fit_seed, "update"), private, record)
                ledger.append(update)
                row["coefficients_on_support"] = values.tolist()
                estimate = np.zeros(scenario["p"])
                estimate[support] = values
                if trace:
                    row.update(trajectory=states, support_events=events,
                               n_losses=sum(event["n_deleted"] for event in events),
                               n_recoveries=sum(event["n_recovered"] for event in events))

            if forced and (0 not in initial or 0 not in support):
                raise ArithmeticError("Intercept not retained")
            if len(support) > scenario["s"] or len(np.unique(support)) != len(support):
                raise ArithmeticError("Invalid working support")
            spent_eps = sum(stage["epsilon"] for stage in ledger)
            spent_delta = sum(stage["delta"] for stage in ledger)
            if spent_eps > eps*(1+1e-12) or spent_delta > delta*(1+1e-12):
                raise ArithmeticError("Sequential budget exceeded")
            row.update(privacy=dict(private=private, stages=ledger, actual_epsilon=spent_eps,
                                    actual_delta=spent_delta, finite_precision_dp_proved=False),
                       initial_support=initial.tolist(), selected=support.tolist(),
                       initializer_seed=str(seed(stage_root if experiment.startswith("support_") else fit_seed, "init")),
                       screening_seed=str(seed(stage_root if experiment == "support_a" else fit_seed, "screen")),
                       update_seed=str(seed(fit_seed, "update")))
            measured = perf_counter()-t0
            # Charge every comparable method for the shared preprocessing it would need alone.
            equivalent = measured + row.get("shared_stage_seconds", 0.)
            if "score_seconds" in row:
                equivalent += row["score_seconds"]-score_computed
            row.update(seconds=equivalent, measured_seconds=measured)
            row.update(metrics(estimate, support, initial, beta_star, Xt, yt, tau, forced))
            if scenario.get("dgp") not in ("weak", "cancellation", "suppressor"):
                row.pop("stress_signal_selected")
        except MemoryError:
            raise
        except (FloatingPointError, ArithmeticError) as error:
            row.update(status="algorithm_failure", error=type(error).__name__+": "+str(error),
                       traceback=traceback.format_exc(), seconds=perf_counter()-t0)
        except Exception as error:
            row.update(status="execution_error", error=type(error).__name__+": "+str(error),
                       traceback=traceback.format_exc(), seconds=perf_counter()-t0)
        rows.append(row)
    return dict(rows=rows, worker_peak_rss_bytes=memory_peak(),
                batch_seconds=perf_counter()-started, data_seconds=data_seconds)
