"""Adapters for the existing screening, initialization and refitting mechanisms."""
import math

import numpy as np

from dpsqr.baselines.huber import _clip, _clip_with_intercept, highdim_step_budget
from dpsqr.core import check_loss, kernel_cdf
from dpsqr.initialization import _clipped_product_scores
from dpsqr.methods import sqr_gd
from dpsqr.pipeline import _initializer
from dpsqr.policy import parameters
from dpsqr.privacy import mu_from_eps_delta, rho_from_eps_delta
from dpsqr.selection import cqs_utilities, peeling, rank_and_cqs_utilities, supremum_rank_utilities
from dpsqr.support_diagnostics import state_record, update_record

from scripts.revision_experiments_v3 import fixed_refit
from simulation_redesign.design import ALLOCATIONS


def budget(epsilon, delta, method, config, allocation=None):
    if method == "oracle_matched":
        result = budget(epsilon, delta, "sr", config, allocation)
        result["screen"] = (0., 0.)
        return result
    if method == "oracle_full":
        i = config["oracle_full_init_fraction"]
        return dict(screen=(0., 0.), init=(i*epsilon, delta/2),
                    update=((1-i)*epsilon, delta/2))
    if method == "controlled":
        return dict(screen=(0., 0.), init=(epsilon/12, delta/2),
                    update=(11*epsilon/12, delta/2))
    if method == "iht":
        public = config["iht_profiles"][config["iht_profile"]]
        scr, i = public["screen"], public["init"]
        return dict(screen=(scr*epsilon, 0.), init=(i*epsilon, delta/2),
                    update=((1-scr-i)*epsilon, delta/2))
    if method == "huber":
        return dict(screen=(epsilon/3, 0.), init=(epsilon/3, delta/2),
                    update=(epsilon/3, delta/2))
    scr = ALLOCATIONS[allocation or config["sr_allocation"]]
    return dict(screen=(scr*epsilon, delta/3), init=(epsilon/12, delta/3),
                update=((1-scr-1/12)*epsilon, delta/3))


def rules(scenario, config, method):
    n, p, s = (scenario[key] for key in ("n", "p", "s"))
    opts = parameters("sqr_sr", n=n, p=p, s=s, regime="high")
    if method == "iht":
        profile = config["iht_profiles"][config["iht_profile"]]
        opts.update(eta=profile["eta"], gamma=profile["gamma"],
                    steps=math.ceil(profile["steps_factor"]*math.log(n)))
    if "_smoke_steps" in scenario:
        opts["steps"] = scenario["_smoke_steps"]
    return {key: opts[key] for key in ("h", "gamma", "eta", "steps", "kernel")}


def screening_scores(kind, X, y, tau):
    n, p = X.shape
    c = max(tau, 1-tau)
    if kind == "rank":
        return supremum_rank_utilities(X, y, tau), 1/n
    if kind == "integrated":
        # Each strict-threshold process has sensitivity 1/n and magnitude <=c.
        # Changing the empirical integrating measure adds at most c²/n.
        return cqs_utilities(X, y, tau), (2*c+c*c)/n
    xi = math.sqrt(math.log(n*p))
    return _clipped_product_scores(X, y, xi), 2*xi/n


def paired_rank_scores(X, y, tau):
    rank, integrated = rank_and_cqs_utilities(X, y, tau)
    n, c = len(y), max(tau, 1-tau)
    return {"rank": (rank, 1/n), "integrated": (integrated, (2*c+c*c)/n)}


def screen(kind, X, y, scenario, stage, rng, private, *, common=False, prepared=None):
    forced = int(scenario["intercept"])
    k = scenario["s"] - forced
    tau = scenario["tau"]
    values, sensitivity = (screening_scores(kind, X, y, tau)
                           if prepared is None else prepared)
    eps, delta = stage
    rho = None
    if not private:
        scale = 0.
    elif kind == "product" and not common:
        scale = 2*k*sensitivity/eps  # Chang's legacy pure-DP screen.
    else:
        rho = rho_from_eps_delta(eps, delta)
        scale = sensitivity*math.sqrt(2*k/rho)
    chosen = forced + peeling(values[forced:], k, scale, rng)
    support = np.sort(np.r_[np.arange(forced), chosen])
    ledger = dict(stage="screen", mechanism=kind, rounds=k, candidates=X.shape[1]-forced,
                  sensitivity=sensitivity, laplace_scale=scale, rho=rho,
                  epsilon=eps if private else 0., delta=delta if private else 0.)
    return support, ledger


def initialize(X, y, support, scenario, stage, rng, private, family="sqr"):
    eps, delta = stage
    local, fit = _initializer(X[:, support], y, family, eps, delta, scenario["tau"],
                              None, "uniform_gap", rng, private,
                              intercept_index=0 if scenario["intercept"] else None)
    return local, [
        dict(stage="scale", epsilon=eps/4 if private else 0., delta=0.,
             mechanisms="two Laplace clipped moments",
             mean_laplace_scale=fit.metadata["mean_laplace_scale"],
             second_moment_laplace_scale=fit.metadata["second_moment_laplace_scale"],
             response_clip=fit.metadata["response_clip"]),
        dict(stage="initial_output", epsilon=3*eps/4 if private else 0.,
             delta=delta if private else 0., method=fit.method, bandwidth=fit.bandwidth,
             sensitivity=fit.sensitivity_bound, gaussian_sd=fit.gaussian_sigma,
             iterations=fit.metadata["optimization_iterations"],
             uniform_gap=fit.metadata["uniform_gap_bound"], scale=fit.scale),
    ]


def trajectory(truth, forced, support, coef):
    active = np.flatnonzero(truth[forced:])
    active += forced
    states, updates = [], []

    def record(current, values, selected=False):
        step = len(states)
        state = state_record(algorithm="update", step=step, support=current,
                             coef=values, truth=truth, active=active)
        state["selection_performed"] = selected
        if states:
            prev = states[-1]
            updates.append(update_record(step=step, support_before=prev["support"],
                                         support_after=current, truth=truth, active=active,
                                         omission_before=prev["omission_loss"],
                                         omission_after=state["omission_loss"]))
        states.append(state)

    record(support, coef)
    return states, updates, record


def fixed(X, y, support, coef, opts, tau, stage, rng, private, record=None):
    eps, delta = stage
    mu = mu_from_eps_delta(eps, delta) if private else None
    sd = (2*opts["gamma"]*max(tau, 1-tau)/len(y)
          * math.sqrt(opts["steps"])/mu) if private else 0.
    if record is None:
        design = X[:, support]
        fit = sqr_gd(design, y, tau=tau, beta0=coef, mu=mu,
                     private=private, clip_nonprivate=False, seed=rng, **opts)
        out = fit.coef
    else:
        calibration = dict(settings=dict(tau=tau, steps=opts["steps"], eta=opts["eta"],
                                         bandwidth=opts["h"], kernel=opts["kernel"]),
                           fixed_update=dict(radial_bound=opts["gamma"]), update=dict(rho=mu**2/2))
        out = fixed_refit(X, y, support, coef, calibration, rng, record)
        design = X[:, support]
    clip = float(np.mean(np.linalg.norm(design, axis=1) > opts["gamma"])) if private else 0.
    return out, dict(stage="update", epsilon=eps if private else 0.,
                     delta=delta if private else 0., mu=mu, accountant="GDP" if private else None,
                     gradient_gaussian_sd=sd,
                     steps=opts["steps"], gamma=opts["gamma"], eta=opts["eta"],
                     bandwidth=opts["h"], clipped_rows=clip)


def dynamic(X, y, support, coef, opts, scenario, stage, rng, private, schedule,
            record=None, huber_scale=None):
    steps, eta, gamma = (opts[key] for key in ("steps", "eta", "gamma"))
    n, p = X.shape
    s = len(support)
    forced = int(scenario["intercept"])
    k = s - forced
    tau = scenario["tau"]
    eps, delta = stage
    rho_sel, rho_val, selection_scale, value_scale = 0., 0., 0., 0.
    # Separately calibrate the number of noisy maxima and signed releases.
    gamma = max(gamma, 1.) if huber_scale is not None and forced else gamma
    sensitivity = 2*eta*gamma*(huber_scale if huber_scale is not None else max(tau, 1-tau))/n
    calls_sel, calls_val = k*len(schedule), s*steps
    if private:
        if huber_scale is None:
            cap = rho_from_eps_delta(eps, delta)
            value_scale = sensitivity*math.sqrt((4*calls_sel+calls_val)/(2*cap))
        else:
            # Keep Chang's per-step scale using s as the conservative bound.
            eps_t, del_t = highdim_step_budget(steps, eps, delta)
            value_scale = sensitivity*2*math.sqrt(5*s*math.log(1/del_t))/eps_t
            cap = rho_from_eps_delta(eps, delta)
        selection_scale = value_scale if calls_sel else 0.
        rho_sel = 2*calls_sel*sensitivity**2/value_scale**2
        rho_val = calls_val*sensitivity**2/(2*value_scale**2)
        if rho_sel+rho_val > cap*(1+1e-10):
            raise ValueError("Update exceeds the declared zCDP cap")
        if huber_scale is None:
            multiplier = np.clip(X, -gamma, gamma)
        else:
            multiplier = _clip_with_intercept(X, gamma) if forced else _clip(X, gamma, np.inf)
        # This audit flag needs only one differing coordinate per row.
        changed = np.zeros(n, dtype=bool)
        for start in range(0, p, 64):
            columns = slice(start, start+64)
            changed |= np.any(multiplier[:, columns] != X[:, columns], axis=1)
            if changed.all():
                break
        clipped_rows = np.count_nonzero(changed)/n
    else:
        multiplier, clipped_rows = X, 0.
    Xs = X[:, support]
    for step in range(1, steps+1):
        residual = Xs @ coef - y
        if huber_scale is None:
            weights = kernel_cdf(residual/opts["h"], opts["kernel"])-tau
        else:
            weights = np.clip(residual, -huber_scale, huber_scale)
        proposal = (-eta/n)*(multiplier.T @ weights)
        proposal[support] += coef
        if step in schedule:
            chosen = forced + peeling(np.abs(proposal[forced:]), k, selection_scale, rng)
            support = np.sort(np.r_[np.arange(forced), chosen])
            Xs = X[:, support]
        coef = proposal[support]
        if private:
            coef += rng.laplace(0, value_scale, s)
        if record is not None:
            record(support, coef, step in schedule)
    return support, coef, dict(
        stage="update", epsilon=eps if private else 0., delta=delta if private else 0.,
        rho_selection=rho_sel, rho_values=rho_val, selection_scale=selection_scale,
        value_scale=value_scale, scheduled_steps=list(schedule), gamma=gamma,
        proposal_sensitivity=sensitivity, steps=steps, eta=eta, bandwidth=opts["h"],
        selection_calls=calls_sel, signed_value_calls=calls_val, clipped_rows=clipped_rows,
        huber_threshold=huber_scale)


def schedule(steps, branch):
    if branch == "K=0":
        return ()
    if branch == "K=1":
        return ((steps+1)//2,)
    if branch == "K=3":
        return tuple(math.ceil(steps*j/4) for j in (1, 2, 3))
    return tuple(range(1, steps+1))


def metrics(beta, support, initial, truth, X_test, y_test, tau, forced):
    active = np.flatnonzero(truth[forced:]) + forced
    hits = np.isin(active, support)
    initial_hits = np.isin(active, initial)
    row = dict(
        coverage=int(hits.all()), recall=float(hits.mean()) if len(hits) else 1.,
        initial_coverage=int(initial_hits.all()),
        initial_recall=float(initial_hits.mean()) if len(initial_hits) else 1.,
        active_selected={str(j+1-forced): int(hit) for j, hit in zip(active, hits)},
        stress_signal_selected=int((5 if forced else 1) in support))
    if beta is None:
        return row
    diff = beta-truth
    mask = np.ones(len(beta), dtype=bool)
    mask[support] = False
    if not np.isfinite(beta).all() or np.any(beta[mask] != 0):
        raise FloatingPointError("Nonfinite fit or nonzero coefficient outside support")
    total = float(diff @ diff)
    if not math.isfinite(total):
        raise FloatingPointError("Nonfinite squared parameter error")
    omit, selected = float(truth[mask] @ truth[mask]), float(diff[support] @ diff[support])
    if not math.isclose(total, omit+selected, abs_tol=1e-10, rel_tol=1e-12):
        raise ArithmeticError("Squared-error decomposition failed")
    truth_idx = np.flatnonzero(truth)
    oracle_prediction = X_test[:, truth_idx] @ truth[truth_idx]
    oracle_residual = y_test-oracle_prediction
    # Compute the residual difference directly when on the same check-loss arm.
    shift = X_test[:, support] @ beta[support] - oracle_prediction
    residual = oracle_residual-shift
    loss_diff = check_loss(residual, tau)-check_loss(oracle_residual, tau)
    same_arm = (residual < 0) == (oracle_residual < 0)
    loss_diff[same_arm] = -shift[same_arm]*(tau-(oracle_residual[same_arm] < 0))
    if not np.isfinite(loss_diff).all():
        raise FloatingPointError("Nonfinite observation-wise excess check loss")
    lost = np.flatnonzero(~np.isin(np.arange(len(truth)), initial))
    row.update(l2_error=math.sqrt(total), squared_error=total,
               omission_sq_error=omit, selected_sq_error=selected,
               initial_omission_sq_error=float(truth[lost] @ truth[lost]),
               excess_ql=float(loss_diff.mean()))
    return row

