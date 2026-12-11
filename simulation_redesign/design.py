"""Public v1.0 grids, parameter truth and paired synthetic samples."""
from itertools import product
import math

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import t


TAUS = (.25, .5, .75)
EPS = (.5, 1.)
RHOS = (0., .3)
METHODS = ("sr", "iht", "sr_np", "iht_np")
ALLOCATIONS = {"A": 1/3, "B": 1/2, "C": 2/3, "D": 3/4}
EXPERIMENTS = ("main", "screening", "support_a", "support_b", "theory", "tails",
               "unbounded", "dimension", "allocation", "weak", "cancellation", "suppressor")


def scenarios(experiment, config):
    def grid(ns=(10000,), rhos=(.3,), taus=TAUS, eps=EPS, **extra):
        for n, rho, tau, epsilon in product(ns, rhos, taus, eps):
            yield dict(n=n, p=12000, s=12, test_n=5000, intercept=True,
                       rho=rho, tau=tau, epsilon=epsilon, **extra)
    if experiment == "main":
        return list(grid(ns=(5000, 10000), rhos=RHOS))
    if experiment == "screening":
        return list(grid(rhos=RHOS, eps=(.5, .75, 1.)))
    if experiment == "support_a":
        return list(grid())
    if experiment == "support_b":
        return [dict(row, initial_hits=hits) for row in grid(taus=(.5,), eps=(1.,))
                for hits in (5, 4, 2)]
    if experiment == "theory":
        return [dict(n=100000, p=120000, s=s, test_n=0, intercept=False, rho=0.,
                     tau=.5, epsilon=1., reused=True) for s in (3, 5)]
    if experiment == "tails":
        return [row for noise in ("gaussian", "t3", "cauchy")
                for row in grid(noise=noise, reuse_main=(noise == "gaussian"))]
    if experiment == "unbounded":
        return [row for distribution in ("uniform", "normal")
                for row in grid(rhos=RHOS, taus=(.5,), dgp="homoskedastic",
                                distribution=distribution)]
    if experiment == "dimension":
        return [dict(row, s=s, reuse_main=(s == 12)) for row in grid(eps=(1.,))
                for s in (6, 9, 12, 18, 24)]
    if experiment == "allocation":
        return [dict(row, allocation=a, reuse_main=(a == config["sr_allocation"]))
                for row in grid(taus=(.5,)) for a in ALLOCATIONS]
    if experiment == "weak":
        return list(grid(rhos=RHOS, eps=(1.,), dgp="weak"))
    if experiment in ("cancellation", "suppressor"):
        return [dict(n=5000, p=6000, s=12, test_n=5000, intercept=False,
                     rho=rho, tau=.5, epsilon=1., dgp=experiment, noise="t3")
                for rho in (0., .3, .5, .8)]
    raise ValueError(experiment)


def methods(experiment, scenario, config):
    if experiment == "main":
        names = (*METHODS, "oracle_matched")
        if scenario["tau"] == .5:
            names += ("huber",)
        if "_smoke_steps" in scenario or all(
                scenario[key] == value for key, value in config["full_oracle"].items()):
            names += ("oracle_full",)
        return names
    if experiment == "unbounded":
        return tuple(config["unbounded_methods"])
    if experiment == "dimension":
        return tuple(config["dimension_methods"])
    if experiment == "allocation":
        return ("sr",)
    if experiment == "weak":
        return tuple(config["weak_methods"])
    if experiment == "screening":
        names = tuple(f"{score}_{variant}" for score, variant in
                      product(("rank", "integrated", "product"), ("np", "private")))
        refit = config["screening_refit"]
        if (scenario["rho"] == refit["rho"] and scenario["tau"] == refit["tau"]
                and scenario["epsilon"] in refit["epsilon"]):
            names += ("rank_refit", "integrated_refit", "product_refit")
        return names
    if experiment == "support_a":
        return ("shared_sr", "shared_iht")
    if experiment == "support_b":
        return ("K=0", "K=1", "K=3", "K=T")
    if experiment == "theory":
        return ("sr",)
    return METHODS


def truth(scenario):
    beta = np.zeros(scenario["p"])
    dgp = scenario.get("dgp", "main")
    rho, tau = scenario["rho"], scenario["tau"]
    if dgp in ("cancellation", "suppressor"):
        beta[:2] = [1., -1. if dgp == "cancellation" else -rho]
        return beta
    q = ndtri(tau)
    beta[:6] = [1. + q, 1., 1., 1., 1., 0. if dgp == "weak" else .8]
    if dgp != "homoskedastic":
        beta[1] += .25*q/math.sqrt(3)
        beta[5] += .50*q/math.sqrt(3)
    return beta


def sample(scenario, n, seed):
    rng = np.random.default_rng(seed)
    sqrt3 = math.sqrt(3)
    dgp = scenario.get("dgp", "main")
    rho = scenario["rho"]
    intercept = int(scenario["intercept"])
    # Generate contiguous columns, so AR recursion, transforms and rank sorting
    # need no second n-by-p array. The extra column is overwritten by the intercept.
    X = rng.standard_normal((scenario["p"], n)).T
    if intercept:
        X[:, 0] = 1.
    slopes = X[:, intercept:]
    if rho:
        innovation_sd = math.sqrt(1 - rho*rho)
        stop = 2 if not intercept else slopes.shape[1]
        for j in range(1, stop):
            slopes[:, j] *= innovation_sd
            slopes[:, j] += rho*slopes[:, j-1]
    if intercept and scenario.get("distribution", "uniform") == "uniform":
        ndtr(slopes, out=slopes)
        slopes *= 2*sqrt3
        slopes -= sqrt3
    noise = scenario.get("noise", "gaussian")
    if noise == "gaussian":
        z = rng.standard_normal(n)
    elif noise == "t3":
        z = rng.standard_t(3, size=n)
        if intercept:
            z *= ndtri(.75)/t.ppf(.75, 3)
    elif noise == "cauchy":
        z = ndtri(.75)*rng.standard_cauchy(n)
    else:
        raise ValueError(noise)
    if not intercept:
        beta = truth(scenario)
        return X, X[:, :2] @ beta[:2] + z
    scale = 1. if dgp == "homoskedastic" else 1 + (.25*X[:, 1] + .50*X[:, 5])/sqrt3
    location = 1. + X[:, 1:5].sum(axis=1)
    if dgp != "weak":
        location += .8*X[:, 5]
    return X, location + scale*z


def task_methods(experiment, scenario, config, mode):
    if mode != "calibration":
        return methods(experiment, scenario, config)
    return (tuple(f"sr:{a}" for a in ALLOCATIONS)
            + tuple(f"iht:{name}" for name in config["iht_profiles"])
            + ("oracle_full:0.08333333333333333", "oracle_full:0.16666666666666666"))
