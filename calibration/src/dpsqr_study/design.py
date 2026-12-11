"""Public simulation designs and deterministic seed labels."""
from hashlib import blake2b
import json

import numpy as np
from scipy.special import ndtr
from scipy.stats import cauchy, norm, t

SQRT3 = np.sqrt(3.0)
DISTRIBUTIONS = {"gaussian": norm, "t3": t(df=3), "cauchy": cauchy}


def seed_for(master, *labels):
    payload = json.dumps([master, *labels], separators=(",", ":"), allow_nan=False)
    return int.from_bytes(blake2b(payload.encode(), digest_size=8).digest(), "little")


def predictor_rows(n, p, rho, rng, competitors=(), competitor_rho=0.0):
    """First column is a fixed intercept; p includes that column."""
    x = np.empty((n, p), dtype=float, order="F")
    x[:, 0] = 1.
    # Draw all latent columns before replacing the prespecified competitors.
    # A flat random draw fills the Fortran layout without another large buffer.
    latent = x[:, 1:]
    rng.standard_normal(out=latent.ravel(order="F"))
    if rho:
        innovation_sd = np.sqrt(1 - rho**2)
        for j in range(1, latent.shape[1]):
            latent[:, j] *= innovation_sd
            latent[:, j] += rho * latent[:, j - 1]
    for j in competitors:
        latent[:, j - 1] = (competitor_rho * x[:, 5]
                            + np.sqrt(1 - competitor_rho**2) * rng.standard_normal(n))
    ndtr(latent, out=latent)
    latent *= 2 * SQRT3
    latent -= SQRT3
    return x


def quantile_coefficients(p, tau, noise):
    dist = DISTRIBUTIONS[noise]
    scale = norm.ppf(.75) / dist.ppf(.75)
    q = 0. if tau == .5 else scale * dist.ppf(tau)
    b = np.zeros(p)
    b[:6] = [1 + q, 1 + q * .25 / SQRT3, 1, 1, -1, q * .5 / SQRT3]
    return b


def response(x, uniforms, noise):
    dist = DISTRIBUTIONS[noise]
    scale = norm.ppf(.75) / dist.ppf(.75)
    # Generator.random() may return the lower endpoint zero in floating point.
    open_uniforms = np.where(uniforms == 0, np.finfo(float).eps / 4, uniforms)
    z = scale * dist.ppf(open_uniforms)
    return (1 + x[:, 1] + x[:, 2] + x[:, 3] - x[:, 4]
            + (1 + (.25 * x[:, 1] + .5 * x[:, 5]) / SQRT3) * z)


def lower_rank_group(y, tau):
    membership = np.zeros(len(y), dtype=bool)
    membership[np.argsort(y, kind="stable")[:int(np.ceil(len(y) * tau)) - 1]] = True
    return membership


def rank_scores(x, y, taus):
    """Rank supremum for each tau, sharing the predictor sort across taus."""
    n, p = x.shape
    weights = np.stack([tau - lower_rank_group(y, tau).astype(float) for tau in taus])
    scores = {tau: np.empty(p) for tau in taus}
    for j in range(p):
        order = np.argsort(x[:, j], kind="stable")
        ordered_x = x[order, j]
        end = np.r_[ordered_x[:-1] != ordered_x[1:], True]
        # The empty prefix has absolute value zero and can never raise the max.
        values = np.max(np.abs(np.cumsum(weights[:, order], axis=1))[:, end], axis=1) / n
        for tau, value in zip(taus, values):
            scores[tau][j] = value
    return scores


def excess_loss(y, fitted, truth, tau):
    """Difference in check losses, evaluated stably for even huge responses."""
    delta = fitted - truth
    distance = np.abs(delta)
    below = np.minimum(fitted, truth)
    difference = np.sign(delta) * ((1 - tau) * distance
                                  - np.clip(y - below, 0, distance))
    return float(np.mean(difference))
