"""Rank-deviation screening, historical squared CQS, and Laplace selection."""
import numpy as np
from .core import data_xy, quantile, integer, positive


def validate_forced_indices(forced, p):
    """Validate public column indices before conversion, preserving their order."""
    raw = np.asarray(forced, dtype=object)
    if raw.ndim != 1:
        raise ValueError("forced must be a one-dimensional sequence of integer indices")
    converted = []
    for value in raw:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("forced indices must be integers, not booleans")
        try:
            index = int(value)
            if index != value:
                raise ValueError("forced indices must be integers")
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("forced indices must be finite integers") from exc
        if not 0 <= index < p:
            raise ValueError("forced must contain unique valid column indices")
        converted.append(index)
    indices = np.asarray(converted, dtype=int)
    if len(np.unique(indices)) != len(indices) or np.any((indices < 0) | (indices >= p)):
        raise ValueError("forced must contain unique valid column indices")
    return indices


def cqs_utilities(X, y, tau):
    """O(np log n), strict predictor inequality and public row-position tie break.

    Raw utilities are internal/nonprivate diagnostics, NOT a DP release.
    """
    X, y = data_xy(X, y)
    quantile(tau)
    n, p = X.shape
    if n < 2:
        raise ValueError("CQS requires n>=2")
    K = int(np.ceil(n*tau))-1
    order_y = np.argsort(y, kind="stable")
    a = np.full(n, tau)
    a[order_y[:K]] -= 1
    utilities = np.empty(p)
    for j in range(p):
        order = np.argsort(X[:, j], kind="stable")
        values = X[order, j]
        starts = np.r_[0, 1+np.flatnonzero(values[1:] != values[:-1])]
        ends = np.r_[starts[1:], n]
        prefix = np.r_[0.0, np.cumsum(a[order])]
        utilities[j] = np.sum((ends-starts)*(prefix[starts]/n)**2)/n
    return utilities


def supremum_rank_utilities(X, y, tau):
    """Single-quantile supremum over ALL real thresholds; sensitivity <=1/n.

    Stable response ranks use the fixed public record position for ties.
    Only prefixes ending at complete predictor tie groups are attainable.
    The zero prefix and the threshold beyond the largest X are included.
    Unperturbed scores are internal statistics, not a private release.
    """
    X, y = data_xy(X, y)
    quantile(tau)
    n, p = X.shape
    if n < 2:
        raise ValueError("Rank screening requires n>=2")
    a = np.full(n, tau)
    a[np.argsort(y, kind="stable")[:int(np.ceil(n*tau))-1]] -= 1
    utilities = np.empty(p)
    for j in range(p):
        order = np.argsort(X[:, j], kind="stable")
        values = X[order, j]
        ends = np.r_[1+np.flatnonzero(values[1:] != values[:-1]), n]
        prefix = np.r_[0., np.cumsum(a[order])]
        utilities[j] = np.max(np.abs(prefix[np.r_[0, ends]]))/n
    return utilities


def rank_and_cqs_utilities(X, y, tau):
    """Compute both utilities from the same exact rank labels and prefixes."""
    X, y = data_xy(X, y)
    quantile(tau)
    n, p = X.shape
    if n < 2:
        raise ValueError("Screening requires n>=2")
    labels = np.full(n, tau)
    labels[np.argsort(y, kind="stable")[:int(np.ceil(n*tau))-1]] -= 1
    rank = np.empty(p)
    integrated = np.empty(p)
    for j in range(p):
        order = np.argsort(X[:, j], kind="stable")
        values = X[order, j]
        ends = np.r_[1+np.flatnonzero(values[1:] != values[:-1]), n]
        starts = np.r_[0, ends[:-1]]
        prefix = np.r_[0., np.cumsum(labels[order])]
        rank[j] = np.max(np.abs(prefix[np.r_[0, ends]]))/n
        integrated[j] = np.sum((ends-starts)*(prefix[starts]/n)**2)/n
    return rank, integrated


def peeling(scores, size, scale, rng):
    """Select max(score+fresh Laplace) each round; smallest index wins ties."""
    u = np.asarray(scores, dtype=float)
    integer("size", size)
    if u.ndim != 1 or size > len(u) or not np.isfinite(u).all():
        raise ValueError("Invalid scores or size")
    if not np.isfinite(scale) or scale < 0:
        raise ValueError("scale must be finite and nonnegative")
    # Compact the ordered candidates in place. Keeping their order preserves
    # both the noise-to-coordinate assignment and smallest-index tie breaking.
    available = np.arange(len(u))
    remaining_scores = u.copy()
    selected = np.empty(size, dtype=int)
    for r in range(size):
        count = len(u)-r
        scores = remaining_scores[:count]
        if scale:
            perturbed = rng.laplace(0, scale, count)
            np.add(scores, perturbed, out=perturbed)
        else:
            perturbed = scores
        winner = int(np.argmax(perturbed))
        selected[r] = available[winner]
        available[winner:count-1] = available[winner+1:count]
        remaining_scores[winner:count-1] = remaining_scores[winner+1:count]
    return selected


def hard_threshold(v, size):
    v = np.asarray(v, dtype=float)
    idx = peeling(np.abs(v), size, 0, np.random.default_rng(0))
    out = np.zeros_like(v)
    out[idx] = v[idx]
    return out, np.sort(idx)


def noisy_ht(v, size, sensitivity, rho, rng):
    positive("sensitivity", sensitivity)
    positive("rho", rho)
    scale = sensitivity*np.sqrt(5*size/(2*rho))
    v = np.asarray(v, dtype=float)
    idx = peeling(np.abs(v), size, scale, rng)
    # Independent p-dimensional noise as explicitly written in S6.
    value_noise = rng.laplace(0, scale, len(v))
    out = np.zeros_like(v)
    out[idx] = v[idx]+value_noise[idx]
    return out, np.sort(idx)
