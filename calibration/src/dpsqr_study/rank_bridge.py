"""Lazily simulate independent continuous null columns in the median example.

Conditional on the response rank group, a null predictor's sorted row labels
form a uniform walk from 0 to 2 with n steps of size +/-1 (n even). Its rank
supremum is max |walk|/(2*n). The lattice reflection formula below equates the
CDF to counts of walks between two absorbing walls. The generation uses the
finite-sample law, with floating-point evaluation of the CDF.
"""
from functools import lru_cache
from math import sqrt

import numpy as np

from .design import SQRT3, rank_scores, seed_for


def bridge_probability(n, maximum, binomial):
    """Probability the median null bridge stays in [-maximum, maximum]."""
    if maximum < 2:
        return np.longdouble(0)
    if maximum >= n // 2 + 1:
        return np.longdouble(1)
    half = n // 2
    spacing = 2 * (maximum + 1)

    def images(center):
        first = center % spacing
        return binomial[np.abs(np.arange(first, n + 1, spacing) - half)].sum()

    # Number from x=m+1 to y=m+3 inside the barriers 0 and 2m+2.
    # Coefficients are divided by the central binomial coefficient.
    return (images(half + 1) - images(half + maximum + 2)) / binomial[1]


@lru_cache(maxsize=2)
def bridge_cdf(n):
    if n < 4 or n % 2:
        raise ValueError("The median bridge requires an even sample size of at least 4.")
    half = n // 2
    offsets = np.arange(1, half + 1, dtype=np.longdouble)
    ratios = (half - offsets + 1) / (half + offsets)
    binomial = np.r_[np.longdouble(1), np.cumprod(ratios)]
    cdf = [0., 0.]
    # Summing every image within the binomial support avoids a tail cutoff.
    # Stop once the remaining probability is below the double uniform resolution.
    numerical_floor = np.finfo(float).eps / 2
    for maximum in range(2, half + 2):
        probability = float(bridge_probability(n, maximum, binomial))
        cdf.append(max(cdf[-1], min(1., probability)))
        if cdf[-1] >= 1 - numerical_floor:
            cdf[-1] = 1.
            break
    return np.asarray(cdf)


def reflected_groups(n, maximum, rng, attempts):
    """Sample a bridge with the specified absolute maximum by reflection."""
    half = n // 2
    # The two reflected endpoints are 2m-2 and -2m-2. Their path-count
    # ratio is C(n, half+m+1) / C(n, half+m-1).
    ratio = ((half - maximum + 1) / (half + maximum)
             * (half - maximum) / (half + maximum + 1)) if maximum < half else 0.
    positive_probability = 1 / (1 + ratio)
    positive = np.ones(n, dtype=np.int8)
    positive[:half - maximum + 1] = -1
    negative = np.full(n, -1, dtype=np.int8)
    negative[:max(0, half - maximum - 1)] = 1
    state = np.empty(n, dtype=np.int32)
    for _ in range(attempts):
        wall = maximum if rng.random() < positive_probability else -maximum
        groups = rng.permutation(positive if wall > 0 else negative)
        np.cumsum(groups, dtype=np.int32, out=state)
        first_hit = int(np.argmax(state == wall))
        groups[first_hit + 1:] *= -1
        np.cumsum(groups, dtype=np.int32, out=state)
        upper, lower = state.max(), -state.min()
        # A path hitting both walls has two reflected images. Keep only
        # the positive-wall image so every accepted path has one image.
        if max(upper, lower) == maximum and (wall > 0 or upper < maximum):
            return groups
    return None


def shuffled_groups(n, maximum, rng, attempts):
    groups = np.ones(n, dtype=np.int8)
    groups[:n // 2 - 1] = -1
    state = np.empty(n, dtype=np.int32)
    for _ in range(attempts):
        rng.shuffle(groups)
        np.cumsum(groups, dtype=np.int32, out=state)
        if max(state.max(), -state.min()) == maximum:
            return groups
    return None


def uses_reflection(n, maximum):
    return maximum >= 1.25 * sqrt(n)


def ranked_null_column(n, maximum, low, rng, attempts=250_000):
    """Uniform null rank order conditioned on its previously generated score."""
    if n < 4 or n % 2 or not 2 <= maximum <= n // 2 + 1:
        raise ValueError(f"Invalid median bridge (n={n}, max={maximum}).")
    draw = reflected_groups if uses_reflection(n, maximum) else shuffled_groups
    groups = draw(n, maximum, rng, attempts)
    if groups is None:
        raise RuntimeError(f"Conditional null rank draw exhausted {attempts} proposals "
                           f"(n={n}, max={maximum}).")
    # Distinct rows are assigned independently of the label sequence, within group.
    order = np.empty(n, dtype=np.int64)
    order[groups == -1] = rng.permutation(np.flatnonzero(low))
    order[groups == 1] = rng.permutation(np.flatnonzero(~low))
    col = np.empty(n, dtype=float)
    col[order] = np.sort(rng.uniform(-SQRT3, SQRT3, n))
    return col


class NullColumns:
    """Score null columns and materialize only those selected by either branch."""

    def __init__(self, n, p, active, response, low, master, engine):
        self.n, self.p = n, p
        self.active, self.response, self.low = active, response, low
        self.master, self.engine = master, engine
        self.first = active.shape[1]
        self.maxima = None
        self.block_size = 64
        self.columns = {}

    def _block(self, start):
        stop = min(self.p, start + self.block_size)
        rng = np.random.default_rng(seed_for(self.master, "dense-null", start))
        return rng.uniform(-SQRT3, SQRT3, (stop - start, self.n)).T

    def scores(self):
        if self.engine == "bridge":
            rng = np.random.default_rng(seed_for(self.master, "bridge-scores"))
            self.maxima = np.searchsorted(bridge_cdf(self.n),
                                         rng.random(self.p - self.first), side="right")
            return self.maxima / (2 * self.n)
        scores = np.empty(self.p - self.first)
        for start in range(self.first, self.p, self.block_size):
            scores[start - self.first:start - self.first + self.block_size] = rank_scores(
                self._block(start), self.response, (.5,)
            )[.5]
        return scores

    def selected(self, support):
        dense_blocks = {}
        for raw in support:
            j = int(raw)
            if j < self.first or j in self.columns:
                continue
            if self.engine == "bridge":
                maximum = int(self.maxima[j - self.first])
                # Tail repairs use a fresh stream independent of the original
                # proposal stream, including when resuming failed tasks.
                label = "bridge-reflected-column" if uses_reflection(self.n, maximum) else "bridge-column"
                rng = np.random.default_rng(seed_for(self.master, label, j))
                self.columns[j] = ranked_null_column(self.n, maximum, self.low, rng)
            else:
                start = self.first + (j - self.first) // self.block_size * self.block_size
                if start not in dense_blocks:
                    dense_blocks[start] = self._block(start)
                self.columns[j] = dense_blocks[start][:, j - start].copy()
        return np.column_stack([
            self.active[:, j] if j < self.first else self.columns[int(j)]
            for j in support
        ])
