"""Seeded synthetic spare-parts demand for a regional airline's maintenance stores.

Weekly demand for each part is ``Bernoulli(p) x size``: an occurrence draw (a heavy check or
an unscheduled removal needs the part this week) times a rounded, at-least-one size drawn from
a lognormal or negative-binomial distribution.

Parts are generated per class with parameters held well inside the Syntetos-Boylan regions so
the true class is unambiguous: the occurrence rate ``p`` (ADI = 1 / p) is at least 25% away
from the 1.32 cut-off and the exact squared coefficient of variation of the rounded size
distribution is at least 25% away from the 0.49 cut-off. The exact values are recorded in the
catalogue, together with the true mean weekly demand ``p x E[size]`` of every stationary part.

A block of parts fitted to a retiring aircraft type is injected: they behave like ordinary
intermittent or lumpy parts until the last demand week, then stop for good.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

CLASSES = ("smooth", "erratic", "intermittent", "lumpy")
CLASS_MIX = {"smooth": 0.20, "erratic": 0.15, "intermittent": 0.40, "lumpy": 0.25}

ADI_CUT = 1.32
CV2_CUT = 0.49
MARGIN = 0.25  # parameters stay at least this far (relative) from the cut-offs

N_WEEKS = 156
STOP_WEEK = 120  # last week with demand for the retiring fleet
N_RETIRING = 30

# Per-class parameter ranges: occurrence probability, size CV^2, size mean, allowed size kinds.
_SPEC = {
    "smooth": dict(p=(0.95, 1.0), cv2=(0.05, 0.30), mean=(4.0, 40.0), kinds=("lognormal",)),
    "erratic": dict(
        p=(0.95, 1.0), cv2=(0.75, 1.5), mean=(6.0, 40.0), kinds=("lognormal", "negbin")
    ),
    "intermittent": dict(p=(0.10, 0.30), cv2=(0.05, 0.30), mean=(4.0, 40.0), kinds=("lognormal",)),
    "lumpy": dict(p=(0.10, 0.30), cv2=(0.75, 1.5), mean=(6.0, 40.0), kinds=("lognormal", "negbin")),
}
# Retiring-fleet parts draw their occurrence probability from this range instead.
RETIRING_P = (0.30, 0.60)


@dataclass
class Catalog:
    """Per-part attributes aligned with the rows of the demand matrix."""

    sku: list[str]
    lead_time: np.ndarray  # weeks, int
    unit_cost: np.ndarray  # dollars
    true_class: list[str]
    retiring: np.ndarray  # bool
    stop_week: np.ndarray  # int, 0 for parts that never stop
    p: np.ndarray  # occurrence probability before any stop
    size_kind: list[str]
    size_mean: np.ndarray  # exact E[size] of the rounded, >= 1 distribution
    size_cv2: np.ndarray  # exact CV^2 of the rounded, >= 1 distribution
    true_mean: np.ndarray  # p x E[size]; weekly demand before any stop

    def __len__(self) -> int:
        return len(self.sku)


def size_pmf(kind: str, mean: float, cv2: float) -> np.ndarray:
    """Exact pmf of the rounded, at-least-one size distribution on ``1..k_max``.

    ``mean`` and ``cv2`` parametrise the underlying (continuous or count) distribution;
    rounding and the floor at one shift both moments slightly, which is why the catalogue
    stores the exact values computed from this pmf.
    """
    if kind == "lognormal":
        sigma2 = np.log1p(cv2)
        dist = stats.lognorm(s=np.sqrt(sigma2), scale=mean / np.sqrt(1.0 + cv2))
        hi = int(dist.ppf(1 - 1e-12)) + 2
        edges = np.arange(1, hi + 1) + 0.5
        cdf = dist.cdf(edges)
        pmf = np.diff(np.concatenate([[0.0], cdf]))
        return pmf / pmf.sum()
    if kind == "negbin":
        var = cv2 * mean * mean
        r = mean * mean / (var - mean)
        dist = stats.nbinom(r, r / (r + mean))
        hi = int(dist.ppf(1 - 1e-12)) + 2
        ks = np.arange(1, hi + 1)
        pmf = dist.pmf(ks)
        pmf[0] += dist.pmf(0)  # a zero draw is floored to one
        return pmf / pmf.sum()
    raise ValueError(f"unknown size kind {kind!r}")


def _pmf_moments(pmf: np.ndarray) -> tuple[float, float]:
    ks = np.arange(1, len(pmf) + 1)
    mean = float((ks * pmf).sum())
    var = float(((ks - mean) ** 2 * pmf).sum())
    return mean, var / (mean * mean)


def _draw_size_distribution(rng: np.random.Generator, cls: str) -> tuple[str, np.ndarray]:
    """Draw a size distribution for a class: ``(kind, pmf over 1..k)``.

    Resamples until the exact CV^2 of the rounded distribution is at least 25% away from the
    cut-off on the side the class requires.
    """
    spec = _SPEC[cls]
    low_side = cls in ("smooth", "intermittent")
    while True:
        kind = str(rng.choice(spec["kinds"]))
        mean = float(np.exp(rng.uniform(np.log(spec["mean"][0]), np.log(spec["mean"][1]))))
        cv2 = float(rng.uniform(*spec["cv2"]))
        if kind == "negbin" and cv2 * mean <= 1.0:
            continue  # a negative binomial needs variance above its mean
        pmf = size_pmf(kind, mean, cv2)
        exact_cv2 = _pmf_moments(pmf)[1]
        if low_side and exact_cv2 <= CV2_CUT * (1 - MARGIN):
            return kind, pmf
        if not low_side and exact_cv2 >= CV2_CUT * (1 + MARGIN):
            return kind, pmf


def generate(
    seed: int = 7, n_skus: int = 600, n_weeks: int = N_WEEKS
) -> tuple[np.ndarray, Catalog]:
    """Return ``(demand, catalog)``: an ``(n_skus, n_weeks)`` int matrix and its attributes."""
    if n_skus < 20:
        raise ValueError("need at least 20 parts to keep the class mix and the retiring fleet")
    rng = np.random.default_rng(seed)
    counts = {c: int(round(n_skus * CLASS_MIX[c])) for c in CLASSES}
    counts["lumpy"] += n_skus - sum(counts.values())
    n_retiring = round(N_RETIRING * n_skus / 600)

    labels: list[str] = []
    for c in CLASSES:
        labels += [c] * counts[c]
    order = rng.permutation(n_skus)
    labels = [labels[i] for i in order]

    # The retiring fleet is drawn at random from the intermittent and lumpy parts.
    candidates = [i for i, c in enumerate(labels) if c in ("intermittent", "lumpy")]
    retiring_idx = set(rng.choice(candidates, size=n_retiring, replace=False).tolist())

    demand = np.zeros((n_skus, n_weeks), dtype=np.int64)
    p_arr = np.zeros(n_skus)
    kinds: list[str] = []
    s_mean = np.zeros(n_skus)
    s_cv2 = np.zeros(n_skus)
    retiring = np.zeros(n_skus, dtype=bool)
    stop_week = np.zeros(n_skus, dtype=np.int64)

    for i, cls in enumerate(labels):
        kind, pmf = _draw_size_distribution(rng, cls)
        s_mean[i], s_cv2[i] = _pmf_moments(pmf)
        kinds.append(kind)
        if i in retiring_idx:
            p = float(rng.uniform(*RETIRING_P))
            retiring[i] = True
            stop_week[i] = STOP_WEEK
        else:
            p = float(rng.uniform(*_SPEC[cls]["p"]))
        p_arr[i] = p
        occurs = rng.random(n_weeks) < p
        if retiring[i]:
            occurs[STOP_WEEK:] = False
        sizes = rng.choice(np.arange(1, len(pmf) + 1), size=n_weeks, p=pmf)
        demand[i] = np.where(occurs, sizes, 0)

    lead_time = rng.integers(2, 9, size=n_skus)
    unit_cost = np.clip(np.exp(rng.normal(np.log(60.0), 1.5, size=n_skus)), 5.0, 4000.0)
    unit_cost = np.round(unit_cost, 2)

    catalog = Catalog(
        sku=[f"PN-{10001 + i}" for i in range(n_skus)],
        lead_time=lead_time,
        unit_cost=unit_cost,
        true_class=labels,
        retiring=retiring,
        stop_week=stop_week,
        p=p_arr,
        size_kind=kinds,
        size_mean=s_mean,
        size_cv2=s_cv2,
        true_mean=p_arr * s_mean,
    )
    return demand, catalog
