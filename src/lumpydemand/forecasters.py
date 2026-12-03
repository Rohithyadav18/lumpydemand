"""One-step-ahead recursive forecasters for intermittent demand.

Every function takes a demand array of shape ``(n_series, n_weeks)`` (a 1-D series is
accepted and returned 1-D) and returns an array of the same shape. Entry ``[i, t]`` is the
forecast issued at *origin* ``t``: the per-week demand rate for week ``t + 1`` computed from
``demand[i, : t + 1]`` only. Nothing in the recursion looks ahead, so changing demand after
origin ``t`` cannot move any forecast at or before ``t``.

Initialisation never uses data beyond the origin. Croston, SBA and TSB have no estimate until
the first non-zero demand, so they forecast zero before it and are seeded at that demand:

* size estimate ``z`` = the first non-zero size;
* Croston/SBA interval estimate ``x`` = the number of weeks elapsed up to and including that
  first demand;
* TSB occurrence probability ``p`` = 1 / (weeks elapsed up to and including that first demand).

SES is seeded with the first observation and MA(13) averages whatever history exists, up to
13 weeks.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

ArrayF = np.ndarray

METHODS = ("ses", "croston", "sba", "tsb", "ma13", "zero")


@dataclass(frozen=True)
class ForecastParams:
    """Smoothing constants shared by the exponential-smoothing family."""

    alpha: float = 0.2  # level / size / interval smoothing
    beta: float = 0.1  # TSB occurrence-probability smoothing

    def __post_init__(self) -> None:
        for name in ("alpha", "beta"):
            value = getattr(self, name)
            if not 0.0 < value < 1.0:
                raise ValueError(f"{name} must lie strictly between 0 and 1, got {value}")


def _as_2d(demand: ArrayF) -> tuple[ArrayF, bool]:
    arr = np.asarray(demand, dtype=float)
    if arr.ndim == 1:
        return arr[None, :], True
    if arr.ndim != 2:
        raise ValueError("demand must be 1-D or 2-D (series x weeks)")
    return arr, False


def _restore(out: ArrayF, was_1d: bool) -> ArrayF:
    return out[0] if was_1d else out


def ses(demand: ArrayF, alpha: float = 0.2) -> ArrayF:
    """Simple exponential smoothing, level seeded with the first observation."""
    y, was_1d = _as_2d(demand)
    n, t_len = y.shape
    out = np.zeros((n, t_len))
    level = y[:, 0].copy()
    out[:, 0] = level
    for t in range(1, t_len):
        level = level + alpha * (y[:, t] - level)
        out[:, t] = level
    return _restore(out, was_1d)


def croston(demand: ArrayF, alpha: float = 0.2) -> ArrayF:
    """Croston's method: smoothed non-zero size divided by smoothed inter-demand interval."""
    y, was_1d = _as_2d(demand)
    n, t_len = y.shape
    out = np.zeros((n, t_len))
    z = np.zeros(n)  # size estimate
    x = np.ones(n)  # interval estimate
    started = np.zeros(n, dtype=bool)
    since = np.zeros(n)  # weeks since the previous demand, counting the current week
    for t in range(t_len):
        since += 1.0
        hit = y[:, t] > 0
        first = hit & ~started
        later = hit & started
        z[first] = y[first, t]
        x[first] = since[first]
        z[later] += alpha * (y[later, t] - z[later])
        x[later] += alpha * (since[later] - x[later])
        started |= hit
        since[hit] = 0.0
        out[:, t] = np.where(started, z / x, 0.0)
    return _restore(out, was_1d)


def sba(demand: ArrayF, alpha: float = 0.2) -> ArrayF:
    """Syntetos-Boylan approximation: Croston scaled by ``1 - alpha / 2``."""
    return croston(demand, alpha) * (1.0 - alpha / 2.0)


def tsb(demand: ArrayF, alpha: float = 0.2, beta: float = 0.1) -> ArrayF:
    """Teunter-Syntetos-Babai: occurrence probability smoothed every week, size on demand.

    After the last demand the probability decays by ``(1 - beta)`` each week, so the forecast
    decays geometrically; Croston's would stay frozen.
    """
    y, was_1d = _as_2d(demand)
    n, t_len = y.shape
    out = np.zeros((n, t_len))
    z = np.zeros(n)
    p = np.zeros(n)
    started = np.zeros(n, dtype=bool)
    for t in range(t_len):
        hit = y[:, t] > 0
        first = hit & ~started
        later = hit & started
        z[first] = y[first, t]
        p[first] = 1.0 / (t + 1)
        z[later] += alpha * (y[later, t] - z[later])
        live = started.copy()  # started before this week: probability updates every week
        p[live] += beta * (hit[live].astype(float) - p[live])
        started |= hit
        out[:, t] = np.where(started, z * p, 0.0)
    return _restore(out, was_1d)


def moving_average(demand: ArrayF, window: int = 13) -> ArrayF:
    """Mean of the last ``window`` weeks (fewer at the start of the series)."""
    y, was_1d = _as_2d(demand)
    csum = np.concatenate([np.zeros((y.shape[0], 1)), np.cumsum(y, axis=1)], axis=1)
    t_len = y.shape[1]
    hi = np.arange(1, t_len + 1)
    lo = np.maximum(hi - window, 0)
    out = (csum[:, hi] - csum[:, lo]) / (hi - lo)
    return _restore(out, was_1d)


def zero(demand: ArrayF) -> ArrayF:
    """Forecast nothing, ever. MAE-optimal when most weeks are zero; defines S = 0."""
    y, was_1d = _as_2d(demand)
    return _restore(np.zeros_like(y), was_1d)


def forecast_all(demand: ArrayF, params: ForecastParams | None = None) -> dict[str, ArrayF]:
    """Run all six methods on the same demand matrix."""
    p = params or ForecastParams()
    runners: dict[str, Callable[[ArrayF], ArrayF]] = {
        "ses": lambda d: ses(d, p.alpha),
        "croston": lambda d: croston(d, p.alpha),
        "sba": lambda d: sba(d, p.alpha),
        "tsb": lambda d: tsb(d, p.alpha, p.beta),
        "ma13": lambda d: moving_average(d, 13),
        "zero": zero,
    }
    return {name: runners[name](demand) for name in METHODS}
