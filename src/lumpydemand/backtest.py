"""Rolling-origin backtest: accuracy metrics for one-step-ahead forecasts.

Forecast arrays follow the convention of :mod:`lumpydemand.forecasters`: ``F[i, t]`` is issued
at origin ``t`` (0-based, using demand through week ``t + 1`` in 1-based terms) for the next
week. The backtest scores every origin step by one: targets are weeks 53 to 156 (1-based), so
origins ``51 .. 154`` (0-based) are used and the first 52 weeks are training history.

Metrics, per series:

``mae``
    Mean absolute error over the target weeks.
``mase``
    ``mae`` divided by the in-sample naive scale, the mean ``|y_t - y_{t-1}|`` over the
    training weeks. NaN when the scale is zero.
``rmsse``
    Root mean squared error divided by the root of the in-sample naive mean squared change.
``scaled_bias``
    ``sum(F - y) / sum(y)`` over the target weeks: positive means over-forecast.
``pis``
    Periods in stock: the cumulative forecast error ``CFE_t = sum_{s<=t} (F_s - y_s)``
    summed over the target weeks and divided by total demand, so it reads as weeks of demand.
    Positive means the forecasts have supplied more than was demanded, negative means a
    notional shortage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TRAIN_WEEKS = 52
FIRST_TARGET_WEEK = 53  # 1-based
LAST_TARGET_WEEK = 156  # 1-based

METRICS = ("mae", "mase", "rmsse", "scaled_bias", "pis")


@dataclass(frozen=True)
class Window:
    """Backtest window in 1-based target weeks."""

    first_week: int = FIRST_TARGET_WEEK
    last_week: int = LAST_TARGET_WEEK

    @property
    def targets(self) -> slice:
        """Slice selecting the target weeks in a demand matrix."""
        return slice(self.first_week - 1, self.last_week)

    @property
    def origins(self) -> slice:
        """Slice selecting the origins that forecast those weeks."""
        return slice(self.first_week - 2, self.last_week - 1)

    @property
    def n_weeks(self) -> int:
        return self.last_week - self.first_week + 1


def naive_scales(demand: np.ndarray, train_weeks: int = TRAIN_WEEKS) -> tuple[np.ndarray, ...]:
    """In-sample naive scales: mean absolute and mean squared week-to-week change."""
    diff = np.diff(np.asarray(demand, dtype=float)[:, :train_weeks], axis=1)
    return np.abs(diff).mean(axis=1), (diff**2).mean(axis=1)


def evaluate(
    demand: np.ndarray, forecast: np.ndarray, window: Window | None = None
) -> dict[str, np.ndarray]:
    """Score one method: returns a dict of per-series metric arrays."""
    win = window or Window()
    y = np.asarray(demand, dtype=float)
    actual = y[:, win.targets]
    pred = np.asarray(forecast, dtype=float)[:, win.origins]
    err = pred - actual
    abs_scale, sq_scale = naive_scales(y, win.first_week - 1)
    total = actual.sum(axis=1)
    mae = np.abs(err).mean(axis=1)
    mse = (err**2).mean(axis=1)
    cfe = np.cumsum(err, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "mae": mae,
            "mase": np.where(abs_scale > 0, mae / abs_scale, np.nan),
            "rmsse": np.where(sq_scale > 0, np.sqrt(mse / sq_scale), np.nan),
            "scaled_bias": np.where(total > 0, err.sum(axis=1) / total, np.nan),
            "pis": np.where(total > 0, cfe.sum(axis=1) / total, np.nan),
        }


def backtest(
    demand: np.ndarray, forecasts: dict[str, np.ndarray], window: Window | None = None
) -> dict[str, dict[str, np.ndarray]]:
    """Score every method: ``{method: {metric: per-series array}}``."""
    return {name: evaluate(demand, f, window) for name, f in forecasts.items()}


def zero_share(demand: np.ndarray) -> np.ndarray:
    """Share of weeks with no demand, per series."""
    return (np.asarray(demand) == 0).mean(axis=1)


def smoothed_mse(demand: np.ndarray, forecast: np.ndarray, gamma: float = 0.1) -> np.ndarray:
    """Exponentially smoothed squared one-step error, indexed by origin.

    ``out[i, t]`` uses the errors of weeks ``1 .. t`` only (forecast issued at origin ``s - 1``
    against demand in week ``s``), so it is known at origin ``t``. It starts at zero.
    """
    y = np.asarray(demand, dtype=float)
    f = np.asarray(forecast, dtype=float)
    out = np.zeros_like(y)
    for t in range(1, y.shape[1]):
        e2 = (y[:, t] - f[:, t - 1]) ** 2
        out[:, t] = out[:, t - 1] + gamma * (e2 - out[:, t - 1])
    return out
