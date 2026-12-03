"""One analysis run: forecasts, backtest, inventory replay and obsolescence for a dataset.

Everything is computed lazily and cached, so a command that only needs the classification
does not pay for the inventory replay.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from lumpydemand.backtest import Window, backtest, smoothed_mse, zero_share
from lumpydemand.classify import Classification, classify
from lumpydemand.forecasters import METHODS, ForecastParams, forecast_all
from lumpydemand.generate import Catalog
from lumpydemand.inventory import ReplayResult, fill_rate, order_up_to, replay
from lumpydemand.obsolescence import ObsolescenceResult, monitor

TARGETS = (0.85, 0.90, 0.95, 0.98)
REPORT_TARGET = 0.95
CLASS_ORDER = ("smooth", "erratic", "intermittent", "lumpy")
TRAP_ZERO_SHARE = 0.6


def levels_from_forecast(
    rate: np.ndarray, mse: np.ndarray, lead_time: np.ndarray, targets: tuple[float, ...]
) -> np.ndarray:
    """Order-up-to levels for every target: shape ``(n_targets, n_series, n_origins)``.

    ``rate`` and ``mse`` are ``(n_series, n_origins)``: the forecast weekly rate and the
    smoothed one-step MSE known at each origin. Demand over the lead time plus one review
    week has mean ``(L + 1) * rate`` and variance ``(L + 1) * mse``.
    """
    horizon = (lead_time + 1)[:, None].astype(float)
    mean_x = horizon * rate
    var_x = horizon * mse
    out = np.zeros((len(targets), *rate.shape), dtype=np.int64)
    live = rate > 0
    for g, target in enumerate(targets):
        out[g][live] = order_up_to(mean_x[live], var_x[live], rate[live], target)
    return out


@dataclass(frozen=True)
class TrapResult:
    """The zero-forecast trap on parts where most weeks are empty."""

    n_skus: int
    zero_beats_sba_share: float  # share of those parts where zero has the lower MAE
    mean_mae_zero: float
    mean_mae_sba: float
    fill_zero: float
    fill_sba: float
    stock_value_zero: float
    stock_value_sba: float


class Study:
    """Lazy pipeline over a demand matrix and its catalogue."""

    def __init__(
        self,
        demand: np.ndarray,
        catalog: Catalog,
        params: ForecastParams | None = None,
        targets: tuple[float, ...] = TARGETS,
        report_target: float = REPORT_TARGET,
        window: Window | None = None,
    ) -> None:
        if report_target not in targets:
            raise ValueError("report_target must be one of the targets")
        self.demand = np.asarray(demand)
        self.catalog = catalog
        self.params = params or ForecastParams()
        self.targets = targets
        self.report_target = report_target
        self.window = window or Window()

    @cached_property
    def classification(self) -> Classification:
        return classify(self.demand)

    @cached_property
    def forecasts(self) -> dict[str, np.ndarray]:
        return forecast_all(self.demand, self.params)

    @cached_property
    def metrics(self) -> dict[str, dict[str, np.ndarray]]:
        return backtest(self.demand, self.forecasts, self.window)

    @cached_property
    def mse(self) -> dict[str, np.ndarray]:
        return {m: smoothed_mse(self.demand, f) for m, f in self.forecasts.items()}

    @cached_property
    def replays(self) -> dict[str, ReplayResult]:
        """Per method, a replay of every target on the held-out weeks."""
        actual = self.demand[:, self.window.targets]
        out = {}
        for method in METHODS:
            rate = self.forecasts[method][:, self.window.origins]
            mse = self.mse[method][:, self.window.origins]
            levels = levels_from_forecast(rate, mse, self.catalog.lead_time, self.targets)
            out[method] = replay(actual, levels, self.catalog.lead_time)
        return out

    @cached_property
    def obsolescence(self) -> ObsolescenceResult:
        return monitor(self.demand)

    def target_index(self, target: float | None = None) -> int:
        return self.targets.index(self.report_target if target is None else target)

    def final_levels(self, method: str, target: float) -> tuple[np.ndarray, np.ndarray]:
        """Order-up-to level and model-implied fill rate for each part after the last week."""
        rate = self.forecasts[method][:, -1:]
        mse = self.mse[method][:, -1:]
        lead = self.catalog.lead_time
        s = levels_from_forecast(rate, mse, lead, (target,))[0][:, 0]
        horizon = (lead + 1).astype(float)
        expected = fill_rate(s, horizon * rate[:, 0], horizon * mse[:, 0], rate[:, 0])
        return s, expected

    def zero_trap(self) -> TrapResult:
        """Compare the zero forecast with SBA on parts whose zero-week share exceeds 0.6."""
        sel = zero_share(self.demand) > TRAP_ZERO_SHARE
        mae_zero = self.metrics["zero"]["mae"][sel]
        mae_sba = self.metrics["sba"]["mae"][sel]
        g = self.target_index()
        value = self.catalog.unit_cost[sel]

        def pooled(method: str) -> tuple[float, float]:
            r = self.replays[method]
            served = r.served[g][sel].sum()
            demand = r.demand[g][sel].sum()
            stock = (r.avg_on_hand[g][sel] * value).mean()
            return (served / demand if demand > 0 else float("nan")), float(stock)

        fill_zero, stock_zero = pooled("zero")
        fill_sba, stock_sba = pooled("sba")
        return TrapResult(
            n_skus=int(sel.sum()),
            zero_beats_sba_share=float((mae_zero < mae_sba).mean()),
            mean_mae_zero=float(mae_zero.mean()),
            mean_mae_sba=float(mae_sba.mean()),
            fill_zero=float(fill_zero),
            fill_sba=float(fill_sba),
            stock_value_zero=stock_zero,
            stock_value_sba=stock_sba,
        )
