"""Order-up-to levels from a demand forecast, and the weekly replay that scores them.

Policy
------
Every week the stock room reviews its inventory position (on hand plus on order) and orders
up to ``S``. An order placed in week ``w`` arrives at the start of week ``w + L``. Unmet demand
is lost. Within a week the sequence is: receive, review and order, serve demand.

``S`` is the smallest integer whose approximate fill rate reaches the target::

    1 - E[(X - S)+] / mu_R  >=  target

where ``X`` is demand over the lead time plus one review week and ``mu_R`` the forecast demand
per review week. ``X`` is negative binomial, fitted by moments to the method's mean and the
smoothed one-step MSE of its forecast errors (a Poisson when the variance does not exceed the
mean).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import special

ArrayF = np.ndarray


def _poisson_sf(k: ArrayF, mean: ArrayF) -> ArrayF:
    """``P(X > k)`` for a Poisson, via the regularised incomplete gamma function."""
    return special.gammainc(k + 1.0, mean)


def _nbinom_sf(k: ArrayF, r: ArrayF, q: ArrayF) -> ArrayF:
    """``P(X > k)`` for a negative binomial with real shape ``r`` and success probability ``q``."""
    return special.betainc(k + 1.0, r, 1.0 - q)


def _loss_and_tail(s: ArrayF, mean: ArrayF, variance: ArrayF) -> tuple[ArrayF, ArrayF]:
    """``E[(X - s)+]`` and ``P(X > s)`` for flat arrays; ``mean > 0`` is required.

    Uses ``E[X 1{X > s}] = mean * P(X* >= s)`` where ``X*`` is ``NB(r + 1, q)`` (``Poisson``
    for the Poisson case), so ``E[(X - s)+] = mean * P(X* >= s) - s * P(X > s)``: two
    regularised-beta evaluations per point.
    """
    poisson = variance <= mean
    sm1 = np.maximum(s - 1.0, 0.0)
    sf_x = np.empty(s.shape)
    sf_star = np.empty(s.shape)
    if poisson.any():
        sf_x[poisson] = _poisson_sf(s[poisson], mean[poisson])
        sf_star[poisson] = _poisson_sf(sm1[poisson], mean[poisson])
    nb = ~poisson
    if nb.any():
        r = mean[nb] ** 2 / (variance[nb] - mean[nb])
        q = r / (r + mean[nb])  # success probability in the (r, q) parametrisation
        sf_x[nb] = _nbinom_sf(s[nb], r, q)
        sf_star[nb] = _nbinom_sf(sm1[nb], r + 1.0, q)
    sf_star = np.where(s <= 0, 1.0, sf_star)  # P(X* >= 0) = 1
    return np.maximum(mean * sf_star - s * sf_x, 0.0), sf_x


def expected_shortfall(s: ArrayF, mean: ArrayF, variance: ArrayF) -> ArrayF:
    """``E[(X - s)+]`` for ``X`` negative binomial (Poisson when ``variance <= mean``).

    All arguments broadcast; ``mean == 0`` gives 0.
    """
    s, mean, variance = np.broadcast_arrays(
        np.asarray(s, dtype=float), np.asarray(mean, dtype=float), np.asarray(variance, dtype=float)
    )
    out = np.zeros(s.shape)
    live = mean > 0
    if live.any():
        out[live] = _loss_and_tail(s[live], mean[live], variance[live])[0]
    return out


def fill_rate(s: ArrayF, mean_x: ArrayF, var_x: ArrayF, mu_r: ArrayF) -> ArrayF:
    """Approximate fill rate ``1 - E[(X - s)+] / mu_R`` (0 where ``mu_R`` is 0)."""
    mu_r = np.asarray(mu_r, dtype=float)
    loss = expected_shortfall(s, mean_x, var_x)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(mu_r > 0, 1.0 - loss / mu_r, 0.0)


def order_up_to(mean_x: ArrayF, var_x: ArrayF, mu_r: ArrayF, target: float | ArrayF) -> ArrayF:
    """Smallest integer ``S`` with approximate fill rate ``>= target``; 0 when ``mu_R`` is 0.

    The loss ``L(S) = E[(X - S)+]`` is convex and decreasing with ``L(S) - L(S + j) <=
    j * P(X > S)``, so from any ``S`` with ``L(S)`` above the allowed loss
    ``c = (1 - target) * mu_R`` the answer is at least ``S + ceil((L(S) - c) / P(X > S))``.
    Jumping by that amount never overshoots, and the walk starts from the bound
    ``S >= mean - c`` (since ``L(S) >= E[X] - S``), so it ends on the exact smallest ``S``.
    """
    mean_x, var_x, mu_r, target = np.broadcast_arrays(
        np.asarray(mean_x, dtype=float),
        np.asarray(var_x, dtype=float),
        np.asarray(mu_r, dtype=float),
        np.asarray(target, dtype=float),
    )
    shape = mean_x.shape
    mean_f, var_f, mu_f = mean_x.ravel(), var_x.ravel(), mu_r.ravel()
    allowed = ((1.0 - target) * mu_r).ravel()
    s = np.where(mu_f > 0, np.maximum(np.ceil(mean_f - allowed), 0.0), 0.0)
    active = np.flatnonzero((mu_f > 0) & (mean_f > 0))
    while active.size:
        loss, tail = _loss_and_tail(s[active], mean_f[active], var_f[active])
        excess = loss - allowed[active]
        todo = excess > 0
        active = active[todo]
        if not active.size:
            break
        step = np.ceil(excess[todo] / np.maximum(tail[todo], 1e-300))
        s[active] += np.clip(step, 1.0, 1e9)
    return s.reshape(shape).astype(np.int64)


@dataclass(frozen=True)
class ReplayResult:
    """Totals per scenario and series, shape ``(n_scenarios, n_series)``."""

    served: np.ndarray
    demand: np.ndarray
    on_hand_sum: np.ndarray  # sum over weeks of end-of-week on-hand units
    n_weeks: int

    @property
    def fill_rate(self) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.demand > 0, self.served / self.demand, np.nan)

    @property
    def avg_on_hand(self) -> np.ndarray:
        return self.on_hand_sum / self.n_weeks


def replay(demand: ArrayF, levels: ArrayF, lead_time: ArrayF) -> ReplayResult:
    """Replay weekly review, order-up-to, lost-sales inventory on actual demand.

    Parameters
    ----------
    demand:
        ``(n_series, n_weeks)`` actual demand for the replay weeks.
    levels:
        ``(n_scenarios, n_series, n_weeks)`` order-up-to level applied at each week's review.
    lead_time:
        ``(n_series,)`` integer lead time in weeks (>= 1).

    Each scenario starts with its first week's order-up-to level on hand and nothing on order.
    """
    demand = np.asarray(demand, dtype=float)
    levels = np.asarray(levels, dtype=float)
    lead = np.asarray(lead_time, dtype=np.int64)
    if lead.min() < 1:
        raise ValueError("lead times must be at least one week")
    n_sc, n, n_weeks = levels.shape
    if demand.shape != (n, n_weeks):
        raise ValueError("demand and levels disagree on shape")
    ring = int(lead.max()) + 1
    arrivals = np.zeros((n_sc, n, ring))
    cols = np.arange(n)
    on_hand = levels[:, :, 0].copy()
    on_order = np.zeros((n_sc, n))
    served = np.zeros((n_sc, n))
    stock_sum = np.zeros((n_sc, n))
    for w in range(n_weeks):
        slot = w % ring
        received = arrivals[:, :, slot]
        on_hand = on_hand + received
        on_order = on_order - received
        arrivals[:, :, slot] = 0.0
        order = np.maximum(levels[:, :, w] - (on_hand + on_order), 0.0)
        arrivals[:, cols, (w + lead) % ring] += order
        on_order = on_order + order
        sold = np.minimum(on_hand, demand[:, w][None, :])
        on_hand = on_hand - sold
        served += sold
        stock_sum += on_hand
    return ReplayResult(
        served=served,
        demand=np.broadcast_to(demand.sum(axis=1), (n_sc, n)).copy(),
        on_hand_sum=stock_sum,
        n_weeks=n_weeks,
    )
