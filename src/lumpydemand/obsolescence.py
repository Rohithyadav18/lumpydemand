"""Run-length obsolescence monitor.

A part is flagged when a long run of zero weeks would be very unlikely if it were still being
demanded at its earlier rate. For each week ``t`` let ``run`` be the current streak of zero
weeks and ``p`` the occurrence rate (share of weeks with demand) in the 52 weeks before that
streak began. If demand were still arriving independently at rate ``p`` the streak would have
probability ``(1 - p) ** run``; the part is flagged when that falls below ``1e-4``.

The alarm is a state, not a history: a demand week clears it, so a part that sat idle for a
long gap and then sold again is not reported as obsolete. ``flag_week`` is the week the alarm
that is active at the end of the scan first fired, and 0 when no alarm is active.

Two practical guards keep the monitor from firing on nothing:

* the 52-week window before the streak must be complete (no verdict on a part with less
  history), and
* the streak must last at least ``min_run`` weeks (default 13, one quarter). Without it, a
  fast mover with ``p = 1`` would be flagged by a single zero week, since ``0 ** 1 < 1e-4``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

THRESHOLD = 1e-4
WINDOW = 52
MIN_RUN = 13


@dataclass(frozen=True)
class ObsolescenceResult:
    """Alarm state per part at the end of the scan."""

    flag_week: np.ndarray  # int, 1-based week the active alarm fired; 0 = no active alarm
    run_at_end: np.ndarray  # zero-week streak at the final week
    p_before_run: np.ndarray  # occurrence rate before the final streak (nan if undefined)

    @property
    def flagged(self) -> np.ndarray:
        return self.flag_week > 0


def monitor(
    demand: np.ndarray,
    threshold: float = THRESHOLD,
    window: int = WINDOW,
    min_run: int = MIN_RUN,
) -> ObsolescenceResult:
    """Scan every week of every series; report the alarm active after the last week."""
    y = np.asarray(demand) > 0
    n, t_len = y.shape
    csum = np.concatenate([np.zeros((n, 1)), np.cumsum(y, axis=1)], axis=1)
    run = np.zeros(n, dtype=np.int64)
    flag_week = np.zeros(n, dtype=np.int64)
    p_hat = np.full(n, np.nan)
    rows = np.arange(n)
    for t in range(t_len):
        run = np.where(y[:, t], 0, run + 1)
        # The streak covers weeks t-run+1..t (0-based); the window is the 52 weeks before it.
        end = t - run + 1  # exclusive end of the window
        start = end - window
        usable = (run > 0) & (start >= 0)
        s = np.clip(start, 0, t_len)
        e = np.clip(end, 0, t_len)
        p_hat = np.where(usable, (csum[rows, e] - csum[rows, s]) / window, np.nan)
        with np.errstate(divide="ignore"):
            surprise = np.where(usable, np.exp(run * np.log1p(-np.nan_to_num(p_hat))), 1.0)
        fire = usable & (run >= min_run) & (surprise < threshold) & (flag_week == 0)
        flag_week[fire] = t + 1
        flag_week[y[:, t]] = 0  # demand clears the alarm
    return ObsolescenceResult(flag_week=flag_week, run_at_end=run, p_before_run=p_hat)
