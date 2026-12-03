import numpy as np

from lumpydemand.obsolescence import monitor


def _alternating_then_silent(silent_weeks: int) -> np.ndarray:
    """52 weeks at occurrence rate 0.5 ending on a demand week, then zeros."""
    y = np.zeros(52 + silent_weeks)
    y[1:52:2] = 4.0  # weeks 2, 4, ..., 52 (1-based): 26 of 52, the last one non-zero
    return y[None, :]


def test_flags_when_the_zero_run_becomes_less_likely_than_one_in_ten_thousand():
    # p = 0.5: 0.5^13 = 1.22e-4 (not yet), 0.5^14 = 6.1e-5 (flag) -> first flagged in week 66.
    assert monitor(_alternating_then_silent(13)).flag_week[0] == 0
    res = monitor(_alternating_then_silent(14))
    assert res.flag_week[0] == 66
    assert res.flagged[0]
    assert res.p_before_run[0] == 0.5
    assert monitor(_alternating_then_silent(30)).flag_week[0] == 66  # still the first week


def test_demand_clears_the_alarm():
    y = _alternating_then_silent(20)
    assert monitor(y).flagged[0]
    y2 = np.concatenate([y, [[3.0]]], axis=1)
    assert not monitor(y2).flagged[0]


def test_a_fast_mover_is_not_flagged_by_a_short_gap():
    # p = 1 would make (1 - p)^run = 0 after a single zero; the minimum run guards against it.
    y = np.ones((1, 60))
    y[0, 55:] = 0
    assert not monitor(y).flagged[0]
    assert monitor(y, min_run=1).flagged[0]


def test_needs_a_complete_window_before_the_streak():
    y = np.zeros((1, 80))
    y[0, 10:20] = 3.0  # only 20 weeks of history before the streak starts
    assert not monitor(y).flagged[0]
    assert monitor(y, window=20).flagged[0]


def test_never_seen_demand_is_not_flagged():
    assert not monitor(np.zeros((1, 156))).flagged[0]


def test_flags_at_least_27_of_30_retiring_parts_by_week_150_and_at_most_2_stationary(dataset):
    demand, catalog = dataset
    res = monitor(demand[:, :150])
    assert res.flagged[catalog.retiring].sum() >= 27
    assert res.flagged[~catalog.retiring].sum() <= 2


def test_flag_weeks_fall_after_the_stop_and_before_the_scan_ends(dataset):
    demand, catalog = dataset
    res = monitor(demand[:, :150])
    weeks = res.flag_week[catalog.retiring & res.flagged]
    assert weeks.min() > 120
    assert weeks.max() <= 150
    # Each flagged part really is on a zero streak at the flag week.
    for i in np.flatnonzero(catalog.retiring & res.flagged):
        last = int(np.flatnonzero(demand[i] > 0)[-1]) + 1  # 1-based last demand week
        assert (demand[i, last : res.flag_week[i]] == 0).all()
        assert res.flag_week[i] - last >= 13
