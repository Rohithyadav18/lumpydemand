import numpy as np
import pytest
from scipy import stats

from lumpydemand.inventory import expected_shortfall, fill_rate, order_up_to, replay


def test_replay_fixture_s3_lead1_lost_sales():
    # Receive, review, then serve; start with 3 on hand.
    demand = np.array([[0, 3, 0, 0, 4, 0, 2, 0, 0, 1]])
    r = replay(demand, np.full((1, 1, 10), 3.0), np.array([1]))
    assert r.fill_rate[0, 0] == pytest.approx(0.90)
    assert r.avg_on_hand[0, 0] == pytest.approx(1.30)
    assert r.served[0, 0] == 9 and r.demand[0, 0] == 10


def test_replay_with_a_two_week_lead_time():
    demand = np.array([[2, 0, 0, 1, 0, 0]])
    r = replay(demand, np.full((1, 1, 6), 2.0), np.array([2]))
    assert r.fill_rate[0, 0] == 1.0
    assert r.avg_on_hand[0, 0] == pytest.approx(3 / 6)  # on-hand 0, 0, 0, 1, 1, 1


def test_replay_with_no_stock_serves_nothing():
    r = replay(np.array([[1, 2, 3, 4]]), np.zeros((1, 1, 4)), np.array([2]))
    assert r.fill_rate[0, 0] == 0.0
    assert r.avg_on_hand[0, 0] == 0.0


def test_replay_scenarios_and_series_are_independent():
    demand = np.array([[0, 3, 0, 0, 4, 0, 2, 0, 0, 1], [1] * 10])
    levels = np.stack([np.full((2, 10), 3.0), np.full((2, 10), 6.0)])
    both = replay(demand, levels, np.array([1, 3]))
    solo = replay(demand[:1], levels[:, :1], np.array([1]))
    assert np.allclose(both.served[:, 0], solo.served[:, 0])
    assert np.allclose(both.on_hand_sum[:, 0], solo.on_hand_sum[:, 0])
    assert (both.served[1] >= both.served[0]).all()


def test_order_up_to_fixture_poisson_mean4_mur2_target95():
    s = order_up_to(4.0, 4.0, 2.0, 0.95)
    assert int(s) == 7
    assert fill_rate(6, 4.0, 4.0, 2.0) == pytest.approx(0.902, abs=5e-4)
    assert fill_rate(7, 4.0, 4.0, 2.0) >= 0.95


@pytest.mark.parametrize(
    "mean,var", [(4.0, 4.0), (4.0, 10.0), (30.0, 200.0), (0.3, 0.9), (120, 50)]
)
def test_expected_shortfall_matches_brute_force_sum(mean, var):
    if var <= mean:
        dist = stats.poisson(mean)
    else:
        r = mean**2 / (var - mean)
        dist = stats.nbinom(r, r / (r + mean))
    k = np.arange(0, 6000)
    for s in (0, 1, 3, 10, 50, 200):
        brute = ((k - s).clip(0) * dist.pmf(k)).sum()
        assert expected_shortfall(s, mean, var) == pytest.approx(brute, rel=1e-8, abs=1e-10)


def test_order_up_to_is_the_smallest_level_meeting_the_target():
    rng = np.random.default_rng(2)
    mean = rng.uniform(0.2, 300, size=2000)
    var = mean * rng.uniform(0.5, 5, size=2000)
    mu_r = mean / rng.integers(3, 10, size=2000)
    for target in (0.85, 0.98):
        s = order_up_to(mean, var, mu_r, target)
        assert (fill_rate(s, mean, var, mu_r) >= target).all()
        below = fill_rate(s - 1, mean, var, mu_r)
        assert ((below < target) | (s == 0)).all()


def test_order_up_to_is_monotone_in_target_and_in_demand_level():
    targets = np.array([0.85, 0.90, 0.95, 0.98])
    s = np.array([order_up_to(20.0, 60.0, 4.0, t) for t in targets])
    assert (np.diff(s) >= 0).all() and s[-1] > s[0]
    means = np.array([5.0, 10.0, 20.0, 40.0])
    s2 = order_up_to(means, means * 3, means / 5, 0.95)
    assert (np.diff(s2) > 0).all()


def test_variance_at_or_below_the_mean_falls_back_to_poisson():
    assert order_up_to(9.0, 2.0, 3.0, 0.95) == order_up_to(9.0, 9.0, 3.0, 0.95)
    k = np.arange(0, 200)
    brute = ((k - 5).clip(0) * stats.poisson(9.0).pmf(k)).sum()
    assert expected_shortfall(5, 9.0, 2.0) == pytest.approx(brute)


def test_zero_forecast_gives_zero_order_up_to():
    s = order_up_to(np.array([0.0, 8.0]), np.array([0.0, 20.0]), np.array([0.0, 2.0]), 0.95)
    assert s[0] == 0 and s[1] > 0
    assert expected_shortfall(3, 0.0, 0.0) == 0.0


def test_replay_validates_inputs():
    with pytest.raises(ValueError):
        replay(np.zeros((1, 4)), np.zeros((1, 1, 4)), np.array([0]))
    with pytest.raises(ValueError):
        replay(np.zeros((1, 4)), np.zeros((1, 1, 5)), np.array([1]))
