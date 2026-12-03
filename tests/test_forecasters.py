import numpy as np
import pytest

from lumpydemand.forecasters import (
    METHODS,
    ForecastParams,
    croston,
    forecast_all,
    moving_average,
    sba,
    ses,
    tsb,
    zero,
)


def test_ses_hand_computed():
    f = ses(np.array([0.0, 4.0, 0.0]), alpha=0.2)
    assert f == pytest.approx([0.0, 0.8, 0.64])


def test_croston_hand_computed():
    # First demand at index 2 (3 weeks elapsed): z = 5, x = 3 -> 5/3.
    # Next demand at index 6, 4 weeks later: z = 5 + 0.2 (3 - 5) = 4.6, x = 3 + 0.2 (4 - 3) = 3.2.
    f = croston(np.array([0, 0, 5, 0, 0, 0, 3.0]), alpha=0.2)
    assert f[:2] == pytest.approx([0.0, 0.0])
    assert f[2:6] == pytest.approx([5 / 3] * 4)
    assert f[6] == pytest.approx(4.6 / 3.2)


def test_tsb_hand_computed():
    # First demand at index 1: z = 3, p = 1/2. Then p decays by (1 - beta) = 0.9 per quiet week.
    f = tsb(np.array([0, 3, 0, 2.0]), alpha=0.2, beta=0.1)
    assert f[0] == 0.0
    assert f[1] == pytest.approx(1.5)
    assert f[2] == pytest.approx(3 * 0.45)
    assert f[3] == pytest.approx((3 + 0.2 * (2 - 3)) * (0.45 + 0.1 * (1 - 0.45)))


def test_moving_average_uses_partial_history_then_a_13_week_window():
    y = np.arange(1.0, 21.0)
    f = moving_average(y, 13)
    assert f[0] == 1.0
    assert f[4] == pytest.approx(3.0)  # mean of 1..5
    assert f[19] == pytest.approx(np.mean(y[7:20]))  # last 13 weeks


def test_zero_forecasts_nothing():
    assert not zero(np.array([[3.0, 0.0, 9.0]])).any()


@pytest.mark.parametrize("alpha", [0.1, 0.2, 0.35])
def test_sba_is_croston_scaled_by_one_minus_half_alpha_at_every_step(dataset, alpha):
    demand, _ = dataset
    c = croston(demand, alpha)
    s = sba(demand, alpha)
    assert np.abs(s - c * (1 - alpha / 2)).max() < 1e-12


def test_tsb_decays_geometrically_after_demand_stops_while_croston_stays_frozen(dataset):
    demand, catalog = dataset
    params = ForecastParams()
    f_tsb = tsb(demand, params.alpha, params.beta)
    f_cro = croston(demand, params.alpha)
    checked = 0
    for i in np.flatnonzero(catalog.retiring):
        w = int(np.flatnonzero(demand[i] > 0)[-1])  # last non-zero week (0-based origin)
        assert w < demand.shape[1] - 5
        for k in range(1, demand.shape[1] - w):
            expected = f_tsb[i, w] * (1 - params.beta) ** k
            assert abs(f_tsb[i, w + k] - expected) < 1e-12
            assert f_cro[i, w + k] == f_cro[i, w]
        assert f_tsb[i, -1] < 0.5 * f_tsb[i, w]
        checked += 1
    assert checked == 30


def test_croston_is_biased_up_and_sba_corrects_it_on_stationary_sparse_parts(dataset):
    demand, catalog = dataset
    sparse = ~catalog.retiring & np.isin(np.array(catalog.true_class), ["intermittent", "lumpy"])
    assert sparse.sum() == 375 - 15
    origins = slice(51, 155)

    def mean_rel_bias(fc):
        return (fc[sparse][:, origins].mean(axis=1) / catalog.true_mean[sparse] - 1).mean()

    croston_bias = mean_rel_bias(croston(demand, 0.2))
    sba_bias = mean_rel_bias(sba(demand, 0.2))
    assert croston_bias > 0
    assert croston_bias > abs(sba_bias)
    assert abs(sba_bias) <= 0.03


def test_croston_bias_on_pure_bernoulli_demand_follows_theory():
    # Stationary Bernoulli(p) with constant size: Croston over-forecasts by roughly
    # alpha / (2 - alpha) * (1 - p) (Jensen on the interval estimate); SBA removes most of it.
    rng = np.random.default_rng(11)
    p = 0.25
    y = (rng.random((4000, 160)) < p) * 5.0
    truth = p * 5.0
    cro = croston(y, 0.2)[:, 52:].mean() / truth - 1
    sb = sba(y, 0.2)[:, 52:].mean() / truth - 1
    assert 0.04 < cro < 0.12
    assert abs(sb) < cro / 2


@pytest.mark.parametrize("method", METHODS)
def test_no_forecast_at_origin_t_depends_on_demand_after_t(method):
    rng = np.random.default_rng(5)
    base = (rng.random((40, 120)) < 0.3) * rng.integers(1, 20, size=(40, 120))
    t = 70
    changed = base.copy()
    changed[:, t + 1 :] = rng.integers(0, 50, size=changed[:, t + 1 :].shape)
    a = forecast_all(base)[method]
    b = forecast_all(changed)[method]
    assert np.array_equal(a[:, : t + 1], b[:, : t + 1])
    if method != "zero":
        assert not np.array_equal(a[:, t + 1 :], b[:, t + 1 :])


def test_one_dimensional_input_round_trips_and_params_are_validated():
    y = np.array([0, 3, 0, 0, 2.0])
    assert croston(y).shape == (5,)
    assert croston(y) == pytest.approx(croston(y[None, :])[0])
    with pytest.raises(ValueError):
        ForecastParams(alpha=1.2)
    with pytest.raises(ValueError):
        croston(np.zeros((2, 2, 2)))
