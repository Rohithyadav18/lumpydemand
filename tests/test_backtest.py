import numpy as np
import pytest

from lumpydemand.backtest import (
    Window,
    backtest,
    evaluate,
    naive_scales,
    smoothed_mse,
    zero_share,
)


def test_default_window_is_weeks_53_to_156_with_origins_one_week_earlier():
    w = Window()
    y = np.arange(156)[None, :]
    assert w.n_weeks == 104
    assert y[:, w.targets][0, 0] == 52 and y[:, w.targets][0, -1] == 155
    assert y[:, w.origins][0, 0] == 51 and y[:, w.origins][0, -1] == 154


def test_metrics_hand_computed():
    # Weeks 1-3 are training, weeks 4-6 are scored; the forecast at origin t targets week t + 1.
    y = np.array([[1, 0, 3, 0, 2, 0]], dtype=float)
    f = np.array([[9, 9, 1, 2, 1, 9]], dtype=float)  # origins 3, 4, 5 -> weeks 4, 5, 6
    m = evaluate(y, f, Window(first_week=4, last_week=6))
    # errors F - y = [1, 0, 1]
    assert m["mae"][0] == pytest.approx(2 / 3)
    assert naive_scales(y, 3)[0][0] == pytest.approx(2.0)  # mean(|0-1|, |3-0|)
    assert m["mase"][0] == pytest.approx((2 / 3) / 2)
    assert m["rmsse"][0] == pytest.approx(np.sqrt((2 / 3) / 5))  # naive mse = mean(1, 9)
    assert m["scaled_bias"][0] == pytest.approx(2 / 2)  # sum(F - y) / sum(y)
    assert m["pis"][0] == pytest.approx((1 + 1 + 2) / 2)  # cumulative error 1, 1, 2


def test_mase_is_undefined_not_infinite_when_the_training_weeks_are_flat():
    y = np.array([[0, 0, 0, 0, 2, 0]], dtype=float)
    m = evaluate(y, np.zeros_like(y), Window(first_week=4, last_week=6))
    assert np.isnan(m["mase"][0]) and np.isnan(m["rmsse"][0])
    assert m["mae"][0] == pytest.approx(2 / 3)


def test_zero_forecast_mae_equals_mean_demand_and_bias_is_minus_one(dataset):
    demand, _ = dataset
    m = evaluate(demand, np.zeros(demand.shape))
    assert np.allclose(m["mae"], demand[:, 52:].mean(axis=1))
    assert np.allclose(np.nan_to_num(m["scaled_bias"], nan=-1.0), -1.0)


def test_backtest_scores_every_method(study):
    assert set(study.metrics) == set(study.forecasts)
    for scores in study.metrics.values():
        assert set(scores) == {"mae", "mase", "rmsse", "scaled_bias", "pis"}
        assert all(v.shape == (600,) for v in scores.values())
    again = backtest(study.demand, study.forecasts)
    assert np.array_equal(again["sba"]["mae"], study.metrics["sba"]["mae"])


def test_smoothed_mse_hand_computed_and_uses_only_known_errors():
    y = np.array([[0.0, 4.0, 0.0, 2.0]])
    f = np.array([[1.0, 1.0, 3.0, 0.0]])  # f[t] forecasts week t + 1
    got = smoothed_mse(y, f, gamma=0.5)[0]
    # Errors of weeks 2, 3, 4: 3, -1, -1. Each step: m += 0.5 * (e^2 - m).
    assert got == pytest.approx([0.0, 4.5, 2.75, 1.875])
    # Origin 2 knows nothing about week 4: changing it leaves the value unchanged.
    y2 = y.copy()
    y2[0, 3] = 99.0
    assert smoothed_mse(y2, f, gamma=0.5)[0, :3] == pytest.approx(got[:3])


def test_zero_forecast_beats_sba_on_mae_for_mostly_empty_parts_but_serves_nobody(study):
    trap = study.zero_trap()
    assert trap.n_skus == int((zero_share(study.demand) > 0.6).sum()) > 300
    assert trap.zero_beats_sba_share >= 0.80
    assert trap.mean_mae_zero < trap.mean_mae_sba
    assert trap.fill_zero == 0.0
    assert trap.stock_value_zero == 0.0
    assert trap.fill_sba > 0.9 and trap.stock_value_sba > 0
