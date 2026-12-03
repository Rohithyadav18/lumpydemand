import numpy as np
import pytest

from lumpydemand.dataio import read_dataset, write_dataset
from lumpydemand.generate import (
    ADI_CUT,
    CV2_CUT,
    MARGIN,
    STOP_WEEK,
    _pmf_moments,
    generate,
    size_pmf,
)


def test_shape_and_determinism(dataset):
    demand, catalog = dataset
    assert demand.shape == (600, 156)
    assert demand.min() >= 0
    again, _ = generate(seed=7)
    assert np.array_equal(demand, again)
    other, _ = generate(seed=8)
    assert not np.array_equal(demand, other)
    assert len(set(catalog.sku)) == 600


def test_class_mix_is_20_15_40_25(dataset):
    _, catalog = dataset
    counts = {c: catalog.true_class.count(c) for c in set(catalog.true_class)}
    assert counts == {"smooth": 120, "erratic": 90, "intermittent": 240, "lumpy": 150}


def test_retiring_parts_stop_at_week_120(dataset):
    demand, catalog = dataset
    retiring = catalog.retiring
    assert retiring.sum() == 30
    assert (demand[retiring][:, STOP_WEEK:] == 0).all()
    # They really were being demanded before the stop, at the injected 0.3-0.6 rate.
    assert (demand[retiring][:, :STOP_WEEK] > 0).any(axis=1).all()
    assert catalog.p[retiring].min() >= 0.3 and catalog.p[retiring].max() <= 0.6
    assert set(np.array(catalog.true_class)[retiring]) <= {"intermittent", "lumpy"}
    assert (catalog.stop_week[retiring] == STOP_WEEK).all()
    assert (catalog.stop_week[~retiring] == 0).all()


def test_parameters_sit_at_least_25_percent_from_the_cutoffs(dataset):
    _, catalog = dataset
    p_cut = 1.0 / ADI_CUT
    for i, cls in enumerate(catalog.true_class):
        p, cv2 = catalog.p[i], catalog.size_cv2[i]
        if cls in ("smooth", "erratic"):
            assert p >= p_cut * (1 + MARGIN) - 1e-9, (i, p)
        else:
            assert p <= p_cut / (1 + MARGIN) + 1e-9, (i, p)
        if cls in ("smooth", "intermittent"):
            assert cv2 <= CV2_CUT * (1 - MARGIN), (i, cv2)
        else:
            assert cv2 >= CV2_CUT * (1 + MARGIN), (i, cv2)


def test_recorded_true_mean_matches_the_simulation(dataset):
    demand, catalog = dataset
    stationary = ~catalog.retiring
    pooled = demand[stationary].mean(axis=1).sum() / catalog.true_mean[stationary].sum()
    assert pooled == pytest.approx(1.0, abs=0.03)
    # Smooth parts occur almost every week with tight sizes, so each one is close on its own.
    smooth = np.array(catalog.true_class) == "smooth"
    ratio = demand[smooth].mean(axis=1) / catalog.true_mean[smooth]
    assert np.abs(ratio - 1).max() < 0.2


def test_true_mean_is_probability_times_exact_size_mean(dataset):
    _, catalog = dataset
    assert np.allclose(catalog.true_mean, catalog.p * catalog.size_mean)


@pytest.mark.parametrize("kind,mean,cv2", [("lognormal", 10.0, 0.2), ("negbin", 12.0, 0.9)])
def test_size_pmf_is_a_proper_distribution_close_to_its_parameters(kind, mean, cv2):
    pmf = size_pmf(kind, mean, cv2)
    assert pmf.sum() == pytest.approx(1.0)
    assert (pmf >= 0).all()
    exact_mean, exact_cv2 = _pmf_moments(pmf)
    assert exact_mean == pytest.approx(mean, rel=0.06)
    assert exact_cv2 == pytest.approx(cv2, rel=0.15)


def test_lead_times_and_costs_stay_in_range(dataset):
    _, catalog = dataset
    assert set(catalog.lead_time.tolist()) == set(range(2, 9))
    assert catalog.unit_cost.min() >= 5.0 and catalog.unit_cost.max() <= 4000.0
    assert catalog.unit_cost.max() > 1000.0  # the lognormal tail is actually used


def test_small_dataset_keeps_the_mix_and_round_trips_through_csv(tmp_path):
    demand, catalog = generate(seed=3, n_skus=60)
    counts = {c: catalog.true_class.count(c) for c in set(catalog.true_class)}
    assert counts == {"smooth": 12, "erratic": 9, "intermittent": 24, "lumpy": 15}
    assert catalog.retiring.sum() == 3
    write_dataset(tmp_path, demand, catalog)
    demand2, catalog2 = read_dataset(tmp_path)
    assert np.array_equal(demand, demand2)
    assert catalog2.sku == catalog.sku
    assert np.array_equal(catalog2.lead_time, catalog.lead_time)
    assert np.allclose(catalog2.true_mean, catalog.true_mean, atol=1e-5)
    assert np.array_equal(catalog2.retiring, catalog.retiring)


def test_too_few_parts_is_rejected():
    with pytest.raises(ValueError):
        generate(seed=1, n_skus=10)
