import numpy as np
import pytest

from lumpydemand.classify import classify


def test_adi_and_cv2_hand_computed():
    # 3 non-zero weeks out of 8: ADI = 8/3; sizes 4, 2, 6 -> mean 4, population var 8/3.
    c = classify(np.array([[0, 0, 4, 0, 2, 0, 0, 6]]))
    assert c.adi[0] == pytest.approx(8 / 3)
    assert c.cv2[0] == pytest.approx((8 / 3) / 16)
    assert c.label[0] == "intermittent"


def test_four_quadrants():
    smooth = [5, 6, 5, 6, 5, 6, 5, 6]
    erratic = [1, 20, 2, 18, 1, 25, 3, 15]
    intermittent = [0, 5, 0, 0, 6, 0, 0, 5]
    lumpy = [0, 1, 0, 0, 30, 0, 0, 3]
    c = classify(np.array([smooth, erratic, intermittent, lumpy]))
    assert list(c.label) == ["smooth", "erratic", "intermittent", "lumpy"]


def test_cutoffs_are_inclusive_on_the_sparse_and_variable_side():
    # 132 weeks, 100 non-zero: ADI = 1.32 exactly -> sparse; 99 non-zero -> ADI > 1.32.
    y = np.zeros((1, 132))
    y[0, :100] = 5
    assert classify(y).adi[0] == pytest.approx(1.32)
    assert classify(y).label[0] == "intermittent"
    y[0, :99] = 5
    y[0, 99:] = 0
    assert classify(y).adi[0] > 1.32
    # 131 weeks, 100 non-zero: ADI = 1.31 -> dense.
    z = np.zeros((1, 131))
    z[0, :100] = 5
    assert classify(z).label[0] == "smooth"


def test_degenerate_series():
    c = classify(np.array([[0, 0, 0, 0], [0, 7, 0, 0]]))
    assert np.isinf(c.adi[0]) and c.label[0] == "intermittent"
    assert c.cv2[1] == 0.0  # a single non-zero size has no spread
    assert c.adi[1] == 4.0


def test_recovers_generator_class_for_at_least_90_percent_of_stationary_parts(dataset, study):
    _, catalog = dataset
    stationary = ~catalog.retiring
    agree = study.classification.label[stationary] == np.array(catalog.true_class)[stationary]
    assert stationary.sum() == 570
    assert agree.mean() >= 0.90
