"""Syntetos-Boylan demand classification from ADI and CV^2 of non-zero sizes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ADI_CUT = 1.32
CV2_CUT = 0.49


@dataclass(frozen=True)
class Classification:
    """ADI, CV^2 and class label per series."""

    adi: np.ndarray
    cv2: np.ndarray
    label: np.ndarray  # str array: smooth, erratic, intermittent, lumpy


def classify(
    demand: np.ndarray, adi_cut: float = ADI_CUT, cv2_cut: float = CV2_CUT
) -> Classification:
    """Classify each row of ``demand`` (series x weeks).

    * ADI is the average demand interval, ``n_weeks / n_nonzero_weeks``.
    * CV^2 is the squared coefficient of variation (population variance) of the non-zero
      sizes. A series with fewer than two non-zero weeks has CV^2 = 0.
    * A series with no demand at all has ADI = inf and is labelled intermittent.

    Cut-offs are the Syntetos-Boylan values: ADI 1.32 splits smooth/erratic from
    intermittent/lumpy, CV^2 0.49 splits smooth/intermittent from erratic/lumpy.
    """
    y = np.asarray(demand, dtype=float)
    n_weeks = y.shape[1]
    nonzero = y > 0
    count = nonzero.sum(axis=1)
    total = np.where(nonzero, y, 0.0).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        adi = np.where(count > 0, n_weeks / count, np.inf)
        mean = np.where(count > 0, total / count, 0.0)
        sq = np.where(nonzero, (y - mean[:, None]) ** 2, 0.0).sum(axis=1)
        var = np.where(count > 1, sq / count, 0.0)
        cv2 = np.where(mean > 0, var / mean**2, 0.0)
    sparse = adi >= adi_cut
    variable = cv2 >= cv2_cut
    label = np.where(
        sparse,
        np.where(variable, "lumpy", "intermittent"),
        np.where(variable, "erratic", "smooth"),
    )
    return Classification(adi=adi, cv2=cv2, label=label)
