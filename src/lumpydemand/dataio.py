"""CSV persistence for the generated dataset."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from lumpydemand.generate import Catalog

DEMAND_FILE = "demand.csv"
CATALOG_FILE = "skus.csv"

_CATALOG_COLUMNS = (
    "sku",
    "lead_time_weeks",
    "unit_cost",
    "true_class",
    "retiring",
    "stop_week",
    "p",
    "size_kind",
    "size_mean",
    "size_cv2",
    "true_mean",
)


def write_dataset(out_dir: str | Path, demand: np.ndarray, catalog: Catalog) -> None:
    """Write ``demand.csv`` (one row per part, one column per week) and ``skus.csv``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_weeks = demand.shape[1]
    with open(out / DEMAND_FILE, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["sku", *[f"w{w}" for w in range(1, n_weeks + 1)]])
        for sku, row in zip(catalog.sku, demand, strict=True):
            writer.writerow([sku, *row.tolist()])
    with open(out / CATALOG_FILE, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(_CATALOG_COLUMNS)
        for i, sku in enumerate(catalog.sku):
            writer.writerow(
                [
                    sku,
                    int(catalog.lead_time[i]),
                    f"{catalog.unit_cost[i]:.2f}",
                    catalog.true_class[i],
                    int(catalog.retiring[i]),
                    int(catalog.stop_week[i]),
                    f"{catalog.p[i]:.6f}",
                    catalog.size_kind[i],
                    f"{catalog.size_mean[i]:.6f}",
                    f"{catalog.size_cv2[i]:.6f}",
                    f"{catalog.true_mean[i]:.6f}",
                ]
            )


def read_dataset(data_dir: str | Path) -> tuple[np.ndarray, Catalog]:
    """Read what :func:`write_dataset` wrote."""
    base = Path(data_dir)
    with open(base / DEMAND_FILE, newline="") as fh:
        reader = csv.reader(fh)
        next(reader)
        rows = list(reader)
    skus = [r[0] for r in rows]
    demand = np.array([[int(v) for v in r[1:]] for r in rows], dtype=np.int64)
    with open(base / CATALOG_FILE, newline="") as fh:
        meta = list(csv.DictReader(fh))
    if [m["sku"] for m in meta] != skus:
        raise ValueError("demand.csv and skus.csv list different parts")
    catalog = Catalog(
        sku=skus,
        lead_time=np.array([int(m["lead_time_weeks"]) for m in meta]),
        unit_cost=np.array([float(m["unit_cost"]) for m in meta]),
        true_class=[m["true_class"] for m in meta],
        retiring=np.array([m["retiring"] == "1" for m in meta]),
        stop_week=np.array([int(m["stop_week"]) for m in meta]),
        p=np.array([float(m["p"]) for m in meta]),
        size_kind=[m["size_kind"] for m in meta],
        size_mean=np.array([float(m["size_mean"]) for m in meta]),
        size_cv2=np.array([float(m["size_cv2"]) for m in meta]),
        true_mean=np.array([float(m["true_mean"]) for m in meta]),
    )
    return demand, catalog
