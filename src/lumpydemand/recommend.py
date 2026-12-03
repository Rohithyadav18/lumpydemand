"""Per-part recommendation table: class, method, order-up-to level, expected fill, obsolescence."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from lumpydemand.study import Study


@dataclass(frozen=True)
class Recommendation:
    sku: str
    cls: str
    method: str
    order_up_to: int
    model_implied_fill_rate: float
    obsolete: bool
    flag_week: int  # 1-based week the active alarm fired; 0 when not flagged


def recommend(study: Study, method_by_class: dict[str, str]) -> list[Recommendation]:
    """One row per part using the method chosen for its class, as of the last observed week.

    A part the obsolescence monitor has flagged is told to stop reordering: its order-up-to
    level is 0 (and so is its model-implied fill rate). Left to the forecast alone, a decaying
    mean paired with a smoothed-MSE variance that has not decayed with it would still give a
    large level for a part that has stopped selling.
    """
    labels = study.classification.label
    obs = study.obsolescence
    out: list[Recommendation] = []
    cache = {m: study.final_levels(m, study.report_target) for m in set(method_by_class.values())}
    for i, sku in enumerate(study.catalog.sku):
        cls = str(labels[i])
        method = method_by_class[cls]
        levels, implied = cache[method]
        dead = bool(obs.flagged[i])
        out.append(
            Recommendation(
                sku=sku,
                cls=cls,
                method=method,
                order_up_to=0 if dead else int(levels[i]),
                model_implied_fill_rate=0.0 if dead else float(implied[i]),
                obsolete=dead,
                flag_week=int(obs.flag_week[i]),
            )
        )
    return out


def write_recommendations(rows: list[Recommendation], path: str | Path) -> None:
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "sku",
                "class",
                "method",
                "order_up_to",
                "model_implied_fill_rate",
                "obsolete",
                "obsolete_flag_week",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    r.sku,
                    r.cls,
                    r.method,
                    r.order_up_to,
                    f"{r.model_implied_fill_rate:.4f}",
                    int(r.obsolete),
                    r.flag_week or "",
                ]
            )
