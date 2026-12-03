"""Stock-versus-fill-rate frontier per demand class, and the method chosen for each class.

For every class, method and target fill rate the replay gives an achieved fill rate (pooled:
units served over units demanded across the class) and an average stock value (mean over the
class's parts of average end-of-week on-hand units times unit cost). A method is
non-dominated at a target when no other method achieves at least its fill rate with at most
its stock, and strictly better on one of the two. The method chosen for a class is the
non-dominated one that reaches the report target with the lowest stock; if none reaches it,
the non-dominated one with the highest achieved fill rate (the closest below).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lumpydemand.forecasters import METHODS
from lumpydemand.study import CLASS_ORDER, Study


@dataclass(frozen=True)
class FrontierRow:
    cls: str
    method: str
    target: float
    n_skus: int
    fill_rate: float
    avg_stock_value: float
    avg_units: float
    non_dominated: bool
    chosen: bool


def dominates(a: tuple[float, float], b: tuple[float, float]) -> bool:
    """``a`` and ``b`` are ``(fill_rate, stock_value)``; True when ``a`` dominates ``b``."""
    return a[0] >= b[0] and a[1] <= b[1] and (a[0] > b[0] or a[1] < b[1])


def non_dominated(points: dict[str, tuple[float, float]]) -> set[str]:
    """Names whose ``(fill_rate, stock_value)`` point no other point dominates."""
    return {
        name
        for name, pt in points.items()
        if not any(dominates(other, pt) for o, other in points.items() if o != name)
    }


def choose(points: dict[str, tuple[float, float]], target: float) -> str:
    """The non-dominated method that reaches ``target`` with the least stock.

    If no non-dominated method reaches the target, the one closest below it (highest fill
    rate, then least stock). Ties on name break alphabetically.
    """
    keep = non_dominated(points)
    reaching = [m for m in keep if points[m][0] >= target]
    if reaching:
        return min(reaching, key=lambda m: (points[m][1], -points[m][0], m))
    return min(keep, key=lambda m: (-points[m][0], points[m][1], m))


def build_frontier(study: Study) -> list[FrontierRow]:
    """Frontier rows for every class, method and target."""
    labels = study.classification.label
    cost = study.catalog.unit_cost
    rows: list[FrontierRow] = []
    for cls in CLASS_ORDER:
        sel = labels == cls
        if not sel.any():
            continue
        per_target: dict[int, dict[str, tuple[float, float, float]]] = {}
        for g in range(len(study.targets)):
            pts = {}
            for method in METHODS:
                r = study.replays[method]
                demand = r.demand[g][sel].sum()
                fill = r.served[g][sel].sum() / demand if demand > 0 else 0.0
                units = r.avg_on_hand[g][sel]
                pts[method] = (float(fill), float((units * cost[sel]).mean()), float(units.mean()))
            per_target[g] = pts
        g_report = study.target_index()
        chosen = choose(
            {m: (v[0], v[1]) for m, v in per_target[g_report].items()}, study.report_target
        )
        for g, target in enumerate(study.targets):
            pts2 = {m: (v[0], v[1]) for m, v in per_target[g].items()}
            keep = non_dominated(pts2)
            for method in METHODS:
                fill, value, units = per_target[g][method]
                rows.append(
                    FrontierRow(
                        cls=cls,
                        method=method,
                        target=target,
                        n_skus=int(sel.sum()),
                        fill_rate=fill,
                        avg_stock_value=value,
                        avg_units=units,
                        non_dominated=method in keep,
                        chosen=(g == g_report and method == chosen),
                    )
                )
    return rows


def chosen_methods(rows: list[FrontierRow]) -> dict[str, str]:
    """Class -> chosen method, read off the frontier rows."""
    return {r.cls: r.method for r in rows if r.chosen}


def write_frontier_csv(rows: list[FrontierRow], path: str | Path) -> None:
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "class",
                "method",
                "target_fill_rate",
                "n_skus",
                "achieved_fill_rate",
                "avg_stock_value",
                "avg_stock_units",
                "non_dominated",
                "chosen",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    r.cls,
                    r.method,
                    f"{r.target:.2f}",
                    r.n_skus,
                    f"{r.fill_rate:.4f}",
                    f"{r.avg_stock_value:.2f}",
                    f"{r.avg_units:.3f}",
                    int(r.non_dominated),
                    int(r.chosen),
                ]
            )


def plot_frontier(rows: list[FrontierRow], path: str | Path, report_target: float) -> None:
    """One panel per class: achieved fill rate against average stock value, a line per method."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    classes = [c for c in CLASS_ORDER if any(r.cls == c for r in rows)]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), squeeze=False)
    colours = dict(
        zip(
            METHODS, ["#7f7f7f", "#d62728", "#ff7f0e", "#2ca02c", "#1f77b4", "#000000"], strict=True
        )
    )
    for ax, cls in zip(axes.ravel(), classes, strict=False):
        for method in METHODS:
            if method == "zero":
                continue  # fill rate 0 at stock 0 in every class: noted in the caption instead
            pts = sorted(
                (r for r in rows if r.cls == cls and r.method == method), key=lambda r: r.target
            )
            ax.plot(
                [p.avg_stock_value for p in pts],
                [p.fill_rate for p in pts],
                marker="o",
                markersize=4,
                color=colours[method],
                label=method,
            )
            for p in pts:
                if p.chosen:
                    ax.scatter(
                        [p.avg_stock_value],
                        [p.fill_rate],
                        s=140,
                        facecolors="none",
                        edgecolors="black",
                        linewidths=1.5,
                        zorder=5,
                    )
        ax.axhline(report_target, color="#999999", linestyle="--", linewidth=0.8)
        ax.set_title(f"{cls} (n = {next(r.n_skus for r in rows if r.cls == cls)})")
        ax.set_xlabel("average stock value per part ($)")
        ax.set_ylabel("achieved fill rate")
        fills = [r.fill_rate for r in rows if r.cls == cls and r.method != "zero"]
        ax.set_ylim(min(fills) - 0.01, max(max(fills), report_target) + 0.01)
        ax.margins(x=0.05)
        ax.grid(alpha=0.25)
    for ax in axes.ravel()[len(classes) :]:
        ax.set_visible(False)
    axes[0][0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Stock versus achieved fill rate, by class and method (circle = chosen)")
    fig.text(
        0.5,
        0.005,
        "Each line runs through the four target fill rates (85% to 98%). The zero forecast "
        "holds no stock and fills 0% in every class, so it is not drawn.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def pooled_curve(study: Study, method: str) -> tuple[np.ndarray, np.ndarray]:
    """Pooled achieved fill rate and mean stock value per part at each target, all parts."""
    r = study.replays[method]
    cost = study.catalog.unit_cost
    fill = r.served.sum(axis=1) / r.demand.sum(axis=1)
    value = (r.avg_on_hand * cost[None, :]).mean(axis=1)
    return fill, value
