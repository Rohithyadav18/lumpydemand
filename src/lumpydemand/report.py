"""Markdown summary of one study: classes, accuracy, inventory outcome, trap, obsolescence."""

from __future__ import annotations

import numpy as np

from lumpydemand.forecasters import METHODS
from lumpydemand.frontier import FrontierRow, chosen_methods
from lumpydemand.study import CLASS_ORDER, Study


def table(header: list[str], rows: list[list[str]]) -> str:
    """Render a GitHub-flavoured Markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def class_counts(study: Study) -> str:
    labels = study.classification.label
    rows = []
    for cls in CLASS_ORDER:
        sel = labels == cls
        rows.append(
            [
                cls,
                str(int(sel.sum())),
                f"{np.nanmean(study.classification.adi[sel]):.2f}" if sel.any() else "-",
                f"{np.nanmean(study.classification.cv2[sel]):.2f}" if sel.any() else "-",
            ]
        )
    return table(["class", "parts", "mean ADI", "mean CV^2"], rows)


def method_table(study: Study, rows: list[FrontierRow]) -> str:
    """Per class and method: MASE, scaled bias, achieved fill rate and stock value at the target."""
    labels = study.classification.label
    by_key = {(r.cls, r.method): r for r in rows if r.target == study.report_target}
    out = []
    for cls in CLASS_ORDER:
        sel = labels == cls
        if not sel.any():
            continue
        for method in METHODS:
            m = study.metrics[method]
            r = by_key[(cls, method)]
            out.append(
                [
                    cls,
                    method + (" *" if r.chosen else ""),
                    f"{np.nanmean(m['mase'][sel]):.2f}",
                    f"{np.nanmean(m['scaled_bias'][sel]):+.1%}",
                    f"{r.fill_rate:.1%}",
                    f"${r.avg_stock_value:,.0f}",
                ]
            )
    header = [
        "class",
        "method",
        "MASE",
        "scaled bias",
        f"fill rate @ {study.report_target:.0%}",
        "avg stock value / part",
    ]
    return table(header, out)


def trap_table(study: Study) -> str:
    t = study.zero_trap()
    rows = [
        ["zero", f"{t.mean_mae_zero:.2f}", f"{t.fill_zero:.1%}", f"${t.stock_value_zero:,.0f}"],
        ["sba", f"{t.mean_mae_sba:.2f}", f"{t.fill_sba:.1%}", f"${t.stock_value_sba:,.0f}"],
    ]
    head = table(
        ["method", "mean MAE", f"fill rate @ {study.report_target:.0%}", "avg stock value / part"],
        rows,
    )
    return (
        f"On the {t.n_skus} parts with more than 60% empty weeks, the zero forecast has a lower "
        f"MAE than SBA for {t.zero_beats_sba_share:.0%} of them.\n\n" + head
    )


def last_demand_week(demand: np.ndarray) -> np.ndarray:
    """1-based week of the last demand per part (0 if none)."""
    nz = demand > 0
    return np.where(nz.any(axis=1), demand.shape[1] - np.argmax(nz[:, ::-1], axis=1), 0)


def obsolescence_summary(study: Study) -> tuple[str, str]:
    """Summary sentence block and the table of flagged parts with their flag weeks."""
    obs = study.obsolescence
    flagged = np.flatnonzero(obs.flagged)
    last = last_demand_week(study.demand)
    cat = study.catalog
    retiring = cat.retiring
    lines = [
        f"{len(flagged)} parts are flagged as of week {study.demand.shape[1]}: "
        f"{int(obs.flagged[retiring].sum())} of the {int(retiring.sum())} injected retiring "
        f"parts and {int(obs.flagged[~retiring].sum())} of the {int((~retiring).sum())} "
        "stationary parts."
    ]
    if len(flagged):
        lag = (obs.flag_week - last)[flagged]
        lines.append(
            f"Median time from last demand to flag: {np.median(lag):.0f} weeks "
            f"(range {lag.min()} to {lag.max()})."
        )
    rows = [
        [
            cat.sku[i],
            str(study.classification.label[i]),
            str(int(last[i])),
            str(int(obs.flag_week[i])),
            f"{obs.p_before_run[i]:.2f}",
            "yes" if retiring[i] else "no",
        ]
        for i in flagged[np.argsort(obs.flag_week[flagged], kind="stable")]
    ]
    header = ["part", "class", "last demand week", "flag week", "p before streak", "retiring"]
    return "\n\n".join(lines), table(header, rows)


def render_report(study: Study, rows: list[FrontierRow]) -> str:
    """The full Markdown report."""
    n, weeks = study.demand.shape
    chosen = chosen_methods(rows)
    summary, flagged_table = obsolescence_summary(study)
    parts = [
        "# lumpydemand report",
        f"{n} parts, {weeks} weeks of demand. Backtest targets are weeks "
        f"{study.window.first_week} to {study.window.last_week}; the inventory replay uses the "
        f"same held-out weeks. Smoothing: alpha {study.params.alpha}, "
        f"TSB beta {study.params.beta}.",
        "## Classes",
        class_counts(study),
        "## Methods judged by inventory",
        "Each forecast drives the same weekly order-up-to policy over the same held-out demand. "
        "`*` marks the method chosen for the class: non-dominated, reaching the target fill rate "
        "with the least stock (or, if none reaches it, the highest fill rate).",
        method_table(study, rows),
        "## The zero-forecast trap",
        "MAE is minimised by forecasting zero whenever more than half the weeks are zero, "
        "so it rewards the one method that never holds stock and never serves a customer.",
        trap_table(study),
        "## Chosen method per class",
        table(["class", "method"], [[c, chosen[c]] for c in CLASS_ORDER if c in chosen]),
        "## Obsolescence flags",
        summary,
        flagged_table,
    ]
    return "\n\n".join(parts) + "\n"
