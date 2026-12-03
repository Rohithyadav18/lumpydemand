"""Command-line interface: generate, classify, backtest, frontier, recommend, report."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import numpy as np
import typer

from lumpydemand.dataio import read_dataset, write_dataset
from lumpydemand.forecasters import METHODS, ForecastParams
from lumpydemand.frontier import build_frontier, chosen_methods, plot_frontier, write_frontier_csv
from lumpydemand.generate import N_WEEKS, generate
from lumpydemand.recommend import recommend, write_recommendations
from lumpydemand.report import class_counts, render_report
from lumpydemand.study import CLASS_ORDER, Study

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Spare-parts demand forecasting judged by the inventory each method produces.",
)

DataOpt = Annotated[Path, typer.Option("--data", help="Directory with demand.csv and skus.csv.")]
OutOpt = Annotated[Path, typer.Option("--out", help="Directory for result files.")]
AlphaOpt = Annotated[float, typer.Option(help="Smoothing constant for level, size and interval.")]
BetaOpt = Annotated[float, typer.Option(help="TSB occurrence-probability smoothing constant.")]


def _study(data: Path, alpha: float, beta: float) -> Study:
    demand, catalog = read_dataset(data)
    return Study(demand, catalog, ForecastParams(alpha=alpha, beta=beta))


@app.command("generate")
def generate_cmd(
    seed: Annotated[int, typer.Option(help="Random seed.")] = 7,
    out: Annotated[Path, typer.Option("--out", help="Output directory.")] = Path("data"),
    skus: Annotated[int, typer.Option(help="Number of part numbers.")] = 600,
) -> None:
    """Write a seeded synthetic dataset: demand.csv and skus.csv (with the true parameters)."""
    demand, catalog = generate(seed=seed, n_skus=skus)
    write_dataset(out, demand, catalog)
    retiring = int(catalog.retiring.sum())
    typer.echo(
        f"wrote {skus} parts x {N_WEEKS} weeks to {out}/ ({retiring} retiring parts stop at "
        "week 120)"
    )


@app.command("classify")
def classify_cmd(
    data: DataOpt = Path("data"),
    out: OutOpt = Path("out"),
) -> None:
    """Classify every part as smooth, erratic, intermittent or lumpy (ADI and CV^2)."""
    demand, catalog = read_dataset(data)
    study = Study(demand, catalog)
    cl = study.classification
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "classes.csv", "w") as fh:
        fh.write("sku,adi,cv2,class\n")
        for sku, adi, cv2, label in zip(catalog.sku, cl.adi, cl.cv2, cl.label, strict=True):
            fh.write(f"{sku},{adi:.3f},{cv2:.3f},{label}\n")
    typer.echo(class_counts(study))
    stationary = ~catalog.retiring
    agree = (cl.label[stationary] == np.array(catalog.true_class)[stationary]).mean()
    typer.echo(f"\nmatches the generator's class for {agree:.1%} of stationary parts")
    typer.echo(f"wrote {out / 'classes.csv'}")


@app.command("backtest")
def backtest_cmd(
    data: DataOpt = Path("data"),
    out: OutOpt = Path("out"),
    alpha: AlphaOpt = 0.2,
    beta: BetaOpt = 0.1,
) -> None:
    """Rolling-origin backtest over weeks 53-156: MAE, MASE, RMSSE, scaled bias, PIS."""
    study = _study(data, alpha, beta)
    labels = study.classification.label
    out.mkdir(parents=True, exist_ok=True)
    cols = ("mae", "mase", "rmsse", "scaled_bias", "pis")
    with open(out / "backtest.csv", "w") as fh:
        fh.write("sku,class,method," + ",".join(cols) + "\n")
        for method in METHODS:
            m = study.metrics[method]
            for i, sku in enumerate(study.catalog.sku):
                vals = ",".join(f"{m[c][i]:.4f}" for c in cols)
                fh.write(f"{sku},{labels[i]},{method},{vals}\n")
    typer.echo(f"{'class':<13}{'method':<9}" + "".join(f"{c:>13}" for c in cols))
    for cls in CLASS_ORDER:
        sel = labels == cls
        for method in METHODS:
            m = study.metrics[method]
            vals = "".join(f"{np.nanmean(m[c][sel]):>13.3f}" for c in cols)
            typer.echo(f"{cls:<13}{method:<9}{vals}")
    typer.echo(f"\nwrote {out / 'backtest.csv'}")


@app.command("frontier")
def frontier_cmd(
    data: DataOpt = Path("data"),
    out: OutOpt = Path("out"),
    alpha: AlphaOpt = 0.2,
    beta: BetaOpt = 0.1,
) -> None:
    """Replay inventory at four target fill rates; write the frontier CSV and PNG."""
    study = _study(data, alpha, beta)
    rows = build_frontier(study)
    out.mkdir(parents=True, exist_ok=True)
    write_frontier_csv(rows, out / "frontier.csv")
    plot_frontier(rows, out / "frontier.png", study.report_target)
    for cls, method in chosen_methods(rows).items():
        typer.echo(f"{cls:<13} -> {method}")
    typer.echo(f"wrote {out / 'frontier.csv'} and {out / 'frontier.png'}")


@app.command("recommend")
def recommend_cmd(
    data: DataOpt = Path("data"),
    out: OutOpt = Path("out"),
    alpha: AlphaOpt = 0.2,
    beta: BetaOpt = 0.1,
) -> None:
    """Per-part class, method, order-up-to level, expected fill rate and obsolescence flag."""
    study = _study(data, alpha, beta)
    methods = chosen_methods(build_frontier(study))
    recs = recommend(study, methods)
    out.mkdir(parents=True, exist_ok=True)
    write_recommendations(recs, out / "recommendations.csv")
    flagged = sum(r.obsolete for r in recs)
    typer.echo(
        f"{len(recs)} parts, {flagged} flagged obsolete; wrote {out / 'recommendations.csv'}"
    )


@app.command("report")
def report_cmd(
    data: DataOpt = Path("data"),
    out: OutOpt = Path("out"),
    alpha: AlphaOpt = 0.2,
    beta: BetaOpt = 0.1,
) -> None:
    """Write the Markdown summary report."""
    study = _study(data, alpha, beta)
    text = render_report(study, build_frontier(study))
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(text)
    typer.echo(text)
    typer.echo(f"wrote {out / 'report.md'}")
