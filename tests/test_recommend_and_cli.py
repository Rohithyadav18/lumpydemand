import csv

import numpy as np
import pytest
from typer.testing import CliRunner

from lumpydemand.cli import app
from lumpydemand.frontier import build_frontier, chosen_methods
from lumpydemand.obsolescence import monitor
from lumpydemand.recommend import recommend, write_recommendations
from lumpydemand.report import last_demand_week, render_report

runner = CliRunner()


@pytest.fixture(scope="module")
def recs(study):
    return recommend(study, chosen_methods(build_frontier(study)))


def test_recommendations_cover_every_part_with_the_class_method(recs, study):
    assert [r.sku for r in recs] == study.catalog.sku
    methods = chosen_methods(build_frontier(study))
    assert all(r.method == methods[r.cls] for r in recs)
    assert all(r.order_up_to >= 0 for r in recs)
    assert all(0.0 <= r.model_implied_fill_rate <= 1.0 for r in recs)
    assert sum(r.order_up_to > 0 for r in recs) > 500  # nearly every live part gets stock


def test_flagged_parts_are_told_to_stop_reordering(recs, study):
    flagged = [r for r in recs if r.obsolete]
    assert len(flagged) >= 27
    assert all(r.order_up_to == 0 and r.model_implied_fill_rate == 0.0 for r in flagged)
    # The stop is a decision of the monitor, not a side effect of a zero forecast: the chosen
    # method would still have recommended stock for most of these parts.
    raw, _ = study.final_levels("tsb", study.report_target)
    idx = [i for i, r in enumerate(recs) if r.obsolete]
    assert (raw[idx] > 0).mean() > 0.9
    live = [r for r in recs if not r.obsolete]
    assert sum(r.order_up_to > 0 for r in live) > 0.95 * len(live)


def test_recommendation_flags_match_the_monitor_and_carry_the_flag_week(recs, study):
    res = monitor(study.demand)
    assert [r.obsolete for r in recs] == res.flagged.tolist()
    assert [r.flag_week for r in recs] == res.flag_week.tolist()
    assert sum(r.obsolete for r in recs) >= 27


def test_order_up_to_covers_demand_over_the_lead_time_for_live_smooth_parts(recs, study):
    live = [i for i, r in enumerate(recs) if r.cls == "smooth" and not study.catalog.retiring[i]]
    assert len(live) == 120
    for i in live:
        recent = study.demand[i, -26:].mean()
        horizon = study.catalog.lead_time[i] + 1
        assert recs[i].order_up_to >= 0.9 * recent * horizon


def test_last_demand_week_helper():
    y = np.array([[0, 2, 0, 0], [0, 0, 0, 0], [5, 0, 0, 1]])
    assert last_demand_week(y).tolist() == [2, 0, 4]


def test_report_contains_every_section_and_the_trap_numbers(study):
    text = render_report(study, build_frontier(study))
    for heading in (
        "## Classes",
        "## Methods judged by inventory",
        "## The zero-forecast trap",
        "## Chosen method per class",
        "## Obsolescence flags",
    ):
        assert heading in text
    assert "| zero | 3." in text and "| 0.0% | $0 |" in text
    chosen = chosen_methods(build_frontier(study))
    for cls, method in chosen.items():
        assert f"| {cls} | {method} * |" in text
    assert "injected retiring" in text


def test_cli_runs_end_to_end_on_a_small_dataset(tmp_path):
    data, out = tmp_path / "data", tmp_path / "out"
    r = runner.invoke(app, ["generate", "--seed", "3", "--skus", "60", "--out", str(data)])
    assert r.exit_code == 0, r.output
    assert (data / "demand.csv").exists() and (data / "skus.csv").exists()
    for cmd in ("classify", "backtest", "frontier", "recommend", "report"):
        r = runner.invoke(app, [cmd, "--data", str(data), "--out", str(out)])
        assert r.exit_code == 0, (cmd, r.output)
    for name in (
        "classes.csv",
        "backtest.csv",
        "frontier.csv",
        "frontier.png",
        "recommendations.csv",
        "report.md",
    ):
        assert (out / name).exists(), name
    with open(out / "recommendations.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 60
    assert list(rows[0]) == [
        "sku",
        "class",
        "method",
        "order_up_to",
        "model_implied_fill_rate",
        "obsolete",
        "obsolete_flag_week",
    ]
    with open(out / "backtest.csv", newline="") as fh:
        assert len(list(csv.DictReader(fh))) == 60 * 6


def test_cli_rejects_a_smoothing_constant_outside_zero_one(tmp_path):
    data = tmp_path / "data"
    runner.invoke(app, ["generate", "--skus", "30", "--out", str(data)])
    r = runner.invoke(
        app, ["backtest", "--data", str(data), "--out", str(tmp_path), "--alpha", "1.5"]
    )
    assert r.exit_code != 0


def test_write_recommendations_blank_flag_week_for_clean_parts(recs, tmp_path):
    write_recommendations(recs, tmp_path / "r.csv")
    with open(tmp_path / "r.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    clean = [r for r in rows if r["obsolete"] == "0"]
    assert clean and all(r["obsolete_flag_week"] == "" for r in clean)
    assert all(r["obsolete_flag_week"] != "" for r in rows if r["obsolete"] == "1")
