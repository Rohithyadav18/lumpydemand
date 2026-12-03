import csv

import numpy as np
import pytest

from lumpydemand.forecasters import METHODS
from lumpydemand.frontier import (
    build_frontier,
    choose,
    chosen_methods,
    dominates,
    non_dominated,
    plot_frontier,
    pooled_curve,
    write_frontier_csv,
)
from lumpydemand.study import CLASS_ORDER, TARGETS


@pytest.fixture(scope="module")
def rows(study):
    return build_frontier(study)


def test_dominance_needs_a_weakly_better_point_that_is_strictly_better_somewhere():
    assert dominates((0.95, 100.0), (0.90, 120.0))
    assert dominates((0.95, 100.0), (0.95, 120.0))
    assert not dominates((0.95, 100.0), (0.95, 100.0))
    assert not dominates((0.99, 200.0), (0.95, 100.0))


def test_non_dominated_set_and_choice_hand_case():
    points = {"a": (0.90, 100.0), "b": (0.96, 150.0), "c": (0.95, 160.0), "d": (0.99, 400.0)}
    assert non_dominated(points) == {"a", "b", "d"}  # c is beaten by b
    assert choose(points, 0.95) == "b"  # reaches 0.95 with the least stock among a, b, d
    assert choose(points, 0.90) == "a"
    # A dominated method is never chosen even when it is nearest the target.
    assert choose({"x": (0.95, 90.0), "y": (0.95, 80.0)}, 0.95) == "y"


def test_choice_prefers_methods_at_or_above_target_and_falls_back_to_closest_below():
    # The cheaper method misses the target; the dearer one reaches it and is chosen.
    assert choose({"cheap": (0.936, 100.0), "ok": (0.964, 120.0)}, 0.95) == "ok"
    # Reaching the target exactly counts.
    assert choose({"cheap": (0.949, 100.0), "ok": (0.95, 120.0)}, 0.95) == "ok"
    # None reaches it: take the highest fill rate (closest below).
    assert choose({"a": (0.80, 50.0), "b": (0.90, 90.0), "c": (0.85, 70.0)}, 0.95) == "b"


def test_every_class_method_and_target_has_a_row(rows, study):
    assert len(rows) == len(CLASS_ORDER) * len(METHODS) * len(TARGETS)
    counts = {c: next(r.n_skus for r in rows if r.cls == c) for c in CLASS_ORDER}
    assert sum(counts.values()) == 600
    assert counts == {c: int((study.classification.label == c).sum()) for c in CLASS_ORDER}


def test_achieved_fill_rate_and_stock_never_fall_as_the_target_rises(rows, study):
    for method in METHODS:
        fill, value = pooled_curve(study, method)
        assert (np.diff(fill) >= -1e-12).all(), method
        assert (np.diff(value) >= -1e-9).all(), method
    for cls in CLASS_ORDER:
        for method in METHODS:
            pts = sorted(
                (r for r in rows if r.cls == cls and r.method == method), key=lambda r: r.target
            )
            assert all(
                b.fill_rate >= a.fill_rate - 1e-12 for a, b in zip(pts, pts[1:], strict=False)
            )
            assert all(
                b.avg_stock_value >= a.avg_stock_value - 1e-9
                for a, b in zip(pts, pts[1:], strict=False)
            )


def test_each_classs_chosen_method_is_non_dominated_and_reaches_the_target_cheaply(rows, study):
    chosen = chosen_methods(rows)
    assert set(chosen) == set(CLASS_ORDER)
    for cls, method in chosen.items():
        at_target = {
            r.method: (r.fill_rate, r.avg_stock_value)
            for r in rows
            if r.cls == cls and r.target == study.report_target
        }
        keep = non_dominated(at_target)
        assert method in keep
        assert method != "zero"
        reaching = [m for m in keep if at_target[m][0] >= study.report_target]
        if reaching:
            assert at_target[method][1] == min(at_target[m][1] for m in reaching)
        else:  # nobody reaches the target: the highest fill rate wins
            assert at_target[method][0] == max(at_target[m][0] for m in keep)
    # On the seeded data three classes reach 95%; erratic parts top out at about 94%.
    reached = [
        c
        for c, m in chosen.items()
        if next(
            r.fill_rate
            for r in rows
            if r.cls == c and r.method == m and r.target == study.report_target
        )
        >= study.report_target
    ]
    assert sorted(reached) == ["intermittent", "lumpy", "smooth"]


def test_zero_forecast_holds_nothing_and_serves_nothing(rows):
    zero_rows = [r for r in rows if r.method == "zero"]
    assert len(zero_rows) == 16
    assert all(r.fill_rate == 0.0 and r.avg_stock_value == 0.0 for r in zero_rows)


def test_tsb_holds_less_than_croston_on_sparse_classes_for_a_similar_fill_rate(rows, study):
    at = {(r.cls, r.method): r for r in rows if r.target == study.report_target}
    for cls in ("intermittent", "lumpy"):
        assert at[(cls, "tsb")].avg_stock_value < at[(cls, "croston")].avg_stock_value
        assert abs(at[(cls, "tsb")].fill_rate - at[(cls, "croston")].fill_rate) < 0.03


def test_frontier_csv_and_png_are_written(rows, tmp_path):
    write_frontier_csv(rows, tmp_path / "frontier.csv")
    plot_frontier(rows, tmp_path / "frontier.png", 0.95)
    with open(tmp_path / "frontier.csv", newline="") as fh:
        data = list(csv.DictReader(fh))
    assert len(data) == len(rows)
    assert sum(int(r["chosen"]) for r in data) == 4
    assert (tmp_path / "frontier.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
