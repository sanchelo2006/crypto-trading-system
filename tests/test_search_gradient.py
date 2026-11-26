"""
Tests for the search gradient (part 4 of the monotone-search mechanism).

Contract:
  * delta_prev is the effect of one row's change; delta_anchor is the distance
    to the best candidate;
  * verdict classifies improved / worse / noise around a noise band;
  * the anchor / best candidate is NEVER put into failed_changes;
  * generic local-mutation text is replaced by the actual knob list;
  * successful_changes contains only new-best rows, never the baseline.
"""
import copy

import pytest

from optimization.optimizer_feedback import (
    build_search_gradient, change_lists, NOISE_BAND, MAX_CHANGE_LIST,
)
from optimization.backtest_optimizer import BacktestOptimizer


def spec(stop=3.0, take=6.0, hold=96):
    return {
        "short": {
            "entry": [
                {"type": "compare", "left": "drop_2_atr", "op": "<", "right": -2.0},
                {"type": "volume", "op": ">", "ref": "avg_volume_96", "mult": 2.0},
            ],
            "stop_loss_atr_mult": stop,
            "take_profit_atr_mult": take,
            "management": {"max_hold_candles": hold},
        }
    }


def row(label, score, spec_=None, changes="changed something", acceptable=False):
    return {
        "iteration": label,
        "selection_score": score,
        "spec": spec_ if spec_ is not None else spec(),
        "changes_summary": changes,
        "acceptable": acceptable,
        "test_expectancy_pct": 0.0,
        "test_profit_factor": 1.0,
        "test_trades": 50,
    }


# --------------------------- deltas & verdicts --------------------------- #
def test_first_row_is_baseline_with_zero_delta():
    g = build_search_gradient([row(1, 10.0)])
    assert g[0]["is_baseline"] is True
    assert g[0]["delta_prev"] == 0.0
    assert g[0]["verdict"] == "noise"
    assert g[0]["record"] is True


def test_delta_prev_and_verdicts():
    g = build_search_gradient([
        row(1, 10.0), row(2, 12.0), row(3, 4.0), row(4, 3.9),
    ])
    assert g[1]["delta_prev"] == pytest.approx(2.0)
    assert g[1]["verdict"] == "improved"
    assert g[2]["delta_prev"] == pytest.approx(-8.0)
    assert g[2]["verdict"] == "worse"
    assert g[3]["verdict"] == "noise"


def test_delta_anchor_uses_given_anchor():
    g = build_search_gradient(
        [row(1, 10.0), row("1-local", 15.0), row(2, 4.0)],
        anchor_label="1-local", anchor_score=15.0,
    )
    assert g[-1]["delta_anchor"] == pytest.approx(-11.0)
    assert g[1]["delta_anchor"] == pytest.approx(0.0)


def test_anchor_score_defaults_to_best():
    g = build_search_gradient([row(1, 5.0), row(2, 9.0), row(3, 1.0)])
    assert g[-1]["delta_anchor"] == pytest.approx(-8.0)


def test_record_marks_new_best_only():
    g = build_search_gradient([
        row(1, 10.0), row(2, 12.0), row(3, 11.0), row(4, 13.0),
    ])
    assert [r["record"] for r in g] == [True, True, False, True]


# --------------------------- the key regression --------------------------- #
def test_best_candidate_is_never_banned():
    """
    SOLUSDT 2026-11-20: nothing was acceptable, so the old rejected_changes
    banned [1-local] - the only change that produced a positive TEST expectancy.
    """
    history = [
        row(1, 11.8593, changes="original spec"),
        row("1-local", 15.9129, changes="Local mutation of numeric parameters."),
        row(2, 4.0822), row(3, -7.6844), row(4, -13.0801), row(5, -5.8006),
    ]
    g = build_search_gradient(history, anchor_label="1-local", anchor_score=15.9129)
    ok, bad = change_lists(g, anchor_label="1-local")

    assert any("1-local" in s for s in ok)
    assert not any("1-local" in s for s in bad)
    assert any("[2]" in s for s in bad)
    assert any("[3]" in s for s in bad)


def test_baseline_is_not_reported_as_success():
    g = build_search_gradient([row(1, 10.0, changes="original spec")])
    ok, bad = change_lists(g)
    assert ok == []
    assert bad == []


def test_lists_are_capped_and_newest_first():
    history = [row(1, 100.0)] + [row(i, 100.0 - i * 10) for i in range(2, 9)]
    g = build_search_gradient(history, limit=20)
    ok, bad = change_lists(g)
    assert len(bad) == MAX_CHANGE_LIST
    assert bad[0].startswith("[8]")


# --------------------------- knobs & generic text --------------------------- #
def test_generic_local_text_is_replaced_by_knobs():
    history = [
        row(1, 10.0, spec_=spec(stop=3.0)),
        row("1-local", 12.0, spec_=spec(stop=3.4),
            changes="Local mutation of numeric parameters."),
    ]
    g = build_search_gradient(history)
    assert g[1]["changes"].startswith("local:")
    assert "short.stop_loss" in g[1]["changes"]
    assert g[1]["knobs_count"] == 1


def test_knobs_counted_from_spec_diff():
    history = [
        row(1, 10.0, spec_=spec()),
        row(2, 8.0, spec_=spec(stop=3.5, take=7.0, hold=64)),
    ]
    g = build_search_gradient(history)
    assert g[1]["knobs_count"] == 3


def test_missing_spec_does_not_crash():
    history = [row(1, 10.0), {"iteration": 2, "selection_score": 5.0}]
    g = build_search_gradient(history)
    assert g[1]["knobs_count"] == 0
    assert g[1]["verdict"] == "worse"


def test_empty_history():
    g = build_search_gradient([])
    assert g == []
    assert change_lists(g) == ([], [])


def test_noise_band_is_sane():
    assert 0.1 <= NOISE_BAND <= 2.0


# --------------------------- optimizer exposure --------------------------- #
def _summary(opt, history, **kw):
    return opt._build_optimization_summary(
        train_stats={}, test_stats={}, train_trades=[], test_trades=[],
        iteration=1, rejected_count=0, history=history, fold_results=[],
        robust_min_profitable_windows_ratio=0.67,
        robust_min_positive_expectancy_windows_ratio=0.67,
        robust_min_pf_pass_windows_ratio=0.67,
        robust_min_median_window_return_pct=0.0,
        robust_max_worst_window_return_pct=-5.0,
        robust_min_stability_score=0.5,
        **kw
    )


def test_summary_exposes_gradient_and_both_lists():
    opt = BacktestOptimizer(engine=None, ai_client=None, memory=None)
    history = [row(1, 10.0), row("1-local", 15.0), row(2, 4.0)]
    s = _summary(opt, history, anchor_label="1-local", anchor_score=15.0)

    assert len(s["search_gradient"]) == 3
    assert any("1-local" in x for x in s["successful_changes"])
    assert not any("1-local" in x for x in s["rejected_changes"])
    assert any("[2]" in x for x in s["rejected_changes"])


def test_summary_works_without_anchor_args():
    opt = BacktestOptimizer(engine=None, ai_client=None, memory=None)
    s = _summary(opt, [row(1, 10.0)])
    assert s["search_gradient"][0]["delta_anchor"] == 0.0
    assert s["rejected_changes"] == []