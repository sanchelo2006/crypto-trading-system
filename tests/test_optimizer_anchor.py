"""
Tests for the elite hill-climbing anchor.

Contract:
  * the anchor is the best BY SCORE, regardless of acceptance;
  * a small drop is tolerated, a real degradation triggers rollback;
  * the anchor score never decreases;
  * the verdict tells the model whether its last change helped or hurt.
"""
import pytest

from optimization.optimizer_anchor import (
    SearchAnchor, ANCHOR_MIN_ABS_DROP, ANCHOR_REL_DROP,
)


def payload(label, score, acceptable=False):
    return {
        "iteration": label,
        "selection_score": score,
        "acceptable": acceptable,
        "spec": {"short": {"stop_loss_atr_mult": 2.0}},
        "rules": f"rules {label}",
        "aggregated_train_stats": {"total_trades": 100},
        "aggregated_test_stats": {"total_trades": 50},
        "train_trades": [], "test_trades": [], "fold_results": [],
    }


def test_first_offer_becomes_anchor():
    a = SearchAnchor()
    assert a.payload is None
    assert a.offer(payload(1, 10.0)) is True
    assert a.label == 1
    assert a.score == 10.0


def test_anchor_ignores_acceptance():
    """The regression that caused downhill drift: best required acceptable."""
    a = SearchAnchor()
    a.offer(payload("1-local", 15.91, acceptable=False))
    assert a.label == "1-local"
    assert a.score == 15.91


def test_anchor_never_decreases():
    a = SearchAnchor()
    for label, score in [(1, 11.86), ("1-local", 15.91), (2, 4.08), (3, -7.68), (4, -13.08)]:
        a.offer(payload(label, score))
    assert a.label == "1-local"
    assert a.score == 15.91


def test_real_report_sequence_rolls_back_every_worse_iteration():
    """Reproduces SOLUSDT 2026-11-20: 3 worse than 2, 4 worse than 3."""
    a = SearchAnchor()
    a.offer(payload(1, 11.8593))
    a.offer(payload("1-local", 15.9129))
    for label, score in [(2, 4.0822), (3, -7.6844), (4, -13.0801), (5, -5.8006)]:
        assert a.should_rollback(score) is True
        a.offer(payload(label, score))
        assert a.label == "1-local"


def test_small_drop_is_tolerated():
    a = SearchAnchor()
    a.offer(payload(1, 20.0))
    assert a.should_rollback(19.9) is False   # within 0.5 tolerance
    assert a.should_rollback(19.0) is True


def test_relative_tolerance_for_large_scores():
    a = SearchAnchor()
    a.offer(payload(1, 100.0))
    assert a.drop_tolerance() == pytest.approx(100.0 * ANCHOR_REL_DROP)
    assert a.should_rollback(97.5) is True
    assert a.should_rollback(98.5) is False


def test_no_anchor_means_no_rollback():
    a = SearchAnchor()
    assert a.should_rollback(-999.0) is False


def test_verdict_reports_degradation_and_rollback():
    a = SearchAnchor()
    a.offer(payload("1-local", 15.9129))
    v = a.verdict(current_label=2, current_score=4.0822,
                  changes="TP 8->6, BE null->0.4", rolled_back=True)
    assert v["improved"] is False
    assert v["rolled_back"] is True
    assert v["anchor_iteration"] == "1-local"
    assert v["delta_vs_anchor"] == pytest.approx(-11.8307, abs=1e-3)
    assert "ROLLED BACK" in v["instruction"]
    assert "Do NOT repeat" in v["instruction"]
    assert "TP 8->6" in v["instruction"]


def test_verdict_reports_improvement():
    a = SearchAnchor()
    a.offer(payload(1, 10.0))
    v = a.verdict(current_label=2, current_score=12.0,
                  changes="added adx gate", rolled_back=False)
    assert v["improved"] is True
    assert "IMPROVED" in v["instruction"]
    assert "continue in that direction" in v["instruction"]


def test_verdict_reports_noise():
    a = SearchAnchor()
    a.offer(payload(1, 10.0))
    v = a.verdict(current_label=2, current_score=9.9, changes="rsi +1")
    assert v["improved"] is False
    assert "no real effect" in v["instruction"]


def test_offers_log_keeps_gradient():
    a = SearchAnchor()
    a.offer(payload(1, 10.0))
    a.offer(payload(2, 12.0))
    a.offer(payload(3, 5.0))
    assert [o["became_anchor"] for o in a.offers] == [True, True, False]
    assert a.offers[2]["delta_vs_anchor"] == pytest.approx(-7.0)


def test_thresholds_are_sane():
    assert 0.1 <= ANCHOR_MIN_ABS_DROP <= 2.0
    assert 0.0 <= ANCHOR_REL_DROP <= 0.10