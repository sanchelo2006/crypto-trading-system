"""
The search anchor must rank feasibility before the objective.

Regression (SOLUSDT 21.11): a 7-trade candidate scored -3.65 and displaced an
81-trade anchor at -49.38, because with almost no trades the return, drawdown
and gap penalties vanish. Two further iterations then mutated the empty spec.
"""
from optimization.optimizer_anchor import SearchAnchor
from optimization.optimizer_scoring import OptimizerScoring


def payload(label, score, has_sample=None):
    p = {"iteration": label, "selection_score": score}
    if has_sample is not None:
        p["has_sample"] = has_sample
    return p


def test_empty_sample_cannot_displace_measurable_anchor():
    a = SearchAnchor()
    assert a.offer(payload("1-local", -49.375, True)) is True
    assert a.offer(payload(2, -3.6498, False)) is False
    assert a.label == "1-local"
    assert a.score == -49.375


def test_measurable_candidate_displaces_empty_anchor():
    a = SearchAnchor()
    a.offer(payload(1, -3.65, False))
    assert a.offer(payload(2, -49.38, True)) is True
    assert a.label == 2


def test_within_same_tier_score_decides():
    a = SearchAnchor()
    a.offer(payload(1, -49.0, True))
    assert a.offer(payload(2, -21.0, True)) is True
    assert a.offer(payload(3, -30.0, True)) is False
    assert a.label == 2


def test_rollback_fires_on_sample_loss_even_when_score_rises():
    a = SearchAnchor()
    a.offer(payload("1-local", -49.375, True))
    assert a.should_rollback(-3.6498, current_has_sample=False) is True


def test_rollback_never_moves_away_from_the_feasible_side():
    a = SearchAnchor()
    a.offer(payload(1, -3.65, False))
    assert a.should_rollback(-49.38, current_has_sample=True) is False


def test_rollback_keeps_noise_tolerance_within_tier():
    a = SearchAnchor()
    a.offer(payload(1, -49.375, True))
    tol = a.drop_tolerance()
    assert a.should_rollback(-49.375 - tol / 2, True) is False
    assert a.should_rollback(-49.375 - tol * 2, True) is True


def test_verdict_blames_the_sample_not_the_score():
    a = SearchAnchor()
    a.offer(payload("1-local", -49.375, True))
    v = a.verdict(
        current_label=2, current_score=-3.6498,
        changes="1h trend alignment", rolled_back=True,
        current_has_sample=False,
    )
    assert v["improved"] is False
    assert v["delta_vs_anchor"] == 45.7252      # the score DID rise
    assert "DESTROYED THE SAMPLE" in v["instruction"]
    assert "LOWERED the score" not in v["instruction"]


def test_legacy_payloads_without_the_flag_compare_by_score():
    a = SearchAnchor()
    assert a.offer(payload(1, 10.0)) is True
    assert a.offer(payload(2, 12.0)) is True
    assert a.offer(payload(3, 11.0)) is False
    assert a.should_rollback(11.8) is False   # within the 0.5 tolerance
    assert a.should_rollback(11.0) is True    # beyond the tolerance


def test_has_sample_is_exactly_the_gates_condition():
    for n in (0, 5, 9, 10, 40):
        stats = {"total_trades": n, "expectancy_pct": 1.0, "profit_factor": 2.0}
        trades = [{"result_pct": 1.0}] * n
        reasons = OptimizerScoring.acceptance_reasons(stats, stats, trades, 10)
        flagged = any(r.startswith("test_trades") for r in reasons)
        assert OptimizerScoring.has_sample(stats, 10) is (not flagged)


def test_acceptable_implies_has_sample_so_best_needs_no_tier():
    stats = {"total_trades": 40, "expectancy_pct": 1.0, "profit_factor": 2.0}
    trades = [{"result_pct": 1.0}] * 40
    assert OptimizerScoring.acceptance_reasons(stats, stats, trades, 10) == []
    assert OptimizerScoring.has_sample(stats, 10) is True

def test_unknown_feasibility_falls_back_to_score_only():
    a = SearchAnchor()
    a.offer(payload("1-local", 15.9129, True))
    # caller did not declare feasibility -> pre-tier behaviour, score decides
    assert a.should_rollback(4.0822) is True
    v = a.verdict(current_label=2, current_score=4.0822,
                  changes="TP 8->6", rolled_back=True)
    assert v["improved"] is False
    assert "LOWERED the score" in v["instruction"]
    assert "DESTROYED THE SAMPLE" not in v["instruction"]