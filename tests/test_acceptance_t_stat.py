"""
Tests for the statistical-significance acceptance gate.

Contract:
  * t_stat = mean / (sample_std / sqrt(n)), computed from the trade list;
  * degenerate samples return safe finite values (JSON must stay valid);
  * the gate rejects a positive but insignificant expectancy;
  * the same edge on 4x trades passes (t scales with sqrt(n));
  * rejection is never silent: reasons are explicit;
  * min_t_stat=0 restores the previous behaviour.
"""
import math

import pytest

from optimization.optimizer_scoring import OptimizerScoring, MIN_ACCEPT_T_STAT
from optimization.backtest_optimizer import BacktestOptimizer


def make_trades(n_wins, win_pct, n_losses, loss_pct):
    return (
        [{"result_pct": float(win_pct), "direction": "short"}] * n_wins
        + [{"result_pct": -abs(float(loss_pct)), "direction": "short"}] * n_losses
    )


def stats_from(trades):
    n = len(trades)
    wins = [t["result_pct"] for t in trades if t["result_pct"] > 0]
    losses = [t["result_pct"] for t in trades if t["result_pct"] <= 0]
    gp, gl = sum(wins), abs(sum(losses))
    total = gp - gl
    return {
        "total_trades": n,
        "win_rate": round(100 * len(wins) / n, 1) if n else 0.0,
        "expectancy_pct": round(total / n, 4) if n else 0.0,
        "avg_trade_pct": round(total / n, 4) if n else 0.0,
        "profit_factor": round(gp / gl, 2) if gl else 999.0,
        "return_pct": round(total / 2, 2),
        "max_drawdown_pct": 5.0,
        "avg_win_pct": round(gp / len(wins), 4) if wins else 0.0,
        "avg_loss_pct": round(gl / len(losses), 4) if losses else 0.0,
        "long_trades": 0,
        "short_trades": n,
    }


GOOD_TRAIN = stats_from(make_trades(200, 1.0, 100, 1.0))   # exp +0.333, PF 2.0


def flags(test_trades, min_t_stat=MIN_ACCEPT_T_STAT):
    return OptimizerScoring.score_and_flags(
        GOOD_TRAIN, stats_from(test_trades), test_trades, 10,
        OptimizerScoring.profit_concentration, min_t_stat=min_t_stat,
    )


# --------------------------- formula --------------------------- #
def test_t_stat_matches_manual_formula():
    trades = make_trades(30, 2.0, 20, 1.0)
    vals = [t["result_pct"] for t in trades]
    n = len(vals)
    mean = sum(vals) / n
    std = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1))
    expected = mean / (std / math.sqrt(n))
    assert OptimizerScoring.expectancy_t_stat(trades) == pytest.approx(expected, abs=1e-3)


def test_t_stat_scales_with_sqrt_n():
    small = make_trades(46, 0.5217, 17, 0.9553)
    big = make_trades(184, 0.5217, 68, 0.9553)
    t_small = OptimizerScoring.expectancy_t_stat(small)
    t_big = OptimizerScoring.expectancy_t_stat(big)
    assert t_big == pytest.approx(t_small * 2, rel=0.02)


def test_t_stat_zero_mean_is_near_zero():
    trades = make_trades(50, 1.0, 50, 1.0)
    assert abs(OptimizerScoring.expectancy_t_stat(trades)) < 1e-6


# --------------------------- degenerate samples --------------------------- #
def test_empty_and_single_trade_return_zero():
    assert OptimizerScoring.expectancy_t_stat([]) == 0.0
    assert OptimizerScoring.expectancy_t_stat([{"result_pct": 5.0}]) == 0.0


def test_identical_wins_return_finite_sentinel():
    t = OptimizerScoring.expectancy_t_stat([{"result_pct": 1.0}] * 20)
    assert t == 999.0
    assert math.isfinite(t)          # JSON must stay valid


def test_identical_losses_return_zero():
    assert OptimizerScoring.expectancy_t_stat([{"result_pct": -1.0}] * 20) == 0.0


def test_invalid_and_nan_values_are_skipped():
    trades = [
        {"result_pct": 2.0}, {"result_pct": -1.0},
        {"result_pct": float("nan")}, {"result_pct": "bad"},
        {}, None,
    ]
    clean = [{"result_pct": 2.0}, {"result_pct": -1.0}]
    assert OptimizerScoring.expectancy_t_stat(trades) == \
        OptimizerScoring.expectancy_t_stat(clean)


# --------------------------- the real regression --------------------------- #
def test_report_candidate_is_now_rejected():
    """
    SOLUSDT 2026-11-19 iteration 5-local: 63 TEST trades, WR 73%,
    avg_win +0.5217%, avg_loss -0.9553%, expectancy +0.1232%.
    It passed the old gate and then lost -12.73% on holdout.
    t ~= 1.48 -> must now be rejected.
    """
    trades = make_trades(46, 0.5217, 17, 0.9553)
    st = stats_from(trades)
    assert st["total_trades"] == 63
    assert st["expectancy_pct"] > 0
    assert st["profit_factor"] > 1.0

    t = OptimizerScoring.expectancy_t_stat(trades)
    assert 1.4 < t < 1.6

    _, acceptable, _, _ = flags(trades)
    assert acceptable is False


def test_same_edge_on_four_times_trades_passes():
    trades = make_trades(184, 0.5217, 68, 0.9553)   # 252 trades
    assert OptimizerScoring.expectancy_t_stat(trades) > 2.0
    _, acceptable, _, _ = flags(trades)
    assert acceptable is True


def test_double_edge_on_same_count_passes():
    trades = make_trades(46, 1.0434, 17, 0.9553)
    assert OptimizerScoring.expectancy_t_stat(trades) > 2.0
    _, acceptable, _, _ = flags(trades)
    assert acceptable is True


# --------------------------- explainability --------------------------- #
def test_rejection_reason_names_the_t_stat():
    trades = make_trades(46, 0.5217, 17, 0.9553)
    reasons = OptimizerScoring.acceptance_reasons(
        GOOD_TRAIN, stats_from(trades), trades, 10
    )
    assert len(reasons) == 1
    assert "t_stat" in reasons[0]


def test_no_reasons_when_acceptable():
    trades = make_trades(184, 0.5217, 68, 0.9553)
    assert OptimizerScoring.acceptance_reasons(
        GOOD_TRAIN, stats_from(trades), trades, 10
    ) == []


def test_reasons_and_flag_always_agree():
    for trades in (
        make_trades(46, 0.5217, 17, 0.9553),
        make_trades(184, 0.5217, 68, 0.9553),
        make_trades(5, 3.0, 2, 1.0),
        make_trades(20, 0.1, 80, 1.0),
    ):
        _, acceptable, _, _ = flags(trades)
        reasons = OptimizerScoring.acceptance_reasons(
            GOOD_TRAIN, stats_from(trades), trades, 10
        )
        assert acceptable == (not reasons)


def test_gate_can_be_disabled():
    trades = make_trades(46, 0.5217, 17, 0.9553)
    _, acceptable, _, _ = flags(trades, min_t_stat=0.0)
    assert acceptable is True


def test_threshold_value_is_sane():
    assert 1.5 <= MIN_ACCEPT_T_STAT <= 3.0


# --------------------------- optimizer exposure --------------------------- #
def test_score_breakdown_exposes_t_stat_and_reasons():
    opt = BacktestOptimizer(engine=None, ai_client=None, memory=None)
    trades = make_trades(46, 0.5217, 17, 0.9553)
    bd = opt._build_score_breakdown(
        train_stats=GOOD_TRAIN, test_stats=stats_from(trades),
        train_trades=[], test_trades=trades,
        raw_selection_score=1.0, window_penalty=0.0,
        final_selection_score=1.0, acceptable=False,
        window_robustness={},
    )
    assert 1.4 < bd["test_expectancy_t_stat"] < 1.6
    assert any("t_stat" in r for r in bd["rejection_reasons"])

def test_genuine_zero_result_is_kept():
    """
    An explicit 0.0% is a real breakeven trade and MUST stay in the sample.
    This pins the exact difference between a present zero and a missing key.
    """
    trades = [{"result_pct": 2.0}, {"result_pct": -1.0}, {"result_pct": 0.0}]
    assert OptimizerScoring.expectancy_t_stat(trades) == pytest.approx(0.378, abs=1e-3)


def test_malformed_entries_are_dropped_not_zero_filled():
    """
    Malformed records must not enter the sample at all: zero-filling changes
    n and sigma and moves t in an unpredictable direction. The statistic must
    be identical to the clean sample.
    """
    real = make_trades(46, 0.5217, 17, 0.9553)
    padded = real + [{} for _ in range(200)] + [None] * 50 + [{"result_pct": None}] * 10
    assert OptimizerScoring.expectancy_t_stat(padded) == \
        OptimizerScoring.expectancy_t_stat(real)