"""
The ranking score must measure what the acceptance gate measures.

Regression: a hand-tuned trade-count bonus (thresholds 20/40, cap 80) gave a
LOSING 84-trade baseline +20 points and a robust 23-trade candidate -4.5,
so the search anchor kept the losing spec. Real numbers from SOLUSDT run 1.
"""
import math

import pytest

from optimization.optimizer_scoring import (
    OptimizerScoring,
    T_STAT_SCORE_CAP,
    T_STAT_SCORE_WEIGHT,
)


def _trades(n: int, mean: float, dev: float):
    """Alternating mean +/- dev. For even n the mean is exact and
    sigma(ddof=1) = dev * sqrt(n / (n - 1)), so t = mean * sqrt(n-1) / dev."""
    return [
        {"result_pct": mean + (dev if i % 2 == 0 else -dev), "direction": "short"}
        for i in range(n)
    ]


def _stats(n, exp, pf, ret, dd):
    return {
        "total_trades": n,
        "expectancy_pct": exp,
        "profit_factor": pf,
        "return_pct": ret,
        "max_drawdown_pct": dd,
    }


def _score(train, test, trades, min_trades=10):
    return OptimizerScoring.compute_raw_selection_score_v2(
        train_stats=train,
        test_stats=test,
        test_trades=trades,
        profit_concentration_func=OptimizerScoring.profit_concentration,
        min_test_trades=min_trades,
    )


# --- real candidates from run 1 -------------------------------------------

BASE_TRAIN = _stats(157, 0.1304, 1.09, 13.15, 31.09)
BASE_TEST = _stats(84, -0.0071, 0.99, -4.30, 17.62)
BASE_TRADES = _trades(84, -0.0071, 2.13)

GOOD_TRAIN = _stats(34, 0.2735, 1.22, 8.12, 12.99)
GOOD_TEST = _stats(24, 0.81, 1.80, 19.27, 6.79)
GOOD_TRADES = _trades(24, 0.81, 2.98)


def test_significance_outranks_frequency():
    good = _score(GOOD_TRAIN, GOOD_TEST, GOOD_TRADES)
    base = _score(BASE_TRAIN, BASE_TEST, BASE_TRADES)
    assert good - base > 10.0, (
        f"robust +0.81% candidate ({good}) must outrank the losing "
        f"84-trade baseline ({base})"
    )


def test_baseline_t_is_negative_and_good_t_is_above_one():
    assert OptimizerScoring.expectancy_t_stat(BASE_TRADES) < 0.0
    assert OptimizerScoring.expectancy_t_stat(GOOD_TRADES) > 1.2


# --- the gate's own sample threshold --------------------------------------

def test_no_significance_credit_below_min_trades():
    trades = _trades(24, 0.81, 2.98)
    below = _score(GOOD_TRAIN, _stats(9, 0.81, 1.80, 19.27, 6.79), trades)
    at = _score(GOOD_TRAIN, _stats(10, 0.81, 1.80, 19.27, 6.79), trades)
    t = OptimizerScoring.expectancy_t_stat(trades)
    assert at - below == pytest.approx(
        T_STAT_SCORE_WEIGHT * min(t, T_STAT_SCORE_CAP), abs=1e-6
    )


def test_tiny_sample_cannot_outrank_a_real_candidate():
    tiny = _score(GOOD_TRAIN, _stats(9, 5.0, 2.5, 45.0, 1.0), _trades(8, 5.0, 0.2))
    real = _score(GOOD_TRAIN, GOOD_TEST, GOOD_TRADES)
    assert tiny < real


# --- the 999.0 zero-variance path must be capped --------------------------

def test_zero_variance_sample_is_capped():
    same = _stats(24, 0.81, 1.80, 19.27, 6.79)
    degenerate = [{"result_pct": 1.0, "direction": "short"} for _ in range(24)]
    assert OptimizerScoring.expectancy_t_stat(degenerate) == 999.0
    high_t = _trades(24, 1.0, 0.05)          # t well above the cap
    assert OptimizerScoring.expectancy_t_stat(high_t) > T_STAT_SCORE_CAP
    assert _score(GOOD_TRAIN, same, degenerate) == _score(GOOD_TRAIN, same, high_t)


# --- direction and smoothness --------------------------------------------

def test_positive_edge_scores_above_negative_edge():
    pos = _score(GOOD_TRAIN, _stats(24, 0.5, 1.3, 12.0, 5.0), _trades(24, 0.5, 2.0))
    neg = _score(GOOD_TRAIN, _stats(24, -0.5, 0.8, -12.0, 5.0), _trades(24, -0.5, 2.0))
    assert pos > neg


def test_no_flat_penalty_jump_at_the_old_threshold_20():
    a = _score(GOOD_TRAIN, _stats(18, 0.5, 1.3, 9.0, 5.0), _trades(18, 0.5, 2.0))
    b = _score(GOOD_TRAIN, _stats(20, 0.5, 1.3, 10.0, 5.0), _trades(20, 0.5, 2.0))
    assert 0.0 < b - a < 3.0, "the old -5.0 / +0.10-per-trade step is gone"


# --- the shadowing bug and the wiring ------------------------------------

def test_concentration_func_receives_the_trade_list():
    seen = []

    def spy(trades):
        seen.append(trades)
        return 0.0

    OptimizerScoring.compute_raw_selection_score_v2(
        train_stats=GOOD_TRAIN,
        test_stats=GOOD_TEST,
        test_trades=GOOD_TRADES,
        profit_concentration_func=spy,
        min_test_trades=10,
    )
    assert len(seen) == 1
    assert seen[0] is GOOD_TRADES


def test_score_and_flags_passes_the_same_threshold():
    raw, acceptable, _, _ = OptimizerScoring.score_and_flags(
        GOOD_TRAIN, GOOD_TEST, GOOD_TRADES, 10,
        OptimizerScoring.profit_concentration,
    )
    assert raw == _score(GOOD_TRAIN, GOOD_TEST, GOOD_TRADES, min_trades=10)
    assert acceptable is False        # t = 1.30 < 2.0, gate still holds