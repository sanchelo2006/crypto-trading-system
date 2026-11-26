"""
Tests for the two rounding boundaries that silently rejected candidates.

1. profit_factor: merge_stats rounds to 2 decimals, so a real PF of 1.004
   became 1.00 and failed the strict `> 1.0` gate. The gate now uses
   profit_factor_raw.
2. window ratios: settings store 2/3 as 0.67, but 4/6 = 0.6667 < 0.67,
   so 2/3 was unreachable with 6 windows. Thresholds are snapped to the
   exact fraction they represent.
"""
import pytest

from optimization.optimizer_scoring import OptimizerScoring
from optimization.optimizer_robustness import (
    OptimizerRobustness,
    _effective_threshold,
)


def make_trades(n_wins, win_pct, n_losses, loss_pct):
    return (
        [{"result_pct": float(win_pct), "direction": "short"}] * n_wins
        + [{"result_pct": -abs(float(loss_pct)), "direction": "short"}] * n_losses
    )


def stats_from(trades):
    return OptimizerScoring.merge_stats(
        stats_list=[{"return_pct": 0.0, "max_drawdown_pct": 1.0}],
        trades_all=trades,
    )


# --------------------------- profit factor --------------------------- #
def test_merge_stats_exposes_unrounded_pf():
    st = stats_from([{"result_pct": 1.004}, {"result_pct": -1.0}])
    assert st["profit_factor"] == 1.0            # rounded, as before
    assert st["profit_factor_raw"] == pytest.approx(1.004)


def test_pf_just_above_one_is_accepted():
    train = stats_from([{"result_pct": 1.004}, {"result_pct": -1.0}])
    assert train["expectancy_pct"] > 0
    test_trades = make_trades(184, 0.5217, 68, 0.9553)   # t ~= 2.96
    reasons = OptimizerScoring.acceptance_reasons(
        train, stats_from(test_trades), test_trades, 10
    )
    assert reasons == []


def test_legacy_stats_without_raw_still_use_rounded_pf():
    train = {"expectancy_pct": 0.01, "profit_factor": 1.0}
    test_trades = make_trades(184, 0.5217, 68, 0.9553)
    reasons = OptimizerScoring.acceptance_reasons(
        train, stats_from(test_trades), test_trades, 10
    )
    assert any("train_profit_factor" in r for r in reasons)


def test_pf_exactly_one_is_still_rejected():
    train = stats_from(make_trades(10, 1.0, 10, 1.0))
    assert train["profit_factor_raw"] == pytest.approx(1.0)
    test_trades = make_trades(184, 0.5217, 68, 0.9553)
    reasons = OptimizerScoring.acceptance_reasons(
        train, stats_from(test_trades), test_trades, 10
    )
    assert any("train_profit_factor" in r for r in reasons)


def test_empty_stats_have_raw_key():
    st = OptimizerScoring.merge_stats(stats_list=[], trades_all=[])
    assert st["profit_factor_raw"] == 0.0


# --------------------------- threshold snapping --------------------------- #
@pytest.mark.parametrize("threshold,n,expected", [
    (0.67, 6, 4 / 6),
    (0.67, 3, 2 / 3),
    (0.67, 100, 0.67),
    (0.5, 6, 0.5),
    (0.75, 6, 0.75),      # not a rounded fraction of 6 -> unchanged
    (0.67, 8, 0.67),      # 5/8=0.625 is 0.045 away -> unchanged
])
def test_effective_threshold(threshold, n, expected):
    assert _effective_threshold(threshold, n) == pytest.approx(expected)


def _wr(profitable, exp_pass, pf_pass, total=6,
        median=0.475, worst=-0.05, std=1.6577, stability=0.9):
    return {
        "windows_total": total,
        "profitable_windows_ratio": round(profitable / total, 4),
        "positive_expectancy_windows_ratio": round(exp_pass / total, 4),
        "pf_pass_windows_ratio": round(pf_pass / total, 4),
        "median_window_return_pct": median,
        "worst_window_return_pct": worst,
        "return_std": std,
        "stability_score": stability,
    }


def test_four_of_six_now_passes_the_067_setting():
    wr = _wr(4, 5, 4)
    res = OptimizerRobustness.assess_window_robustness(
        wr,
        min_profitable_windows_ratio=0.67,
        min_positive_expectancy_windows_ratio=0.67,
        min_pf_pass_windows_ratio=0.67,
    )
    assert "profitable_windows_ratio_too_low" not in res["reasons"]
    assert "pf_pass_windows_ratio_too_low" not in res["reasons"]
    assert res["status"] == "robust"


def test_three_of_six_is_still_flagged():
    wr = _wr(3, 3, 3, median=-1.0, worst=-7.0, stability=0.3)
    res = OptimizerRobustness.assess_window_robustness(
        wr,
        min_profitable_windows_ratio=0.67,
        min_positive_expectancy_windows_ratio=0.67,
        min_pf_pass_windows_ratio=0.67,
    )
    assert "profitable_windows_ratio_too_low" in res["reasons"]
    assert res["status"] != "robust"


def test_stricter_threshold_is_not_relaxed():
    wr = _wr(4, 5, 4)
    res = OptimizerRobustness.assess_window_robustness(
        wr,
        min_profitable_windows_ratio=0.75,
        min_positive_expectancy_windows_ratio=0.75,
        min_pf_pass_windows_ratio=0.75,
    )
    assert "profitable_windows_ratio_too_low" in res["reasons"]


def test_four_of_six_gets_no_borderline_penalty():
    penalty, reasons = OptimizerRobustness.window_stability_penalty(_wr(4, 5, 4))
    assert penalty == 0.0
    assert reasons == []


def test_three_of_six_still_penalised():
    penalty, _ = OptimizerRobustness.window_stability_penalty(
        _wr(3, 3, 3, median=-1.0, worst=-7.0)
    )
    assert penalty > 0.0