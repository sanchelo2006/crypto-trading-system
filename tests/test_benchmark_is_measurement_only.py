"""
The A6 benchmark is a measurement, not a prescriber.

It must stay in the report as a comparable per-coin probe, and must NOT
reach the model: deriving instructions from a fixed RR-0.75 scalper
competed with the acceptance gate (which requires t_stat >= 2) and told the
model to cut trade frequency exactly when the gate required more trades.
"""
import pytest

import optimization.benchmark as bm
from optimization.optimizer_robustness import OptimizerRobustness
from optimization.backtest_optimizer import BacktestOptimizer
from prompts.optimize_prompt import OPTIMIZE_PROMPT
from ai_client import DeepSeekClient


STATS = {
    "total_trades": 12,
    "win_rate": 55.0,
    "expectancy_pct": 0.1,
    "profit_factor": 1.2,
    "return_pct": 1.0,
    "max_drawdown_pct": 3.0,
}


def _evaluation():
    return {
        "fold_results": [{"test_result": {"stats": dict(STATS)}}],
        "aggregated": {
            "train_stats": dict(STATS),
            "test_stats": dict(STATS),
        },
    }


def _measure(evaluate_func, **overrides):
    kwargs = dict(
        evaluate_func=evaluate_func,
        splits=[{"fold": 1}],
        full_df="FRAME_SENTINEL",
        symbol="TESTUSDT",
        initial_capital=1000.0,
        commission_pct=0.055,
        robustness=OptimizerRobustness(),
    )
    kwargs.update(overrides)
    return bm.evaluate_a6_benchmark(**kwargs)


# ---------------------------------------------------------------- payload


def test_benchmark_payload_has_no_instruction_or_spec():
    result = _measure(lambda **kw: _evaluation())
    assert result["enabled"] is True
    assert "instruction" not in result
    assert "spec" not in result
    assert result["test"]["total_trades"] == 12
    assert result["windows_total"] == 1
    assert result["profitable_windows_ratio"] == 1.0


def test_benchmark_uses_identical_splits_capital_commission():
    seen = {}

    def fake(**kw):
        seen.update(kw)
        return _evaluation()

    _measure(fake, initial_capital=2500.0, commission_pct=0.02)
    assert seen["splits"] == [{"fold": 1}]
    assert seen["full_df"] == "FRAME_SENTINEL"
    assert seen["initial_capital"] == 2500.0
    assert seen["commission_pct"] == 0.02
    assert seen["symbol"] == "TESTUSDT"


def test_benchmark_exception_does_not_break_run():
    def boom(**kw):
        raise RuntimeError("engine down")

    result = _measure(boom)
    assert result["enabled"] is False
    assert result["reason"].startswith("evaluation_error:")


def test_benchmark_error_result_is_reported():
    result = _measure(lambda **kw: {"error": "not enough candles"})
    assert result["enabled"] is False
    assert result["reason"] == "not enough candles"


def test_a6_exit_profile_survives_defaults_without_guard():
    spec = bm.build_a6_spec()
    assert spec is not None
    mgmt = spec["short"]["management"]
    assert mgmt["trailing_atr_mult"] is None
    assert mgmt["move_to_breakeven_at_tp_pct"] is None
    assert mgmt["max_hold_candles"] == 8
    assert spec["short"]["stop_loss_atr_mult"] == 2.0
    assert spec["short"]["take_profit_atr_mult"] == 1.5
    assert spec["frozen_entries"] is True


def test_dead_test_function_removed_from_production_module():
    assert not hasattr(
        bm, "test_ensure_engine_defaults_would_reenable_breakeven"
    )


# ------------------------------------------------------- model-facing path


def _summary():
    opt = BacktestOptimizer(engine=object(), ai_client=None, memory=None)
    opt.benchmark = {"enabled": True, "name": bm.A6_BENCHMARK_NAME}
    return opt._build_optimization_summary(
        train_stats=dict(STATS),
        test_stats=dict(STATS),
        train_trades=[{"result_pct": 1.0, "direction": "short"}],
        test_trades=[{"result_pct": 1.0, "direction": "short"}],
        iteration=1,
        rejected_count=0,
        history=[],
        fold_results=[{"test_result": {"stats": dict(STATS)}}],
        robust_min_profitable_windows_ratio=0.67,
        robust_min_positive_expectancy_windows_ratio=0.67,
        robust_min_pf_pass_windows_ratio=0.67,
        robust_min_median_window_return_pct=0.0,
        robust_max_worst_window_return_pct=-5.0,
        robust_min_stability_score=0.5,
    )


def test_benchmark_absent_from_ai_summary():
    summary = _summary()
    assert "benchmark" not in summary
    assert "rejection_reasons" in summary["diagnostics"]


def test_optimize_message_has_no_benchmark_override():
    client = DeepSeekClient(api_key="test-key")
    msg = client._build_optimize_message(
        analysis_summary=_summary(),
        current_spec={"short": {"entry": []}},
        current_rules="none",
    )
    assert "benchmark.instruction" not in msg
    assert "OVERRIDES" not in msg
    assert "rejection_reasons" in msg
    assert "Do not repeat the changes listed in rejected_changes." in msg


def test_prompt_has_no_benchmark_section():
    assert "### BENCHMARK" not in OPTIMIZE_PROMPT
    assert "benchmark.instruction" not in OPTIMIZE_PROMPT
    assert "`benchmark`" not in OPTIMIZE_PROMPT
    assert "rejection_reasons" in OPTIMIZE_PROMPT