"""
A6 reference measurement for every optimization run.

WHY
---
A6_SHORT_MOMENTUM is the only archetype whose exits were validated in the
exit laboratory (34 datasets, frac_pos 0.91), and its grid has exactly ONE
parameter combo -> one evaluation on the walk-forward splits.

Measured on the SAME windows, capital and costs as the candidates, it is a
fixed, comparable probe: does THIS coin carry momentum edge at THESE costs?
That makes it useful for screening and for ranking coins against each other.

WHAT IT IS NOT
--------------
It is not a bar and not a prescriber. Its payoff geometry (stop 2.0 / take
1.5 ATR, RR 0.75, break-even WR 57%) is a different class of distribution
from the candidates the optimizer builds, and it does not compute t_stat -
the metric that actually gates acceptance. Deriving instructions from it
competed with the acceptance gate and, on SOLUSDT, told the model to cut
trade frequency exactly when the gate required more trades.

The single prescriber is diagnostics.rejection_reasons. This module only
measures and reports; it never becomes 'best', is never added to
rejected_fingerprints and is never saved to memory.
"""
from __future__ import annotations

import logging
from typing import Callable, Dict, Optional

from strategy_spec import ensure_engine_defaults
from optimization.archetypes import ARCHETYPES

logger = logging.getLogger(__name__)

A6_BENCHMARK_NAME = "A6_SHORT_MOMENTUM"

BENCHMARK_RULES = (
    "Reference benchmark A6_SHORT_MOMENTUM: short-only continuation after a "
    "2-candle drop > 2 ATR with volume > 2.0x avg_volume_96; stop 2.0 ATR, "
    "take 1.5 ATR, time-stop 8 candles, no trailing, no breakeven."
)


def build_a6_spec() -> Optional[Dict]:
    """
    The single lab-validated A6 parameter set, or None if absent.

    The builder sets trailing and breakeven to an explicit null, and
    ensure_engine_defaults() honours explicit null (it fills only ABSENT
    keys), so the laboratory exit profile survives normalization as-is.
    """
    for arch in ARCHETYPES:
        if arch.get("name") != A6_BENCHMARK_NAME:
            continue
        grid = arch.get("grid")() or []
        if not grid:
            return None
        return ensure_engine_defaults(arch["build"](grid[0]))
    return None


def _compact(stats: Dict) -> Dict:
    stats = stats or {}
    return {
        "total_trades": int(stats.get("total_trades", 0) or 0),
        "win_rate": float(stats.get("win_rate", 0) or 0),
        "expectancy_pct": float(
            stats.get("expectancy_pct", stats.get("avg_trade_pct", 0)) or 0
        ),
        "profit_factor": float(stats.get("profit_factor", 0) or 0),
        "return_pct": float(stats.get("return_pct", 0) or 0),
        "max_drawdown_pct": float(stats.get("max_drawdown_pct", 0) or 0),
    }


def evaluate_a6_benchmark(
    *,
    evaluate_func: Callable,
    splits,
    full_df,
    symbol: str,
    initial_capital: float,
    commission_pct: float,
    robustness=None,
) -> Dict:
    """
    Measures A6 on the candidate splits. Never raises: a benchmark failure
    must not break the optimization run.
    """
    base = {"enabled": False, "name": A6_BENCHMARK_NAME}
    spec = build_a6_spec()
    if spec is None:
        return dict(base, reason="archetype_not_found")

    try:
        evaluation = evaluate_func(
            spec=spec, rules=BENCHMARK_RULES, splits=splits, full_df=full_df,
            symbol=symbol, initial_capital=initial_capital,
            commission_pct=commission_pct,
        )
    except Exception as exc:
        logger.exception("A6 benchmark evaluation failed")
        return dict(base, reason=f"evaluation_error: {exc}")

    if not isinstance(evaluation, dict):
        return dict(base, reason="no_result")
    if "error" in evaluation:
        return dict(base, reason=str(evaluation["error"]))

    agg = evaluation.get("aggregated") or {}
    train = _compact(agg.get("train_stats"))
    test = _compact(agg.get("test_stats"))

    windows_total = 0
    profitable_ratio = 0.0
    worst_window = 0.0
    if robustness is not None:
        try:
            wr = robustness.compute_window_robustness(
                evaluation.get("fold_results") or []
            )
            windows_total = int(wr.get("windows_total", 0) or 0)
            profitable_ratio = float(wr.get("profitable_windows_ratio", 0) or 0)
            worst_window = float(wr.get("worst_window_return_pct", 0) or 0)
        except Exception:
            logger.exception("A6 benchmark robustness failed")

    return {
        "enabled": True,
        "name": A6_BENCHMARK_NAME,
        "train": train,
        "test": test,
        "windows_total": windows_total,
        "profitable_windows_ratio": profitable_ratio,
        "worst_window_return_pct": worst_window,
    }