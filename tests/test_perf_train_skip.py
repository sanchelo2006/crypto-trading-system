"""
Tests for performance fix #1: skip TRAIN simulations for folds 1..N-1.

Contract under test:
  * TRAIN is simulated only for the LAST fold;
  * every TEST window is still simulated;
  * aggregated stats / trades / robustness are IDENTICAL to the old mode;
  * window-size guards and error paths still work.

No network, no TA-Lib: a deterministic stub engine is used.
"""
from datetime import timedelta

import pandas as pd
import pytest

from optimization.backtest_optimizer import BacktestOptimizer
from optimization.optimizer_data_utils import OptimizerDataUtils
from optimization.optimizer_robustness import OptimizerRobustness


class StubEngine:
    """Deterministic engine: output depends only on the window it receives."""

    def __init__(self):
        self.calls = []          # [(start_date, end_date, n_rows)]
        self.fail_on = None      # ('TRAIN'|'TEST', start_date) -> force error

    def run_on_dataframe(self, *, df, symbol, strategy_spec, initial_capital,
                         commission_pct, rules_text="", start_date=None,
                         end_date=None, **kwargs):
        n = len(df)
        self.calls.append((start_date, end_date, n))

        if self.fail_on and start_date == self.fail_on[1]:
            return {"error": "stub forced error"}

        trades = [
            {
                "result_pct": round(((i * 7 + n) % 11) - 5.0, 2),
                "direction": "long" if i % 2 else "short",
            }
            for i in range(max(1, n // 150))
        ]
        total = sum(t["result_pct"] for t in trades)
        wins = [t for t in trades if t["result_pct"] > 0]
        losses = [t for t in trades if t["result_pct"] <= 0]
        gp = sum(t["result_pct"] for t in wins)
        gl = abs(sum(t["result_pct"] for t in losses))
        stats = {
            "total_trades": len(trades),
            "win_rate": round(100 * len(wins) / len(trades), 1),
            "total_pnl_pct": round(total, 2),
            "return_pct": round(total / 2.0, 2),
            "max_drawdown_pct": round(abs(min(0.0, total)) / 3.0, 2),
            "profit_factor": round(gp / gl, 2) if gl else 999.0,
            "avg_trade_pct": round(total / len(trades), 4),
            "expectancy_pct": round(total / len(trades), 4),
            "avg_win_pct": round(gp / len(wins), 4) if wins else 0.0,
            "avg_loss_pct": round(gl / len(losses), 4) if losses else 0.0,
            "long_trades": sum(1 for t in trades if t["direction"] == "long"),
            "short_trades": sum(1 for t in trades if t["direction"] == "short"),
        }
        return {"stats": stats, "trades": trades}


def make_df(n_rows: int) -> pd.DataFrame:
    start = pd.Timestamp("2025-01-01", tz="UTC")
    ts = [start + timedelta(minutes=15 * i) for i in range(n_rows)]
    return pd.DataFrame({
        "timestamp": ts,
        "open": [100.0 + i * 0.01 for i in range(n_rows)],
        "high": [101.0 + i * 0.01 for i in range(n_rows)],
        "low": [99.0 + i * 0.01 for i in range(n_rows)],
        "close": [100.5 + i * 0.01 for i in range(n_rows)],
        "volume": [1000.0 + i for i in range(n_rows)],
    })


def make_optimizer(engine):
    return BacktestOptimizer(engine=engine, ai_client=None, memory=None)


def evaluate(opt, df, splits, **kw):
    return opt._evaluate_spec_on_splits(
        spec={"long": {}}, rules="stub", splits=splits, full_df=df,
        symbol="TESTUSDT", initial_capital=1000.0, commission_pct=0.05, **kw
    )


@pytest.fixture
def setup_3folds():
    df = make_df(4000)
    splits = OptimizerDataUtils.make_splits(
        start_date=df["timestamp"].iloc[0].to_pydatetime(),
        end_date=df["timestamp"].iloc[-1].to_pydatetime(),
        train_ratio=0.7,
        walk_forward_folds=3,
    )
    assert len(splits) == 3
    return df, splits


# ------------------------------------------------------------------ #
# 1. Call counts
# ------------------------------------------------------------------ #
def test_train_simulated_only_for_last_fold(setup_3folds):
    df, splits = setup_3folds
    eng = StubEngine()
    res = evaluate(make_optimizer(eng), df, splits)

    assert "error" not in res
    train_starts = {s["train_start"] for s in splits}
    test_starts = {s["test_start"] for s in splits}
    train_calls = [c for c in eng.calls if c[0] in train_starts]
    test_calls = [c for c in eng.calls if c[0] in test_starts]

    assert len(eng.calls) == 4                     # was 6
    assert len(train_calls) == 1
    assert train_calls[0][0] == splits[-1]["train_start"]
    assert len(test_calls) == 3


def test_full_mode_still_evaluates_every_train(setup_3folds):
    df, splits = setup_3folds
    eng = StubEngine()
    res = evaluate(make_optimizer(eng), df, splits, only_last_train=False)

    assert "error" not in res
    assert len(eng.calls) == 6


# ------------------------------------------------------------------ #
# 2. Parity: metrics must not change
# ------------------------------------------------------------------ #
def test_aggregated_metrics_identical(setup_3folds):
    df, splits = setup_3folds
    fast = evaluate(make_optimizer(StubEngine()), df, splits)
    full = evaluate(make_optimizer(StubEngine()), df, splits, only_last_train=False)

    assert fast["aggregated"] == full["aggregated"]


def test_window_robustness_identical(setup_3folds):
    df, splits = setup_3folds
    fast = evaluate(make_optimizer(StubEngine()), df, splits)
    full = evaluate(make_optimizer(StubEngine()), df, splits, only_last_train=False)

    r_fast = OptimizerRobustness.compute_window_robustness(fast["fold_results"])
    r_full = OptimizerRobustness.compute_window_robustness(full["fold_results"])
    assert r_fast == r_full


def test_skipped_folds_carry_safe_empty_payload(setup_3folds):
    df, splits = setup_3folds
    res = evaluate(make_optimizer(StubEngine()), df, splits)
    folds = res["fold_results"]

    for fold in folds[:-1]:
        tr = fold["train_result"]
        assert tr.get("skipped_unused_train") is True
        assert tr.get("stats", {}) == {}
        assert tr.get("trades", []) == []
        assert fold["test_result"].get("stats")      # TEST always present

    assert "skipped_unused_train" not in folds[-1]["train_result"]
    assert folds[-1]["train_result"]["stats"]["total_trades"] > 0


# ------------------------------------------------------------------ #
# 3. Guards and error paths
# ------------------------------------------------------------------ #
def test_too_small_train_window_returns_error():
    df = make_df(100)
    splits = OptimizerDataUtils.make_splits(
        start_date=df["timestamp"].iloc[0].to_pydatetime(),
        end_date=df["timestamp"].iloc[-1].to_pydatetime(),
        train_ratio=0.5, walk_forward_folds=1,
    )
    eng = StubEngine()
    res = evaluate(make_optimizer(eng), df, splits)
    assert "error" in res
    assert "TRAIN=" in res["error"]
    assert eng.calls == []                            # nothing simulated


def test_too_small_test_window_returns_error():
    df = make_df(4000)
    splits = OptimizerDataUtils.make_splits(
        start_date=df["timestamp"].iloc[0].to_pydatetime(),
        end_date=df["timestamp"].iloc[-1].to_pydatetime(),
        train_ratio=0.7, walk_forward_folds=40,      # tiny TEST windows
    )
    res = evaluate(make_optimizer(StubEngine()), df, splits)
    assert "error" in res
    assert "TEST=" in res["error"]


def test_empty_splits_returns_error_not_crash():
    df = make_df(4000)
    res = evaluate(make_optimizer(StubEngine()), df, [])
    assert "error" in res


def test_engine_error_propagates(setup_3folds):
    df, splits = setup_3folds
    eng = StubEngine()
    eng.fail_on = ("TEST", splits[1]["test_start"])
    res = evaluate(make_optimizer(eng), df, splits)
    assert "error" in res
    assert "TEST, window 2" in res["error"]