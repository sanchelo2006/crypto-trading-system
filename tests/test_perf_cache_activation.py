"""
Guards for performance fix #2 ACTIVATION (not just its mechanics).

The earlier tests set _split_cache by hand, so they passed while run()
never created a cache. These tests close that gap.
"""
import inspect
from datetime import timedelta
from pathlib import Path
import sys

import pandas as pd
import pytest

import optimization.backtest_optimizer as bo
from optimization.backtest_optimizer import BacktestOptimizer
from optimization.split_cache import SplitFrameCache
from strategy_spec import default_strategy_spec

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def make_df(n_rows=4000):
    start = pd.Timestamp("2025-01-01", tz="UTC")
    return pd.DataFrame({
        "timestamp": [start + timedelta(minutes=15 * i) for i in range(n_rows)],
        "open": [100.0 + i * 0.01 for i in range(n_rows)],
        "high": [101.0 + i * 0.01 for i in range(n_rows)],
        "low": [99.0 + i * 0.01 for i in range(n_rows)],
        "close": [100.5 + i * 0.01 for i in range(n_rows)],
        "volume": [1000.0 + i for i in range(n_rows)],
    })


class StubEngine:
    def __init__(self):
        self.calls = 0

    def run_on_dataframe(self, *, df, symbol, strategy_spec, initial_capital,
                         commission_pct, rules_text="", start_date=None,
                         end_date=None, **kw):
        self.calls += 1
        n = len(df)
        trades = [{"result_pct": round(((i * 7 + n) % 11) - 5.0, 2),
                   "direction": "long"} for i in range(max(1, n // 200))]
        total = sum(t["result_pct"] for t in trades)
        return {"stats": {
            "total_trades": len(trades),
            "win_rate": 30.0,
            "total_pnl_pct": round(total, 2),
            "return_pct": round(total / 2, 2),
            "max_drawdown_pct": 5.0,
            "profit_factor": 0.9,
            "avg_trade_pct": round(total / len(trades), 4),
            "expectancy_pct": round(total / len(trades), 4),
            "avg_win_pct": 2.0, "avg_loss_pct": 1.0,
            "long_trades": len(trades), "short_trades": 0,
        }, "trades": trades}


class StubCM:
    def get_state(self):
        return {"strategy_spec": default_strategy_spec()}

    def get_rules(self):
        return "stub rules"

    def update_state(self, d): pass
    def update_rules(self, r): pass
    def save(self): pass


class StubMemory:
    def get(self, symbol):
        return StubCM()


class DummyReport:
    def __init__(self, root, symbol):
        self.path = Path("dummy_report.txt")

    def line(self, message): pass
    def section(self, title, data): pass


def test_run_source_creates_the_cache():
    """Cheap, unambiguous guard against the exact regression we hit."""
    src = inspect.getsource(BacktestOptimizer.run)
    assert "SplitFrameCache(" in src, "run() never builds SplitFrameCache"


def test_cache_keeps_strong_reference_to_full_df():
    df = make_df(200)
    cache = SplitFrameCache(df)
    assert getattr(cache, "_df", None) is df, (
        "cache must pin full_df, otherwise id() can be reused by a new frame"
    )


def test_run_activates_cache_and_skips_unused_train(tmp_path, monkeypatch):
    df = make_df(4000)
    eng = StubEngine()
    opt = BacktestOptimizer(engine=eng, ai_client=None, memory=StubMemory())

    monkeypatch.setattr(bo, "OptimizationReport", DummyReport)
    monkeypatch.setattr(opt.summary, "save_round", lambda **kw: None)
    monkeypatch.setattr(
        opt.data_utils, "load_prepared_dataframe",
        lambda **kw: {"df": df, "candles_count": len(df)},
    )

    result = opt.run(
        symbol="TESTUSDT", category="linear",
        max_iterations=1,                 # breaks before any AI call
        initial_capital=1000.0, commission_pct=0.05,
        csv_path=str(tmp_path),
        start_date=df["timestamp"].iloc[0].to_pydatetime(),
        end_date=df["timestamp"].iloc[-1].to_pydatetime(),
        train_ratio=0.7, walk_forward_folds=3,
        phase0_screen=False, local_search_mutations=0,
        save_best_to_memory=False,
    )

    assert "error" not in result
    assert opt._split_cache is not None, "run() did not activate the cache"
    # The A6 benchmark and the candidate use the SAME 4 windows:
    # 3 TEST + 1 TRAIN (first fold only — disjoint from every TEST).
    st = opt._split_cache.stats()
    assert st["slices"] == 4
    assert st["misses"] == 4
    assert st["hits"] == 4        # candidate reused the benchmark's slices
    # 4 benchmark + 4 candidate + 1 holdout: the holdout now runs on the
    # search anchor even when nothing is acceptable, and bypasses the cache.
    assert eng.calls == 9


def test_run_resets_cache_between_runs(tmp_path, monkeypatch):
    df = make_df(4000)
    opt = BacktestOptimizer(engine=StubEngine(), ai_client=None, memory=StubMemory())
    opt._split_cache = SplitFrameCache(make_df(4000))   # stale cache from "previous run"
    stale = opt._split_cache

    monkeypatch.setattr(bo, "OptimizationReport", DummyReport)
    monkeypatch.setattr(opt.summary, "save_round", lambda **kw: None)
    monkeypatch.setattr(
        opt.data_utils, "load_prepared_dataframe",
        lambda **kw: {"df": df, "candles_count": len(df)},
    )

    opt.run(
        symbol="TESTUSDT", category="linear",
        max_iterations=1, initial_capital=1000.0, commission_pct=0.05,
        csv_path=str(tmp_path),
        start_date=df["timestamp"].iloc[0].to_pydatetime(),
        end_date=df["timestamp"].iloc[-1].to_pydatetime(),
        train_ratio=0.7, walk_forward_folds=3,
        phase0_screen=False, local_search_mutations=0,
        save_best_to_memory=False,
    )
    assert opt._split_cache is not stale