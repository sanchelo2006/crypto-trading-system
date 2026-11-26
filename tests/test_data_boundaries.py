"""
Data-boundary regression tests for the optimizer.

A. Phase 0 screening and the buy&hold baseline must be measured on the
   OPTIMIZATION period only: the holdout tail must not influence the seed.
B. Aggregated TRAIN must come from the FIRST walk-forward fold. The last
   fold's TRAIN contains 5 of 6 TEST windows, so local search tuned on TEST.
"""
import pandas as pd
import pytest

from optimization.backtest_optimizer import BacktestOptimizer
from optimization.optimizer_data_utils import OptimizerDataUtils


def _frame(n: int) -> pd.DataFrame:
    ts = pd.date_range("2025-01-01", periods=n, freq="15min", tz="UTC")
    px = pd.Series(range(1, n + 1), dtype=float)
    return pd.DataFrame({
        "timestamp": ts,
        "open": px, "high": px + 1, "low": px - 1,
        "close": px, "volume": px * 10,
    })


class _RecordingEngine:
    """Records every run_on_dataframe call, returns empty but valid stats."""

    def __init__(self):
        self.calls = []

    def run_on_dataframe(self, *, df, symbol, strategy_spec, initial_capital,
                         commission_pct, rules_text="", start_date=None,
                         end_date=None, cached_records=None, **kw):
        self.calls.append({
            "start": start_date, "end": end_date, "n": len(df),
            "first_ts": df["timestamp"].iloc[0],
            "last_ts": df["timestamp"].iloc[-1],
        })
        return {"stats": {"total_trades": 0, "return_pct": 0.0}, "trades": []}


class _Mem:
    def get(self, symbol):
        return self

    def get_state(self):
        return {}

    def get_rules(self):
        return ""


class _Report:
    def __init__(self, *a, **k):
        self.path = "report.txt"

    def line(self, msg):
        pass

    def section(self, *a, **k):
        pass


# ------------------------------------------------------------------ B


def test_train_period_disjoint_from_every_test_window():
    splits = OptimizerDataUtils.make_splits(
        pd.Timestamp("2025-01-01", tz="UTC"),
        pd.Timestamp("2026-06-27", tz="UTC"),
        train_ratio=0.5, walk_forward_folds=6,
    )
    assert len(splits) == 6
    train_end = splits[0]["train_end"]
    assert all(train_end <= s["test_start"] for s in splits)


def test_aggregate_train_taken_from_first_fold():
    first = {
        "train_result": {"stats": {"return_pct": 11.0},
                         "trades": [{"result_pct": 1.0}]},
        "test_result": {"stats": {"return_pct": 1.0},
                        "trades": [{"result_pct": 1.0}]},
    }
    last = {
        "train_result": {"stats": {"return_pct": 99.0},
                         "trades": [{"result_pct": 9.0}] * 5},
        "test_result": {"stats": {"return_pct": 2.0},
                        "trades": [{"result_pct": 2.0}]},
    }
    agg = BacktestOptimizer._aggregate_fold_results([first, last])
    assert agg["train_trades"] == [{"result_pct": 1.0}]
    assert agg["train_stats"]["total_trades"] == 1
    assert len(agg["test_trades"]) == 2


def test_train_computed_only_for_first_fold():
    df = _frame(1200)
    splits = OptimizerDataUtils.make_splits(
        df["timestamp"].iloc[0], df["timestamp"].iloc[-1],
        train_ratio=0.5, walk_forward_folds=4,
    )
    engine = _RecordingEngine()
    opt = BacktestOptimizer(engine=engine, ai_client=None, memory=None)

    res = opt._evaluate_spec_on_splits(
        spec={}, rules="", splits=splits, full_df=df,
        symbol="TESTUSDT", initial_capital=1000.0, commission_pct=0.05,
    )
    assert "error" not in res

    train_calls = [c for c in engine.calls if c["end"] == splits[0]["train_end"]]
    assert len(train_calls) == 1, "TRAIN must be evaluated exactly once"
    assert train_calls[0]["last_ts"] < splits[0]["test_start"]
    assert len(engine.calls) == 1 + len(splits), "TRAIN skipped for folds 2..N"


def test_single_fold_behaviour_unchanged():
    splits = OptimizerDataUtils.make_splits(
        pd.Timestamp("2025-01-01", tz="UTC"),
        pd.Timestamp("2025-12-31", tz="UTC"),
        train_ratio=0.7, walk_forward_folds=1,
    )
    assert len(splits) == 1
    assert splits[0]["train_end"] == splits[0]["test_start"]


# ------------------------------------------------------------------ A


def _run_until_splits(monkeypatch, tmp_path, df, *, phase0):
    """Runs run() up to the split formation and captures measured frames."""
    import optimization.baselines as baselines
    import optimization.screen_runner as screen_runner
    import optimization.backtest_optimizer as bo

    captured = {}

    def fake_bh(frame):
        captured["bh"] = {"n": len(frame), "last": frame["timestamp"].iloc[-1]}
        return {"return_pct": 0.0, "max_drawdown_pct": 0.0}

    def fake_screen(*, engine, df, symbol, commission_pct, initial_capital):
        captured["screen"] = {"n": len(df), "last": df["timestamp"].iloc[-1]}
        return "screen", {"overall": None, "by_name": {}}

    monkeypatch.setattr(bo, "OptimizationReport", _Report)
    monkeypatch.setattr(baselines, "buy_and_hold", fake_bh)
    monkeypatch.setattr(screen_runner, "run_screen", fake_screen)

    opt = BacktestOptimizer(engine=_RecordingEngine(), ai_client=None, memory=_Mem())
    monkeypatch.setattr(
        opt.data_utils, "load_prepared_dataframe",
        lambda **kw: {"df": df, "candles_count": len(df)},
    )
    monkeypatch.setattr(opt.data_utils, "make_splits", lambda **kw: [])

    result = opt.run(
        symbol="TESTUSDT", category="linear", max_iterations=1,
        initial_capital=1000.0, commission_pct=0.05, csv_path=str(tmp_path),
        start_date=df["timestamp"].iloc[0].to_pydatetime(),
        end_date=df["timestamp"].iloc[-1].to_pydatetime(),
        phase0_screen=phase0, walk_forward_folds=4,
    )
    return result, captured
