"""
Sample roles under scheme B.

Phase 0 and the anchor both select on TRAIN + TEST, so the seed is picked on a
multi-regime sample. TEST is a tuning/validation sample, NOT out-of-sample;
the holdout tail is the only OOS arbiter and must never be seen by selection.

TRAIN aggregation stays disjoint from TEST — covered by test_data_boundaries.
"""
import pandas as pd
import pytest

import optimization.backtest_optimizer as bo
from optimization.backtest_optimizer import BacktestOptimizer
from optimization.optimizer_data_utils import OptimizerDataUtils

TOTAL = 5000
HOLDOUT = 750          # max(int(5000 * 0.15), 500)
OPT = TOTAL - HOLDOUT


def _frame(n):
    ts = pd.date_range("2025-01-01", periods=n, freq="15min", tz="UTC")
    px = pd.Series(range(1, n + 1), dtype=float)
    return pd.DataFrame({
        "timestamp": ts, "open": px, "high": px + 1,
        "low": px - 1, "close": px, "volume": px * 10,
    })


def _splits(df):
    opt_df = df.iloc[:OPT]
    return OptimizerDataUtils.make_splits(
        opt_df["timestamp"].iloc[0].to_pydatetime(),
        opt_df["timestamp"].iloc[-1].to_pydatetime(),
        train_ratio=0.5, walk_forward_folds=4,
    )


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


class _StopHere(Exception):
    """Raised by the cache stub to stop run() right after selection."""


class _CacheStop:
    def __init__(self, *a, **k):
        raise _StopHere()


def _run(monkeypatch, *, phase0):
    import optimization.baselines as baselines
    import optimization.screen_runner as screen_runner

    df = _frame(TOTAL)
    captured = {}

    def fake_bh(frame):
        captured["bh"] = frame
        return {"return_pct": 0.0, "max_drawdown_pct": 0.0}

    def fake_screen(*, engine, df, symbol, commission_pct, initial_capital):
        captured["screen"] = df
        return "screen", {"overall": None, "by_name": {}}

    monkeypatch.setattr(bo, "OptimizationReport", _Report)
    monkeypatch.setattr(bo, "SplitFrameCache", _CacheStop)
    monkeypatch.setattr(baselines, "buy_and_hold", fake_bh)
    monkeypatch.setattr(screen_runner, "run_screen", fake_screen)

    opt = BacktestOptimizer(engine=object(), ai_client=None, memory=_Mem())
    monkeypatch.setattr(
        opt.data_utils, "load_prepared_dataframe",
        lambda **kw: {"df": df, "candles_count": len(df)},
    )

    with pytest.raises(_StopHere):
        opt.run(
            symbol="TESTUSDT", category="linear", max_iterations=1,
            initial_capital=1000.0, commission_pct=0.05, csv_path="unused",
            start_date=df["timestamp"].iloc[0].to_pydatetime(),
            end_date=df["timestamp"].iloc[-1].to_pydatetime(),
            train_ratio=0.5, walk_forward_folds=4,
            phase0_screen=phase0, local_search_mutations=0,
        )
    return df, captured


def test_phase0_and_baseline_use_the_whole_optimization_period(monkeypatch):
    df, captured = _run(monkeypatch, phase0=True)
    for key in ("bh", "screen"):
        frame = captured[key]
        assert len(frame) == OPT
        assert frame["timestamp"].iloc[0] == df["timestamp"].iloc[0]
        assert frame["timestamp"].iloc[-1] == df["timestamp"].iloc[OPT - 1]


def test_phase0_and_baseline_never_see_the_holdout(monkeypatch):
    df, captured = _run(monkeypatch, phase0=True)
    holdout_start = df["timestamp"].iloc[OPT]
    for key in ("bh", "screen"):
        assert captured[key]["timestamp"].iloc[-1] < holdout_start


def test_selection_frame_covers_train_and_test(monkeypatch):
    df, captured = _run(monkeypatch, phase0=True)
    first_test_start = min(s["test_start"] for s in _splits(df))
    for key in ("bh", "screen"):
        assert captured[key]["timestamp"].iloc[-1] >= first_test_start


def test_no_phase0_measures_baseline_and_does_not_crash(monkeypatch):
    df, captured = _run(monkeypatch, phase0=False)
    assert "screen" not in captured
    assert len(captured["bh"]) == OPT