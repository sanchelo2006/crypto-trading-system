"""
Tests for the A6 reference benchmark.

Contract:
  * the benchmark spec is the single lab-validated A6 combo and is valid;
  * it costs exactly ONE candidate evaluation (same splits/capital/costs);
  * metrics are mapped correctly and the instruction reacts to the numbers;
  * any failure degrades to enabled=False and never raises;
  * run() measures it, exposes it to the AI, and it NEVER becomes 'best'.
"""
from datetime import timedelta
from pathlib import Path

import pandas as pd
import pytest

import optimization.backtest_optimizer as bo
import optimization.benchmark as bm
from optimization.backtest_optimizer import BacktestOptimizer
from optimization.benchmark import (
    A6_BENCHMARK_NAME, build_a6_spec, evaluate_a6_benchmark,
)
from strategy_spec import validate_strategy_spec, default_strategy_spec


WIN_TEST = {"total_trades": 120, "win_rate": 55.0, "expectancy_pct": 0.19,
            "profit_factor": 1.21, "return_pct": 12.3, "max_drawdown_pct": 6.0}
LOSE_TEST = {"total_trades": 150, "win_rate": 30.0, "expectancy_pct": -0.12,
             "profit_factor": 0.82, "return_pct": -9.0, "max_drawdown_pct": 11.0}
TRAIN = {"total_trades": 300, "expectancy_pct": 0.05, "profit_factor": 1.05}


def _eval_stub(test_stats, train_stats=None, error=None, raises=False):
    calls = []

    def ev(**kw):
        calls.append(kw)
        if raises:
            raise RuntimeError("boom")
        if error:
            return {"error": error}
        return {
            "aggregated": {"train_stats": train_stats or TRAIN,
                           "test_stats": test_stats},
            "fold_results": [],
        }
    return ev, calls


def _run_bm(ev, **kw):
    return evaluate_a6_benchmark(
        evaluate_func=ev, splits=[], full_df=None, symbol="TESTUSDT",
        initial_capital=1000.0, commission_pct=0.05, **kw
    )


# --------------------------- spec --------------------------- #
def test_a6_spec_is_the_validated_combo():
    spec = build_a6_spec()
    assert spec is not None
    assert validate_strategy_spec(spec) is None
    assert "short" in spec and "long" not in spec
    assert spec["short"]["stop_loss_atr_mult"] == 2.0
    assert spec["short"]["take_profit_atr_mult"] == 1.5
    assert spec["short"]["management"]["max_hold_candles"] == 8
    assert spec["short"]["management"]["trailing_atr_mult"] is None
    assert spec["short"]["management"]["move_to_breakeven_at_tp_pct"] is None
    assert spec.get("frozen_entries") is True
    assert "exit_corridor" in spec


def test_missing_archetype_degrades(monkeypatch):
    monkeypatch.setattr(bm, "ARCHETYPES", [])
    res = _run_bm(_eval_stub(WIN_TEST)[0])
    assert res["enabled"] is False
    assert res["reason"] == "archetype_not_found"


# --------------------------- cost & mapping --------------------------- #
def test_costs_exactly_one_evaluation_with_same_costs():
    ev, calls = _eval_stub(WIN_TEST)
    res = _run_bm(ev)
    assert res["enabled"] is True
    assert len(calls) == 1
    assert calls[0]["commission_pct"] == 0.05
    assert calls[0]["initial_capital"] == 1000.0
    assert calls[0]["symbol"] == "TESTUSDT"


def test_metrics_are_mapped():
    res = _run_bm(_eval_stub(WIN_TEST)[0])
    assert res["test"]["expectancy_pct"] == 0.19
    assert res["test"]["profit_factor"] == 1.21
    assert res["test"]["total_trades"] == 120
    assert res["train"]["profit_factor"] == 1.05


def test_expectancy_falls_back_to_avg_trade_pct():
    stats = dict(WIN_TEST)
    stats.pop("expectancy_pct")
    stats["avg_trade_pct"] = 0.33
    res = _run_bm(_eval_stub(stats)[0])
    assert res["test"]["expectancy_pct"] == 0.33



# --------------------------- fail-soft --------------------------- #
def test_engine_error_degrades():
    res = _run_bm(_eval_stub(WIN_TEST, error="not enough candles")[0])
    assert res["enabled"] is False
    assert "not enough candles" in res["reason"]


def test_exception_degrades():
    res = _run_bm(_eval_stub(WIN_TEST, raises=True)[0])
    assert res["enabled"] is False
    assert "evaluation_error" in res["reason"]

# --------------------------- run() integration --------------------------- #
def make_df(n=4000):
    start = pd.Timestamp("2025-01-01", tz="UTC")
    return pd.DataFrame({
        "timestamp": [start + timedelta(minutes=15 * i) for i in range(n)],
        "open": [100.0 + i * 0.01 for i in range(n)],
        "high": [101.0 + i * 0.01 for i in range(n)],
        "low": [99.0 + i * 0.01 for i in range(n)],
        "close": [100.5 + i * 0.01 for i in range(n)],
        "volume": [1000.0 + i for i in range(n)],
    })


class SplitEngine:
    """A6 (short-only) profits; every candidate (long+short) loses."""

    def __init__(self):
        self.a6_calls = 0
        self.candidate_calls = 0

    def run_on_dataframe(self, *, df, strategy_spec=None, **kw):
        is_a6 = "long" not in (strategy_spec or {})
        if is_a6:
            self.a6_calls += 1
            trades = ([{"result_pct": 1.0, "direction": "short"}] * 20
                      + [{"result_pct": -0.5, "direction": "short"}] * 20)
        else:
            self.candidate_calls += 1
            trades = [{"result_pct": -1.0, "direction": "long"}] * 40
        total = sum(t["result_pct"] for t in trades)
        gp = sum(t["result_pct"] for t in trades if t["result_pct"] > 0)
        gl = abs(sum(t["result_pct"] for t in trades if t["result_pct"] <= 0))
        return {"stats": {
            "total_trades": len(trades), "win_rate": 50.0,
            "total_pnl_pct": round(total, 2), "return_pct": round(total / 2, 2),
            "max_drawdown_pct": 5.0,
            "profit_factor": round(gp / gl, 2) if gl else 999.0,
            "avg_trade_pct": round(total / len(trades), 4),
            "expectancy_pct": round(total / len(trades), 4),
            "avg_win_pct": 1.0, "avg_loss_pct": 0.5,
            "long_trades": 0 if is_a6 else len(trades),
            "short_trades": len(trades) if is_a6 else 0,
        }, "trades": trades}


class RecordingCM:
    def __init__(self):
        self.state_updates = []
        self.saved = False

    def get_state(self):
        return {"strategy_spec": default_strategy_spec()}

    def get_rules(self):
        return "t"

    def update_state(self, d):
        self.state_updates.append(d)

    def update_rules(self, r):
        pass

    def save(self):
        self.saved = True


class RecordingMemory:
    def __init__(self):
        self.cm = RecordingCM()

    def get(self, symbol):
        return self.cm


class DummyReport:
    def __init__(self, root, symbol):
        self.path = Path("dummy.txt")

    def line(self, m):
        pass

    def section(self, t, d):
        pass


def test_run_measures_benchmark_but_never_saves_it(tmp_path, monkeypatch):
    df = make_df()
    eng = SplitEngine()
    mem = RecordingMemory()
    opt = BacktestOptimizer(engine=eng, ai_client=None, memory=mem)

    monkeypatch.setattr(bo, "OptimizationReport", DummyReport)
    monkeypatch.setattr(opt.summary, "save_round", lambda **kw: None)
    monkeypatch.setattr(opt.data_utils, "load_prepared_dataframe",
                        lambda **kw: {"df": df, "candles_count": len(df)})

    result = opt.run(
        symbol="TESTUSDT", category="linear", max_iterations=1,
        initial_capital=1000.0, commission_pct=0.05,
        csv_path=str(tmp_path),
        start_date=df["timestamp"].iloc[0].to_pydatetime(),
        end_date=df["timestamp"].iloc[-1].to_pydatetime(),
        train_ratio=0.7, walk_forward_folds=3,
        phase0_screen=False, local_search_mutations=0,
        save_best_to_memory=True,
    )

    assert "error" not in result
    # benchmark measured once: 3 TEST + 1 TRAIN (last fold only)
    assert eng.a6_calls == 4
    assert opt.benchmark["enabled"] is True
    assert opt.benchmark["test"]["expectancy_pct"] > 0
    # ...but it is NOT a candidate: losing candidates -> no best, nothing saved
    assert result["best"] is None
    assert mem.cm.state_updates == []
    assert mem.cm.saved is False

def test_ensure_engine_defaults_honours_explicit_null():
    """
    Regression guard for the FIXED semantics: an explicit null in
    `management` is a deliberate choice and must survive
    ensure_engine_defaults(). Only ABSENT keys are filled.
    Previously null was treated as missing and breakeven was silently
    re-enabled at 0.5, destroying the A6 exit profile.
    """
    import copy as _copy
    from strategy_spec import ensure_engine_defaults

    raw = None
    for arch in bm.ARCHETYPES:
        if arch.get("name") == A6_BENCHMARK_NAME:
            raw = arch["build"](arch["grid"]()[0])
            break
    assert raw is not None
    assert raw["short"]["management"]["move_to_breakeven_at_tp_pct"] is None

    defaulted = ensure_engine_defaults(_copy.deepcopy(raw))
    assert defaulted["short"]["management"]["move_to_breakeven_at_tp_pct"] is None
    assert defaulted["short"]["management"]["trailing_atr_mult"] is None

    assert build_a6_spec()["short"]["management"][
        "move_to_breakeven_at_tp_pct"] is None