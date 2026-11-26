"""
Tests for the change budget (part 3 of the monotone-search mechanism).

Contract:
  * identical / reordered / renamed-shape specs count as 0 changes;
  * ATR multiplier + its pct fallback = ONE knob;
  * frozen_entries / exit_corridor and engine defaults are ignored;
  * a whole new entry_any group = ONE knob, a full rewrite = many;
  * mutate_one_knob changes at most one knob and respects corridor / RR;
  * run() rejects an over-budget AI candidate and retries with the reason.
"""
import copy
import random
from datetime import timedelta
from pathlib import Path

import pandas as pd
import pytest

import optimization.backtest_optimizer as bo
from optimization.backtest_optimizer import BacktestOptimizer
from optimization.optimizer_diff import (
    spec_diff, budget_violation, MAX_CHANGES_PER_ITERATION,
)
from optimization.optimizer_mutations import (
    OptimizerMutations, MUT_STOP_RANGE, MUT_TAKE_RANGE, MUT_MIN_RR,
)
from strategy_spec import default_strategy_spec, ensure_engine_defaults


def base_spec():
    return ensure_engine_defaults(default_strategy_spec())


def a6_spec():
    from optimization.benchmark import build_a6_spec
    return build_a6_spec()


# --------------------------- zero-change cases --------------------------- #
def test_identical_specs_zero():
    assert spec_diff(base_spec(), base_spec()).count == 0


def test_reordered_conditions_zero():
    b = base_spec()
    c = copy.deepcopy(b)
    c["long"]["entry"] = list(reversed(c["long"]["entry"]))
    assert spec_diff(b, c).count == 0


def test_entry_to_entry_any_same_group_zero():
    b = base_spec()
    c = copy.deepcopy(b)
    c["long"]["entry_any"] = [c["long"].pop("entry")]
    assert spec_diff(b, c).count == 0


def test_service_flags_ignored():
    b = base_spec()
    c = copy.deepcopy(b)
    c["frozen_entries"] = True
    c["exit_corridor"] = {"stop_loss_atr_mult": [1.0, 2.0]}
    assert spec_diff(b, c).count == 0


def test_engine_defaults_do_not_consume_budget():
    raw = default_strategy_spec()          # no risk_controls
    c = copy.deepcopy(raw)
    c["long"]["stop_loss_atr_mult"] = 1.7
    assert spec_diff(raw, c).count == 1


# --------------------------- counting --------------------------- #
def test_atr_and_pct_fallback_are_one_knob():
    b = base_spec()
    c = copy.deepcopy(b)
    c["long"]["stop_loss_atr_mult"] = 1.9
    c["long"]["stop_loss_pct"] = 2.4
    d = spec_diff(b, c)
    assert d.count == 1
    assert "long.stop_loss" in d.names()


def test_two_knobs_within_budget():
    b = base_spec()
    c = copy.deepcopy(b)
    c["long"]["stop_loss_atr_mult"] = 1.9
    c["long"]["management"]["max_hold_candles"] = 100
    assert spec_diff(b, c).count == 2
    assert budget_violation(b, c) is None


def test_three_knobs_exceed_budget():
    b = base_spec()
    c = copy.deepcopy(b)
    c["long"]["stop_loss_atr_mult"] = 1.9
    c["long"]["take_profit_atr_mult"] = 4.0
    c["long"]["management"]["max_hold_candles"] = 100
    assert spec_diff(b, c).count == 3
    msg = budget_violation(b, c)
    assert msg and "CHANGE BUDGET EXCEEDED" in msg


def test_management_and_risk_controls_keys():
    b = base_spec()
    c = copy.deepcopy(b)
    c["short"]["management"]["trailing_atr_mult"] = 2.5
    c["risk_controls"]["pause_candles_after_losses"] = 16
    assert spec_diff(b, c).count == 2


def test_filter_threshold_change_is_one():
    b = base_spec()
    c = copy.deepcopy(b)
    c["filters"][0]["right"] = 25
    assert spec_diff(b, c).count == 1


def test_added_condition_is_one():
    b = base_spec()
    c = copy.deepcopy(b)
    c["long"]["entry"].append(
        {"type": "compare", "left": "close_position", "op": ">", "right": 0.6}
    )
    assert spec_diff(b, c).count == 1


def test_removed_condition_is_one():
    b = base_spec()
    c = copy.deepcopy(b)
    c["long"]["entry"].pop()
    assert spec_diff(b, c).count == 1


def test_whole_new_group_is_one_knob():
    b = base_spec()
    c = copy.deepcopy(b)
    group2 = copy.deepcopy(c["long"]["entry"])
    group2[0] = {"type": "compare", "left": "close", "op": ">", "right": "sma_20"}
    c["long"]["entry_any"] = [c["long"].pop("entry"), group2]
    assert spec_diff(b, c).count == 1


def test_full_entry_rewrite_is_many():
    b = base_spec()
    c = copy.deepcopy(b)
    n = len(c["long"]["entry"])
    c["long"]["entry"] = [
        {"type": "compare", "left": "close", "op": ">", "right": i}
        for i in range(n)
    ]
    assert spec_diff(b, c).count == n


def test_reordered_groups_zero():
    b = base_spec()
    b["long"]["entry_any"] = [
        b["long"].pop("entry"),
        [{"type": "compare", "left": "close", "op": ">", "right": "sma_20"}],
    ]
    c = copy.deepcopy(b)
    c["long"]["entry_any"] = list(reversed(c["long"]["entry_any"]))
    assert spec_diff(b, c).count == 0


def test_describe_lists_names():
    b = base_spec()
    c = copy.deepcopy(b)
    c["long"]["stop_loss_atr_mult"] = 1.9
    assert "long.stop_loss" in spec_diff(b, c).describe()


def test_budget_constant_is_sane():
    assert 1 <= MAX_CHANGES_PER_ITERATION <= 3


# --------------------------- single-knob mutation --------------------------- #
@pytest.mark.parametrize("factory", [base_spec, a6_spec])
def test_mutate_one_knob_changes_at_most_one(factory):
    m = OptimizerMutations(engine=None)
    b = factory()
    for seed in range(60):
        random.seed(seed)
        c = m.mutate_one_knob(b)
        assert spec_diff(b, c).count <= 1, (seed, spec_diff(b, c).describe())


def test_mutate_one_knob_respects_corridor():
    m = OptimizerMutations(engine=None)
    b = a6_spec()
    for seed in range(60):
        random.seed(seed)
        c = m.mutate_one_knob(b)["short"]
        assert 1.8 <= c["stop_loss_atr_mult"] <= 2.2
        assert 1.3 <= c["take_profit_atr_mult"] <= 1.7
        assert 6 <= c["management"]["max_hold_candles"] <= 12


def test_mutate_one_knob_respects_rr_without_corridor():
    m = OptimizerMutations(engine=None)
    b = base_spec()
    for seed in range(60):
        random.seed(seed)
        c = m.mutate_one_knob(b)
        for side in ("long", "short"):
            s = c[side]["stop_loss_atr_mult"]
            t = c[side]["take_profit_atr_mult"]
            # RR must never be degraded by a single-knob step.
            assert t >= MUT_MIN_RR * s - 1e-9, (seed, side, s, t)
            # Only a knob that MOVED must land inside its allowed range.
            if s != b[side]["stop_loss_atr_mult"]:
                assert MUT_STOP_RANGE[0] <= s <= MUT_STOP_RANGE[1], (seed, side, s)
            if t != b[side]["take_profit_atr_mult"]:
                assert MUT_TAKE_RANGE[0] <= t <= MUT_TAKE_RANGE[1], (seed, side, t)


def test_mutate_one_knob_keeps_frozen_entries():
    m = OptimizerMutations(engine=None)
    b = a6_spec()
    for seed in range(30):
        random.seed(seed)
        c = m.mutate_one_knob(b)
        assert c["short"]["entry"] == b["short"]["entry"]


def test_mutate_one_knob_rsi_range_stays_valid():
    m = OptimizerMutations(engine=None)
    b = base_spec()
    for seed in range(80):
        random.seed(seed)
        c = m.mutate_one_knob(b)
        for side in ("long", "short"):
            for cond in c[side]["entry"]:
                if cond.get("type") == "range":
                    assert cond["max"] - cond["min"] >= 4.9, (seed, cond)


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


class StubEngine:
    def run_on_dataframe(self, *, df, **kw):
        trades = [{"result_pct": -1.0, "direction": "long"}] * 30
        return {"stats": {
            "total_trades": 30, "win_rate": 0.0, "total_pnl_pct": -30.0,
            "return_pct": -15.0, "max_drawdown_pct": 5.0, "profit_factor": 0.0,
            "avg_trade_pct": -1.0, "expectancy_pct": -1.0,
            "avg_win_pct": 0.0, "avg_loss_pct": 1.0,
            "long_trades": 30, "short_trades": 0,
        }, "trades": trades}


class StubCM:
    def get_state(self): return {"strategy_spec": default_strategy_spec()}
    def get_rules(self): return "r"
    def update_state(self, d): pass
    def update_rules(self, r): pass
    def save(self): pass


class StubMemory:
    def get(self, symbol): return StubCM()


class DummyReport:
    def __init__(self, root, symbol): self.path = Path("dummy.txt")
    def line(self, m): pass
    def section(self, t, d): pass


class StubAI:
    def __init__(self, specs):
        self.specs = list(specs)
        self.instructions = []

    def optimize_strategy(self, *, analysis_summary, current_spec, current_rules,
                          rejected_specs=None, extra_instruction=""):
        self.instructions.append(extra_instruction)
        if not self.specs:
            return None
        return {"strategy_spec": self.specs.pop(0),
                "new_rules": "r", "changes_summary": "stub"}


def test_run_rejects_over_budget_candidate_and_retries(tmp_path, monkeypatch):
    b = default_strategy_spec()

    over = copy.deepcopy(b)
    over["long"]["stop_loss_atr_mult"] = 1.9
    over["long"]["take_profit_atr_mult"] = 4.0
    over["long"]["management"]["max_hold_candles"] = 100
    over["filters"][0]["right"] = 25                      # 4 knobs

    small = copy.deepcopy(b)
    small["long"]["stop_loss_atr_mult"] = 1.7             # 1 knob

    df = make_df()
    ai = StubAI([over, small])
    opt = BacktestOptimizer(engine=StubEngine(), ai_client=ai, memory=StubMemory())

    monkeypatch.setattr(bo, "OptimizationReport", DummyReport)
    monkeypatch.setattr(opt.summary, "save_round", lambda **kw: None)
    monkeypatch.setattr(opt.data_utils, "load_prepared_dataframe",
                        lambda **kw: {"df": df, "candles_count": len(df)})

    result = opt.run(
        symbol="T", category="linear", max_iterations=2,
        initial_capital=1000.0, commission_pct=0.05,
        csv_path=str(tmp_path),
        start_date=df["timestamp"].iloc[0].to_pydatetime(),
        end_date=df["timestamp"].iloc[-1].to_pydatetime(),
        train_ratio=0.7, walk_forward_folds=3,
        phase0_screen=False, local_search_mutations=0,
        save_best_to_memory=False,
    )

    assert "error" not in result
    assert len(ai.instructions) == 2
    assert ai.instructions[0] == ""
    assert "CHANGE BUDGET EXCEEDED" in ai.instructions[1]
    assert result["history"][1]["spec"]["long"]["stop_loss_atr_mult"] == 1.7


def test_summary_exposes_change_budget():
    src = __import__("inspect").getsource(BacktestOptimizer._build_optimization_summary)
    assert "change_budget" in src

def test_single_knob_mutation_does_not_repair_out_of_bounds_base():
    """
    default_strategy_spec has stop 1.5 / take 3.5, outside MUT_*_RANGE.
    Repairing both would cost 2 knobs and break attribution, so untouched
    knobs are left alone. With take 3.5 the RR floor caps stop at 1.75,
    so MUT_STOP_RANGE and RR are mutually unsatisfiable for this base.
    """
    m = OptimizerMutations(engine=None)
    b = base_spec()
    assert b["long"]["stop_loss_atr_mult"] < MUT_STOP_RANGE[0]
    for seed in range(40):
        random.seed(seed)
        c = m.mutate_one_knob(b)
        assert spec_diff(b, c).count <= 1


def test_stop_becomes_movable_once_take_allows_it():
    """Self-healing: after take rises, the stop knob enters its legal range."""
    m = OptimizerMutations(engine=None)
    b = base_spec()
    for side in ("long", "short"):
        b[side]["take_profit_atr_mult"] = 6.0

    moved = []
    for seed in range(150):
        random.seed(seed)
        s = m.mutate_one_knob(b)["long"]["stop_loss_atr_mult"]
        if s != b["long"]["stop_loss_atr_mult"]:
            moved.append(s)

    assert moved, "stop knob never became movable"
    assert all(
        MUT_STOP_RANGE[0] <= s <= 6.0 / MUT_MIN_RR + 1e-9 for s in moved
    ), moved