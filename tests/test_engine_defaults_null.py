"""
Contract for ensure_engine_defaults() management semantics.

  * ABSENT key      -> filled with the engine default;
  * explicit null   -> preserved (deliberate "disabled");
  * explicit False/0-> preserved;
  * idempotent;
  * the A6 laboratory exit profile survives every optimizer path.
"""
import copy

import pytest

from strategy_spec import ensure_engine_defaults, default_strategy_spec
from optimization.archetypes import ARCHETYPES
from optimization.backtest_optimizer import BacktestOptimizer
from optimization.optimizer_mutations import OptimizerMutations
from optimization.benchmark import A6_BENCHMARK_NAME, build_a6_spec


def spec_with_mgmt(mgmt):
    return {
        "long": {
            "entry": [],
            "stop_loss_atr_mult": 3.0,
            "take_profit_atr_mult": 6.0,
            "management": dict(mgmt),
        }
    }


def raw_a6():
    for arch in ARCHETYPES:
        if arch["name"] == A6_BENCHMARK_NAME:
            return arch["build"](arch["grid"]()[0])
    return None


# --------------------------- fill semantics --------------------------- #
def test_absent_keys_are_filled():
    out = ensure_engine_defaults(spec_with_mgmt({}))
    mgmt = out["long"]["management"]
    ref = default_strategy_spec()["long"]["management"]
    for key, value in ref.items():
        assert mgmt[key] == value, key


def test_explicit_null_is_preserved():
    out = ensure_engine_defaults(
        spec_with_mgmt({"move_to_breakeven_at_tp_pct": None})
    )
    mgmt = out["long"]["management"]
    assert mgmt["move_to_breakeven_at_tp_pct"] is None
    assert mgmt["max_hold_candles"] == 120      # others still filled


def test_explicit_false_is_preserved():
    out = ensure_engine_defaults(
        spec_with_mgmt({"exit_on_level_failure": False,
                        "exit_on_trend_loss": False})
    )
    mgmt = out["long"]["management"]
    assert mgmt["exit_on_level_failure"] is False
    assert mgmt["exit_on_trend_loss"] is False


def test_explicit_zero_is_preserved():
    out = ensure_engine_defaults(spec_with_mgmt({"breakeven_offset_pct": 0.0}))
    assert out["long"]["management"]["breakeven_offset_pct"] == 0.0


def test_null_time_stop_is_preserved():
    out = ensure_engine_defaults(spec_with_mgmt({"max_hold_candles": None}))
    assert out["long"]["management"]["max_hold_candles"] is None


def test_idempotent_with_explicit_nulls():
    spec = spec_with_mgmt({"move_to_breakeven_at_tp_pct": None,
                           "trailing_atr_mult": None})
    once = ensure_engine_defaults(spec)
    twice = ensure_engine_defaults(once)
    assert once == twice


def test_input_not_mutated():
    spec = spec_with_mgmt({"move_to_breakeven_at_tp_pct": None})
    before = copy.deepcopy(spec)
    ensure_engine_defaults(spec)
    assert spec == before


# --------------------------- non-management unchanged --------------------------- #
def test_atr_mults_added_only_when_both_absent():
    spec = {"long": {"entry": []}}
    out = ensure_engine_defaults(spec)
    assert out["long"]["stop_loss_atr_mult"] > 0
    assert out["long"]["take_profit_atr_mult"] > 0


def test_pct_only_spec_gets_no_atr_mults():
    spec = {"long": {"entry": [], "stop_loss_pct": 2.0,
                     "take_profit_pct": [4.0]}}
    out = ensure_engine_defaults(spec)
    assert "stop_loss_atr_mult" not in out["long"]
    assert "take_profit_atr_mult" not in out["long"]


def test_risk_controls_added_when_absent():
    out = ensure_engine_defaults(spec_with_mgmt({}))
    assert isinstance(out["risk_controls"], dict)
    assert out["risk_controls"]["enabled"] is True


# --------------------------- A6 survives every path --------------------------- #
def test_a6_profile_survives_defaults():
    out = ensure_engine_defaults(raw_a6())
    mgmt = out["short"]["management"]
    assert mgmt["move_to_breakeven_at_tp_pct"] is None
    assert mgmt["trailing_atr_mult"] is None
    assert mgmt["max_hold_candles"] == 8
    assert out["short"]["stop_loss_atr_mult"] == 2.0
    assert out["short"]["take_profit_atr_mult"] == 1.5


def test_a6_profile_survives_defaults_then_corridor_then_defaults():
    base = ensure_engine_defaults(raw_a6())
    cand = copy.deepcopy(base)
    cand["short"]["management"]["move_to_breakeven_at_tp_pct"] = 0.5
    cand["short"]["management"]["trailing_atr_mult"] = 3.0
    cand = BacktestOptimizer._enforce_exit_corridor(cand, base)
    cand = ensure_engine_defaults(cand)          # the AI-path order
    mgmt = cand["short"]["management"]
    assert mgmt["move_to_breakeven_at_tp_pct"] is None
    assert mgmt["trailing_atr_mult"] is None
    assert 1.8 <= cand["short"]["stop_loss_atr_mult"] <= 2.2
    assert 1.3 <= cand["short"]["take_profit_atr_mult"] <= 1.7