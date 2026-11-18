"""
Unit tests for the strategy_spec sanitizer in the live trader.

Covered change:
  AutoTraderSymbol._sanitize_strategy_spec() normalizes the spec with
  strategy_spec.ensure_engine_defaults() - the SAME function used by coin
  initialization and by the optimizer - instead of inventing live-only
  defaults (max_hold_candles=48, trailing_atr_mult=2.0).

Run:  pytest tests/test_spec_sanitize_parity.py -q
"""
import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import trading.auto_trader as auto_trader
from trading.auto_trader import AutoTraderSymbol
from trading.position_manager import PositionManager
from backtest_engine import BacktestEngine
from strategy_spec import default_strategy_spec, ensure_engine_defaults

SIDES = ("long", "short")

# A neutral candle: it does not touch SL/TP, so only soft exits can fire.
CANDLE = {
    "timestamp": "2026-01-01 00:00:00+00:00",
    "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
    "atr_14": 1.0,
}


class FakeCoinMemory:
    """CoinMemory stub: state plus update/save counters."""

    def __init__(self, spec):
        self._state = {} if spec is None else {"strategy_spec": copy.deepcopy(spec)}
        self.update_calls = 0
        self.save_calls = 0

    def get_state(self):
        return copy.deepcopy(self._state)

    def update_state(self, updates):
        self.update_calls += 1
        self._state.update(copy.deepcopy(updates))

    def save(self):
        self.save_calls += 1

    @property
    def spec(self):
        return self._state.get("strategy_spec")


class FakeMemoryManager:
    def __init__(self, cm):
        self._cm = cm

    def get(self, symbol):
        return self._cm


class FakeTradeLogger:
    def __init__(self):
        self.events = []

    def log_event(self, event_type, message, details=None, group=None):
        self.events.append((event_type, message))


def make_trader(spec):
    """
    Builds AutoTraderSymbol WITHOUT __init__ (the real one opens state files
    and calls the exchange). The sanitizer only needs memory, symbol,
    trade_logger, log_lines and notify_fn.
    """
    cm = FakeCoinMemory(spec)
    trader = AutoTraderSymbol.__new__(AutoTraderSymbol)
    trader.symbol = "TESTUSDT"
    trader.memory = FakeMemoryManager(cm)
    trader.trade_logger = FakeTradeLogger()
    trader.log_lines = []
    trader.notifications = []
    trader.notify_fn = lambda msg, ntype: trader.notifications.append((msg, ntype))
    return trader, cm


@pytest.fixture
def raw_spec():
    """A 'legacy' spec: entries and ATR exits exist, management is missing."""
    spec = default_strategy_spec()
    for side in SIDES:
        spec[side].pop("management", None)
    spec.pop("risk_controls", None)
    return spec


# ---------------------------------------------------------------------------
# 1. A spec produced by INIT / optimizer must not be touched
# ---------------------------------------------------------------------------

def test_normalized_spec_is_left_untouched(raw_spec):
    trader, cm = make_trader(ensure_engine_defaults(raw_spec))
    before = copy.deepcopy(cm.spec)

    assert trader._sanitize_strategy_spec() is False
    assert cm.spec == before
    assert cm.update_calls == 0
    assert cm.save_calls == 0
    assert trader.trade_logger.events == []
    assert trader.notifications == []


def test_sanitize_is_idempotent(raw_spec):
    trader, cm = make_trader(raw_spec)

    assert trader._sanitize_strategy_spec() is True
    saved = copy.deepcopy(cm.spec)

    assert trader._sanitize_strategy_spec() is False
    assert cm.spec == saved
    assert cm.save_calls == 1


def test_model_values_are_preserved(raw_spec):
    spec = ensure_engine_defaults(raw_spec)
    spec["long"]["management"].update({
        "max_hold_candles": 8,
        "trailing_atr_mult": 2.5,
        "move_to_breakeven_at_tp_pct": 0.3,
    })
    trader, cm = make_trader(spec)

    assert trader._sanitize_strategy_spec() is False
    mgmt = cm.spec["long"]["management"]
    assert mgmt["max_hold_candles"] == 8
    assert mgmt["trailing_atr_mult"] == 2.5
    assert mgmt["move_to_breakeven_at_tp_pct"] == 0.3


# ---------------------------------------------------------------------------
# 2. A raw spec gets exactly the shared engine defaults
# ---------------------------------------------------------------------------

def test_raw_spec_gets_exactly_engine_defaults(raw_spec):
    trader, cm = make_trader(raw_spec)

    assert trader._sanitize_strategy_spec() is True
    assert cm.spec == ensure_engine_defaults(raw_spec)
    assert cm.update_calls == 1
    assert cm.save_calls == 1
    assert [e[0] for e in trader.trade_logger.events] == ["SPEC_SANITIZED"]
    assert trader.notifications[0][1] == "warning"


@pytest.mark.parametrize("side", SIDES)
def test_no_live_only_defaults(raw_spec, side):
    trader, cm = make_trader(raw_spec)
    trader._sanitize_strategy_spec()

    mgmt = cm.spec[side]["management"]
    assert mgmt["max_hold_candles"] == 120       # live-only path used 48
    assert mgmt["trailing_atr_mult"] is None     # live-only path forced 2.0


def test_risk_controls_filled_from_shared_defaults(raw_spec):
    trader, cm = make_trader(raw_spec)
    trader._sanitize_strategy_spec()

    assert cm.spec["risk_controls"] == ensure_engine_defaults(raw_spec)["risk_controls"]


@pytest.mark.parametrize("spec", [None, "not a dict", 42, []])
def test_missing_or_invalid_spec_is_safe(spec):
    trader, cm = make_trader(spec)

    assert trader._sanitize_strategy_spec() is False
    assert cm.save_calls == 0


def test_live_only_default_constants_are_gone():
    assert not hasattr(auto_trader, "DEFAULT_MAX_HOLD_CANDLES")
    assert not hasattr(auto_trader, "DEFAULT_TRAILING_ATR_MULT")


# ---------------------------------------------------------------------------
# 3. The diff helper reports what was filled in
# ---------------------------------------------------------------------------

def test_diff_lists_filled_fields(raw_spec):
    paths = AutoTraderSymbol._spec_default_diff(
        raw_spec, ensure_engine_defaults(raw_spec)
    )
    assert "long.management.max_hold_candles" in paths
    assert "short.management.max_hold_candles" in paths
    assert "risk_controls" in paths


def test_diff_is_empty_for_identical_specs(raw_spec):
    spec = ensure_engine_defaults(raw_spec)
    assert AutoTraderSymbol._spec_default_diff(spec, copy.deepcopy(spec)) == []


# ---------------------------------------------------------------------------
# 4. Parity: the same time-stop candle in backtest and live
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bars_held,expected_reason", [
    (48, ""),             # old live default closed here - backtest did not
    (120, "time_stop"),   # shared default closes here in BOTH paths
])
def test_time_stop_matches_backtest_after_sanitize(raw_spec, bars_held, expected_reason):
    trader, cm = make_trader(raw_spec)
    trader._sanitize_strategy_spec()
    side_spec = cm.spec["long"]

    engine_pos = BacktestEngine._open_position("long", dict(CANDLE), side_spec)
    engine_pos["bars_held"] = bars_held
    _, engine_reason = BacktestEngine._check_exit(engine_pos, CANDLE)

    live_pos = {
        "direction": "long",
        "entry_price": 100.0,
        "stop_loss": engine_pos["stop_loss"],
        "take_profit": engine_pos["take_profit"],
        "management": side_spec.get("management", {}),
        "bars_held": bars_held,
    }
    _, live_reason = PositionManager._check_management_exits(live_pos, CANDLE)

    assert engine_reason == expected_reason
    assert live_reason == engine_reason