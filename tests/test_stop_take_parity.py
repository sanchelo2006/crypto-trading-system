"""
Unit tests for the unified SL/TP calculation (backtest must equal live).

Covered change:
  strategy_spec.compute_stop_take()   - single formula for both paths;
  BacktestEngine._open_position()     - uses it (behaviour unchanged);
  PositionManager._compute_tp_sl()    - uses atr_14 (NOT atr_14_4h),
                                        no 2.5% / 10% caps,
                                        rounds to tickSize only.

Run:  pytest tests/test_stop_take_parity.py -q
"""
import sys
from pathlib import Path

import pytest

# Tests must work even without conftest.py.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strategy_spec import compute_stop_take
from backtest_engine import BacktestEngine
from trading.executor import BybitExecutor
from trading.position_manager import PositionManager

SIDES = ("long", "short")


class FakeExecutor:
    """Executor stub: instrument info + the real price rounding, no network."""

    def __init__(self, tick_size=None):
        self._tick_size = tick_size

    def get_instrument_info(self, symbol):
        if self._tick_size is None:
            return False, "instrument info unavailable"
        return True, {"tickSize": self._tick_size}

    @staticmethod
    def round_price(price, tick_size):
        return BybitExecutor.round_price(price, tick_size)


def make_side_spec(stop_mult=3.0, tp_mult=6.0, stop_pct=2.0, tp_pct=(4.0,)):
    """Builds a minimal side block of strategy_spec."""
    spec = {
        "stop_loss_pct": stop_pct,
        "take_profit_pct": list(tp_pct),
        "management": {},
    }
    if stop_mult is not None:
        spec["stop_loss_atr_mult"] = stop_mult
    if tp_mult is not None:
        spec["take_profit_atr_mult"] = tp_mult
    return spec


def engine_levels(direction, entry, atr, side_spec):
    """SL/TP as computed by the backtest engine."""
    row = {"close": entry, "timestamp": "2026-01-01 00:00:00+00:00"}
    if atr is not None:
        row["atr_14"] = atr
    pos = BacktestEngine._open_position(direction, row, side_spec)
    return pos["stop_loss"], pos["take_profit"]


def live_levels(direction, entry, indicators, side_spec, tick_size=None):
    """SL/TP as computed by the live position manager."""
    pm = PositionManager(FakeExecutor(tick_size), "TESTUSDT")
    return pm._compute_tp_sl(direction, entry, side_spec, indicators)


# ---------------------------------------------------------------------------
# 1. The shared formula
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("direction,expected", [
    ("long", (97.0, 106.0)),
    ("short", (103.0, 94.0)),
])
def test_atr_multipliers(direction, expected):
    spec = make_side_spec(stop_mult=3.0, tp_mult=6.0)
    assert compute_stop_take(direction, 100.0, spec, 1.0) == pytest.approx(expected)


@pytest.mark.parametrize("atr", [None, 0.0, -1.0, float("nan")])
@pytest.mark.parametrize("direction,expected", [
    ("long", (98.0, 104.0)),
    ("short", (102.0, 96.0)),
])
def test_percent_fallback_without_valid_atr(atr, direction, expected):
    spec = make_side_spec(stop_pct=2.0, tp_pct=[4.0])
    assert compute_stop_take(direction, 100.0, spec, atr) == pytest.approx(expected)


def test_take_falls_back_to_percent_when_multiplier_missing():
    spec = make_side_spec(stop_mult=3.0, tp_mult=None, tp_pct=[5.0])
    assert compute_stop_take("long", 100.0, spec, 1.0) == pytest.approx((97.0, 105.0))


def test_empty_take_profit_list_uses_default_three_percent():
    spec = make_side_spec(stop_mult=None, tp_mult=None, stop_pct=2.0, tp_pct=[])
    assert compute_stop_take("long", 100.0, spec, None) == pytest.approx((98.0, 103.0))


# ---------------------------------------------------------------------------
# 2. Live specifics: 15m ATR, no caps
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("direction,expected", [
    ("long", (97.0, 106.0)),
    ("short", (103.0, 94.0)),
])
def test_live_uses_15m_atr_and_ignores_4h(direction, expected):
    spec = make_side_spec(stop_mult=3.0, tp_mult=6.0)
    indicators = {"atr_14": 1.0, "atr_14_4h": 5.0}
    assert live_levels(direction, 100.0, indicators, spec) == pytest.approx(expected)


@pytest.mark.parametrize("direction,expected", [
    ("long", (94.0, 116.0)),
    ("short", (106.0, 84.0)),
])
def test_live_does_not_cap_stop_and_take(direction, expected):
    # ATR = 2% of price -> stop 6%, take 16%. Old code cut them to 2.5% / 10%.
    spec = make_side_spec(stop_mult=3.0, tp_mult=8.0)
    indicators = {"atr_14": 2.0}
    assert live_levels(direction, 100.0, indicators, spec) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# 3. Parity: backtest == live
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("direction", SIDES)
@pytest.mark.parametrize("atr", [1.0, 0.3333, 2.0, None, float("nan")])
def test_engine_and_live_produce_identical_levels(direction, atr):
    spec = make_side_spec(stop_mult=3.0, tp_mult=6.0, stop_pct=2.0, tp_pct=[4.0])
    indicators = {} if atr is None else {"atr_14": atr}
    # tick_size=None -> instrument info unavailable -> no rounding, no crash.
    assert live_levels(direction, 100.0, indicators, spec) == pytest.approx(
        engine_levels(direction, 100.0, atr, spec), abs=1e-9
    )


def test_live_rounds_levels_to_tick_size():
    spec = make_side_spec(stop_mult=3.0, tp_mult=6.0)
    indicators = {"atr_14": 0.3333}

    stop, take = live_levels("long", 100.0, indicators, spec, tick_size=0.01)
    assert (stop, take) == (99.0, 101.99)

    raw_stop, raw_take = engine_levels("long", 100.0, 0.3333, spec)
    assert (raw_stop, raw_take) == pytest.approx((99.0001, 101.9998), abs=1e-6)