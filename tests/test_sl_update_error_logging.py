"""
Unit tests: a rejected set_trading_stop must be logged with the exchange reason.

Covered change:
  the failure branch of _apply_management_to_position() used
  direction.UPPER() (no such str method) and raised AttributeError,
  which the outer try/except turned into a generic "Error managing position".
  Now it uses direction.upper() and logs the reason plus both SL prices.

Run:  pytest tests/test_sl_update_error_logging.py -q
"""
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trading.auto_trader import AutoTraderSymbol
from trading.executor import BybitExecutor

TS = datetime(2026, 11, 18, 12, 15, tzinfo=timezone.utc)

BE_MGMT = {
    "move_to_breakeven_at_tp_pct": 0.5,   # trigger 103 long / 97 short
    "breakeven_offset_pct": 0.1,          # breakeven 100.1 long / 99.9 short
}


class FakeExecutor:
    """Exchange stub: tickSize, real rounding, configurable set_trading_stop."""

    def __init__(self, ok=True, err="ok", tick=0.01):
        self.ok = ok
        self.err = err
        self.tick = tick
        self.stop_calls = []

    def get_instrument_info(self, symbol):
        if self.tick is None:
            return False, "instrument info unavailable"
        return True, {"tickSize": self.tick}

    @staticmethod
    def round_price(price, tick_size):
        return BybitExecutor.round_price(price, tick_size)

    def set_trading_stop(self, symbol, stop_loss=None, take_profit=None):
        self.stop_calls.append((stop_loss, take_profit))
        return self.ok, self.err


def make_trader(executor=None):
    """AutoTraderSymbol WITHOUT __init__: no files, no network."""
    t = AutoTraderSymbol.__new__(AutoTraderSymbol)
    t.symbol = "TESTUSDT"
    t.executor = executor if executor is not None else FakeExecutor()
    t.events = []
    t.sl_updates = []
    t.trade_logger = SimpleNamespace(
        log_event=lambda et, msg, details=None, group=None: t.events.append((et, msg)),
        log_sl_update=lambda **kw: t.sl_updates.append(kw),
    )
    t.log_lines = []
    t.notify_fn = lambda msg, ntype: None
    t.saved = []
    t._save_state = lambda: t.saved.append(1)
    t.position_manager = SimpleNamespace(
        positions=[],
        check_soft_exit=lambda pos, candle: (None, ""),
    )
    return t


def make_position(direction="long"):
    if direction == "long":
        return {
            "position_id": "p1", "direction": "long", "entry_price": 100.0,
            "stop_loss": 97.0, "take_profit": 106.0, "management": dict(BE_MGMT),
        }
    return {
        "position_id": "p1", "direction": "short", "entry_price": 100.0,
        "stop_loss": 103.0, "take_profit": 94.0, "management": dict(BE_MGMT),
    }


def candle(direction="long", close=None):
    """Candle that touches the breakeven trigger and closes on the safe side."""
    if direction == "long":
        return {
            "timestamp": TS, "high": 103.5, "low": 99.0,
            "close": 102.0 if close is None else close, "atr_14": 1.0,
        }
    return {
        "timestamp": TS, "high": 100.5, "low": 96.5,
        "close": 99.0 if close is None else close, "atr_14": 1.0,
    }


# ---------------------------------------------------------------------------
# 1. Rejection: the reason reaches the log, nothing is changed
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("direction,attempted,kept", [
    ("long", 100.1, 97.0),
    ("short", 99.9, 103.0),
])
def test_exchange_rejection_is_logged_and_sl_is_unchanged(direction, attempted, kept):
    reason = "ErrCode 10001: stop loss is on the wrong side of LastPrice"
    trader = make_trader(FakeExecutor(ok=False, err=reason))
    pos = make_position(direction)

    trader._apply_management_to_position(pos, candle(direction))  # must not raise

    errors = [msg for et, msg in trader.events if et == "ERROR"]
    assert len(errors) == 1
    assert reason in errors[0]
    assert f"({direction.upper()})" in errors[0]

    assert pos["stop_loss"] == pytest.approx(kept)
    assert trader.saved == []
    assert trader.sl_updates == []

    assert len(trader.executor.stop_calls) == 1
    sent_sl, sent_tp = trader.executor.stop_calls[0]
    assert sent_sl == pytest.approx(attempted)
    assert sent_tp == pytest.approx(pos["take_profit"])


def test_error_message_shows_attempted_and_kept_sl():
    trader = make_trader(FakeExecutor(ok=False, err="rejected by exchange"))
    pos = make_position("long")

    trader._apply_management_to_position(pos, candle("long"))

    msg = [m for et, m in trader.events if et == "ERROR"][0]
    assert "Attempted SL=100.1000" in msg
    assert "keeping 97.0000" in msg
    assert "Will retry on the next candle" in msg


# ---------------------------------------------------------------------------
# 2. The success path is intact
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("direction,new_sl", [
    ("long", 100.1),
    ("short", 99.9),
])
def test_success_updates_sl_and_writes_sl_update(direction, new_sl):
    trader = make_trader(FakeExecutor(ok=True, err="ok"))
    pos = make_position(direction)
    old_sl = pos["stop_loss"]

    trader._apply_management_to_position(pos, candle(direction))

    assert pos["stop_loss"] == pytest.approx(new_sl)
    assert [et for et, _ in trader.events] == ["MGMT"]
    assert trader.saved == [1]
    assert len(trader.sl_updates) == 1
    update = trader.sl_updates[0]
    assert update["old_sl"] == pytest.approx(old_sl)
    assert update["new_sl"] == pytest.approx(new_sl)
    assert update["reason"] == "breakeven"


# ---------------------------------------------------------------------------
# 3. Through the real caller: no generic "Error managing position"
# ---------------------------------------------------------------------------

def test_live_management_reports_the_reason_not_a_generic_error(caplog):
    reason = "ErrCode 10001: wrong side of price"
    trader = make_trader(FakeExecutor(ok=False, err=reason))
    pos = make_position("long")
    trader.position_manager.positions = [pos]

    with caplog.at_level(logging.ERROR):
        trader._apply_live_management(candle("long"))

    assert "Error managing position" not in caplog.text
    assert any(et == "ERROR" and reason in msg for et, msg in trader.events)
    assert pos["stop_loss"] == pytest.approx(97.0)
    assert pos["_last_managed_candle_ts"] == TS


# ---------------------------------------------------------------------------
# 4. Neighbouring guards still prevent a useless exchange call
# ---------------------------------------------------------------------------

def test_tick_size_unavailable_skips_the_exchange_call():
    trader = make_trader(FakeExecutor(ok=True, tick=None))
    pos = make_position("long")

    trader._apply_management_to_position(pos, candle("long"))

    assert trader.executor.stop_calls == []
    assert pos["stop_loss"] == pytest.approx(97.0)
    assert any(
        et == "ERROR" and "tickSize unavailable" in msg
        for et, msg in trader.events
    )


def test_stop_above_close_is_skipped_before_sending():
    trader = make_trader(FakeExecutor(ok=True))
    pos = make_position("long")

    # High touched the trigger, but the candle closed BELOW breakeven.
    trader._apply_management_to_position(pos, candle("long", close=99.8))

    assert trader.executor.stop_calls == []
    assert pos["stop_loss"] == pytest.approx(97.0)
    assert any(
        et == "MGMT" and "SL skipped" in msg
        for et, msg in trader.events
    )