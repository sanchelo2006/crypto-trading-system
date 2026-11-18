"""
Unit tests for market-only entries in the live trader.

Covered change:
  the Post-Only limit branch was removed from _open_position_from_signal()
  and _should_use_limit_entry() was deleted. The backtest always fills at the
  open of the next candle with taker commission, so live must do the same.
  _monitor_pending_limit_orders() stays to resolve orders from older runs.

Run:  pytest tests/test_market_entry_only.py -q
"""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trading.auto_trader import AutoTraderConfig, AutoTraderSymbol


def utc(hour, minute, second=0):
    return datetime(2026, 11, 18, hour, minute, second, tzinfo=timezone.utc)


class FakeExecutor:
    """Exchange stub: price, sizing, order status, cancel tracking."""

    def __init__(self, price=100.0, qty=1.0, size_ok=True):
        self.price = price
        self.qty = qty
        self.size_ok = size_ok
        self.cancel_calls = []
        self.order_status = {"orderStatus": "New"}

    def get_ticker_price(self, symbol):
        if self.price is None:
            return False, None
        return True, self.price

    def calculate_position_size(self, *, symbol, capital_usdt, leverage, entry_price):
        if not self.size_ok:
            return False, "notional 3.2 USDT < min 5 USDT"
        return True, self.qty

    def cancel_order(self, symbol, order_id):
        self.cancel_calls.append((symbol, order_id))
        return True, None

    def get_order_info(self, symbol, order_id):
        return True, dict(self.order_status)


class FakePositionManager:
    """Records which entry API the trader used."""

    def __init__(self):
        self.positions = []
        self.market_calls = []
        self.limit_calls = []
        self.finalize_calls = []

    def open_position(self, **kwargs):
        self.market_calls.append(kwargs)
        self.positions.append({
            "position_id": "p1",
            "direction": kwargs["direction"],
            "qty": kwargs["qty"],
            "entry_price": kwargs["current_price"],
        })
        return True, None

    def open_position_limit(self, **kwargs):
        self.limit_calls.append(kwargs)
        return True, "ord-1", 100.0

    def finalize_limit_entry(self, **kwargs):
        self.finalize_calls.append(kwargs)
        return True, None


class FakeTradeLogger:
    def __init__(self):
        self.events = []

    def log_event(self, event_type, message, details=None, group=None):
        self.events.append((event_type, message))


def make_trader(price=100.0, qty=1.0, size_ok=True):
    """
    AutoTraderSymbol WITHOUT __init__ (the real one opens state files and
    calls the exchange). _save_state / stop are stubbed so nothing is written.
    """
    trader = AutoTraderSymbol.__new__(AutoTraderSymbol)
    trader.symbol = "TESTUSDT"
    trader.cfg = AutoTraderConfig(symbol="TESTUSDT")
    trader.allocated_capital = 1000.0
    trader.executor = FakeExecutor(price=price, qty=qty, size_ok=size_ok)
    trader.position_manager = FakePositionManager()
    trader.trade_logger = FakeTradeLogger()
    trader.log_lines = []
    trader.notifications = []
    trader.notify_fn = lambda msg, ntype: trader.notifications.append((msg, ntype))
    trader.last_candle_time = utc(12, 0)
    trader._pending_limit_orders = []
    trader.save_calls = []
    trader._save_state = lambda: trader.save_calls.append(1)
    trader.stopped = []
    trader.stop = lambda **kw: trader.stopped.append(kw)
    return trader


def make_signal(direction="long"):
    return {
        "direction": direction,
        "side_spec": {
            "stop_loss_atr_mult": 3.0,
            "take_profit_atr_mult": 6.0,
            "management": {},
        },
        "reasons": ["test signal"],
    }


def make_pending_order(age_sec, order_id="ord-1"):
    """A limit order left over from an older run."""
    return {
        "order_id": order_id,
        "direction": "long",
        "qty": 1.0,
        "price": 100.0,
        "side_spec": {"management": {}},
        "reasons": ["legacy"],
        "indicators": {"close": 100.0, "atr_14": 1.0},
        "candle_ts": utc(12, 0),
        "placed_at": datetime.now(timezone.utc) - timedelta(seconds=age_sec),
    }


# ---------------------------------------------------------------------------
# 1. Every signal goes to market
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("atr", [0.1, 0.8, 0.9, 3.0, None])
def test_signal_always_opens_market_position(atr):
    # ATR 3.0 on close 100 = 3% -> the old code placed a Post-Only limit here.
    trader = make_trader()
    indicators = {"close": 100.0, "timestamp": utc(12, 0)}
    if atr is not None:
        indicators["atr_14"] = atr

    trader._open_position_from_signal(make_signal("long"), indicators)

    pm = trader.position_manager
    assert len(pm.market_calls) == 1
    assert pm.limit_calls == []
    assert trader._pending_limit_orders == []
    assert [e[0] for e in trader.trade_logger.events] == ["OPEN"]


def test_market_entry_uses_ticker_price_and_signal_candle():
    trader = make_trader(price=123.45, qty=2.5)
    trader.last_candle_time = utc(12, 15)
    signal = make_signal("short")

    trader._open_position_from_signal(signal, {"close": 100.0, "atr_14": 3.0})

    call = trader.position_manager.market_calls[0]
    assert call["direction"] == "short"
    assert call["qty"] == 2.5
    assert call["current_price"] == 123.45
    assert call["entry_candle_ts"] == utc(12, 15)
    assert call["side_spec"] is signal["side_spec"]


def test_limit_entry_helper_is_gone():
    assert not hasattr(AutoTraderSymbol, "_should_use_limit_entry")


# ---------------------------------------------------------------------------
# 2. Early returns are still intact
# ---------------------------------------------------------------------------

def test_too_small_order_does_not_open_anything():
    trader = make_trader(size_ok=False)

    trader._open_position_from_signal(make_signal(), {"close": 100.0, "atr_14": 3.0})

    assert trader.position_manager.market_calls == []
    assert trader.position_manager.limit_calls == []
    assert [e[0] for e in trader.trade_logger.events] == ["ORDER_TOO_SMALL"]


def test_missing_price_does_not_open_anything():
    trader = make_trader(price=None)

    trader._open_position_from_signal(make_signal(), {"close": 100.0, "atr_14": 3.0})

    assert trader.position_manager.market_calls == []
    assert [e[0] for e in trader.trade_logger.events] == ["ERROR"]


# ---------------------------------------------------------------------------
# 3. Legacy limit orders are still resolved
# ---------------------------------------------------------------------------

def test_legacy_order_is_cancelled_after_timeout():
    trader = make_trader()
    trader._pending_limit_orders = [make_pending_order(age_sec=901)]

    trader._monitor_pending_limit_orders()

    assert trader.executor.cancel_calls == [("TESTUSDT", "ord-1")]
    assert trader._pending_limit_orders == []
    assert [e[0] for e in trader.trade_logger.events] == ["ORDER_TIMEOUT"]


def test_fresh_legacy_order_keeps_waiting():
    trader = make_trader()
    trader.executor.order_status = {"orderStatus": "New"}
    trader._pending_limit_orders = [make_pending_order(age_sec=60)]

    trader._monitor_pending_limit_orders()

    assert trader.executor.cancel_calls == []
    assert len(trader._pending_limit_orders) == 1


def test_filled_legacy_order_is_finalized():
    trader = make_trader()
    trader.executor.order_status = {
        "orderStatus": "Filled",
        "cumExecQty": "1.5",
        "avgPrice": "99.5",
    }
    trader._pending_limit_orders = [make_pending_order(age_sec=120)]

    trader._monitor_pending_limit_orders()

    assert len(trader.position_manager.finalize_calls) == 1
    call = trader.position_manager.finalize_calls[0]
    assert call["qty"] == 1.5
    assert call["entry_price"] == 99.5
    assert call["order_id"] == "ord-1"
    assert trader._pending_limit_orders == []


def test_exchange_cancelled_legacy_order_is_dropped():
    trader = make_trader()
    trader.executor.order_status = {"orderStatus": "Cancelled"}
    trader._pending_limit_orders = [make_pending_order(age_sec=60)]

    trader._monitor_pending_limit_orders()

    assert trader._pending_limit_orders == []
    assert [e[0] for e in trader.trade_logger.events] == ["ORDER_CANCELLED"]