"""
Unit tests: no new entry on the candle where a position was closed.

Covered change:
  AutoTraderSymbol._last_exit_candle_ts + _candle_open_from_unix();
  it is set in _register_closed_position (exchange fill time),
  _close_by_soft_exit and _close_all_positions (current candle),
  and checked in _loop_iteration before _process_signals.

  The backtest does `continue` after closing a trade, so it never looks for
  a new entry on the exit candle. Live must behave the same.

Run:  pytest tests/test_exit_candle_block.py -q
"""
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trading.auto_trader import AutoTraderSymbol


def utc(hour, minute, second=0):
    return datetime(2026, 11, 18, hour, minute, second, tzinfo=timezone.utc)


C0 = utc(12, 0)
C1 = utc(12, 15)
C2 = utc(12, 30)


def base_trader(last_candle_time):
    """AutoTraderSymbol WITHOUT __init__: no files, no network."""
    t = AutoTraderSymbol.__new__(AutoTraderSymbol)
    t.symbol = "TESTUSDT"
    t.last_candle_time = last_candle_time
    t._last_exit_candle_ts = None
    t._consecutive_losses = 0
    t._recent_loss_flags = []
    t._cooldown_remaining = 0
    t._consumed_closed_pnl_ids = set()
    t._taker_fee_pct = 0.055
    t._pending_limit_orders = []
    t.events = []
    t.trades_logged = []
    t.trade_logger = SimpleNamespace(
        log_event=lambda et, msg, details=None, group=None: t.events.append((et, msg)),
        log_trade=lambda trade: t.trades_logged.append(trade),
    )
    t.log_lines = []
    t.notify_fn = lambda msg, ntype: None
    t.saved = []
    t._save_state = lambda: t.saved.append(1)
    t.recorded = []
    t.risk_manager = SimpleNamespace(
        record_closed_trade=lambda pct, value: t.recorded.append((pct, value)),
        _check_rollover=lambda: None,
        should_stop_daily=lambda unrealized: False,
        should_optimize_monthly=lambda: False,
    )
    t._get_risk_controls = lambda: {"enabled": False}
    t.position_manager = SimpleNamespace(positions=[])
    return t


def loop_trader(candle_time, exit_candle_ts=None):
    """Trader ready for one _loop_iteration() call using the candle cache."""
    t = base_trader(candle_time)
    t.is_optimizing = False
    t.status_message = ""
    t.last_processed_candle_time = None
    t.candles_processed = 0
    t.last_price = None
    t.last_indicators_summary = ""
    t.last_iteration_utc = None
    t._cached_indicators = {"close": 100.0, "timestamp": candle_time}
    t._cached_prev_indicators = {}
    t._cached_candle_time = candle_time
    t._last_exit_candle_ts = exit_candle_ts
    t._needs_fresh_candles = lambda now: False       # cache only, no download
    t._monitor_positions = lambda indicators=None: None
    t._monitor_pending_limit_orders = lambda: None
    t.processed = []
    t._process_signals = lambda ind, prev: t.processed.append(ind)
    return t


def long_position():
    return {
        "position_id": "p1",
        "direction": "long",
        "entry_price": 100.0,
        "qty": 1.0,
        "entry_time": C0,
        "stop_loss": 97.0,
        "take_profit": 106.0,
    }


# ---------------------------------------------------------------------------
# 1. Candle flooring
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("moment,expected", [
    (utc(12, 7, 33), C0),
    (utc(12, 15, 0), C1),
    (utc(12, 59, 59), utc(12, 45)),
])
def test_candle_open_from_unix(moment, expected):
    assert AutoTraderSymbol._candle_open_from_unix(
        moment.timestamp()
    ) == expected.timestamp()


# ---------------------------------------------------------------------------
# 2. The gate in _loop_iteration
# ---------------------------------------------------------------------------

def test_entry_is_blocked_on_the_exit_candle():
    trader = loop_trader(C0, exit_candle_ts=C0.timestamp())

    trader._loop_iteration()

    assert trader.processed == []
    assert trader.candles_processed == 1
    assert trader.last_processed_candle_time == C0
    assert any(
        et == "SIGNAL_CHECK" and "no new entry" in msg
        for et, msg in trader.events
    )


def test_entry_is_allowed_on_the_next_candle():
    trader = loop_trader(C1, exit_candle_ts=C0.timestamp())

    trader._loop_iteration()

    assert len(trader.processed) == 1


def test_entry_is_allowed_when_nothing_was_closed():
    trader = loop_trader(C0, exit_candle_ts=None)

    trader._loop_iteration()

    assert len(trader.processed) == 1


# ---------------------------------------------------------------------------
# 3. Where the exit candle is taken from
# ---------------------------------------------------------------------------

def test_soft_exit_records_the_current_candle():
    trader = base_trader(C1)
    trade = {
        "direction": "long", "qty": 1.0, "entry_price": 100.0,
        "exit_price": 100.5, "result_pct": 0.4,
    }
    trader.position_manager.close_position = (
        lambda pos, reason, current_price=None: (True, trade)
    )

    trader._close_by_soft_exit({"direction": "long"}, "time_stop", 100.5)

    assert trader._last_exit_candle_ts == C1.timestamp()


def test_hard_exit_uses_the_fill_candle_not_the_detection_candle():
    trader = base_trader(C2)                 # closure noticed on the 12:30 candle
    fill = utc(12, 7, 33)                    # stop actually hit inside 12:00
    trader.executor = SimpleNamespace(
        get_closed_pnl=lambda symbol, limit=20: (True, [{
            "orderId": "o1",
            "side": "Buy",
            "qty": "1.0",
            "updatedTime": str(int(fill.timestamp() * 1000)),
            "closedPnl": "-3.0",
            "avgExitPrice": "97.0",
            "avgEntryPrice": "100.0",
        }]),
        get_ticker_price=lambda symbol: (True, 96.0),
    )
    position = long_position()
    trader.position_manager.positions = [position]

    trader._register_closed_position(position)

    assert trader._last_exit_candle_ts == C0.timestamp()


def test_hard_exit_without_closed_pnl_falls_back_to_the_last_candle():
    trader = base_trader(C1)
    trader.executor = SimpleNamespace(
        get_closed_pnl=lambda symbol, limit=20: (False, "api error"),
        get_ticker_price=lambda symbol: (True, 96.0),
    )
    position = long_position()
    trader.position_manager.positions = [position]

    trader._register_closed_position(position)

    assert trader._last_exit_candle_ts == C1.timestamp()


# ---------------------------------------------------------------------------
# 4. Forced / manual close
# ---------------------------------------------------------------------------

def test_close_all_records_the_exit_candle():
    trader = base_trader(C1)
    trade = {"direction": "long", "qty": 1.0,
             "entry_price": 100.0, "result_pct": -1.0}
    trader.position_manager.positions = [{"position_id": "p1"}]
    trader.position_manager.close_all_positions = lambda reason="manual": [trade]

    trader._close_all_positions(reason="manual_from_ui")

    assert trader._last_exit_candle_ts == C1.timestamp()


def test_close_all_without_trades_does_not_block_the_next_entry():
    trader = base_trader(C1)
    trader.position_manager.positions = [{"position_id": "p1"}]
    trader.position_manager.close_all_positions = lambda reason="manual": []

    trader._close_all_positions(reason="manual_from_ui")

    assert trader._last_exit_candle_ts is None