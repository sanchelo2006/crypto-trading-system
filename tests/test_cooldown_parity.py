"""
Unit tests: the live cooldown skips exactly as many candles as the backtest.

Covered change:
  AutoTraderSymbol._activate_cooldown(controls) sets
  _cooldown_remaining = max(0, pause - 1) and is called from BOTH
  _close_by_soft_exit() and _register_closed_position().

  The engine sets cooldown_until_index = exit_candle + pause and skips while
  index < cooldown_until_index -> pause - 1 candles. Live decrements before
  looking for a signal, so it must start one lower.

Run:  pytest tests/test_cooldown_parity.py -q
"""
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest_engine import BacktestEngine
from trading.auto_trader import AutoTraderSymbol


def utc(hour, minute, second=0):
    return datetime(2026, 11, 18, hour, minute, second, tzinfo=timezone.utc)


def make_controls(pause):
    return {
        "enabled": True,
        "max_consecutive_losses": 1,      # pause after the FIRST loss
        "pause_candles_after_losses": pause,
        "max_losses_in_window": 99,       # window rule must not interfere
        "loss_window_trades": 10,
    }


def make_spec(pause):
    return {
        "long": {
            "entry": [{"type": "compare", "left": "rsi_14", "op": ">", "right": 50}],
            "stop_loss_atr_mult": 3.0,    # SL = 97 for entry 100 with ATR 1
            "take_profit_atr_mult": 6.0,
            "management": {},
        },
        "filters": [],
        "risk_controls": make_controls(pause),
    }


def make_trader(controls=None):
    """AutoTraderSymbol WITHOUT __init__: no files, no network."""
    t = AutoTraderSymbol.__new__(AutoTraderSymbol)
    t.symbol = "TESTUSDT"
    t._cooldown_remaining = 0
    t._consecutive_losses = 0
    t._recent_loss_flags = []
    t._consumed_closed_pnl_ids = set()
    t._taker_fee_pct = 0.0
    t.last_candle_time = None
    t.events = []
    t.trade_logger = SimpleNamespace(
        log_event=lambda et, msg, details=None, group=None: t.events.append((et, msg)),
        log_trade=lambda trade: None,
    )
    t.log_lines = []
    t.notify_fn = lambda msg, ntype: None
    t._save_state = lambda: None
    t.risk_manager = SimpleNamespace(record_closed_trade=lambda pct, value: None)
    t.controls = controls if controls is not None else {"enabled": False}
    t._get_risk_controls = lambda: t.controls
    t.position_manager = SimpleNamespace(positions=[])
    t.memory = SimpleNamespace(
        get=lambda symbol: SimpleNamespace(
            get_state=lambda: {"strategy_spec": make_spec(5)}
        )
    )
    t._log_signal_diagnostics = lambda *a, **kw: None
    t.detected = []

    def detect(**kwargs):
        t.detected.append(1)
        return []

    t.signal_detector = SimpleNamespace(detect_signals=detect)
    return t


# ---------------------------------------------------------------------------
# 1. The counter arithmetic
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("pause,expected", [
    (32, 31), (96, 95), (5, 4), (2, 1), (1, 0),
])
def test_activate_cooldown_matches_engine_arithmetic(pause, expected):
    trader = make_trader(make_controls(pause))
    trader._activate_cooldown(trader.controls)
    assert trader._cooldown_remaining == expected


def test_activate_cooldown_logs_the_counter():
    trader = make_trader(make_controls(32))
    trader._activate_cooldown(trader.controls)
    assert ("COOLDOWN_ACTIVATED", "Activated pause for 31 candles") in trader.events


def test_missing_pause_value_is_safe():
    trader = make_trader()
    trader._activate_cooldown({})
    assert trader._cooldown_remaining == 0


# ---------------------------------------------------------------------------
# 2. Real runs: engine vs live
# ---------------------------------------------------------------------------

START = pd.Timestamp("2026-11-18 12:00", tz="UTC")


def make_df(pause):
    """
    One losing trade on candle 2, then the entry condition is true on EVERY
    candle. The next entry can only happen after the cooldown, so the
    entry_time of the second trade shows how many candles were skipped.
    """
    rows = []
    for i in range(pause + 8):
        rsi = 60.0 if (i == 1 or i >= 3) else 40.0
        if i == 1:      # SIGNAL candle of the first trade
            row = dict(open=98.0, high=100.5, low=97.5, close=99.0)
        elif i == 2:    # ENTRY candle: low 96 breaks the stop at 97
            row = dict(open=100.0, high=100.5, low=96.0, close=97.0)
        else:           # quiet prices, no SL/TP hit
            row = dict(open=100.0, high=100.5, low=99.0, close=100.0)
        row.update(timestamp=START + pd.Timedelta(minutes=15 * i),
                   volume=1000.0, atr_14=1.0, rsi_14=rsi)
        rows.append(row)
    return pd.DataFrame(rows)


def count_live_skips(pause):
    """How many candles the real _process_signals skips because of cooldown."""
    trader = make_trader(make_controls(pause))
    trader._activate_cooldown(trader.controls)
    for _ in range(pause + 5):
        trader._process_signals({"close": 100.0}, {})
    return sum(1 for et, _ in trader.events if et == "COOLDOWN")


@pytest.mark.parametrize("pause", [1, 2, 5, 32])
def test_live_and_engine_skip_the_same_number_of_candles(pause):
    engine = BacktestEngine(fetcher=None)
    trades, _, _ = engine._simulate(
        make_df(pause), make_spec(pause), 1000.0, 0.0, 0.0
    )

    # One loss, then exactly one re-entry after the cooldown.
    assert len(trades) == 2
    assert trades[0]["result_pct"] < 0

    # The engine skipped candles 3 .. 2+pause-1 and entered at candle 3+pause.
    engine_entry_index = int(
        (trades[1]["entry_time"] - START) / pd.Timedelta(minutes=15)
    )
    assert engine_entry_index == 3 + pause

    live_skips = count_live_skips(pause)
    assert live_skips == pause - 1

    # Live also starts counting at candle 3: first allowed signal candle is
    # 3 + live_skips, so its entry lands on the NEXT candle - same as engine.
    assert 3 + live_skips + 1 == engine_entry_index


# ---------------------------------------------------------------------------
# 3. Both activation call sites use the helper
# ---------------------------------------------------------------------------

def test_soft_exit_activates_cooldown_with_engine_offset():
    trader = make_trader(make_controls(32))
    trade = {
        "direction": "long", "qty": 1.0, "entry_price": 100.0,
        "exit_price": 99.0, "result_pct": -1.0,
    }
    trader.position_manager.close_position = (
        lambda pos, reason, current_price=None: (True, trade)
    )

    trader._close_by_soft_exit({"direction": "long"}, "time_stop", 99.0)

    assert trader._cooldown_remaining == 31


def test_closed_position_activates_cooldown_with_engine_offset():
    trader = make_trader(make_controls(32))
    fill = utc(12, 7, 33)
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
    position = {
        "position_id": "p1", "direction": "long", "entry_price": 100.0,
        "qty": 1.0, "entry_time": utc(12, 0),
        "stop_loss": 97.0, "take_profit": 106.0,
    }
    trader.position_manager.positions = [position]

    trader._register_closed_position(position)

    assert trader._cooldown_remaining == 31