"""
Unit tests: SL management in the backtest acts only from the NEXT candle.

Covered change:
  _simulate() checks exits BEFORE _apply_position_management(), and calls
  management in the "position is still open" block.
  _apply_position_management() keeps the previous SL when the new one would
  sit on the wrong side of the candle close (Bybit rejects such SL).

  This mirrors the live trader: it sends set_trading_stop AFTER the candle
  closed, so the new stop can only be hit by later candles.

Run:  pytest tests/test_management_timing.py -q
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest_engine import BacktestEngine
from trading.auto_trader import AutoTraderSymbol
from trading.executor import BybitExecutor

TS0 = pd.Timestamp("2026-11-18 11:45", tz="UTC")
TS1 = pd.Timestamp("2026-11-18 12:00", tz="UTC")   # SIGNAL candle
TS2 = pd.Timestamp("2026-11-18 12:15", tz="UTC")   # ENTRY candle
TS3 = pd.Timestamp("2026-11-18 12:30", tz="UTC")

BE_MGMT = {
    "move_to_breakeven_at_tp_pct": 0.5,   # trigger 103 for a long
    "breakeven_offset_pct": 0.1,          # breakeven 100.1
    "trailing_atr_mult": None,
    "max_hold_candles": None,
}
TRAIL_MGMT = {
    "move_to_breakeven_at_tp_pct": None,
    "trailing_atr_mult": 1.0,
    "max_hold_candles": None,
}


def candle(ts, o, h, l, c, rsi, atr=1.0):
    return {
        "timestamp": ts, "open": o, "high": h, "low": l, "close": c,
        "volume": 1000.0, "atr_14": atr, "rsi_14": rsi,
    }


def make_spec(management):
    return {
        "long": {
            "entry": [{"type": "compare", "left": "rsi_14", "op": ">", "right": 50}],
            "stop_loss_atr_mult": 3.0,    # SL = 97 for a long entered at 100
            "take_profit_atr_mult": 6.0,  # TP = 106
            "management": management,
        },
        "filters": [],
    }


def make_position(direction="long", management=None):
    """Real position: entry 100, ATR of the SIGNAL candle = 1.0."""
    side_spec = {
        "stop_loss_atr_mult": 3.0,
        "take_profit_atr_mult": 6.0,
        "management": management if management is not None else {},
    }
    signal = {"timestamp": TS1, "close": 99.0, "atr_14": 1.0}
    entry = {"timestamp": TS2, "close": 100.0, "atr_14": 1.0}
    return BacktestEngine._open_position(
        direction, entry, side_spec, signal_row=signal
    )


def run_sim(candles, management):
    """No commission and no slippage -> prices in assertions are exact."""
    engine = BacktestEngine(fetcher=None)
    trades, _, _ = engine._simulate(
        pd.DataFrame(candles), make_spec(management), 1000.0, 0.0, 0.0
    )
    return trades


# ---------------------------------------------------------------------------
# 1. Timing inside _simulate
# ---------------------------------------------------------------------------

def test_breakeven_cannot_close_the_trade_on_its_own_candle():
    # Candle: high 103.5 touches the BE trigger, low 96 breaks the ORIGINAL stop.
    # Live had SL=97 during this candle -> loss -3%. The old engine moved SL to
    # 100.1 first and reported a ~0% "breakeven" exit.
    trades = run_sim([
        candle(TS0, 99, 100, 98, 99, rsi=40),
        candle(TS1, 98, 100.5, 97.5, 99, rsi=60),      # signal
        candle(TS2, 100, 103.5, 96.0, 99.0, rsi=70),   # entry at 100
        candle(TS3, 99, 100, 98, 99, rsi=40),
    ], BE_MGMT)

    assert len(trades) == 1
    assert trades[0]["entry_price"] == 100.0
    assert trades[0]["exit_reason"] == "stop_loss"
    assert trades[0]["exit_price"] == pytest.approx(97.0)
    assert trades[0]["result_pct"] == pytest.approx(-3.0)


def test_breakeven_protects_on_the_next_candle():
    trades = run_sim([
        candle(TS0, 99, 100, 98, 99, rsi=40),
        candle(TS1, 98, 100.5, 97.5, 99, rsi=60),      # signal
        candle(TS2, 100, 103.5, 99.0, 102.0, rsi=70),  # BE applied after close
        candle(TS3, 102, 102.0, 99.5, 100.5, rsi=40),  # now the new stop is hit
    ], BE_MGMT)

    assert len(trades) == 1
    assert trades[0]["exit_reason"] == "stop_loss"
    assert trades[0]["exit_price"] == pytest.approx(100.1)
    assert trades[0]["result_pct"] == pytest.approx(0.1)


def test_trailing_cannot_close_the_trade_on_its_own_candle():
    # close 100, ATR 1, trail 1.0 -> new SL 99, but this candle's low is 98.5.
    # The stop only becomes active on the NEXT candle, so the trade survives.
    trades = run_sim([
        candle(TS0, 99, 100, 98, 99, rsi=40),
        candle(TS1, 98, 100.5, 97.5, 99, rsi=60),       # signal
        candle(TS2, 100, 100.5, 98.5, 100.0, rsi=70),   # entry at 100
        candle(TS3, 100, 100.5, 99.5, 100.0, rsi=40),   # low 99.5 > SL 99
    ], TRAIL_MGMT)

    assert len(trades) == 1
    assert trades[0]["exit_reason"] == "end_of_period"
    assert trades[0]["exit_price"] == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# 2. The stop must stay on the correct side of the price
# ---------------------------------------------------------------------------

def test_long_breakeven_applied_when_close_is_above_it():
    engine = BacktestEngine(fetcher=None)
    pos = make_position("long", BE_MGMT)
    engine._apply_position_management(
        pos, {"high": 103.5, "low": 99.0, "close": 102.0, "atr_14": 1.0}
    )
    assert pos["stop_loss"] == pytest.approx(100.1)


def test_long_breakeven_skipped_when_close_is_below_it():
    engine = BacktestEngine(fetcher=None)
    pos = make_position("long", BE_MGMT)
    engine._apply_position_management(
        pos, {"high": 103.5, "low": 99.0, "close": 99.8, "atr_14": 1.0}
    )
    assert pos["stop_loss"] == pytest.approx(97.0)   # unchanged


def test_short_breakeven_applied_when_close_is_below_it():
    engine = BacktestEngine(fetcher=None)
    pos = make_position("short", BE_MGMT)            # SL 103, TP 94, BE 99.9
    engine._apply_position_management(
        pos, {"high": 100.5, "low": 96.5, "close": 99.0, "atr_14": 1.0}
    )
    assert pos["stop_loss"] == pytest.approx(99.9)


def test_short_breakeven_skipped_when_close_is_above_it():
    engine = BacktestEngine(fetcher=None)
    pos = make_position("short", BE_MGMT)
    engine._apply_position_management(
        pos, {"high": 100.5, "low": 96.5, "close": 100.2, "atr_14": 1.0}
    )
    assert pos["stop_loss"] == pytest.approx(103.0)  # unchanged


def test_trailing_moves_the_stop_forward():
    engine = BacktestEngine(fetcher=None)
    pos = make_position("long", TRAIL_MGMT)
    engine._apply_position_management(
        pos, {"high": 102.5, "low": 100.0, "close": 102.0, "atr_14": 1.0}
    )
    assert pos["stop_loss"] == pytest.approx(101.0)


def test_trailing_never_moves_the_stop_backward():
    engine = BacktestEngine(fetcher=None)
    pos = make_position("long", TRAIL_MGMT)
    pos["stop_loss"] = 101.5
    engine._apply_position_management(
        pos, {"high": 100.5, "low": 99.0, "close": 100.0, "atr_14": 1.0}
    )
    assert pos["stop_loss"] == pytest.approx(101.5)


def test_empty_management_changes_nothing():
    engine = BacktestEngine(fetcher=None)
    pos = make_position("long", {})
    engine._apply_position_management(
        pos, {"high": 103.5, "low": 96.0, "close": 99.0, "atr_14": 1.0}
    )
    assert pos["stop_loss"] == pytest.approx(97.0)


# ---------------------------------------------------------------------------
# 3. Parity: the engine and the live trader decide the same way
# ---------------------------------------------------------------------------

class FakeExecutor:
    def get_instrument_info(self, symbol):
        return True, {"tickSize": 0.01}

    @staticmethod
    def round_price(price, tick_size):
        return BybitExecutor.round_price(price, tick_size)

    def set_trading_stop(self, symbol, stop_loss=None, take_profit=None):
        return True, "ok"


def make_trader():
    """AutoTraderSymbol WITHOUT __init__: no files, no network."""
    trader = AutoTraderSymbol.__new__(AutoTraderSymbol)
    trader.symbol = "TESTUSDT"
    trader.executor = FakeExecutor()
    trader.trade_logger = SimpleNamespace(
        log_sl_update=lambda **kw: None,
        log_event=lambda *a, **kw: None,
    )
    trader.log_lines = []
    trader.notify_fn = lambda msg, ntype: None
    trader._save_state = lambda: None
    return trader


@pytest.mark.parametrize("close,expected_sl", [
    (102.0, 100.1),   # breakeven below the price -> both apply it
    (99.8, 97.0),     # breakeven above the price -> both skip it
])
def test_breakeven_decision_matches_live(close, expected_sl):
    row = {"timestamp": TS2, "high": 103.5, "low": 99.0,
           "close": close, "atr_14": 1.0}

    engine = BacktestEngine(fetcher=None)
    engine_pos = make_position("long", BE_MGMT)
    engine._apply_position_management(engine_pos, row)

    trader = make_trader()
    live_pos = make_position("long", BE_MGMT)
    live_pos["position_id"] = "p1"
    trader._apply_management_to_position(live_pos, row)

    assert engine_pos["stop_loss"] == pytest.approx(expected_sl)
    assert live_pos["stop_loss"] == pytest.approx(expected_sl)