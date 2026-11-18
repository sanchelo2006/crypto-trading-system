"""
Unit tests: a closed position is recorded at its ACTUAL fill price.

Covered change:
  PositionManager.close_position() now reads avgPrice / cumExecQty of the
  closing order via executor.get_order_info(), exactly like open_position()
  does for the entry. current_price (candle close for a soft exit, ticker for
  a manual close) is only a fallback estimate, marked as exit_price_source.

Run:  pytest tests/test_close_fill_price.py -q
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trading.position_manager import PositionManager


class FakeExecutor:
    """Exchange stub: position size, market order, order history."""

    def __init__(self, side="Buy", size="1.0"):
        self.side = side
        self.size = size
        self.ticker = 100.30
        self.market_result = (True, {"orderId": "close-1"})
        self.order_info_result = (True, {"avgPrice": "100.14", "cumExecQty": "1.0"})
        self.market_calls = []
        self.order_info_calls = []
        self.ticker_calls = []

    def get_position_info(self, symbol, category=None):
        return True, [{"side": self.side, "size": self.size}]

    get_positions = get_position_info

    def get_ticker_price(self, symbol):
        self.ticker_calls.append(symbol)
        return True, self.ticker

    def place_market_order(self, **kwargs):
        self.market_calls.append(kwargs)
        return self.market_result

    def get_order_info(self, symbol, order_id, **kwargs):
        self.order_info_calls.append(order_id)
        return self.order_info_result


def make_position(direction="long"):
    return {
        "position_id": "p1",
        "direction": direction,
        "entry_price": 100.0,
        "qty": 1.0,
        "entry_time": datetime(2026, 11, 18, 12, 0, tzinfo=timezone.utc),
        "stop_loss": 97.0 if direction == "long" else 103.0,
        "take_profit": 106.0 if direction == "long" else 94.0,
        "entry_reasons": ["test"],
    }


def make_pm(executor, fee=0.0):
    """fee=0 by default so the asserted percentages are exact."""
    pm = PositionManager(executor, "TESTUSDT", taker_fee_pct=fee)
    pm.positions = [make_position("long")]
    return pm


# ---------------------------------------------------------------------------
# 1. The real fill wins over the candle close
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("direction,side,estimate,fill", [
    ("long", "Buy", 100.20, "100.14"),
    ("short", "Sell", 99.80, "99.86"),
])
def test_soft_exit_uses_actual_fill(direction, side, estimate, fill):
    executor = FakeExecutor(side=side)
    executor.order_info_result = (True, {"avgPrice": fill, "cumExecQty": "1.0"})
    pm = PositionManager(executor, "TESTUSDT", taker_fee_pct=0.0)
    pos = make_position(direction)
    pm.positions = [pos]

    ok, trade = pm.close_position(pos, "time_stop", current_price=estimate)

    assert ok is True
    assert trade["exit_price"] == pytest.approx(float(fill))
    assert trade["exit_price_source"] == "fill"
    assert trade["result_pct"] == pytest.approx(0.14)
    assert trade["exit_reason"] == "time_stop"


@pytest.mark.parametrize("info_result", [
    (True, None),                                   # history not updated yet
    (False, "api error"),                           # request failed
    (True, {"avgPrice": "0", "cumExecQty": "0"}),    # fill not reported yet
])
def test_fallback_to_estimate_when_fill_unavailable(info_result):
    executor = FakeExecutor()
    executor.order_info_result = info_result
    pm = PositionManager(executor, "TESTUSDT", taker_fee_pct=0.0)
    pos = make_position("long")
    pm.positions = [pos]

    ok, trade = pm.close_position(pos, "time_stop", current_price=100.20)

    assert ok is True
    assert trade["exit_price"] == pytest.approx(100.20)
    assert trade["exit_price_source"] == "estimate"
    assert trade["result_pct"] == pytest.approx(0.20)


def test_ticker_is_only_an_estimate():
    executor = FakeExecutor()
    executor.ticker = 100.30
    pm = PositionManager(executor, "TESTUSDT", taker_fee_pct=0.0)
    pos = make_position("long")
    pm.positions = [pos]

    ok, trade = pm.close_position(pos, "manual", current_price=None)

    assert ok is True
    assert executor.ticker_calls == ["TESTUSDT"]
    assert trade["exit_price"] == pytest.approx(100.14)
    assert trade["exit_price_source"] == "fill"


# ---------------------------------------------------------------------------
# 2. Quantity and bookkeeping
# ---------------------------------------------------------------------------

def test_partial_fill_records_the_filled_qty():
    executor = FakeExecutor(size="1.0")
    executor.order_info_result = (True, {"avgPrice": "100.14", "cumExecQty": "0.6"})
    pm = PositionManager(executor, "TESTUSDT", taker_fee_pct=0.0)
    pos = make_position("long")
    pm.positions = [pos]

    ok, trade = pm.close_position(pos, "time_stop", current_price=100.20)

    assert ok is True
    assert trade["qty"] == pytest.approx(0.6)
    # the order itself was sent for the FULL size reported by the exchange
    assert executor.market_calls[0]["qty"] == pytest.approx(1.0)
    assert executor.market_calls[0]["reduce_only"] is True
    assert executor.market_calls[0]["side"] == "Sell"


def test_position_is_removed_after_a_successful_close():
    pm = make_pm(FakeExecutor())
    pos = pm.positions[0]

    ok, _ = pm.close_position(pos, "time_stop", current_price=100.20)

    assert ok is True
    assert pm.positions == []


def test_rejected_order_keeps_the_position():
    executor = FakeExecutor()
    executor.market_result = (False, "insufficient balance")
    pm = PositionManager(executor, "TESTUSDT", taker_fee_pct=0.0)
    pos = make_position("long")
    pm.positions = [pos]

    ok, err = pm.close_position(pos, "time_stop", current_price=100.20)

    assert ok is False
    assert err == "insufficient balance"
    assert pm.positions == [pos]
    assert executor.order_info_calls == []


def test_commission_is_subtracted_from_the_real_fill():
    pm = make_pm(FakeExecutor(), fee=0.055)
    pos = pm.positions[0]

    ok, trade = pm.close_position(pos, "time_stop", current_price=100.20)

    assert ok is True
    # 0.14% price move minus 2 x 0.055% taker fee
    assert trade["result_pct"] == pytest.approx(0.03)
    