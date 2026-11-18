"""
Unit tests: soft exits pay taker slippage in the backtest.

Covered change:
  _apply_slippage_to_exit() now shifts time_stop / level_failure / trend_loss /
  macd_flip against the trade, exactly like stop_loss / take_profit.
  In live ALL of them are market orders, and PositionManager.close_position()
  records the real avgPrice, so the model must charge the same cost.
  end_of_period stays unshifted: an artificial close with no live analog.

Run:  pytest tests/test_exit_slippage.py -q
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest_engine import BacktestEngine

EPS = 0.0005          # 0.05% - the config default
PRICE = 100.0
SOFT_REASONS = ("time_stop", "level_failure", "trend_loss", "macd_flip")
HARD_REASONS = ("stop_loss", "take_profit")
SIDES = [("long", 99.95), ("short", 100.05)]

START = pd.Timestamp("2026-11-18 12:00", tz="UTC")


# ---------------------------------------------------------------------------
# 1. The helper
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reason", SOFT_REASONS)
@pytest.mark.parametrize("direction,expected", SIDES)
def test_soft_exits_are_shifted_against_the_trade(reason, direction, expected):
    assert BacktestEngine._apply_slippage_to_exit(
        PRICE, reason, direction, EPS
    ) == pytest.approx(expected)


@pytest.mark.parametrize("reason", HARD_REASONS)
@pytest.mark.parametrize("direction,expected", SIDES)
def test_hard_exits_keep_their_previous_behaviour(reason, direction, expected):
    assert BacktestEngine._apply_slippage_to_exit(
        PRICE, reason, direction, EPS
    ) == pytest.approx(expected)


@pytest.mark.parametrize("direction", ["long", "short"])
def test_end_of_period_is_never_shifted(direction):
    assert BacktestEngine._apply_slippage_to_exit(
        PRICE, "end_of_period", direction, EPS
    ) == PRICE


@pytest.mark.parametrize("reason", ["manual_or_other", ""])
def test_unknown_reason_is_not_shifted(reason):
    assert BacktestEngine._apply_slippage_to_exit(
        PRICE, reason, "long", EPS
    ) == PRICE


@pytest.mark.parametrize("eps", [0.0, -0.001])
@pytest.mark.parametrize("reason", ["time_stop", "stop_loss"])
def test_no_slippage_when_eps_is_not_positive(eps, reason):
    assert BacktestEngine._apply_slippage_to_exit(
        PRICE, reason, "long", eps
    ) == PRICE


# ---------------------------------------------------------------------------
# 2. Through the real simulation
# ---------------------------------------------------------------------------

def make_df():
    """Signal on candle 1, entry at candle 2 open, quiet prices afterwards."""
    rows = [
        dict(open=99.0, high=100.0, low=98.0, close=99.0, rsi_14=40.0),
        dict(open=98.0, high=100.5, low=97.5, close=99.0, rsi_14=60.0),
        dict(open=100.0, high=100.5, low=99.0, close=100.0, rsi_14=40.0),
        dict(open=100.0, high=100.5, low=99.0, close=100.0, rsi_14=40.0),
    ]
    for i, row in enumerate(rows):
        row.update(timestamp=START + pd.Timedelta(minutes=15 * i),
                   volume=1000.0, atr_14=1.0)
    return pd.DataFrame(rows)


def make_spec(max_hold):
    return {
        "long": {
            "entry": [{"type": "compare", "left": "rsi_14", "op": ">", "right": 50}],
            "stop_loss_atr_mult": 3.0,
            "take_profit_atr_mult": 6.0,
            "management": {"max_hold_candles": max_hold},
        },
        "filters": [],
    }


def run_sim(max_hold, slippage_pct):
    """Commission 0 so the whole result comes from slippage only."""
    engine = BacktestEngine(fetcher=None)
    trades, _, _ = engine._simulate(
        make_df(), make_spec(max_hold), 1000.0, 0.0, slippage_pct
    )
    return trades


def test_simulate_charges_slippage_on_time_stop():
    trades = run_sim(max_hold=2, slippage_pct=0.05)
    assert len(trades) == 1
    trade = trades[0]
    assert trade["exit_reason"] == "time_stop"

    # The entry paid slippage upwards - recover the eps actually used.
    eps = trade["entry_price"] / 100.0 - 1.0
    assert eps > 0
    # The exit must pay the SAME slippage downwards.
    assert trade["exit_price"] == pytest.approx(100.0 * (1.0 - eps))
    assert trade["result_pct"] < 0

    free = run_sim(max_hold=2, slippage_pct=0.0)
    assert free[0]["exit_price"] == pytest.approx(100.0)
    assert free[0]["result_pct"] == pytest.approx(0.0)


def test_simulate_does_not_charge_slippage_on_end_of_period():
    trades = run_sim(max_hold=None, slippage_pct=0.05)
    assert len(trades) == 1
    trade = trades[0]
    assert trade["exit_reason"] == "end_of_period"
    assert trade["entry_price"] > 100.0                    # entry slippage applied
    assert trade["exit_price"] == pytest.approx(100.0)      # exit NOT shifted