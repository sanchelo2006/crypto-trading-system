"""
Tests for the local-only backtest data source.

Contract:
  * backtest/optimization read backtest_data CSV files and NEVER download;
  * several year files are concatenated, deduplicated and clipped to the period;
  * insufficient coverage raises LocalDataError starting with the
    "OHLCV not enough - download first!" message and naming what is missing;
  * an end_date in the future is clamped to the last closed candle, not an error.
"""
from datetime import timedelta

import pandas as pd
import pytest

import data_loader
from data_loader import load_backtest_candles, LocalDataError, NOT_ENOUGH_MSG


STEP = pd.Timedelta(minutes=15)


def write_csv(dir_path, name, start, n, *, sep=",", time_col="datetime_utc", offset=0.0):
    dir_path.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n):
        ts = start + i * STEP
        price = 100.0 + offset + i * 0.01
        rows.append({
            time_col: ts.isoformat(),
            "open": price, "high": price * 1.004,
            "low": price * 0.996, "close": price * 1.001,
            "volume": 1000.0 + i,
        })
    pd.DataFrame(rows).to_csv(dir_path / name, sep=sep, index=False)


@pytest.fixture
def local_dir(tmp_path, monkeypatch):
    root = tmp_path / "backtest_data"
    monkeypatch.setattr(data_loader, "BACKTEST_DATA_DIR", root)
    return root


# --------------------------- happy paths --------------------------- #
def test_loads_single_file(local_dir):
    start = pd.Timestamp("2025-01-01", tz="UTC")
    write_csv(local_dir / "SOLUSDT", "SOLUSDT_15min_2025.csv", start, 500)
    df, meta = load_backtest_candles("SOLUSDT", start, start + 400 * STEP)
    assert len(df) == 401
    assert meta["source"] == "local_csv"
    assert list(df.columns) == ["timestamp", "open", "high", "low", "close", "volume"]


def test_concatenates_two_years(local_dir):
    y25 = pd.Timestamp("2025-12-30", tz="UTC")
    y26 = pd.Timestamp("2026-01-01", tz="UTC")
    write_csv(local_dir / "SOLUSDT", "SOLUSDT_15min_2025.csv", y25, 200)
    write_csv(local_dir / "SOLUSDT", "SOLUSDT_15min_2026.csv", y26, 200)
    df, meta = load_backtest_candles("SOLUSDT", y25, y26 + 100 * STEP)
    assert len(meta["files"]) == 2
    assert df["timestamp"].is_monotonic_increasing
    assert df["timestamp"].duplicated().sum() == 0


def test_deduplicates_overlap(local_dir):
    start = pd.Timestamp("2025-01-01", tz="UTC")
    write_csv(local_dir / "SOLUSDT", "SOLUSDT_15min_2025.csv", start, 300)
    write_csv(local_dir / "SOLUSDT", "SOLUSDT_all.csv", start, 300, offset=5.0)
    df, _ = load_backtest_candles("SOLUSDT", start, start + 200 * STEP)
    assert len(df) == 201


def test_tab_separated_and_timestamp_column(local_dir):
    start = pd.Timestamp("2025-01-01", tz="UTC")
    write_csv(local_dir / "SOLUSDT", "SOLUSDT_15m_2025.csv", start, 300,
              sep="\t", time_col="timestamp")
    df, _ = load_backtest_candles("SOLUSDT", start, start + 200 * STEP)
    assert len(df) == 201


def test_future_end_is_clamped_not_an_error(local_dir):
    """
    A request 'up to tomorrow' cannot be covered by any file - that is not a
    data defect: end_date is clamped to the last CLOSED candle. The file must
    still reach that candle; otherwise it is a genuine coverage gap.
    """
    now_floor = pd.Timestamp.now(tz="UTC").floor(STEP)
    start = now_floor - 500 * STEP
    # 500 rows -> last row = now_floor - 1 step = the last closed candle
    write_csv(local_dir / "SOLUSDT", "SOLUSDT_15min_2026.csv", start, 500)
    future = now_floor + timedelta(days=1)

    df, meta = load_backtest_candles("SOLUSDT", start, future)
    assert meta["clamped_end"] is True
    assert meta["effective_end"] < future
    assert len(df) == 500


# --------------------------- coverage failures --------------------------- #
def test_no_files(local_dir):
    with pytest.raises(LocalDataError) as exc:
        load_backtest_candles("SOLUSDT", "2025-01-01", "2025-02-01")
    assert str(exc.value).startswith(NOT_ENOUGH_MSG)


def test_period_before_available_data(local_dir):
    start = pd.Timestamp("2025-06-01", tz="UTC")
    write_csv(local_dir / "SOLUSDT", "SOLUSDT_15min_2025.csv", start, 500)
    with pytest.raises(LocalDataError) as exc:
        load_backtest_candles("SOLUSDT", "2025-01-01", "2025-06-02")
    assert "starts" in str(exc.value)


def test_period_after_available_data(local_dir):
    start = pd.Timestamp("2025-01-01", tz="UTC")
    write_csv(local_dir / "SOLUSDT", "SOLUSDT_15min_2025.csv", start, 500)
    with pytest.raises(LocalDataError) as exc:
        load_backtest_candles("SOLUSDT", start, start + 5000 * STEP)
    msg = str(exc.value)
    assert msg.startswith(NOT_ENOUGH_MSG)
    assert "ends" in msg and "download" in msg.lower()


def test_internal_hole_is_detected(local_dir):
    start = pd.Timestamp("2025-01-01", tz="UTC")
    write_csv(local_dir / "SOLUSDT", "SOLUSDT_15min_2025.csv", start, 200)
    write_csv(local_dir / "SOLUSDT", "SOLUSDT_all.csv", start + 400 * STEP, 200)
    with pytest.raises(LocalDataError) as exc:
        load_backtest_candles("SOLUSDT", start, start + 550 * STEP)
    assert "holes" in str(exc.value)


def test_missing_columns(local_dir):
    d = local_dir / "SOLUSDT"
    d.mkdir(parents=True)
    pd.DataFrame({"datetime_utc": ["2025-01-01"], "open": [1.0]}).to_csv(
        d / "SOLUSDT_15min_2025.csv", index=False
    )
    with pytest.raises(LocalDataError) as exc:
        load_backtest_candles("SOLUSDT", "2025-01-01", "2025-01-02")
    assert "missing columns" in str(exc.value)


# --------------------------- no network --------------------------- #
class PoisonFetcher:
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        raise AssertionError(f"backtest must not use fetcher.{name}")


def test_engine_run_never_downloads(local_dir):
    pytest.importorskip("talib")
    from backtest_engine import BacktestEngine
    eng = BacktestEngine(PoisonFetcher())
    res = eng.run(
        symbol="SOLUSDT", category="linear", strategy_spec=None,
        start_date=pd.Timestamp("2025-01-01", tz="UTC").to_pydatetime(),
        end_date=pd.Timestamp("2025-02-01", tz="UTC").to_pydatetime(),
    )
    assert "error" in res
    assert res["error"].startswith(NOT_ENOUGH_MSG)


def test_optimizer_never_downloads(local_dir):
    from optimization.optimizer_data_utils import OptimizerDataUtils
    utils = OptimizerDataUtils(engine=type("E", (), {"fetcher": PoisonFetcher()})())
    res = utils.load_prepared_dataframe(
        symbol="SOLUSDT", category="linear",
        start_date=pd.Timestamp("2025-01-01", tz="UTC").to_pydatetime(),
        end_date=pd.Timestamp("2025-02-01", tz="UTC").to_pydatetime(),
    )
    assert "error" in res
    assert res["error"].startswith(NOT_ENOUGH_MSG)

def test_future_end_does_not_hide_a_real_gap(local_dir):
    """
    Clamping must not become a loophole: if the local file stops well before
    the last closed candle, that IS a coverage gap and must raise the
    'download first' error even when end_date is in the future.
    """
    now_floor = pd.Timestamp.now(tz="UTC").floor(STEP)
    start = now_floor - 500 * STEP
    write_csv(local_dir / "SOLUSDT", "SOLUSDT_15min_2026.csv", start, 400)
    future = now_floor + timedelta(days=1)

    with pytest.raises(LocalDataError) as exc:
        load_backtest_candles("SOLUSDT", start, future)
    assert str(exc.value).startswith(NOT_ENOUGH_MSG)
    assert "ends" in str(exc.value)