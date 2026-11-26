"""
Tests for performance fix #2: cached split slices + cached row dicts.

Contract:
  * slices are byte-identical to plain boolean masking (TRAIN end exclusive,
    TEST end inclusive);
  * the same object is returned on repeated calls;
  * a different / disabled cache bypasses caching;
  * the engine's row payload is used ONLY on an exact frame match;
  * REAL ENGINE results are identical cached vs uncached, and the engine
    does not mutate the cached rows (repeat-run + pickle snapshot checks).
"""
import pickle
from datetime import timedelta

import pandas as pd
import pytest

from optimization.split_cache import SplitFrameCache, RECORDS_ATTR, payload_of
from optimization.backtest_optimizer import BacktestOptimizer
from optimization.optimizer_data_utils import OptimizerDataUtils


def make_df(n_rows=4000, seed=7):
    start = pd.Timestamp("2025-01-01", tz="UTC")
    ts = [start + timedelta(minutes=15 * i) for i in range(n_rows)]
    base = 100.0
    closes, opens, highs, lows, vols = [], [], [], [], []
    for i in range(n_rows):
        # trend + oscillation + volume spikes -> real signals, not a flat line
        base *= 1.0 + 0.0015 * ((i % 97) - 48) / 48.0
        o = base
        c = base * (1.0 + 0.002 * ((i % 13) - 6) / 6.0)
        h = max(o, c) * 1.004
        l = min(o, c) * 0.996
        opens.append(o); closes.append(c); highs.append(h); lows.append(l)
        vols.append(1000.0 * (3.0 if i % 29 == 0 else 1.0))
    return pd.DataFrame({
        "timestamp": ts, "open": opens, "high": highs,
        "low": lows, "close": closes, "volume": vols,
    })


def plain(df, start, end, inclusive_end):
    ts = df["timestamp"]
    mask = (ts >= start) & ((ts <= end) if inclusive_end else (ts < end))
    return df[mask].copy()

def _rows_equal(a, b) -> bool:
    """NaN-safe row-dict comparison (indicator frames contain NaN)."""
    return pd.DataFrame(a).equals(pd.DataFrame(b))


@pytest.fixture
def df_splits():
    df = make_df()
    splits = OptimizerDataUtils.make_splits(
        start_date=df["timestamp"].iloc[0].to_pydatetime(),
        end_date=df["timestamp"].iloc[-1].to_pydatetime(),
        train_ratio=0.7, walk_forward_folds=3,
    )
    return df, splits


# --------------------------- slice correctness --------------------------- #
def test_slices_match_plain_masking(df_splits):
    df, splits = df_splits
    cache = SplitFrameCache(df)
    for s in splits:
        got_tr = cache.get(df, s["train_start"], s["train_end"], inclusive_end=False)
        got_te = cache.get(df, s["test_start"], s["test_end"], inclusive_end=True)
        pd.testing.assert_frame_equal(got_tr, plain(df, s["train_start"], s["train_end"], False))
        pd.testing.assert_frame_equal(got_te, plain(df, s["test_start"], s["test_end"], True))


def test_repeated_get_returns_same_object_and_counts_hits(df_splits):
    df, splits = df_splits
    cache = SplitFrameCache(df)
    s = splits[-1]
    a = cache.get(df, s["test_start"], s["test_end"], inclusive_end=True)
    b = cache.get(df, s["test_start"], s["test_end"], inclusive_end=True)
    assert a is b
    assert cache.stats() == {"hits": 1, "misses": 1, "slices": 1}


def test_payload_matches_frame(df_splits):
    df, splits = df_splits
    cache = SplitFrameCache(df)
    s = splits[0]
    f = cache.get(df, s["test_start"], s["test_end"], inclusive_end=True)
    p = f.attrs[RECORDS_ATTR]
    assert p["n"] == len(f)
    assert p["cols"] == tuple(f.columns)
    assert len(p["records"]) == len(f)
    assert p["records"][0]["close"] == f["close"].iloc[0]


def test_different_frame_bypasses_cache(df_splits):
    df, splits = df_splits
    cache = SplitFrameCache(df)
    other = make_df(3000)
    assert cache.matches(other) is False
    s = splits[0]
    f = cache.get(other, s["test_start"], s["test_end"], inclusive_end=True)
    assert RECORDS_ATTR not in f.attrs


def test_disabled_cache_bypasses(df_splits):
    df, splits = df_splits
    cache = SplitFrameCache(df, enabled=False)
    s = splits[0]
    f = cache.get(df, s["test_start"], s["test_end"], inclusive_end=True)
    assert RECORDS_ATTR not in f.attrs
    assert cache.hits == 0 and cache.misses == 0


# --------------------------- engine fast path --------------------------- #
def test_engine_helper_falls_back_on_mismatch():
    from backtest_engine import _bt_rows
    df = make_df(200)
    df.attrs[RECORDS_ATTR] = {
        "n": len(df) + 1, "cols": tuple(df.columns), "records": [{"x": 1}],
    }
    assert _bt_rows(df) == df.to_dict("records")      # length mismatch

    df.attrs[RECORDS_ATTR] = {
        "n": len(df), "cols": ("wrong",), "records": [{"x": 1}],
    }
    assert _bt_rows(df) == df.to_dict("records")      # column mismatch

    good = df.to_dict("records")
    df.attrs[RECORDS_ATTR] = {"n": len(df), "cols": tuple(df.columns), "records": good}
    assert _bt_rows(df) is good                       # exact match -> reused


def test_no_attrs_means_unchanged_behaviour():
    from backtest_engine import _bt_rows
    df = make_df(200)
    assert _bt_rows(df) == df.to_dict("records")


# --------------------------- REAL ENGINE parity --------------------------- #
class NoNetworkFetcher:
    """Poison stub: any network use inside run_on_dataframe is a bug."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        raise AssertionError(
            f"run_on_dataframe must not use fetcher.{name} — tests are offline"
        )


@pytest.fixture
def real_engine():
    pytest.importorskip("talib")
    from backtest_engine import BacktestEngine
    return BacktestEngine(NoNetworkFetcher())


def _spec():
    from strategy_spec import default_strategy_spec, ensure_engine_defaults
    return ensure_engine_defaults(default_strategy_spec())

def _prepared(engine, df):
    """Production-like frame: indicators computed ONCE (load_prepared_dataframe)."""
    return engine._build_indicator_frame(df)


def _run(engine, df, spec, start, end):
    return engine.run_on_dataframe(
        df=df, symbol="TESTUSDT", strategy_spec=spec,
        initial_capital=1000.0, commission_pct=0.05, rules_text="t",
        start_date=start, end_date=end,
    )


def test_real_engine_cached_equals_uncached(real_engine, df_splits):
    df, splits = df_splits
    df = _prepared(real_engine, df)
    cache = SplitFrameCache(df)
    spec = _spec()
    for s in splits:
        for start, end, inc in (
            (s["train_start"], s["train_end"], False),
            (s["test_start"], s["test_end"], True),
        ):
            cached = cache.get(df, start, end, inclusive_end=inc)
            a = _run(real_engine, cached, spec, start, end)
            assert "error" not in a, a.get("error")
            b = _run(real_engine, plain(df, start, end, inc), spec, start, end)
            assert a.get("stats") == b.get("stats")
            assert a.get("trades") == b.get("trades")


def test_real_engine_does_not_mutate_cached_rows(real_engine):
    df = _prepared(real_engine, make_df(1200))
    cache = SplitFrameCache(df)
    start = df["timestamp"].iloc[0].to_pydatetime()
    end = df["timestamp"].iloc[-1].to_pydatetime()
    frame = cache.get(df, start, end, inclusive_end=True)
    before = pickle.dumps(frame.attrs[RECORDS_ATTR]["records"])

    spec = _spec()
    r1 = _run(real_engine, frame, spec, start, end)
    r2 = _run(real_engine, frame, spec, start, end)

    assert pickle.dumps(frame.attrs[RECORDS_ATTR]["records"]) == before
    assert r1.get("stats") == r2.get("stats")
    assert r1.get("trades") == r2.get("trades")


def _scale_stops(obj, factor=1.8):
    """Scales every stop_loss_atr_mult found at any depth. Returns True if changed."""
    changed = False
    if isinstance(obj, dict):
        for k, v in list(obj.items()):
            if k == "stop_loss_atr_mult" and isinstance(v, (int, float)):
                obj[k] = round(float(v) * factor, 2)
                changed = True
            elif isinstance(v, (dict, list)):
                changed = _scale_stops(v, factor) or changed
    elif isinstance(obj, list):
        for v in obj:
            changed = _scale_stops(v, factor) or changed
    return changed


def test_real_engine_two_specs_do_not_interfere(real_engine):
    df = _prepared(real_engine, make_df(1200))
    cache = SplitFrameCache(df)
    start = df["timestamp"].iloc[0].to_pydatetime()
    end = df["timestamp"].iloc[-1].to_pydatetime()
    frame = cache.get(df, start, end, inclusive_end=True)

    spec_a = _spec()
    spec_b = _spec()
    assert _scale_stops(spec_b), "could not build a different spec_b"
    assert spec_b != spec_a

    a1 = _run(real_engine, frame, spec_a, start, end)
    assert "error" not in a1, a1.get("error")
    _run(real_engine, frame, spec_b, start, end)
    a2 = _run(real_engine, frame, spec_a, start, end)

    assert a1.get("stats") == a2.get("stats")
    assert a1.get("trades") == a2.get("trades")


# --------------------------- optimizer parity --------------------------- #
def test_optimizer_cached_equals_uncached(real_engine, df_splits):
    raw_df, splits = df_splits
    df = _prepared(real_engine, raw_df)   # row count / timestamps unchanged
    spec = _spec()

    def ev(opt):
        return opt._evaluate_spec_on_splits(
            spec=spec, rules="t", splits=splits, full_df=df,
            symbol="TESTUSDT", initial_capital=1000.0, commission_pct=0.05,
        )

    opt_cached = BacktestOptimizer(engine=real_engine, ai_client=None, memory=None)
    opt_cached._split_cache = SplitFrameCache(df)
    opt_plain = BacktestOptimizer(engine=real_engine, ai_client=None, memory=None)

    fast, slow = ev(opt_cached), ev(opt_plain)
    assert "error" not in fast and "error" not in slow
    assert fast["aggregated"] == slow["aggregated"]

    st = opt_cached._split_cache.stats()
    assert st["slices"] == 4      # 3 TEST + 1 TRAIN (last fold only)
    assert st["misses"] == 4
    assert st["hits"] == 0        # first pass: every window is new

    # Second candidate on the SAME windows -> this is where the speedup lives.
    fast2 = ev(opt_cached)
    assert fast2["aggregated"] == fast["aggregated"]
    st2 = opt_cached._split_cache.stats()
    assert st2["hits"] == 4
    assert st2["misses"] == 4     # nothing rebuilt

def test_payload_reaches_simulate_after_engine_copy(real_engine):
    """
    attrs are dropped by reset_index() on this pandas version, so the payload
    must be passed explicitly. This is the test that proves fix #2 is active.
    """
    from backtest_engine import _bt_rows

    df = _prepared(real_engine, make_df(1200))
    cache = SplitFrameCache(df)
    start = df["timestamp"].iloc[0].to_pydatetime()
    end = df["timestamp"].iloc[-1].to_pydatetime()
    frame = cache.get(df, start, end, inclusive_end=True)
    payload = payload_of(frame)
    assert payload is not None

    prepared = frame.copy().reset_index(drop=True)   # what the engine does
    assert _bt_rows(prepared, payload) is payload["records"]

    # Fallback checks: strip attrs so ONLY the explicit payload can be used.
    prepared.attrs.pop(RECORDS_ATTR, None)
    fresh = prepared.to_dict("records")

    bad_n = dict(payload, n=payload["n"] + 1)
    got = _bt_rows(prepared, bad_n)
    assert got is not payload["records"], "stale rows returned on length mismatch"
    assert _rows_equal(got, fresh)

    bad_cols = dict(payload, cols=("wrong",))
    got = _bt_rows(prepared, bad_cols)
    assert got is not payload["records"], "stale rows returned on column mismatch"
    assert _rows_equal(got, fresh)

def test_row_comparison_is_nan_safe(real_engine):
    """
    Regression guard: prepared indicator frames contain NaN, and NaN != NaN.
    Naive `list_of_dicts == list_of_dicts` is unreliable there — always use
    _rows_equal() when comparing engine row payloads.
    """
    df = _prepared(real_engine, make_df(300))
    assert df.isna().any().any(), "expected NaN in early indicator rows"
    assert _rows_equal(df.to_dict("records"), df.to_dict("records"))


def test_real_engine_with_cached_records_matches(real_engine):
    df = _prepared(real_engine, make_df(1200))
    cache = SplitFrameCache(df)
    start = df["timestamp"].iloc[0].to_pydatetime()
    end = df["timestamp"].iloc[-1].to_pydatetime()
    frame = cache.get(df, start, end, inclusive_end=True)
    spec = _spec()

    a = real_engine.run_on_dataframe(
        df=frame, symbol="TESTUSDT", strategy_spec=spec,
        initial_capital=1000.0, commission_pct=0.05,
        start_date=start, end_date=end,
        cached_records=payload_of(frame),
    )
    b = _run(real_engine, plain(df, start, end, True), spec, start, end)
    assert "error" not in a, a.get("error")
    assert a["stats"] == b["stats"]
    assert a["trades"] == b["trades"]


def test_optimizer_passes_payload_to_engine(df_splits):
    """The optimizer must actually forward the payload, not just build it."""
    df, splits = df_splits
    seen = []

    class SpyEngine:
        def run_on_dataframe(self, **kw):
            seen.append(kw.get("cached_records"))
            n = len(kw["df"])
            return {"stats": {"total_trades": 1, "return_pct": 0.0,
                              "max_drawdown_pct": 0.0, "profit_factor": 1.0,
                              "expectancy_pct": 0.0},
                    "trades": [{"result_pct": 0.0, "direction": "long"}]}

    opt = BacktestOptimizer(engine=SpyEngine(), ai_client=None, memory=None)
    opt._split_cache = SplitFrameCache(df)
    res = opt._evaluate_spec_on_splits(
        spec=_spec(), rules="t", splits=splits, full_df=df,
        symbol="TESTUSDT", initial_capital=1000.0, commission_pct=0.05,
    )
    assert "error" not in res
    assert len(seen) == 4
    assert all(p is not None for p in seen), "payload not forwarded to engine"


def test_engine_without_payload_is_unchanged(df_splits):
    """No cache -> cached_records=None everywhere (live-trading path)."""
    df, splits = df_splits
    seen = []

    class SpyEngine:
        def run_on_dataframe(self, **kw):
            seen.append(kw.get("cached_records"))
            return {"stats": {"total_trades": 1, "return_pct": 0.0,
                              "max_drawdown_pct": 0.0, "profit_factor": 1.0,
                              "expectancy_pct": 0.0},
                    "trades": [{"result_pct": 0.0, "direction": "long"}]}

    opt = BacktestOptimizer(engine=SpyEngine(), ai_client=None, memory=None)
    opt._evaluate_spec_on_splits(
        spec=_spec(), rules="t", splits=splits, full_df=df,
        symbol="TESTUSDT", initial_capital=1000.0, commission_pct=0.05,
    )
    assert seen and all(p is None for p in seen)