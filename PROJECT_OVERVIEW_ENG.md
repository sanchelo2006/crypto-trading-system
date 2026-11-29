# Crypto Trading System — Detailed Description

This document describes the **current working tree** of the project (verified on 29 November 2026, including uncommitted changes). It replaces the earlier description built around a separate research laboratory: the current code has no Lab page, no CLI research package and no 4h series in the strategy DSL. Backtesting and optimization are the only strategy-search paths, and they run entirely on local historical data.

---

## 1. What the system is

A single-user, locally hosted application for manual and automated trading of **Bybit linear perpetual futures**, written in Python with a NiceGUI web interface.

The system is built around one rule:

> **The LLM proposes, the engine disposes.**

DeepSeek is used at design and consultation time: it researches a coin, writes a `strategy_spec` as strict JSON, comments on market packages and can revise a strategy when numeric diagnostics show defects. It is never called during trade execution. A deterministic pandas engine evaluates the same spec on historical data and in live signal detection, so a strategy that produced a given set of trades in a backtest produces the same signals live.

The application combines five layers:

| Layer | Responsibility |
|---|---|
| `ui/` + `nicegui_app.py` | Local web UI, page routing, background workers, auto mode |
| `ai_client.py` + `prompts/` | DeepSeek calls: initialization, analysis, optimization, chat |
| `strategy_spec.py` | The executable strategy DSL, validation and SL/TP calculation |
| `backtest_engine.py` + `optimization/` | Historical simulation and gated strategy search |
| `trading/` | Live order execution, position management, risk limits, trade logs |

Supporting layers: `data_fetcher.py` / `data_loader.py` / `indicators.py` for market data, `memory_manager.py` for per-coin state and journals, `utils/` for logging, exports and P&L history.

### What is not in the current tree

- No `research/` package, no Lab page, no 16 CLI research scripts and no 8-strategy registry. These were removed; the optimizer is the only automated search path.
- No strategy-visible 4h indicators. The strategy frame is 15m plus 1h features only; the backtest engine computes a few 4h columns internally, but they are not in `AVAILABLE_SERIES` and live trading does not compute them.
- No runtime language selector. The UI is English-only; documentation exists in English and Russian.
- No multi-user support or authentication. The UI binds to `0.0.0.0` and must not be exposed to untrusted networks.

---

## 2. Requirements, configuration and launch

### 2.1 Dependencies

Python 3.10 or newer, the native **TA-Lib** library, and the packages in `requirements.txt` (pandas, numpy, pybit, nicegui, openai, feedparser, transformers/torch for news sentiment, pyarrow, xlsxwriter, pytest, json_repair).

### 2.2 Environment variables

Copy `.env.example` to `.env`. The main variables:

| Variable | Default | Meaning |
|---|---|---|
| `DEEPSEEK_API_KEY` | — | Required for any AI action |
| `DEEPSEEK_MODEL` | `deepseek-chat` | Model name |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | OpenAI-compatible endpoint |
| `BYBIT_API_KEY` / `BYBIT_API_SECRET` | — | Required for orders and private endpoints; public candles work without them |
| `BYBIT_TESTNET` | `false` | **Order execution** network |
| `BYBIT_DATA_TESTNET` | `false` | **Market data** network |
| `DATA_DIR` | `./data` | Runtime state, journals, logs |
| `LOG_LEVEL` | `INFO` | Application log level |
| `AUTO_TRADING_ENABLED` | `true` | Shows the Auto trading page and allows auto traders |
| `BACKTEST_SLIPPAGE_PCT` | `0.05` | Default backtest slippage per market fill |

The two Bybit flags are deliberately independent. Testnet candles are synthetic and distort ATR/ADX, so backtests and optimization must use mainnet data even while orders stay on testnet. For fully consistent behavior set both flags to the same value.

### 2.3 Paths

| Path | Contents |
|---|---|
| `data/` | Per-coin state, journals, settings, auto-trading state, backtest XLSX |
| `backtest_data/` | Local OHLCV CSVs for backtest and optimization |
| `logs/` | Application logs |
| `optimization_reports/` | Text reports of optimization runs |
| `prompts/` | System, initialization and optimization prompts |

`data/` and `backtest_data/` are gitignored. A fresh clone contains no historical CSVs: backtest and optimization will refuse to run until the files are supplied.

### 2.4 Start

```
python nicegui_app.py
```

The app initializes services, creates the NiceGUI pages, scans ports from 8081 for a free one and serves the UI locally. On startup a one-shot timer restores auto traders recorded in `data/auto_trading/active_traders.json`.

Top-level `check.py` and `help.txt` are local scratch/audit files listed in `.gitignore`; they are not part of the application.

---

## 3. UI and daily workflow

### 3.1 Application shell

The left sidebar contains two groups.

**Controls:** Summary, Trade journal, Chat, Settings, Backtest, Statistics, Logs, and Auto trading when `AUTO_TRADING_ENABLED` is true.

**Coins:** one button per configured coin. The icon reflects the state:

- ⚪ — idle;
- 🟢 — AI auto mode is running;
- 🤖 — auto trading is running;
- 🔒 — the trading day is closed.

A status label at the top reports whether auto mode is active. All pages live in one process; switching pages only changes visibility, so background threads keep running.

### 3.2 Pages

| Page | What it does |
|---|---|
| **Summary** | One row per coin: status, last setup, last signal, active position, last analysis time |
| **Trade journal** | Merged table of manual and auto-trading trades; “clear all journals” action |
| **Chat** | General AI chat. The coin is detected from the message text; the coin must be initialized. Uses the intraday package, the stored rules/context and 12 local tools. It can edit rules and drafts but never places orders |
| **Settings** | Data-package toggles (1h, 15m, fundamentals, orderbook, trades, news), weak-holdout saving, and the robustness thresholds used by optimization |
| **Backtest** | Single backtest and optimization controls, report rendering, XLSX export |
| **Statistics** | P&L and capital chart built from auto-trading trade logs and manual journals |
| **Logs** | Three tabs — App Logs, Auto-trading Logs, Optimization Reports — with preview, download and delete |
| **Auto trading** | Capital allocation, per-coin risk limits, start/stop, close positions, live state table |
| **Coin page** | Per-coin Analysis, Rules and Day archive tabs |

### 3.3 Coin page

The header shows the symbol, the adaptive ADX threshold from the last package, and the main actions:

- **Initialize** — visible until the coin is initialized;
- **Auto mode** — start/stop the AI consultation loop;
- **Refresh** and **Clear** (delete the coin's data, keeping the journal);
- **Morning package**, **Intraday package**;
- **Close day**, **Open day**.

**Analysis tab:** last analysis summary, current setup/signal with entry and cancel conditions, the last five indicator values, the active position (edit/close), a manual “open position” form, and position advice from the last AI response.

**Rules tab:** a parsed table of trading and risk-management rules plus a Markdown editor; “Save rules” writes `trading_rules.md`.

**Day archive tab:** archived days with P&L and trade count. Clicking a row opens the archived `state.json`, morning/intraday contexts, key events and trades.

### 3.4 Day lifecycle

Initialization sets the current UTC date in `state.json`. **Close day** archives the day to `data/{SYMBOL}/archive/{YYYY-MM-DD}/` (state, morning context, intraday context, key events, trades), sets `day_closed`, and blocks new analysis and auto mode. **Open day** resets the day-scoped fields (setup, signal, contexts) and unlocks trading.

The morning package opens a new day automatically: after the morning analysis, `open_new_day()` is called and `last_morning_update_utc` is recorded.

### 3.5 AI auto mode

Auto mode is a per-coin daemon thread, not a trading engine. Its loop:

1. Optionally catches up on candles missed while the app was idle (15m and 1h), computes indicators and runs one analysis.
2. If no morning package has been sent today (UTC), fetches it, analyzes it, opens the new day and records the timestamp.
3. Wakes at the next 15-minute boundary. On each wake it checks for an active position or a stored setup:
   - setup or position exists → **intraday-light** package (2×15m and 2×1h candles);
   - otherwise → full **intraday** package.
4. Sends the package to `analyze()`, stores the returned analysis, setup and signal, and updates the UI.

Auto mode only stores advisory data. It never calls the executor. Starting auto trading for a coin is refused while auto mode is running, and vice versa.

### 3.6 Settings page scope

The Settings page exposes only a subset of `data/settings.json`: package content toggles, `allow_weak_holdout_save`, and the six robustness thresholds plus `block_fragile_best_candidate`. Other defaults (capital, timezone, theme, news sources, auto interval) exist in `app_settings.py` and persist in JSON but have no dedicated UI controls.

---

## 4. strategy_spec — the executable strategy contract

### 4.1 Shape

A spec is a JSON object with optional `long` and `short` blocks, optional global `filters`, and optional `risk_controls`. A minimal side block:

```json
{
  "long": {
    "entry": [
      {"type": "compare", "left": "close", "op": ">", "right": "sma_50"},
      {"type": "compare", "left": "adx_14", "op": ">", "right": 20},
      {"type": "volume", "op": ">", "ref": "avg_volume_96", "mult": 1.2}
    ],
    "stop_loss_atr_mult": 1.5,
    "take_profit_atr_mult": 3.5,
    "management": {"move_to_breakeven_at_tp_pct": 0.5}
  },
  "filters": [
    {"type": "compare", "left": "adx_14", "op": ">", "right": 20}
  ]
}
```

### 4.2 Entry semantics

- `filters` are evaluated first and apply to both sides. A failed filter blocks all entries on that candle.
- `entry_any` is a list of OR groups; each group is a list of AND conditions. The first matching group wins.
- `entry` is the legacy single AND group, used when `entry_any` is absent.
- An empty or missing group never fires. Missing indicator values evaluate to `False`, never to a default.

### 4.3 The six condition primitives

| Type | Parameters | Semantics |
|---|---|---|
| `compare` | `left`, `op`, `right` | `left op right`; operands may be series names, numbers, or `{name, mult, offset}` |
| `cross` | `a`, `b`, `dir` | `dir: "above"` — a was ≤ b and is now > b; any other value — a was ≥ b and is now < b |
| `range` | `value`, `min`, `max` | Inclusive range check |
| `volume` | `op`, `ref`, `mult` | `volume op ref × mult` |
| `slope` | `value`, `dir` | `dir: "up"` — value rose versus the previous candle; otherwise fell |
| `distance` | `a`, `b`, `min_pct`, `max_pct` | Percentage distance between operands within optional bounds |

`cross` and `slope` need the previous candle's context; on the first bar they return `False`.

### 4.4 Indicator frame

All series are computed on 15m candles, with a parallel 1h frame merged without lookahead:

- OHLCV; SMA 20/50; RSI 14; ATR 14; Bollinger Bands; MACD (line, signal, histogram); ADX 14; daily-reset VWAP;
- previous-day pivot, resistance 1–3 and support 1–3;
- average volume 20 and 96;
- 1h versions of SMA 20/50, RSI 14, ATR 14, Bollinger, MACD, ADX, VWAP, pivots and average volumes.

1h features are merged with `merge_asof` so a 15m candle only sees the last **closed** 1h candle. The backtest engine also forward-fills a few 4h columns (4h volume, average volume, ATR, velocity and close position), but they are not exposed in `AVAILABLE_SERIES`; strategies and live trading use the 15m + 1h frame only.

### 4.5 Validation

`validate_strategy_spec()` rejects a spec unless:

- it is an object containing at least one side;
- every condition uses one of the six allowed types and valid operands;
- every entry group contains a **volume filter**, a **trend filter** and a **level-or-momentum confirmation**;
- each side defines a stop (ATR multiplier or percentage) and a take profit (ATR multiplier or percentage).

The trend/level classification is based on the series referenced by the conditions, not on a free-text label. A spec that fails is rejected outright; it is never partially applied.

### 4.6 Engine defaults

`ensure_engine_defaults()` returns a deep copy with gaps filled:

- ATR stop/take multipliers are added only when the side has neither ATR multipliers nor percentage fallbacks.
- The `management` block is created if missing; **only absent keys** are filled. An explicit `null` is preserved, because disabling breakeven or trailing is a deliberate strategy choice (the A6 archetype relies on it).
- `risk_controls` is created if missing or not an object.

Default management: breakeven at 0.5 of the take-profit distance with a 0.1% offset, no trailing, max hold 120 candles, soft exits off.

Default `risk_controls`: enabled, pause after 4 consecutive losses, 32-candle pause, or 6 losses within the last 10 trades.

### 4.7 Stop and take-profit calculation

`compute_stop_take()` is shared by backtest and live trading:

- ATR multipliers take priority when ATR is available and positive;
- otherwise `stop_loss_pct` and the first value of `take_profit_pct` are used;
- long: SL = entry − distance, TP = entry + distance; short: mirrored.

Only the **first** take-profit value is used. There is no partial take-profit ladder.

### 4.8 Risk controls and parity

`risk_controls` pauses new entries after a losing streak or after N losses in a rolling window. The backtest and the live auto trader use the same rules and the same 15m candle accounting. In live trading the risk-control state is persisted and reset after 24 hours of inactivity, because a loss streak from a week ago is no longer a streak.

---

## 5. AI layer

### 5.1 Client

`DeepSeekClient` wraps the OpenAI SDK against the DeepSeek endpoint. Analysis, revision and optimization calls request `response_format={"type": "json_object"}`; initialization relies on the prompt contract and is parsed with a `json_repair` fallback.

| Call | Limit | Temperature | Output |
|---|---|---|---|
| `init_symbol` | 5 iterations; web search tools only in the first 3 | 0.5 | Research, `strategy_spec`, rule lists, rules text |
| `revise_init_strategy` | one revision per call | 0.2 | Corrected spec and rules |
| `optimize_strategy` | one proposal per call | 0.2 | New spec, rules, change summary |
| `analyze` | single call, max 2000 tokens | 0.3 | JSON with analysis, setup, signal, position update |
| `chat_with_tools` | 5 tool iterations, max 2000 tokens | 0.5 | Text answer |

Initialization and optimization use 8000/16000 max tokens respectively because the full spec and rule set must fit in one JSON object.

### 5.2 Coin initialization

`ui/pages/coin_page.py` calls `run_init_with_sanity()`:

1. The model receives the morning package, the init prompt and `web_search` (first three iterations) and must return strict JSON.
2. The returned spec is validated. Invalid specs are sent back as feedback.
3. A sanity backtest replays the spec over the last **60 days** of 15m history.
4. Diagnostics require: at least **1.5 trades/week**, PF ≥ 1.0 or non-negative expectancy, and no more than **50%** of losses closing within **3 candles**.
5. On defects, the model receives the numbers plus a remediation checklist and revises — up to **two revision rounds**. The best PF seen is kept.
6. The accepted response is processed by `ui/ai_handlers.py`: research, `strategy_spec`, `trading_rules.md`, rule lists and the indicator snapshot are written to `data/{SYMBOL}/`.

If the sanity backtest cannot run (no fetcher, insufficient history, network error), initialization proceeds with the original response and a warning in the log.

### 5.3 Analysis responses

`analyze()` returns a JSON object with some of:

- `analysis` — market narrative and key levels;
- `setup` — conditional watch: direction, entry, SL, TPs, conditions, cancel conditions, confidence;
- `signal` — actionable signal; only stored when `confidence_pct > 0`;
- `position_update` — advice for an open position;
- `new_key_events` — events added to the compressed day context.

`ui/ai_handlers.py` guarantees a safe empty setup when the model returns none, so the UI always has a structure to render. Signals and setups are advisory state only.

### 5.4 Chat tools

`tool_registry.py` exposes 12 local tools: read/append/replace trading rules, read/update setup, read analysis, read active trade, read trade stats, read news, read extended news analysis, and read/append behavior rules. The executor mutates the coin's memory only. There is no order-placement tool.

### 5.5 Data packages

`data_fetcher.py` builds three tiers:

| Package | Candles | Extras |
|---|---|---|
| **Morning** | up to 64×15m and 15×1h (config defaults), `morning_days_back` days of fundamentals | Orderbook, recent trades, funding/OI/long-short, Fear & Greed, news, market stats, volume profile, key events |
| **Intraday** | up to 30×15m (hard cap; the `intraday_candles_count` setting defaults to 50 and widens the fetch window), 15×1h | Fundamentals for the window, orderbook, trades, news, indicators, market stats |
| **Intraday-light** | 2×15m, 2×1h | Minimal context for an existing thesis |

`market_stats` contains an adaptive ADX threshold (percentile-based for the symbol), 24h BTC correlation (cached), open-interest delta, funding rate, long/short ratio and Fear & Greed when available.

---

## 6. Data layer

### 6.1 Live data

`BybitDataFetcher` uses pybit public endpoints for OHLCV, orderbook, recent trades, funding, open interest, long/short ratio and Fear & Greed, and `news_fetcher.py` for RSS news with optional FinBERT sentiment. Network calls are used by live trading, coin initialization and AI analysis.

### 6.2 Local backtest data

`data_loader.py` is the only source for backtest and optimization. Layout:

```
backtest_data/
    XRPUSDT/
        XRPUSDT_15m_2024.csv
        XRPUSDT_15m_2025.csv
    SOLUSDT/
        SOLUSDT_15min_2025.csv
```

Rules:

- CSV may be comma- or tab-separated.
- The time column may be `timestamp` or `datetime_utc`; it is normalized to UTC.
- Required columns: `timestamp`, `open`, `high`, `low`, `close`, `volume`.
- Files are selected by the year in the filename; files without a year are always included.
- If several files match a year, a `15m`/`15min` file is preferred.

### 6.3 Coverage checks

Before a run, `load_backtest_candles()` builds the expected 15m grid and checks:

- both period edges are covered within **4 candles**;
- missing candles are at most **2%** of the internal grid;
- no continuous gap exceeds **8 candles**.

The end date is clamped to the last closed candle, so “up to today” is not treated as a data defect. Any failure raises `LocalDataError` with the message `OHLCV not enough - download first!` plus the specific reason and the expected folder.

Nothing is downloaded silently. This keeps optimization reproducible and fast, and prevents a multi-minute API fetch from being mistaken for a strategy result.

---

## 7. Backtest engine

### 7.1 Entry points

- `BacktestEngine.run(symbol, category, strategy_spec, start_date, end_date, ...)` loads local candles and calls the core.
- `BacktestEngine.run_on_dataframe(df, symbol, strategy_spec, ...)` runs on a prepared frame; the optimizer and the init sanity check use this to avoid recomputing indicators.

If the frame does not already contain indicator columns, `_build_indicator_frame()` computes them once.

### 7.2 Execution model

For each candle `i` (starting from 1):

1. If a pending entry exists and no position is open, fill at the **open of candle i**, with slippage against the trade.
2. If a position is open, increment `bars_held` and check exits on candle `i`:
   - hard exits: stop loss first, then take profit, using the candle's high/low;
   - soft exits: `time_stop`, `level_failure`, `trend_loss`, `macd_flip`, evaluated on the close.
3. On exit, charge commission and exit slippage, update capital, append the trade, and `continue` — **no new entry on the exit candle**.
4. After a loss, update the streak counters and possibly start a cooldown.
5. If a position remains open, apply management (breakeven, trailing) using the closed candle and `continue`. The new stop becomes active on the next candle, matching the live `set_trading_stop` timing.
6. During cooldown, skip signal search.
7. Evaluate global filters, then long, then short. A matched group becomes a pending entry for the next candle.

At the end of the data, any open position is closed at the last close with reason `end_of_period` (no slippage, since this close has no live analog).

### 7.3 Signals and stops

- Signals are evaluated on the **closed** candle `i` and filled on `i+1`.
- ATR for SL/TP and the entry snapshot come from the **signal candle**, because at the next open the entry candle does not exist yet.
- `entry_reasons` stores per-condition pass/fail with actual values; `entry_snapshot` stores RSI, ADX, ATR, pivots and related values at the signal candle.

### 7.4 Costs and sizing

- Default commission: **0.055% per side** (engine default; the Backtest page field defaults to 0.05%, so check it before comparing runs).
- Default slippage: **0.05%** against the trade on entry and on every market exit — `stop_loss`, `take_profit`, `time_stop`, `level_failure`, `trend_loss`, `macd_flip`. `end_of_period` is the only exception.
- The engine compounds on the **full current capital** for every trade. There is no position sizing, leverage or partial allocation in the backtest; `return_pct` is therefore an all-in compounded return, not a portfolio return.

### 7.5 Statistics

`_compute_stats()` reports: total trades, win rate, total P&L %, return %, final capital, max drawdown %, profit factor (999.0 when there are no losses), average trade %, expectancy %, average win/loss %, and long/short counts. Risk-control metadata (activations, skipped candles) is attached separately.

### 7.6 Reports

- The Backtest page renders a stats table, risk-control info and the full trade list.
- `export_backtest_to_xlsx()` writes `{SYMBOL}_backtest_{start}_{end}.xlsx` with Statistics and Trades sheets to the selected folder (default `data/backtests/`).

---

## 8. Optimization

### 8.1 Inputs

`BacktestOptimizer.run()` receives the symbol, category, period, initial capital, commission, iteration limit, walk-forward folds, initial TRAIN share, optional seed archetype, entry-freezing flag, weak-holdout flag and the six robustness thresholds. The Backtest page defaults are:

| Field | Default |
|---|---|
| Period | last 180 days |
| Initial capital | 1000 |
| Commission per side | 0.05% |
| Iterations | 10 (max 30) |
| Initial TRAIN share | 70% |
| Walk-forward TEST windows | 6 |
| Phase 0 screening | off |
| Freeze entries | off |
| Allow weak holdout save | off |

### 8.2 Sample roles

The period is split into three parts with distinct roles:

- **TRAIN** — tuning and local search.
- **TEST** — selection and validation. It is **not** out-of-sample: the model sees TEST metrics and is optimized against them.
- **HOLDOUT** — the last **15%**, at least **500 candles**, never shown to the search. It is the only out-of-sample arbiter.

At least **3000 candles** must remain for optimization; otherwise holdout is disabled and the run proceeds without it.

With multiple folds, TRAIN starts at the configured share and expands before each consecutive TEST window. Fold statistics merge trades for expectancy and profit factor; returns compound across windows, and the reported drawdown is the worst window drawdown rather than an average.

### 8.3 Per-iteration loop

1. Evaluate the current spec on all TRAIN/TEST windows.
2. Record a candidate: stats, score breakdown, robustness, diagnostics, spec, rules.
3. **Local search** — if TRAIN PF ≥ 0.90 and there are at least 30 TRAIN trades, try 8 single-knob numeric mutations. The best TRAIN score improvement is recorded as `{iteration}-local`.
4. **Anchor check** — the anchor is the best candidate by score, regardless of acceptance. If the current score fell by more than `max(0.5, 2% of anchor score)`, roll back the search base to the anchor.
5. **AI proposal** — up to 3 attempts. Each proposal is validated, inherited engine blocks are restored, frozen entries and the exit corridor are enforced, the change budget is checked (max 2 knobs), and fingerprints already tested are rejected. A failed attempt receives an explicit retry instruction.
6. **Programmatic fallback** — if no valid AI proposal survives, try up to 20 single-knob mutations.
7. Continue until the iteration limit.

The AI sees a compact summary: aggregated TRAIN/TEST stats, per-window results, robustness diagnostics, the search gradient (which changes helped or hurt versus the parent), the anchor label and score, and the list of rejected fingerprints.

### 8.4 Scoring

The raw selection score is aligned with the acceptance gate:

```
score = 10 × min(TEST t-stat, 3)          (only with ≥10 TEST trades)
      + 0.30 × TEST return
      + 1.5 × (min(TEST PF, 2.5) − 1)
      + 1.5 × TRAIN expectancy
      + 0.8 × (min(TRAIN PF, 2.5) − 1)
      + 0.015 × min(TRAIN trades, 80)
      − 0.30 × max(TEST drawdown − 2, 0)
      − 0.08 × max(|TRAIN−TEST return| − 10, 0)
      − 4.0 × max(|TRAIN−TEST expectancy| − 0.15, 0)
      − 1.5 × max(TEST profit concentration − 0.60, 0)
```

A window-stability penalty (up to 3.0) is subtracted from this raw score to produce the final selection score. The penalty grows when too few windows are profitable, have positive expectancy, or have PF > 1, when the worst window is below −5%/−10%, and when return dispersion is high.

### 8.5 Acceptance gate

A candidate is `acceptable` only when **all** hold:

- at least **10 TEST trades**;
- TRAIN expectancy > 0;
- TEST expectancy > 0;
- TRAIN PF > 1.0;
- TEST PF > 1.0;
- TEST expectancy t-statistic ≥ **2.0** (`t = mean / (std / √n)`, sample std).

The t-statistic is an optimistic bound because trades cluster by regime; the code documents raising it to 2.5–3.0 when many candidates are tested.

### 8.6 Robustness

Across walk-forward windows the defaults require:

- ≥ 67% profitable windows;
- ≥ 67% windows with positive expectancy;
- ≥ 67% windows with PF > 1;
- median window return ≥ 0;
- worst window ≥ −5%;
- stability score ≥ 0.5.

Ratios are snapped to the exact fraction possible for the window count (e.g. 2/3 rather than a literal 0.67). Statuses are `robust`, `fragile` or `unstable`. A fragile candidate is blocked from displacing a robust best unless its score is at least 10% higher; the flag `block_fragile_best_candidate` controls this.

### 8.7 Holdout gate and saving

The final candidate is the best **acceptable** candidate; if none is acceptable, the anchor is still evaluated on holdout for research purposes but is never saved.

Holdout statuses:

- `passed` — ≥ 10 trades, expectancy > 0, PF > 1.05, return > 0;
- `weak_pass` — 5–9 trades with good metrics;
- `failed` — bad metrics or fewer than 5 trades.

Saving rules:

- `passed` → saved to `state.json` (`strategy_spec`) and `trading_rules.md`.
- `weak_pass` → saved only when `allow_weak_holdout_save` is enabled.
- `failed` → never saved; the coin keeps its old spec.
- holdout disabled → the holdout check does not block saving.

### 8.8 Phase 0 screening and benchmark

Phase 0 (optional, slow) evaluates 10 fixed archetypes on the optimization period: A1 trend pullback, A2 volume breakout, A3 mean reversion, A4 trend momentum, A5 strong volume breakout, A6 short momentum, R1 Bollinger mean reversion, R2 RSI reversion, R3 range boundaries, R4 VWAP reversion, plus buy & hold.

- Screening never saves a strategy.
- If an archetype beats buy & hold with PF > 1.0, it becomes the starting point for the search. An explicit seed archetype selected in the UI overrides the automatic choice and enables Phase 0.
- The A6_SHORT_MOMENTUM reference benchmark is measured once on the same windows and costs; it is informational and does not gate or rank candidates.

### 8.9 Outputs

- A text report in `optimization_reports/{SYMBOL}_{timestamp}.txt` with every iteration, AI inputs/responses, score breakdowns, robustness and the final holdout.
- Per-iteration CSVs in the folder selected on the Backtest page (default `data/backtests/`): summary, TRAIN trades, TEST trades and specs.
- The UI shows the iteration history, best candidate, TRAIN/TEST comparison and holdout status.

---

## 9. Auto trading

### 9.1 Configuration

Auto trading is configured per coin on the Auto trading page:

| Field | UI default | `AutoTraderConfig` default |
|---|---|---|
| Share of total capital | 30% | 30% |
| Position size (% of coin capital) | 10% | 50% |
| Leverage | 1 | 10 |
| Daily loss limit | 1% | 1% |
| Monthly loss limit | 15% | 15% |
| Optimization period | 180 days | 90 days |
| Optimization iterations | 8 | 10 |
| Walk-forward folds | 3 | 3 |

The sum of capital shares across selected coins must not exceed 100%. Before starting, the app checks that the exchange minimum order size is reachable with the allocated capital and leverage; if not, the start is rejected with the reason in the log and UI.

### 9.2 Lifecycle

- One daemon thread per symbol; `MAX_POSITIONS_PER_SYMBOL = 1`.
- Starting is refused if auto mode is running for the same symbol.
- On start the spec is normalized with `ensure_engine_defaults()`, the config is written to `active_traders.json`, and the thread begins.
- On stop, the trader is removed from the restore file. Open positions are kept unless “close positions” is requested.
- After an application restart, `active_traders.json` restores the traders; position state is restored from `data/auto_trading/positions/{SYMBOL}.json`.

### 9.3 Main loop

- Timeframe: 15m. History is reloaded once per closed candle, with a 5-second delay after the boundary so Bybit has published the candle. Between boundaries the cached indicator frame is reused.
- On each closed candle: manage open positions, then detect signals with `SignalDetector` (same evaluator as the backtest).
- New entries are **market orders**; the backtest fills at the next open, and a post-only limit would change both the fill price and which trades exist. Legacy pending limit orders are still monitored for backward compatibility, but new entries do not create them.
- Exchange TP/SL is set immediately after the fill. If protection fails, the position is logged as `TPSL_FAILED` and the user is warned.
- Position size = allocated capital × position-size %; quantity is computed with the configured leverage and exchange filters.
- The taker fee is read from the exchange; 0.055% is the fallback.
- After a close, the live trader skips entries on the same candle, matching the backtest.

### 9.4 Risk limits

`RiskManager` tracks realized daily and monthly P&L plus unrealized P&L for the daily check, all as a percentage of current coin capital.

- **Daily loss limit** — closes all positions and stops the trader; it does not resume automatically and must be restarted manually.
- **Monthly loss limit** — pauses trading, runs an optimization over the configured window with the configured iterations and folds, logs the result, and automatically resumes. If no new strategy passes the gates, trading resumes with the old one.
- Day and month rollovers reset the corresponding counters and flags.
- `risk_controls` (loss streak / N losses in a window) pause new entries independently of the daily/monthly limits.

### 9.5 Error handling and persistence

- Network errors use exponential backoff (15 → 30 → 60 → 120 → 240 → 300 s) and **never** stop a trader automatically.
- Non-network errors are capped at **60 consecutive** occurrences, after which the trader stops itself.
- Risk state is persisted to `data/auto_trading/risk_state.json`; position state per symbol; `active_traders.json` for restore.
- Trade logs are written by `TradeLogger` (see section 10).

---

## 10. Journal, statistics and logs

### 10.1 Manual journal

Each coin has `data/{SYMBOL}/trade_journal.csv` with date, time, pair, direction, prices, result %, reason, entry/exit type, snapshots and P&L in USDT. The Trade journal page merges all coin journals with auto-trading trades into one table.

### 10.2 Auto-trading logs

`TradeLogger` writes weekly ISO files to `data/auto_trading/logs/`:

- `{SYMBOL}_trades_YYYY_Www.csv` — closed trades;
- `{SYMBOL}_events_YYYY_Www.csv` and `.html` — event stream with a readable HTML view;
- `{SYMBOL}_sl_updates_YYYY_Www.csv` — stop-loss changes;
- `{SYMBOL}_optimization_YYYY_Www.csv` — optimization results.

Files rotate weekly so CSV/HTML do not grow indefinitely.

### 10.3 Statistics

`utils/pnl_history.py` aggregates auto-trading trade CSVs and manual journals into monthly records with P&L, trade count and reconstructed month-end capital. Capital is reconstructed by walking backward from `current_capital` in `risk_state.json`; deposits and withdrawals make this approximate.

Note: the auto-trading logger now rotates **weekly** (`YYYY_Www`), while the statistics aggregator derives its bucket from the filename suffix and its docstring still describes monthly files. With weekly files the chart labels become week identifiers. Treat month-level totals as approximate until the two formats are aligned.

### 10.4 Logs page

Three tabs:

- **App Logs** — `logs/` (app, errors, user and rotated files);
- **Auto-trading Logs** — `data/auto_trading/logs/`;
- **Optimization Reports** — `optimization_reports/`.

Large files show only the last 500 lines; the full file can be downloaded. Deleting a file still open by the app is handled with a warning.

---

## 11. Configuration reference

### 11.1 `config.py`

| Setting | Value |
|---|---|
| `TRADING_PAIRS` | XRPUSDT, HYPEUSDT, SOLUSDT, ETHUSDT, DOGEUSDT, ARBUSDT (all linear) |
| `TIMEFRAME_1H` / `TIMEFRAME_15M` | `60` / `15` |
| `MORNING_1H_CANDLES` / `MORNING_15M_CANDLES` | 15 / 64 |
| `INTRADAY_1H_CANDLES` / `INTRADAY_15M_CANDLES` | 15 / 30 |
| `ORDERBOOK_DEPTH` | 10 |
| `RECENT_TRADES_LIMIT` | 100 |
| `INDICATORS_LATEST_MORNING` / `_INTRADAY` | 20 / 15 |
| `SCHEDULE_SECOND` / `SCHEDULE_MINUTES` | 5 / `0,15,30,45` |
| `DEFAULT_MAX_STOP_LOSS_PCT` | 2.0 |
| `BACKTEST_SLIPPAGE_PCT` | 0.05 |
| `AUTO_TRADING_ENABLED` | true |
| `UI_REFRESH_INTERVAL` | 5 s |

### 11.2 `app_settings.py` defaults

Morning window 3 days; intraday candles 50; all package sections enabled; orderbook depth 25; recent trades 100; fundamentals 1000; auto interval 15 minutes; max trades/day 5; initial capital 0; max stop 2%; ATR stop multiplier 1.5; timezone offset 0; light theme; news windows 24h/6h; FinBERT on; weak holdout off; robustness thresholds 0.67/0.67/0.67/0.0/−5.0/0.5; fragile-best blocking on.

### 11.3 UI defaults worth checking

- Backtest commission field: **0.05%**, engine default **0.055%**.
- Backtest period: last 180 days.
- Auto trading: position size 10%, leverage 1, optimization 180 days / 8 iterations.
- `AutoTraderConfig`: position size 50%, leverage 10, optimization 90 days / 10 iterations.

These differences are intentional defaults in different layers, not a single source of truth; always check the field before a live run.

---

## 12. File map

```
nicegui_app.py              Application entry point, shell, page routing, auto-trade restore
config.py                   Environment, symbols, timeframes, flags, defaults
app_settings.py             Persisted UI settings (data/settings.json)
strategy_spec.py            DSL, validation, defaults, SL/TP, condition evaluation
backtest_engine.py          Indicator frame, simulation, costs, statistics
data_loader.py              Local backtest CSVs, coverage checks, LocalDataError
data_fetcher.py             Bybit market data, packages, market stats
indicators.py               TA-Lib indicators, 1h features, merge_asof
ai_client.py                DeepSeek init/analyze/optimize/revise/chat
memory_manager.py           Per-coin state, journal, rules, archive
tool_registry.py            12 chat tools and their executor
web_search.py               Web search used during initialization
news_fetcher.py             RSS news and sentiment

prompts/
    system_prompt.py        System prompt and analysis contract
    init_prompt.py          Initialization prompt
    optimize_prompt.py      Optimization prompt

optimization/
    backtest_optimizer.py   Orchestrator: splits, loop, gates, saving
    archetypes.py           10 fixed archetypes and their grids
    baselines.py            Buy & hold baseline
    benchmark.py            A6 reference benchmark (measurement only)
    screen_runner.py        Phase 0 screening
    optimizer_data_utils.py Local data loading, splits, holdout split
    split_cache.py          Cached split frames
    optimizer_mutations.py  Local and fallback numeric mutations
    optimizer_scoring.py    Ranking score, acceptance gate, t-statistic
    optimizer_robustness.py Window robustness and penalties
    optimizer_anchor.py     Search anchor and rollback tolerance
    optimizer_diff.py       Spec diff and change budget
    optimizer_feedback.py   Search gradient and change lists
    optimizer_holdout.py    Holdout evaluation and statuses
    optimizer_summary.py    Per-iteration CSV summaries
    optimization_report.py  Text report writer

trading/
    auto_trader.py          Per-symbol daemon, loop, limits, persistence
    signal_detector.py      Live entry detection on strategy_spec
    position_manager.py     Market entries, exchange TP/SL, trailing, closes
    risk_manager.py         Daily/monthly loss limits, risk state
    executor.py             Bybit order/position/fee wrapper
    trade_logger.py         Weekly trade/event/SL/optimization logs

ui/
    pages/                  Summary, journal, chat, settings, backtest,
                            coin, auto trading, statistics, logs
    auto_mode.py            AI consultation loop
    ai_handlers.py          Response processing and memory writes
    init_validator.py       60-day sanity backtest and revisions
    trade_helpers.py        Journal merging, catch-up, archive helpers
    services.py             Service container
    app_context.py          Global UI context
    queues.py               UI-safe queues

utils/
    logger_setup.py         Logging configuration
    helpers.py              CSV/time helpers
    backtest_exporter.py    XLSX export
    pnl_history.py          Monthly P&L aggregation

tests/                      32 pytest modules covering execution, gates, parity
backtest_data/              Local OHLCV CSVs (gitignored)
data/                       Runtime state (gitignored)
logs/                       Application logs
optimization_reports/       Optimization text reports
```

---

## 13. Tests

The `tests/` package locks the behaviors most likely to drift:

- execution: next-open fills, close fill price, exit-candle blocking, exit slippage, market-entry-only, management timing, stop/take parity;
- data: local-only loading, coverage boundaries;
- spec: defaults with explicit nulls, sanitize parity, signal candle context;
- optimizer: acceptance t-stat, score/gate alignment, anchor feasibility and rollback, change budget, gradient lineage and parent diff, selection frame, split cache, local search attribution, benchmark measurement-only, A6 benchmark, optimizer wiring;
- live/backtest parity: cooldown parity, candle fetch timing, SL update error logging;
- UI structure: backtest page layout.

Run with:

```
pytest
```

---

## 14. Operational notes and current limitations

1. **Backtest data is external.** The repository ships no CSVs. Download or export 15m history into `backtest_data/{SYMBOL}/` before using Backtest or optimization. The error message tells you which folder and which coverage rule failed.
2. **Optimization is not out-of-sample on TEST.** TEST is used for selection. Only HOLDOUT is out-of-sample; a `weak_pass` holdout is statistically thin even when the operator allows saving.
3. **Returns are all-in.** The backtest compounds the entire current capital per trade with no leverage or position sizing, so its return is not directly comparable to the live auto trader's allocated-capital returns.
4. **Commission default mismatch.** The engine defaults to 0.055% per side; the Backtest page field defaults to 0.05%. Use one value consistently when comparing runs.
5. **Weekly logs vs monthly statistics.** See section 10.3; month totals may be approximate.
6. **Auto mode and auto trading are exclusive per coin.** Both can run on different coins, but not on the same one.
7. **One position per symbol, market entries.** There is no hedging, grid or partial TP ladder in live trading.
8. **UI is local and unauthenticated.** Do not bind it to a public interface without adding authentication and TLS.
9. **No strategy-visible 4h layer.** The backtest engine computes a few 4h columns internally, but they are not in `AVAILABLE_SERIES`; any description mentioning usable 4h indicators or a research lab refers to removed code.
10. **English UI only.** Documentation is maintained in English and Russian; the application itself has no language switch.

---

## 15. Disclaimer

This software is provided for informational and technical purposes only. It is not financial advice and offers no guarantee of profitability. Backtests and optimization results are historical simulations obtained under assumptions that may differ from live conditions. Trading perpetual futures with leverage can result in the loss of the entire deposit. Test on a testnet or demo account before risking real funds, restrict API key permissions (disable withdrawals), and comply with the license and your local regulations.
