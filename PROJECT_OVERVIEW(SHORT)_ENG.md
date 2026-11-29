# Crypto Trading System — Short Description

A local Python/NiceGUI application for trading Bybit linear perpetuals. It follows one rule: **the LLM proposes, the engine disposes**. DeepSeek researches a coin and writes a strategy as strict JSON; a deterministic engine is the only thing that decides whether a trade happens.

The configured symbols are XRPUSDT, HYPEUSDT, SOLUSDT, ETHUSDT, DOGEUSDT and ARBUSDT (`config.TRADING_PAIRS`).

## strategy_spec — the executable contract

`strategy_spec.py` is the boundary between reasoning and execution. Per side (`long` / `short`) a spec declares:

| Field | Meaning |
|---|---|
| `entry` | One AND-group of conditions |
| `entry_any` | OR-combined AND-groups (takes priority over `entry`) |
| `stop_loss_atr_mult`, `take_profit_atr_mult` | ATR-based risk, with `stop_loss_pct` / `take_profit_pct` fallbacks |
| `management` | Breakeven, ATR trailing, max hold, optional soft exits |
| `filters` | Conditions applied to both sides |
| `risk_controls` | Cooldown after a losing streak or N losses in a window |

Conditions are built from six primitives — `compare`, `cross`, `range`, `volume`, `slope`, `distance` — evaluated against a fixed frame of 15m indicators plus 1h features: SMA, RSI, ATR, ADX, MACD, Bollinger Bands, daily-reset VWAP, previous-day pivots and average volumes. The backtest engine also computes a few 4h columns internally, but they are not exposed in `AVAILABLE_SERIES`, so strategies cannot reference them.

Three properties make the spec executable rather than descriptive:

- **Validation is opinionated.** Every entry group must contain a volume filter, a trend filter and a level-or-momentum confirmation, plus a stop and a take profit. A spec that fails is rejected; it is never silently half-applied.
- **One evaluator everywhere.** Backtest and live signal detection share the same condition semantics. A strategy that produced 100 trades in the backtest produces the same signals live.
- **Defaults close the gaps.** `ensure_engine_defaults()` fills only absent keys, so a partially specified spec still executes deterministically. An explicit `null` is preserved as a deliberate choice.

No LLM is called at execution time. Same spec + same data = same trades.

## How the application is used

The NiceGUI app is a local web UI. The sidebar contains Summary, Trade journal, Chat, Settings, Backtest, Statistics, Logs and — when `AUTO_TRADING_ENABLED=true` — Auto trading. Each configured coin has its own page with three tabs: **Analysis**, **Rules**, **Day archive**.

A coin's life cycle:

1. **Initialize.** The AI studies the coin (up to 5 iterations; web search is available for the first 3) and returns a `strategy_spec`, research and rules. The result is not trusted blindly: it is replayed on the last 60 days of 15m history. If trade frequency is below 1.5/week, PF < 1.0 with negative expectancy, or more than 50% of losses close within 3 candles, the model receives the diagnostics and revises — up to two rounds, keeping the best profit factor. The accepted spec is stored in `data/{SYMBOL}/state.json`.
2. **Monitor.** Morning, intraday and intraday-light data packages are sent to the model, which returns a setup (conditional watch) or a signal (`confidence_pct > 0`). Auto mode wakes on each closed 15m candle, uses the morning package once per UTC day and switches to the light package when a setup or an open position already exists.
3. **Trade.** AI output is advisory. Real orders come only from `trading/`, gated by two independent flags: `BYBIT_TESTNET` for orders and `BYBIT_DATA_TESTNET` for market data.

## Backtesting and optimization

Backtests and optimization read **local history only** from `backtest_data/{SYMBOL}/{SYMBOL}_15m_YYYY.csv` (comma or tab separated; `datetime_utc` or `timestamp`). Nothing is downloaded: if the period is not covered, the run fails with `LocalDataError` — “OHLCV not enough - download first!”.

Execution model: a signal on the close of bar *i* is filled at the open of *i+1*; ATR for SL/TP comes from the signal candle; only the first take-profit value is used; default commission is 0.055% per side; slippage is 0.05% against the trade on entry and on all market exits except the artificial `end_of_period` close. No new entry is opened on the exit candle, and management changes become active on the next candle.

Optimization splits the period into:

- **TRAIN** — tuning;
- **TEST** — selection and validation, not out-of-sample;
- **HOLDOUT** — the last 15% (minimum 500 candles), never seen during the search, the only out-of-sample arbiter.

The minimum optimization period is 3000 candles. The default UI run uses a 70% initial TRAIN share and 6 walk-forward TEST windows with an expanding TRAIN.

A candidate is **acceptable** only with at least 10 TEST trades, positive expectancy on TRAIN and TEST, PF > 1.0 on both, and a TEST expectancy t-statistic of at least 2.0. Robustness adds window requirements (default: 67% of windows profitable, with positive expectancy and PF > 1; median window return ≥ 0; worst window ≥ −5%; stability ≥ 0.5), and a fragile candidate is blocked from becoming “best”.

The search combines AI proposals (up to 3 per iteration, validated and deduplicated), 8 single-knob local mutations on TRAIN, and a fallback of 20 programmatic mutations. An anchor keeps the best candidate by score and rolls back when the score regresses. Before saving, the winner must clear the holdout gate: at least 10 trades, expectancy > 0, PF > 1.05 and positive return. 5–9 trades is `weak_pass` and blocks saving unless the operator explicitly allows it. Only a winner that clears every gate is written to `state.json` and `trading_rules.md`.

Phase 0 screening of the A1–A6 and R1–R4 archetypes never saves anything. It compares each archetype with buy & hold and, if one beats the baseline with PF > 1.0, uses it as the starting point for the search; an explicit seed archetype selected in the UI overrides this.

Reports: an XLSX file per backtest in `data/backtests/`, a text report in `optimization_reports/`, and per-iteration CSVs in the folder selected on the Backtest page (default `data/backtests/`).

## Auto trading

Each symbol runs in its own daemon thread on 15m candles with at most one position. New entries are market orders; the exchange taker fee is applied. Risk limits are per symbol: a daily loss limit closes positions and stops the trader until it is restarted manually; a monthly loss limit pauses trading, runs an optimization over the configured window, and automatically resumes.

State lives in `data/auto_trading/`; `active_traders.json` restores running traders after a restart. Network errors are retried with exponential backoff and never stop a trader; 60 consecutive non-network errors do.

Auto mode and auto trading are different things. Auto mode is an AI consultant: it stores setups and signals but never places orders. Auto trading is rule-based: it executes the stored `strategy_spec`.

## Journal, statistics, logs

- Manual trades are appended to `data/{SYMBOL}/trade_journal.csv`; the Trade journal page merges them with auto-trading trades.
- Auto trading writes weekly ISO files: `{SYMBOL}_trades_YYYY_Www.csv`, plus events, SL updates and optimization logs.
- Statistics builds a P&L and capital chart from the auto-trading trade logs and the manual journals.
- The Logs page has three tabs: App Logs, Auto-trading Logs, Optimization Reports.

## Design invariants

- **Zero lookahead** — signals on closed bars, fills on the next open, all rolling indicators shifted, pivots from the previous day.
- **Honest costs** — commission and slippage are charged where the live trader would pay them.
- **Deterministic replay** — the engine is pure pandas over a DataFrame it already holds.
- **Diagnosable trades** — every trade carries `entry_reasons` (per-condition pass/fail with actual values) and `entry_snapshot`.
- **Reasoning never touches money** — the chat can write rules and drafts, the analysis pipeline can raise confidence, and only `trading/` can place an order.

## Requirements and start

Python 3.10+, TA-Lib and the packages in `requirements.txt`. Copy `.env.example` to `.env` and set `DEEPSEEK_API_KEY`; Bybit keys are optional for public data but required for orders. Provide local CSVs in `backtest_data/` before running backtests or optimization. Start with:

```
python nicegui_app.py
```

The UI is English-only and serves on the first free port from 8081; it binds to `0.0.0.0`, so do not expose it to untrusted networks.
