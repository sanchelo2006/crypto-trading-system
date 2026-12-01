This is a trading system for manual and automated trading of Bybit linear perpetual futures. It combines a local NiceGUI interface, a deterministic strategy engine, and DeepSeek used for research, strategy generation and diagnostics.
| coin page | backtest | autotrading |
| :---: | :---: | :---: |
| ![coin page](assests/crypto_1.jpg) | ![backtest](assests/crypto_2.jpg) | ![autotrading](assests/crypto_3.jpg) |

In brief: the AI proposes a strategy as strict JSON (`strategy_spec`), and a deterministic engine executes it without any AI at runtime. Backtesting and optimization run on local historical data; candidates are screened with walk-forward validation, and the best candidate is checked against a holdout sample.

Documentation:

- [Short description (English)](<PROJECT_OVERVIEW(SHORT)_ENG.md>) · [Краткое описание (русский)](<PROJECT_OVERVIEW(SHORT)_RUS.md>)
- [Detailed description (English)](PROJECT_OVERVIEW_ENG.md) · [Подробное описание (русский)](PROJECT_OVERVIEW_RUS.md)

The application UI is English-only. Comments and suggestions are always welcome.

## ⚠️ Disclaimer

**Last updated: 04.11.2026**

users must disable the withdrawal permission in their API keys !!!!!

This software ("Bot", "Software") is provided solely for informational and technical purposes.
By cloning, running, configuring or otherwise using the Software, you fully accept this Disclaimer
and the terms of the [LICENSE](LICENSE) file. If you do not agree, do not use the Software.

### Not financial advice

Nothing in this repository — including the source code, documentation, comments, issues, pull requests,
configuration examples, strategy parameters, logs or correspondence with the maintainers — constitutes:

- investment, financial, legal or tax advice;
- a recommendation or offer to buy, sell or hold any asset;
- a guarantee or forecast of profit;
- an invitation to enter into any transaction.

All trading decisions are made **by you and you alone**. The maintainers are not registered as
investment advisers or brokers in any jurisdiction.

### No guarantee of profitability

Backtests, historical results, optimization results, paper-trading metrics and any performance figures
given in this repository are **purely illustrative**. They were obtained under conditions that may differ
from yours — different fees, spreads, liquidity, latency, slippage, exchange rules and market regimes.
Past results **do not guarantee** future results. The Software may be unprofitable, may contain
bugs and may not meet your goals.

### Risks

Trading digital assets involves a high level of risk, including the **risk of losing your entire
deposit**. By using the Software, you acknowledge, among other things:

- **Volatility** — crypto asset prices can change by tens of percent within minutes.
- **Leverage and liquidation** — when using margin or futures, losses may exceed the initial
  deposit, and positions may be forcibly liquidated.
- **Liquidity and slippage** — execution at the expected price is not guaranteed, especially on thin
  markets or during sharp moves.
- **Technical failures** — bugs in the code, network latency, exchange outages, API rate limits,
  endpoint changes, symbol delistings, token forks/migrations, as well as hosting or provider downtime.
- **Security** — leakage or compromise of API keys, account takeover, phishing and malware.
  You bear sole responsibility for the secure storage of keys and for restricting their permissions
  (for example, **disabling the withdrawal permission**).
- **Fees and funding** — trading fees, network fees and perpetual contract funding rates can significantly
  affect results.
- **Regulatory risk** — changes in legislation, restrictions on access to exchanges and tax consequences.
- **Human factor** — configuration errors, running multiple instances or choosing the wrong instrument
  or position size.

### Your responsibility

You bear sole responsibility for:

- assessing whether the Software meets your goals, experience and risk tolerance;
- determining your trading capital and avoiding risking funds whose loss would be critical for you;
- ensuring the legality of using the Software in your jurisdiction and paying applicable taxes;
- protecting your API keys, passwords and device access;
- testing the Software on a testnet or demo account **before** running it with real funds.

### Limitation of liability

To the maximum extent permitted by applicable law, the authors and maintainers of the Software
are not liable for any direct, indirect, incidental, special, consequential or punitive damages —
including lost profit, lost deposits, lost opportunities, downtime or data loss — arising in connection with the use
or inability to use the Software, even if they were advised of the possibility of
such damages.

The Software is provided **"as is"** and **"as available"**, without any warranties, express or
implied, including, but not limited to, warranties of merchantability, fitness for a particular
purpose and non-infringement.

### No fiduciary relationship

Use of the Software does not create any fiduciary, advisory, brokerage or agency relationship between
you and the authors or maintainers. The maintainers do not hold, manage or have access to your funds.

### Eligibility of use

The Software is intended for adults who have reached the legal age. You confirm that you are not subject to sanctions or
regulatory restrictions that prohibit you from using digital assets or automated trading, and that such
use is not prohibited in your jurisdiction.

### Changes

This Disclaimer may be updated at any time. The current version is always available in this repository.
Continued use of the Software after changes are published constitutes your acceptance of them.

### Acceptance of terms

By running the Software, connecting API keys or otherwise using it, you confirm that you have read
and understood this Disclaimer and fully accept all risks associated with it.

## 📄 License

This project is licensed under the **Business Source License 1.1 (BSL-1.1)**.

### What you MAY do:
- ✅ Read, study and learn from the source code
- ✅ Fork the repository for educational purposes
- ✅ Use the code for personal non-commercial experiments
- ✅ Modify the code for your own learning

### What you may NOT do:
- ❌ Use the software for real cryptocurrency trading
- ❌ Use the software to provide trading services to other persons
- ❌ Sell, sublicense or commercially exploit the software
- ❌ Deploy the software as a service (SaaS)

The Licensed Work will become available under the terms of the Apache License 2.0 on **January 1, 2029**.

For commercial licensing inquiries, contact: sanchelo2006@yandex.ru

Full license text: [LICENSE](LICENSE)
