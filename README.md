# AlphaPulse Quant — Zero-Lookahead Vectorized Backtester & Live Funding/Basis Toolkit

![AlphaPulse Banner](docs/assets/alphapulse-github-og-1280x640.png)

![AlphaPulse Live Demo](docs/assets/alphapulse_quant_demo.gif)

> **Research & backtesting software only.** Simulated performance is hypothetical, does not guarantee future results, and does not constitute financial or investment advice.

## Why AlphaPulse?

Most backtesters make it silently easy to overfit: centered rolling windows, same-bar close fills, missing taker fees & slippage, unmodeled perpetual funding drag, and 252-day equity Sharpe annualization applied to 24/7 crypto hourly bars.

**AlphaPulse** enforces institutional quantitative hygiene out of the box:
- **Dual Mathematical Lookahead Proof (`--verify-lookahead`)**: Automatically runs BOTH prefix-truncation invariance (`35% / 60% / 85%`) AND adversarial `+/-50%` future-perturbation invariance. If a strategy peeks even 1 bar ahead, AlphaPulse fails loudly.
- **Strict `t-1 -> t` Execution Shift**: Target weights computed at bar `t` close strictly earn bar `t+1` returns.
- **Two-Leg Delta-Neutral Native**: First-class Spot+Perp carry & pairs accounting where both legs pay real fees/slippage while only the perp leg pays/receives funding.
- **Zero-API-Key Live Public Market Data**: Multi-exchange failover across OKX, Hyperliquid, Gate.io, Bitget, Deribit, Binance Vision, and Coinbase.
- **Blazing Fast, Zero Bloat**: Pure Python stdlib core with automatic NumPy vectorization; outputs crisp terminal reports and zero-CDN dark/light SVG HTML tearsheets.

## Verified Benchmarks (Windows x64, Python 3.13, 17,520 Hourly Bars = 2.0 Full Years)

| Benchmark | Measured Result | Notes |
|---|---:|---|
| **6 Causal Indicators** (EMA, RSI, ATR, Bollinger, Donchian, VWAP) | **13.68 ms** | 17,520 bars (NumPy vectorized) |
| **Full 2-Year Backtest + 9x Dual Lookahead Proof** | **193.63 ms** | Includes prefix + future-shock invariance |
| **Independent QA Causal Canary** (OSS + Pro Strategies) | **18/18 PASS** | Fee monotonicity & flat-market sanity PASS |
| **Peak RSS Memory** | **< 120 MB** | Zero browser / heavy runtime deps |

## 30-Second Quickstart

```bash
pip install -e ".[fast]"

# 1. Live multi-exchange perpetual funding & basis scan (zero API keys)
python -m alphapulse.cli funding-scan --symbols BTC,ETH,SOL

# 2. Live BTC-USDT zero-lookahead backtest + dark/light SVG HTML tearsheet
python -m alphapulse.cli backtest --strategy donchian_breakout --symbol BTC-USDT --limit 300 --verify-lookahead --html tearsheet.html

# 3. Reproduce the 2-year (17,520-bar) benchmark + mathematical lookahead proof
python -m alphapulse.cli benchmark --bars 17520
```

## OSS Core vs AlphaPulse Pro v1.1.0

![AlphaPulse Pro Feature Card](docs/assets/alphapulse-feature-1200x675.png)

| Capability | OSS Core (MIT — Free) | AlphaPulse Pro v1.1.0 ($29 / $79 / $199) |
|---|:---:|:---:|
| Zero-lookahead vectorized engine + dual proof | Included | Included |
| Live multi-exchange OHLCV & funding scanner | Included | Included |
| Causal Strategy Modules | 3 Baseline | **15 Institutional Modules** (Funding Carry, Basis Arb, Kalman Pairs, Avellaneda-Stoikov MM Sim, Cross-Sectional Rank, Drawdown Circuit Breaker, Regime Ensemble, Kelly & Risk Parity) |
| `compare-all` 15x15 Correlation + Risk-Parity (`115.85 ms`) | — | Included |
| Walk-Forward OOS Validator + 500x Monte Carlo Stress Suite | — | Included |
| Interactive Dark/Light Multi-Strategy Tearsheet Studio | Single Tearsheet | Full Multi-Strategy Studio |
| Live Discord / Telegram / Slack / HMAC Webhook Alerts | — | Included |
| Offline Ed25519 License (Zero Telemetry, One-Time Purchase) | MIT | Starter $29 · Pro $79 · Desk $199 (5 seats) |

**Get AlphaPulse Pro (Live Paid Checkout — One-Time Offline License, 14-Day Refund Policy):**
- **Direct Checkout (itch.io):** [https://lllooo165.itch.io/alphapulse-pro](https://lllooo165.itch.io/alphapulse-pro)
- **Try Live Browser Sandbox:** [https://caliperdev.site/playgrounds/alphapulse_live_sandbox.html](https://caliperdev.site/playgrounds/alphapulse_live_sandbox.html)
- **Official Storefront & Pricing:** [https://caliperdev.site/pricing.html](https://caliperdev.site/pricing.html)

## License

MIT License — see [LICENSE](LICENSE).
