"""AlphaPulse OSS CLI — instant public OHLCV/funding puller & zero-lookahead backtester."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

from .data import fetch_live_funding_rates, fetch_live_ohlcv, generate_synthetic_ohlcv, load_ohlcv_csv
from .engine import BacktestConfig, run_backtest
from .indicators import atr, bollinger_bands, donchian_channels, ema, rsi
from .strategies import OSS_STRATEGIES, get_oss_strategy
from .tearsheet import format_terminal_tearsheet, render_html_tearsheet


def _cmd_strategies(_args: argparse.Namespace) -> int:
    for name in sorted(OSS_STRATEGIES):
        doc = (OSS_STRATEGIES[name].__doc__ or "").strip().splitlines()[0]
        print(f"  - {name:<22} {doc}")
    return 0


def _cmd_fetch(args: argparse.Namespace) -> int:
    out = Path(args.out) if args.out else None
    md = fetch_live_ohlcv(
        symbol=args.symbol,
        timeframe=args.timeframe,
        limit=args.limit,
        exchange=args.exchange,
        cache_path=out,
    )
    info = {
        "ok": True,
        "symbol": md.symbol,
        "timeframe": md.timeframe,
        "source": md.source,
        "n_bars": md.n_bars,
        "first_close": float(md.close[0]),
        "last_close": float(md.close[-1]),
        "saved_to": str(out.resolve()) if out else None,
    }
    print(json.dumps(info, indent=2))
    return 0


def _cmd_funding_scan(args: argparse.Namespace) -> int:
    coins = [c.strip().upper() for c in args.symbols.split(",") if c.strip()]
    snaps = fetch_live_funding_rates(coins, timeout=args.timeout)
    if args.json:
        print(json.dumps([asdict(s) for s in snaps], indent=2))
        return 0
    print(f"{'EXCHANGE':<13} {'SYMBOL':<16} {'RATE':>10} {'INT(h)':>6} {'APR %':>9} {'BASIS(bps)':>11} {'MARK':>12}")
    print("-" * 82)
    for s in snaps:
        print(
            f"{s.exchange:<13} {s.symbol:<16} {s.funding_rate*100:>+9.4f}% {s.interval_hours:>6.0f} "
            f"{s.annualized_apr_pct:>+8.2f}% {s.basis_bps:>+10.2f} {s.mark_price:>12,.2f}"
        )
    return 0


def _cmd_backtest(args: argparse.Namespace) -> int:
    if args.csv:
        md = load_ohlcv_csv(Path(args.csv), symbol=args.symbol, timeframe=args.timeframe)
    elif args.synthetic:
        md = generate_synthetic_ohlcv(n_bars=args.limit, timeframe=args.timeframe, symbol=args.symbol)
    else:
        md = fetch_live_ohlcv(symbol=args.symbol, timeframe=args.timeframe, limit=args.limit, exchange=args.exchange)

    strat = get_oss_strategy(args.strategy)
    cfg = BacktestConfig(
        initial_capital=args.capital,
        fee_bps=args.fee_bps,
        slippage_bps=args.slippage_bps,
        verify_causality=args.verify_lookahead,
    )
    t0 = time.perf_counter()
    res = run_backtest(md, strat, config=cfg, strategy_name=args.strategy)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if args.html:
        render_html_tearsheet(res, Path(args.html))

    if args.json:
        out = res.summary_dict()
        out["elapsed_ms"] = round(elapsed_ms, 2)
        print(json.dumps(out, indent=2))
    else:
        print(format_terminal_tearsheet(res))
        print(f"Completed in {elapsed_ms:.2f} ms" + (f" | HTML tearsheet: {args.html}" if args.html else ""))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    md = generate_synthetic_ohlcv(n_bars=args.bars, timeframe="1h", seed=42)
    t0 = time.perf_counter()
    _ = ema(md.close, 12)
    _ = ema(md.close, 36)
    _ = rsi(md.close, 14)
    _ = atr(md.high, md.low, md.close, 14)
    _ = bollinger_bands(md.close, 20)
    _ = donchian_channels(md.high, md.low, 24)
    ind_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    res = run_backtest(md, get_oss_strategy("donchian_breakout"), BacktestConfig(verify_causality=True))
    bt_ms = (time.perf_counter() - t1) * 1000.0

    payload = {
        "n_bars": md.n_bars,
        "years_simulated": round(md.n_bars / 8760.0, 2),
        "six_indicators_ms": round(ind_ms, 2),
        "backtest_with_lookahead_proof_ms": round(bt_ms, 2),
        "lookahead_verified": res.lookahead_verified,
        "sharpe_ratio": round(res.sharpe_ratio, 3),
    }
    print(json.dumps(payload, indent=2))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="alphapulse", description="AlphaPulse OSS — Zero-Lookahead Quant Backtester")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_str = sub.add_parser("strategies", help="List available OSS strategies")
    p_str.set_defaults(func=_cmd_strategies)

    p_fetch = sub.add_parser("fetch", help="Fetch live public OHLCV candles")
    p_fetch.add_argument("--symbol", default="BTC-USDT")
    p_fetch.add_argument("--timeframe", default="1h")
    p_fetch.add_argument("--limit", type=int, default=300)
    p_fetch.add_argument("--exchange", default="auto", choices=["auto", "okx", "binance_vision", "coinbase"])
    p_fetch.add_argument("--out", default="", help="Optional JSON output path")
    p_fetch.set_defaults(func=_cmd_fetch)

    p_fund = sub.add_parser("funding-scan", help="Scan live multi-exchange perpetual funding & basis")
    p_fund.add_argument("--symbols", default="BTC,ETH,SOL")
    p_fund.add_argument("--timeout", type=float, default=8.0)
    p_fund.add_argument("--json", action="store_true")
    p_fund.set_defaults(func=_cmd_funding_scan)

    p_bt = sub.add_parser("backtest", help="Run zero-lookahead backtest on live, CSV, or synthetic data")
    p_bt.add_argument("--strategy", default="donchian_breakout")
    p_bt.add_argument("--symbol", default="BTC-USDT")
    p_bt.add_argument("--timeframe", default="1h")
    p_bt.add_argument("--limit", type=int, default=500)
    p_bt.add_argument("--exchange", default="auto")
    p_bt.add_argument("--csv", default="", help="Optional local OHLCV CSV path")
    p_bt.add_argument("--synthetic", action="store_true", help="Use deterministic synthetic test fixture")
    p_bt.add_argument("--capital", type=float, default=10000.0)
    p_bt.add_argument("--fee-bps", type=float, default=5.0)
    p_bt.add_argument("--slippage-bps", type=float, default=3.0)
    p_bt.add_argument("--verify-lookahead", action="store_true", help="Run mathematical prefix-invariance lookahead proof")
    p_bt.add_argument("--html", default="", help="Write self-contained HTML tearsheet to path")
    p_bt.add_argument("--json", action="store_true")
    p_bt.set_defaults(func=_cmd_backtest)

    p_bm = sub.add_parser("benchmark", help="Run multi-year vectorized speed & lookahead-proof benchmark")
    p_bm.add_argument("--bars", type=int, default=17520, help="Default 17520 = 2 years of 1h crypto bars")
    p_bm.set_defaults(func=_cmd_benchmark)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
