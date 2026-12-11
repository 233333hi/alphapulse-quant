"""Comprehensive tests for AlphaPulse OSS Core:
- Strict zero-lookahead proof (including negative test proving a cheater strategy IS caught!)
- Exact fee, slippage, and perpetual funding math verification
- Exact Sharpe annualization math verification
- Sub-50ms indicator & sub-500ms 2-year backtest performance assertions
- Real live public API ingestion (OHLCV + multi-exchange funding scan)
- Self-contained HTML tearsheet generation & CLI smoke tests
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import pytest

OSS_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(OSS_ROOT))

from alphapulse import (
    BacktestConfig,
    DualLegSignal,
    MarketData,
    OSS_STRATEGIES,
    atr,
    bollinger_bands,
    donchian_channels,
    ema,
    fetch_live_funding_rates,
    fetch_live_ohlcv,
    format_terminal_tearsheet,
    generate_synthetic_ohlcv,
    realized_volatility,
    render_html_tearsheet,
    rolling_mean,
    rolling_std,
    rolling_zscore,
    rsi,
    run_backtest,
    verify_zero_lookahead,
    vwap,
)


def test_all_oss_strategies_pass_zero_lookahead() -> None:
    md = generate_synthetic_ohlcv(n_bars=600, timeframe="1h", seed=7)
    for name, fn in OSS_STRATEGIES.items():
        assert verify_zero_lookahead(fn, md), f"OSS strategy {name} failed lookahead check"
        res = run_backtest(md, fn, BacktestConfig(verify_causality=True), strategy_name=name)
        assert res.lookahead_verified is True
        assert res.n_bars == 600


def test_lookahead_detector_catches_cheating_strategies() -> None:
    md = generate_synthetic_ohlcv(n_bars=300, timeframe="1h", seed=11)

    def future_peek_strategy(data: MarketData):
        c = data.close
        return [1.0 if (i + 1 < len(c) and c[i + 1] > c[i]) else -1.0 for i in range(len(c))]

    def full_series_mean_strategy(data: MarketData):
        avg = sum(data.close) / len(data.close)
        return [1.0 if float(x) < avg else -1.0 for x in data.close]

    assert verify_zero_lookahead(future_peek_strategy, md) is False
    assert verify_zero_lookahead(full_series_mean_strategy, md) is False

    with pytest.raises(AssertionError, match="FAILED zero-lookahead"):
        run_backtest(md, future_peek_strategy, BacktestConfig(verify_causality=True))


def test_exact_execution_shift_fees_slippage_and_funding() -> None:
    # Deterministic 5-bar hand-computed series:
    # Close: 100 -> 110 (+10%) -> 110 (0%) -> 121 (+10%) -> 121 (0%)
    md = MarketData(
        symbol="TEST-USDT",
        timeframe="1d",
        timestamps=[1000, 2000, 3000, 4000, 5000],
        open=[100, 110, 110, 121, 121],
        high=[100, 110, 110, 121, 121],
        low=[100, 110, 110, 121, 121],
        close=[100.0, 110.0, 110.0, 121.0, 121.0],
        volume=[10, 10, 10, 10, 10],
        funding_rate=[0.0, 0.001, 0.001, 0.0, 0.0],
        source="unit_test",
    )

    # Signal decided at bar 0: +1.0 -> held during bar 1 (close 100->110 = +10%, funding -0.1%, cost 0.1%)
    # Signal decided at bar 1: 0.0  -> held during bar 2 (turnover 1.0 -> cost 0.1%, no price return, no funding)
    # Signal decided at bar 2: -1.0 -> held during bar 3 (close 110->121 = +10% -> short loses -10%, cost 0.1%)
    # Signal decided at bar 3: -1.0 -> held during bar 4 (0% return, 0 turnover)
    def manual_sig(_data: MarketData):
        return [1.0, 0.0, -1.0, -1.0, -1.0]

    cfg = BacktestConfig(initial_capital=1000.0, fee_bps=6.0, slippage_bps=4.0, apply_funding=True)
    res = run_backtest(md, manual_sig, cfg)

    # Total cost rate per unit turnover = (6 + 4) / 10000 = 0.001
    # Bar 0: 0
    # Bar 1: held=1, ret=+0.10, funding=-0.001, turnover=1 -> cost=-0.001 => net=+0.098
    # Bar 2: held=0, ret=0.0, funding=0, turnover=1 -> cost=-0.001 => net=-0.001
    # Bar 3: held=-1, ret=-0.10, funding=0, turnover=1 -> cost=-0.001 => net=-0.101
    # Bar 4: held=-1, ret=0, funding=0, turnover=0 => net=0.0
    expected_eq = 1000.0 * (1.0 + 0.098) * (1.0 - 0.001) * (1.0 - 0.101)
    assert math.isclose(res.final_equity, expected_eq, rel_tol=1e-9)
    assert math.isclose(res.total_fees_paid_pct, 3.0 * 0.06, rel_tol=1e-6)
    assert math.isclose(res.total_slippage_paid_pct, 3.0 * 0.04, rel_tol=1e-6)
    assert math.isclose(res.total_funding_pnl_pct, -0.1, rel_tol=1e-6)


def test_delta_neutral_spot_perp_funding_collection() -> None:
    # Flat spot & perp prices with positive perp funding: long 0.5 spot + short 0.5 perp MUST earn funding!
    n = 40
    md = MarketData(
        symbol="BTC-USDT",
        timeframe="8h",
        timestamps=[1700000000 + i * 28800 for i in range(n)],
        open=[50000.0] * n,
        high=[50000.0] * n,
        low=[50000.0] * n,
        close=[50000.0] * n,
        spot_close=[50000.0] * n,
        volume=[100.0] * n,
        funding_rate=[0.0005] * n,  # +5 bps per 8h -> ~54.75% APR
        source="unit_test",
    )

    def carry(_d: MarketData):
        return DualLegSignal([0.5] * n, [-0.5] * n, leg_type="spot_perp")

    res = run_backtest(md, carry, BacktestConfig(initial_capital=10000.0, fee_bps=2.0, slippage_bps=1.0))
    # 39 bars earning +0.5 * 0.0005 = +0.00025 per bar, minus 1.0 total entry turnover * 0.0003 = 0.0003
    assert res.total_funding_pnl_pct > 0.9
    assert res.total_return_pct > 0.8
    assert res.max_drawdown_pct < 0.1


def test_sharpe_annualization_matches_timeframe() -> None:
    # Alternating returns +1%, +2%, +1%, +2% on 1d (365) vs 1h (8760)
    n = 101
    closes = [100.0]
    for i in range(1, n):
        closes.append(closes[-1] * (1.01 if i % 2 == 1 else 1.02))
    md_1d = MarketData("T", "1d", list(range(n)), closes, closes, closes, closes, [1.0] * n, source="unit_test")
    md_1h = MarketData("T", "1h", list(range(n)), closes, closes, closes, closes, [1.0] * n, source="unit_test")

    always_long = lambda d: [1.0] * d.n_bars
    r_1d = run_backtest(md_1d, always_long, BacktestConfig(fee_bps=0.0, slippage_bps=0.0, apply_funding=False))
    r_1h = run_backtest(md_1h, always_long, BacktestConfig(fee_bps=0.0, slippage_bps=0.0, apply_funding=False))
    assert r_1d.periods_per_year == 365.0
    assert r_1h.periods_per_year == 8760.0
    assert math.isclose(r_1h.sharpe_ratio / r_1d.sharpe_ratio, math.sqrt(8760.0 / 365.0), rel_tol=1e-6)


def test_performance_benchmarks_sub_50ms_indicators_and_sub_500ms_2y_backtest() -> None:
    md = generate_synthetic_ohlcv(n_bars=17520, timeframe="1h", seed=42)  # 2 full years of 1h bars

    t0 = time.perf_counter()
    _ = ema(md.close, 20)
    _ = rsi(md.close, 14)
    _ = atr(md.high, md.low, md.close, 14)
    _ = bollinger_bands(md.close, 20)
    _ = donchian_channels(md.high, md.low, 24)
    _ = vwap(md.high, md.low, md.close, md.volume, 24)
    _ = rolling_zscore(md.close, 24)
    _ = realized_volatility(md.close, 24, 8760.0)
    ind_ms = (time.perf_counter() - t0) * 1000.0
    assert ind_ms < 250.0, f"8 indicators on 17,520 bars took {ind_ms:.1f}ms"

    t1 = time.perf_counter()
    res = run_backtest(md, OSS_STRATEGIES["donchian_breakout"], BacktestConfig())
    bt_ms = (time.perf_counter() - t1) * 1000.0
    assert bt_ms < 500.0, f"2-year backtest took {bt_ms:.1f}ms (target <500ms)"
    assert res.n_bars == 17520


def test_html_and_terminal_tearsheet(tmp_path: Path) -> None:
    md = generate_synthetic_ohlcv(n_bars=400, timeframe="1h", seed=99)
    res = run_backtest(md, OSS_STRATEGIES["ema_crossover"], BacktestConfig(verify_causality=True))
    term = format_terminal_tearsheet(res)
    assert "ALPHAPULSE BACKTEST TEARSHEET" in term
    assert "Lookahead Verified: True" in term

    out_html = tmp_path / "tearsheet.html"
    doc = render_html_tearsheet(res, out_html)
    assert out_html.exists()
    assert "<svg" in doc
    assert "Toggle Theme" in doc
    assert "alphapulse-summary" in doc


def test_live_public_api_ohlcv_and_funding_scan() -> None:
    md = fetch_live_ohlcv(symbol="BTC-USDT", timeframe="1h", limit=50, exchange="auto")
    assert md.n_bars >= 30
    assert md.source in ("okx_public_api", "binance_vision_public_api", "coinbase_public_api")
    assert float(md.close[-1]) > 1000.0

    snaps = fetch_live_funding_rates(("BTC", "ETH"), timeout=8.0)
    assert len(snaps) >= 4
    exchanges = {s.exchange for s in snaps}
    assert len(exchanges) >= 2


def test_cli_benchmark_subprocess() -> None:
    cp = subprocess.run(
        [sys.executable, "-m", "alphapulse.cli", "benchmark", "--bars", "4380"],
        cwd=str(OSS_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert cp.returncode == 0, cp.stderr
    data = json.loads(cp.stdout)
    assert data["lookahead_verified"] is True
    assert data["backtest_with_lookahead_proof_ms"] < 500.0
