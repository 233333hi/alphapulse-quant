"""Terminal and self-contained interactive HTML tearsheet renderers."""

from __future__ import annotations

import datetime as dt
import html
import json
from pathlib import Path
from typing import Optional, Sequence

from .engine import BacktestResult


def format_terminal_tearsheet(result: BacktestResult) -> str:
    """Format a crisp ASCII/UTF-8 terminal summary report."""
    s = result.summary_dict()
    lines = [
        "=" * 72,
        f"  ALPHAPULSE BACKTEST TEARSHEET  |  {s['strategy']}  ({s['symbol']} {s['timeframe']})",
        f"  Source: {s['source']}  |  Bars: {s['n_bars']}  |  Lookahead Verified: {s['lookahead_verified']}",
        "=" * 72,
        f"  Initial Capital : ${s['initial_capital']:>12,.2f}    Final Equity     : ${s['final_equity']:>12,.2f}",
        f"  Total Return    : {s['total_return_pct']:>+11.2f}%    Buy & Hold       : {s['buy_and_hold_return_pct']:>+11.2f}%",
        f"  CAGR            : {s['cagr_pct']:>+11.2f}%    Annualized Vol   : {s['annualized_volatility_pct']:>11.2f}%",
        f"  Sharpe Ratio    : {s['sharpe_ratio']:>12.3f}    Sortino Ratio    : {s['sortino_ratio']:>12.3f}",
        f"  Calmar Ratio    : {s['calmar_ratio']:>12.3f}    Max Drawdown     : {s['max_drawdown_pct']:>11.2f}%",
        f"  Max DD Duration : {s['max_drawdown_duration_bars']:>9d} bars    Ulcer Index      : {s['ulcer_index']:>12.4f}",
        "-" * 72,
        f"  Trades          : {s['num_trades']:>12d}    Win Rate         : {s['win_rate_pct']:>11.2f}%",
        f"  Profit Factor   : {s['profit_factor']:>12.3f}    Expectancy       : {s['expectancy_bps']:>+9.2f} bps",
        f"  Avg Hold        : {s['avg_holding_bars']:>8.1f} bars    Exposure         : {s['exposure_pct']:>11.2f}%",
        f"  Annual Turnover : {s['annualized_turnover']:>11.2f}x",
        "-" * 72,
        f"  Cost Attribution (additive sum over bars):",
        f"    Gross Price PnL : {s['gross_return_pct']:>+8.2f}%   Funding PnL : {s['total_funding_pnl_pct']:>+8.2f}%",
        f"    Trading Fees    : {-s['total_fees_paid_pct']:>+8.2f}%   Slippage    : {-s['total_slippage_paid_pct']:>+8.2f}%",
        "-" * 72,
        f"  NOTE: {s['disclaimer']}",
        "=" * 72,
    ]
    return "\n".join(lines)


def _svg_polyline(values: Sequence[float], width: int, height: int, pad: int = 18) -> tuple[str, float, float]:
    n = len(values)
    if n < 2:
        return "", 0.0, 0.0
    # Downsample gracefully if huge
    step = max(1, n // 400)
    sampled = [float(values[i]) for i in range(0, n, step)]
    if sampled[-1] != float(values[-1]):
        sampled.append(float(values[-1]))
    vmin = min(sampled)
    vmax = max(sampled)
    span = max(vmax - vmin, 1e-9)
    m = len(sampled)
    pts = []
    for idx, v in enumerate(sampled):
        x = pad + (width - 2 * pad) * (idx / max(1, m - 1))
        y = pad + (height - 2 * pad) * (1.0 - (v - vmin) / span)
        pts.append(f"{x:.1f},{y:.1f}")
    return " ".join(pts), vmin, vmax


def render_html_tearsheet(result: BacktestResult, out_path: Optional[Path] = None) -> str:
    """Render a self-contained, zero-CDN interactive HTML tearsheet (Light/Dark toggle)."""
    s = result.summary_dict()
    eq_pts, eq_min, eq_max = _svg_polyline(result.equity_curve, 860, 260)
    bh_pts, _, _ = _svg_polyline(result.benchmark_curve, 860, 260)
    dd_pts, dd_min, _ = _svg_polyline(result.drawdown_curve, 860, 140)

    # Shared y-scale for equity vs benchmark overlay
    combined_min = min(min(result.equity_curve), min(result.benchmark_curve))
    combined_max = max(max(result.equity_curve), max(result.benchmark_curve))
    span = max(combined_max - combined_min, 1e-9)

    def _overlay(vals: Sequence[float]) -> str:
        n = len(vals)
        step = max(1, n // 400)
        samp = [float(vals[i]) for i in range(0, n, step)]
        if samp[-1] != float(vals[-1]):
            samp.append(float(vals[-1]))
        pts = []
        for idx, v in enumerate(samp):
            x = 24 + 812 * (idx / max(1, len(samp) - 1))
            y = 18 + 224 * (1.0 - (v - combined_min) / span)
            pts.append(f"{x:.1f},{y:.1f}")
        return " ".join(pts)

    eq_overlay = _overlay(result.equity_curve)
    bh_overlay = _overlay(result.benchmark_curve)

    # Underwater fill polygon
    dd_poly = f"18,18 {dd_pts} 842,18" if dd_pts else ""

    t_start = dt.datetime.fromtimestamp(result.timestamps[0], tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    t_end = dt.datetime.fromtimestamp(result.timestamps[-1], tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    trade_rows = []
    for idx, t in enumerate(result.trades[-25:], start=max(1, len(result.trades) - 24)):
        et = dt.datetime.fromtimestamp(t.entry_ts, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
        xt = dt.datetime.fromtimestamp(t.exit_ts, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
        cls = "pos" if t.net_return_pct >= 0 else "neg"
        trade_rows.append(
            f"<tr><td>#{idx}</td><td>{html.escape(t.direction)}</td>"
            f"<td>{et}</td><td>{xt}</td><td>{t.holding_bars}</td>"
            f"<td>{t.avg_gross_exposure:.2f}x</td>"
            f"<td class='{cls}'>{t.net_return_pct:+.2f}%</td></tr>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AlphaPulse Tearsheet — {html.escape(result.strategy_name)} ({html.escape(result.symbol)})</title>
<style>
  :root[data-theme="light"] {{
    --bg: #f6f4ef; --card: #ffffff; --ink: #16181d; --muted: #5c6270;
    --line: #dedad0; --accent: #0b5fff; --bench: #8a8f9c; --pos: #0d8a55; --neg: #c9332b;
  }}
  :root[data-theme="dark"] {{
    --bg: #101216; --card: #171a21; --ink: #eceff4; --muted: #939aa8;
    --line: #272c38; --accent: #4d8dff; --bench: #6b7280; --pos: #22c58b; --neg: #f15b50;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         background: var(--bg); color: var(--ink); line-height: 1.5; padding: 28px 20px 56px; }}
  .wrap {{ max-width: 960px; margin: 0 auto; }}
  header {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 16px;
           border-bottom: 2px solid var(--ink); padding-bottom: 16px; margin-bottom: 24px; }}
  h1 {{ margin: 0; font-size: 1.55rem; letter-spacing: -0.02em; }}
  .meta {{ color: var(--muted); font-size: 0.85rem; margin-top: 4px; font-family: ui-monospace, monospace; }}
  button.theme-btn {{ background: var(--card); color: var(--ink); border: 1px solid var(--line);
                      padding: 8px 14px; border-radius: 6px; cursor: pointer; font-weight: 600; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 14px 16px; }}
  .kpi .lbl {{ font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }}
  .kpi .val {{ font-size: 1.35rem; font-weight: 700; margin-top: 4px; font-family: ui-monospace, monospace; }}
  .pos {{ color: var(--pos); }} .neg {{ color: var(--neg); }}
  .panel {{ background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 18px 20px; margin-bottom: 18px; }}
  .panel h2 {{ margin: 0 0 12px; font-size: 0.95rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }}
  svg {{ width: 100%; height: auto; display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; font-family: ui-monospace, monospace; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--line); }}
  th {{ color: var(--muted); font-weight: 600; font-size: 0.76rem; text-transform: uppercase; }}
  .legend {{ display: flex; gap: 18px; font-size: 0.8rem; color: var(--muted); margin-bottom: 8px; }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }}
  footer {{ margin-top: 24px; font-size: 0.78rem; color: var(--muted); border-top: 1px solid var(--line); padding-top: 14px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>AlphaPulse Tearsheet &mdash; {html.escape(result.strategy_name)}</h1>
      <div class="meta">{html.escape(result.symbol)} &middot; {html.escape(result.timeframe)} &middot; {result.n_bars} bars ({t_start} &rarr; {t_end}) &middot; source={html.escape(result.source)} &middot; lookahead_verified={result.lookahead_verified}</div>
    </div>
    <button class="theme-btn" onclick="const r=document.documentElement; r.dataset.theme=r.dataset.theme==='dark'?'light':'dark';">Toggle Theme</button>
  </header>

  <section class="kpi-grid">
    <div class="kpi"><div class="lbl">Total Return</div><div class="val {'pos' if s['total_return_pct']>=0 else 'neg'}">{s['total_return_pct']:+.2f}%</div></div>
    <div class="kpi"><div class="lbl">Sharpe Ratio</div><div class="val">{s['sharpe_ratio']:.3f}</div></div>
    <div class="kpi"><div class="lbl">Sortino Ratio</div><div class="val">{s['sortino_ratio']:.3f}</div></div>
    <div class="kpi"><div class="lbl">Max Drawdown</div><div class="val neg">-{s['max_drawdown_pct']:.2f}%</div></div>
    <div class="kpi"><div class="lbl">CAGR</div><div class="val">{s['cagr_pct']:+.2f}%</div></div>
    <div class="kpi"><div class="lbl">Profit Factor</div><div class="val">{s['profit_factor']:.2f}</div></div>
    <div class="kpi"><div class="lbl">Win Rate ({s['num_trades']} tr)</div><div class="val">{s['win_rate_pct']:.1f}%</div></div>
    <div class="kpi"><div class="lbl">Total Fees+Slip</div><div class="val neg">-{s['total_fees_paid_pct']+s['total_slippage_paid_pct']:.2f}%</div></div>
  </section>

  <section class="panel">
    <h2>01 // Equity Curve vs Buy &amp; Hold (${combined_min:,.0f} &ndash; ${combined_max:,.0f})</h2>
    <div class="legend">
      <span><span class="dot" style="background:var(--accent)"></span>Strategy (${s['final_equity']:,.2f})</span>
      <span><span class="dot" style="background:var(--bench)"></span>Buy &amp; Hold ({s['buy_and_hold_return_pct']:+.2f}%)</span>
    </div>
    <svg viewBox="0 0 860 260" role="img" aria-label="Equity curve">
      <polyline fill="none" stroke="var(--bench)" stroke-width="1.6" stroke-dasharray="5,4" points="{bh_overlay}" />
      <polyline fill="none" stroke="var(--accent)" stroke-width="2.4" points="{eq_overlay}" />
    </svg>
  </section>

  <section class="panel">
    <h2>02 // Underwater Drawdown (Worst: -{s['max_drawdown_pct']:.2f}%, Duration: {s['max_drawdown_duration_bars']} bars)</h2>
    <svg viewBox="0 0 860 140" role="img" aria-label="Underwater drawdown">
      <polygon fill="rgba(201,51,43,0.18)" points="{dd_poly}" />
      <polyline fill="none" stroke="var(--neg)" stroke-width="1.8" points="{dd_pts}" />
    </svg>
  </section>

  <section class="panel">
    <h2>03 // Cost &amp; Funding Attribution</h2>
    <table>
      <thead><tr><th>Component</th><th>Cumulative Impact</th><th>Notes</th></tr></thead>
      <tbody>
        <tr><td>Gross Price PnL</td><td class="{'pos' if s['gross_return_pct']>=0 else 'neg'}">{s['gross_return_pct']:+.3f}%</td><td>Strict t-1 causal signal &times; bar t return</td></tr>
        <tr><td>Perpetual Funding PnL</td><td class="{'pos' if s['total_funding_pnl_pct']>=0 else 'neg'}">{s['total_funding_pnl_pct']:+.3f}%</td><td>Short perp collects positive funding; long pays</td></tr>
        <tr><td>Trading Fees</td><td class="neg">-{s['total_fees_paid_pct']:.3f}%</td><td>Applied on every position turnover</td></tr>
        <tr><td>Execution Slippage</td><td class="neg">-{s['total_slippage_paid_pct']:.3f}%</td><td>Spread + market impact bps per side</td></tr>
        <tr><td>Annualized Turnover</td><td>{s['annualized_turnover']:.2f}x</td><td>Exposure {s['exposure_pct']:.1f}% of bars</td></tr>
      </tbody>
    </table>
  </section>

  <section class="panel">
    <h2>04 // Recent Trades (showing last {min(25, len(result.trades))} of {len(result.trades)})</h2>
    <table>
      <thead><tr><th>#</th><th>Side</th><th>Entry (UTC)</th><th>Exit (UTC)</th><th>Bars</th><th>Gross Exp</th><th>Net Return</th></tr></thead>
      <tbody>{''.join(trade_rows) if trade_rows else '<tr><td colspan="7">No completed trades in period.</td></tr>'}</tbody>
    </table>
  </section>

  <footer>
    <strong>AlphaPulse OSS Core v1.0.0</strong> &mdash; {html.escape(result.disclaimer)}
    <script type="application/json" id="alphapulse-summary">{json.dumps(s)}</script>
  </footer>
</div>
</body>
</html>
"""
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(doc, encoding="utf-8")
    return doc
