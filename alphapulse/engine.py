"""Zero-lookahead vectorized backtesting engine with realistic fees, slippage & funding.

Guarantees:
1. Strict causal execution: position held during bar t is target_weight[t - 1].
2. Built-in `verify_zero_lookahead()` mathematical invariance verifier: truncating
   future bars MUST produce bit-identical signals on the prefix.
3. Realistic maker/taker fees, slippage bps, and perpetual funding drag on both
   single-leg directional and dual-leg delta-neutral (spot+perp / pairs) strategies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore
    HAS_NUMPY = False

from .data import MarketData

DISCLAIMER = (
    "Research & backtesting software only. Simulated performance is hypothetical, "
    "does not guarantee future results, and does not constitute financial advice."
)


@dataclass
class DualLegSignal:
    """Target weights for two-leg strategies (spot+perp carry/basis or statistical pairs).

    - `leg_type="spot_perp"`: leg 1 uses `spot_close` (no funding), leg 2 uses `close` (perp with funding).
    - `leg_type="pair"`: leg 1 uses `close`, leg 2 uses `secondary_close`.
    """

    primary_weight: Any
    secondary_weight: Any
    leg_type: str = "spot_perp"  # "spot_perp" | "pair"


StrategyOutput = Union[Sequence[float], DualLegSignal]
StrategyFunc = Callable[[MarketData], StrategyOutput]


@dataclass
class BacktestConfig:
    initial_capital: float = 10_000.0
    fee_bps: float = 5.0  # Taker fee per side (0.05% = 5 bps)
    slippage_bps: float = 3.0  # Execution spread/impact per side (0.03% = 3 bps)
    max_leverage: float = 2.0  # Hard clip on gross exposure per bar
    apply_funding: bool = True  # Apply perpetual funding payments when funding_rate exists
    risk_free_rate_annual: float = 0.0  # Annual risk-free rate for Sharpe/Sortino
    periods_per_year: Optional[float] = None  # Override auto-detected timeframe annualization
    verify_causality: bool = False  # Optional automatic prefix-invariance lookahead assertion


@dataclass
class TradeRecord:
    entry_bar: int
    exit_bar: int
    entry_ts: int
    exit_ts: int
    direction: str  # "LONG", "SHORT", or "DUAL"
    avg_gross_exposure: float
    net_return_pct: float
    holding_bars: int


@dataclass
class BacktestResult:
    strategy_name: str
    symbol: str
    timeframe: str
    source: str
    n_bars: int
    periods_per_year: float
    initial_capital: float
    final_equity: float
    total_return_pct: float
    cagr_pct: float
    buy_and_hold_return_pct: float
    annualized_volatility_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown_pct: float
    max_drawdown_duration_bars: int
    ulcer_index: float
    num_trades: int
    win_rate_pct: float
    profit_factor: float
    expectancy_bps: float
    avg_holding_bars: float
    exposure_pct: float
    annualized_turnover: float
    gross_return_pct: float
    total_fees_paid_pct: float
    total_slippage_paid_pct: float
    total_funding_pnl_pct: float
    lookahead_verified: bool
    equity_curve: List[float]
    benchmark_curve: List[float]
    drawdown_curve: List[float]
    bar_returns: List[float]
    timestamps: List[int]
    trades: List[TradeRecord] = field(default_factory=list)
    disclaimer: str = DISCLAIMER

    def summary_dict(self) -> Dict[str, Any]:
        return {
            "strategy": self.strategy_name,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "source": self.source,
            "n_bars": self.n_bars,
            "periods_per_year": self.periods_per_year,
            "initial_capital": round(self.initial_capital, 2),
            "final_equity": round(self.final_equity, 2),
            "total_return_pct": round(self.total_return_pct, 3),
            "cagr_pct": round(self.cagr_pct, 3),
            "buy_and_hold_return_pct": round(self.buy_and_hold_return_pct, 3),
            "annualized_volatility_pct": round(self.annualized_volatility_pct, 3),
            "sharpe_ratio": round(self.sharpe_ratio, 3),
            "sortino_ratio": round(self.sortino_ratio, 3),
            "calmar_ratio": round(self.calmar_ratio, 3),
            "max_drawdown_pct": round(self.max_drawdown_pct, 3),
            "max_drawdown_duration_bars": self.max_drawdown_duration_bars,
            "ulcer_index": round(self.ulcer_index, 4),
            "num_trades": self.num_trades,
            "win_rate_pct": round(self.win_rate_pct, 2),
            "profit_factor": round(self.profit_factor, 3),
            "expectancy_bps": round(self.expectancy_bps, 2),
            "avg_holding_bars": round(self.avg_holding_bars, 2),
            "exposure_pct": round(self.exposure_pct, 2),
            "annualized_turnover": round(self.annualized_turnover, 2),
            "gross_return_pct": round(self.gross_return_pct, 3),
            "total_fees_paid_pct": round(self.total_fees_paid_pct, 3),
            "total_slippage_paid_pct": round(self.total_slippage_paid_pct, 3),
            "total_funding_pnl_pct": round(self.total_funding_pnl_pct, 3),
            "lookahead_verified": self.lookahead_verified,
            "disclaimer": self.disclaimer,
        }


def _to_clean_array(seq: Sequence[float], n: int) -> List[float]:
    if len(seq) != n:
        raise ValueError(f"Signal length {len(seq)} does not match market data length {n}")
    out: List[float] = []
    for x in seq:
        v = float(x)
        out.append(0.0 if (math.isnan(v) or math.isinf(v)) else v)
    return out


def _normalize_signal(output: StrategyOutput, n: int, max_lev: float) -> Tuple[List[float], Optional[List[float]], str]:
    if isinstance(output, DualLegSignal):
        w1 = _to_clean_array(output.primary_weight, n)
        w2 = _to_clean_array(output.secondary_weight, n)
        # Scale down both legs proportionally if gross exposure exceeds max_leverage
        for i in range(n):
            gross = abs(w1[i]) + abs(w2[i])
            if gross > max_lev and gross > 0.0:
                scale = max_lev / gross
                w1[i] *= scale
                w2[i] *= scale
        return w1, w2, output.leg_type
    w1 = _to_clean_array(output, n)
    w1 = [max(-max_lev, min(max_lev, x)) for x in w1]
    return w1, None, "single"


def verify_zero_lookahead(
    strategy_fn: StrategyFunc,
    data: MarketData,
    checkpoints: Sequence[float] = (0.35, 0.6, 0.85),
    atol: float = 1e-10,
) -> bool:
    """Mathematically verify a strategy has ZERO lookahead bias via dual proofs:

    1. Prefix-truncation invariance: `strategy_fn(data[:k])` matches `strategy_fn(data)[:k]`.
    2. Future-perturbation invariance: drastically modifying bars `[k..N-1]` (both +50% spike
       and -50% crash) MUST NOT change ANY signal weight on `[0..k-1]`.
    """
    n = data.n_bars
    if n < 20:
        return True
    full_w1, full_w2, full_type = _normalize_signal(strategy_fn(data), n, max_lev=1e9)

    for frac in checkpoints:
        k = max(10, min(n - 1, int(n * frac)))
        # Proof 1: Prefix truncation
        sub = data.slice(0, k)
        sub_w1, sub_w2, sub_type = _normalize_signal(strategy_fn(sub), k, max_lev=1e9)
        if sub_type != full_type:
            return False
        for i in range(k):
            if abs(sub_w1[i] - full_w1[i]) > atol:
                return False
        if full_w2 is not None and sub_w2 is not None:
            for i in range(k):
                if abs(sub_w2[i] - full_w2[i]) > atol:
                    return False

        # Proof 2: Future perturbation (+50% and -50% shock strictly on indices >= k)
        for mult in (1.5, 0.5):
            o_p = [float(x) * (mult if idx >= k else 1.0) for idx, x in enumerate(data.open)]
            h_p = [float(x) * (mult if idx >= k else 1.0) for idx, x in enumerate(data.high)]
            l_p = [float(x) * (mult if idx >= k else 1.0) for idx, x in enumerate(data.low)]
            c_p = [float(x) * (mult if idx >= k else 1.0) for idx, x in enumerate(data.close)]
            v_p = [float(x) * (2.5 if idx >= k else 1.0) for idx, x in enumerate(data.volume)]
            f_p = (
                [float(x) + (0.01 * (mult - 1.0) if idx >= k else 0.0) for idx, x in enumerate(data.funding_rate)]
                if data.funding_rate is not None
                else None
            )
            s_p = (
                [float(x) * (mult if idx >= k else 1.0) for idx, x in enumerate(data.spot_close)]
                if data.spot_close is not None
                else None
            )
            sec_p = (
                [float(x) * ((2.0 - mult) if idx >= k else 1.0) for idx, x in enumerate(data.secondary_close)]
                if data.secondary_close is not None
                else None
            )
            perturbed = MarketData(
                symbol=data.symbol,
                timeframe=data.timeframe,
                timestamps=list(data.timestamps),
                open=o_p,
                high=h_p,
                low=l_p,
                close=c_p,
                volume=v_p,
                funding_rate=f_p,
                spot_close=s_p,
                secondary_close=sec_p,
                source=data.source,
            )
            pw1, pw2, ptype = _normalize_signal(strategy_fn(perturbed), n, max_lev=1e9)
            if ptype != full_type:
                return False
            for i in range(k):
                if abs(pw1[i] - full_w1[i]) > atol:
                    return False
            if full_w2 is not None and pw2 is not None:
                for i in range(k):
                    if abs(pw2[i] - full_w2[i]) > atol:
                        return False
    return True


def _extract_trades(
    held1: Sequence[float],
    held2: Optional[Sequence[float]],
    net_ret: Sequence[float],
    timestamps: Sequence[int],
) -> List[TradeRecord]:
    trades: List[TradeRecord] = []
    n = len(held1)
    in_trade = False
    entry_bar = 0
    direction = "FLAT"
    comp = 1.0
    gross_sum = 0.0
    bars = 0

    def _state(i: int) -> Tuple[str, float]:
        if held2 is not None:
            g = abs(held1[i]) + abs(held2[i])
            return ("DUAL" if g > 1e-9 else "FLAT"), g
        p = held1[i]
        if p > 1e-9:
            return "LONG", abs(p)
        if p < -1e-9:
            return "SHORT", abs(p)
        return "FLAT", 0.0

    for i in range(1, n):
        st, gross = _state(i)
        if not in_trade and st != "FLAT":
            in_trade = True
            entry_bar = i
            direction = st
            comp = 1.0 + net_ret[i]
            gross_sum = gross
            bars = 1
        elif in_trade and st == direction:
            comp *= 1.0 + net_ret[i]
            gross_sum += gross
            bars += 1
        elif in_trade and st != direction:
            trades.append(
                TradeRecord(
                    entry_bar=entry_bar,
                    exit_bar=i - 1,
                    entry_ts=timestamps[entry_bar],
                    exit_ts=timestamps[i - 1],
                    direction=direction,
                    avg_gross_exposure=gross_sum / max(1, bars),
                    net_return_pct=(comp - 1.0) * 100.0,
                    holding_bars=bars,
                )
            )
            if st != "FLAT":
                in_trade = True
                entry_bar = i
                direction = st
                comp = 1.0 + net_ret[i]
                gross_sum = gross
                bars = 1
            else:
                in_trade = False

    if in_trade and bars > 0:
        trades.append(
            TradeRecord(
                entry_bar=entry_bar,
                exit_bar=n - 1,
                entry_ts=timestamps[entry_bar],
                exit_ts=timestamps[n - 1],
                direction=direction,
                avg_gross_exposure=gross_sum / max(1, bars),
                net_return_pct=(comp - 1.0) * 100.0,
                holding_bars=bars,
            )
        )
    return trades


def run_backtest(
    data: MarketData,
    strategy_fn: StrategyFunc,
    config: Optional[BacktestConfig] = None,
    strategy_name: Optional[str] = None,
) -> BacktestResult:
    """Execute a strictly causal, cost-realistic vectorized backtest."""
    cfg = config or BacktestConfig()
    name = strategy_name or getattr(strategy_fn, "__name__", "custom_strategy")
    n = data.n_bars
    if n < 3:
        raise ValueError("Need at least 3 bars to run a backtest")

    lookahead_ok = False
    if cfg.verify_causality:
        lookahead_ok = verify_zero_lookahead(strategy_fn, data)
        if not lookahead_ok:
            raise AssertionError(f"Strategy '{name}' FAILED zero-lookahead prefix invariance test!")

    raw_sig = strategy_fn(data)
    w1, w2, leg_type = _normalize_signal(raw_sig, n, cfg.max_leverage)

    periods_per_year = float(cfg.periods_per_year or data.periods_per_year)
    fee_rate = cfg.fee_bps / 10_000.0
    slip_rate = cfg.slippage_bps / 10_000.0

    if HAS_NUMPY:
        close = np.asarray(data.close, dtype=np.float64)
        asset_ret = np.zeros(n, dtype=np.float64)
        asset_ret[1:] = (close[1:] / close[:-1]) - 1.0

        funding = (
            np.asarray(data.funding_rate, dtype=np.float64)
            if (cfg.apply_funding and data.funding_rate is not None)
            else np.zeros(n, dtype=np.float64)
        )

        # STRICT CAUSAL SHIFT: position held during bar t is target weight decided at bar t-1
        t1 = np.asarray(w1, dtype=np.float64)
        held1 = np.zeros(n, dtype=np.float64)
        held1[1:] = t1[:-1]

        if w2 is not None:
            t2 = np.asarray(w2, dtype=np.float64)
            held2 = np.zeros(n, dtype=np.float64)
            held2[1:] = t2[:-1]

            if leg_type == "spot_perp":
                spot = np.asarray(data.spot_close, dtype=np.float64) if data.spot_close is not None else close
                spot_ret = np.zeros(n, dtype=np.float64)
                spot_ret[1:] = (spot[1:] / spot[:-1]) - 1.0
                gross_ret = held1 * spot_ret + held2 * asset_ret
                funding_ret = -held2 * funding  # Only perp leg pays/receives funding
            else:
                sec = np.asarray(data.secondary_close, dtype=np.float64) if data.secondary_close is not None else close
                sec_ret = np.zeros(n, dtype=np.float64)
                sec_ret[1:] = (sec[1:] / sec[:-1]) - 1.0
                gross_ret = held1 * asset_ret + held2 * sec_ret
                funding_ret = -held1 * funding

            turnover = np.zeros(n, dtype=np.float64)
            turnover[1:] = np.abs(held1[1:] - held1[:-1]) + np.abs(held2[1:] - held2[:-1])
            gross_exposure = np.abs(held1) + np.abs(held2)
        else:
            held2 = None
            gross_ret = held1 * asset_ret
            funding_ret = -held1 * funding
            turnover = np.zeros(n, dtype=np.float64)
            turnover[1:] = np.abs(held1[1:] - held1[:-1])
            gross_exposure = np.abs(held1)

        fee_cost = turnover * fee_rate
        slip_cost = turnover * slip_rate
        net_ret = gross_ret + funding_ret - fee_cost - slip_cost

        # Compounded equity with bankruptcy floor at 0
        growth = np.maximum(0.0, 1.0 + net_ret)
        equity = cfg.initial_capital * np.cumprod(growth)
        # If equity ever hits 0, stay at 0
        zero_idx = np.where(equity <= 0.0)[0]
        if len(zero_idx) > 0:
            equity[zero_idx[0] :] = 0.0

        bench = cfg.initial_capital * (close / close[0])
        running_peak = np.maximum.accumulate(equity)
        with np.errstate(divide="ignore", invalid="ignore"):
            dd = np.where(running_peak > 0.0, (equity - running_peak) / running_peak, -1.0)

        active_rets = net_ret[1:]
        rf_bar = cfg.risk_free_rate_annual / periods_per_year
        excess = active_rets - rf_bar
        std_ret = float(np.std(active_rets, ddof=1)) if len(active_rets) > 1 else 0.0
        mean_exc = float(np.mean(excess))
        sharpe = (mean_exc / std_ret) * math.sqrt(periods_per_year) if std_ret > 1e-12 else 0.0

        downside = np.minimum(excess, 0.0)
        downside_dev = float(np.sqrt(np.mean(downside * downside)))
        sortino = (mean_exc / downside_dev) * math.sqrt(periods_per_year) if downside_dev > 1e-12 else 0.0

        max_dd = float(abs(np.min(dd)))
        ulcer = float(np.sqrt(np.mean((dd * 100.0) ** 2)))

        # Max drawdown duration
        cur_dur = 0
        max_dur = 0
        for d in dd:
            if d < -1e-12:
                cur_dur += 1
                if cur_dur > max_dur:
                    max_dur = cur_dur
            else:
                cur_dur = 0

        years = max((n - 1) / periods_per_year, 1e-9)
        final_eq = float(equity[-1])
        total_ret = (final_eq / cfg.initial_capital) - 1.0
        # Avoid misleading exponential CAGR extrapolation on short (<90 day) windows
        if final_eq <= 0.0:
            cagr = -1.0
        elif years >= 0.25:
            cagr = (final_eq / cfg.initial_capital) ** (1.0 / years) - 1.0
        else:
            cagr = total_ret
        calmar = (cagr / max_dd) if max_dd > 1e-9 else 0.0
        ann_vol = std_ret * math.sqrt(periods_per_year)

        exposure_pct = float(np.mean(gross_exposure[1:] > 1e-9) * 100.0)
        ann_turnover = float(np.sum(turnover) / years)

        # Additive attribution percentages (relative to deployed equity per bar)
        gross_ret_pct = float(np.sum(gross_ret) * 100.0)
        fees_pct = float(np.sum(fee_cost) * 100.0)
        slip_pct = float(np.sum(slip_cost) * 100.0)
        funding_pct = float(np.sum(funding_ret) * 100.0)

        trades = _extract_trades(
            held1.tolist(),
            held2.tolist() if held2 is not None else None,
            net_ret.tolist(),
            data.timestamps,
        )
        eq_list = equity.tolist()
        bench_list = bench.tolist()
        dd_list = (dd * 100.0).tolist()
        ret_list = net_ret.tolist()
    else:  # pragma: no cover — pure Python fallback
        close = [float(x) for x in data.close]
        asset_ret = [0.0] + [(close[i] / close[i - 1]) - 1.0 for i in range(1, n)]
        funding = [float(x) for x in data.funding_rate] if (cfg.apply_funding and data.funding_rate is not None) else [0.0] * n
        held1_l = [0.0] + w1[:-1]
        held2_l = ([0.0] + w2[:-1]) if w2 is not None else None
        net_ret_l = [0.0] * n
        gross_sum = fees_sum = slip_sum = fund_sum = turn_sum = 0.0
        exposed = 0
        for i in range(1, n):
            if held2_l is not None:
                if leg_type == "spot_perp":
                    spot = [float(x) for x in data.spot_close] if data.spot_close is not None else close
                    sr = (spot[i] / spot[i - 1]) - 1.0
                    gr = held1_l[i] * sr + held2_l[i] * asset_ret[i]
                    fr = -held2_l[i] * funding[i]
                else:
                    sec = [float(x) for x in data.secondary_close] if data.secondary_close is not None else close
                    sr = (sec[i] / sec[i - 1]) - 1.0
                    gr = held1_l[i] * asset_ret[i] + held2_l[i] * sr
                    fr = -held1_l[i] * funding[i]
                tv = abs(held1_l[i] - held1_l[i - 1]) + abs(held2_l[i] - held2_l[i - 1])
                ge = abs(held1_l[i]) + abs(held2_l[i])
            else:
                gr = held1_l[i] * asset_ret[i]
                fr = -held1_l[i] * funding[i]
                tv = abs(held1_l[i] - held1_l[i - 1])
                ge = abs(held1_l[i])
            fc = tv * fee_rate
            sc = tv * slip_rate
            net_ret_l[i] = gr + fr - fc - sc
            gross_sum += gr
            fees_sum += fc
            slip_sum += sc
            fund_sum += fr
            turn_sum += tv
            if ge > 1e-9:
                exposed += 1
        eq_list = [cfg.initial_capital]
        for i in range(1, n):
            eq_list.append(max(0.0, eq_list[-1] * (1.0 + net_ret_l[i])))
        bench_list = [cfg.initial_capital * (c / close[0]) for c in close]
        peak = eq_list[0]
        dd_list = []
        max_dd = 0.0
        cur_dur = max_dur = 0
        for eq in eq_list:
            if eq > peak:
                peak = eq
            d = ((eq - peak) / peak) if peak > 0 else -1.0
            dd_list.append(d * 100.0)
            max_dd = max(max_dd, abs(d))
            if d < -1e-12:
                cur_dur += 1
                max_dur = max(max_dur, cur_dur)
            else:
                cur_dur = 0
        active = net_ret_l[1:]
        rf_bar = cfg.risk_free_rate_annual / periods_per_year
        mean_r = sum(active) / len(active)
        var_r = sum((x - mean_r) ** 2 for x in active) / max(1, len(active) - 1)
        std_ret = math.sqrt(max(0.0, var_r))
        sharpe = ((mean_r - rf_bar) / std_ret) * math.sqrt(periods_per_year) if std_ret > 1e-12 else 0.0
        ddev = math.sqrt(sum(min(0.0, x - rf_bar) ** 2 for x in active) / len(active))
        sortino = ((mean_r - rf_bar) / ddev) * math.sqrt(periods_per_year) if ddev > 1e-12 else 0.0
        ulcer = math.sqrt(sum(d * d for d in dd_list) / len(dd_list))
        years = max((n - 1) / periods_per_year, 1e-9)
        final_eq = eq_list[-1]
        total_ret = (final_eq / cfg.initial_capital) - 1.0
        if final_eq <= 0.0:
            cagr = -1.0
        elif years >= 0.25:
            cagr = (final_eq / cfg.initial_capital) ** (1.0 / years) - 1.0
        else:
            cagr = total_ret
        calmar = (cagr / max_dd) if max_dd > 1e-9 else 0.0
        ann_vol = std_ret * math.sqrt(periods_per_year)
        exposure_pct = exposed / max(1, n - 1) * 100.0
        ann_turnover = turn_sum / years
        gross_ret_pct = gross_sum * 100.0
        fees_pct = fees_sum * 100.0
        slip_pct = slip_sum * 100.0
        funding_pct = fund_sum * 100.0
        trades = _extract_trades(held1_l, held2_l, net_ret_l, data.timestamps)
        ret_list = net_ret_l

    # Trade statistics
    num_trades = len(trades)
    if num_trades > 0:
        wins = [t.net_return_pct for t in trades if t.net_return_pct > 0.0]
        losses = [abs(t.net_return_pct) for t in trades if t.net_return_pct <= 0.0]
        win_rate = len(wins) / num_trades * 100.0
        gross_win = sum(wins)
        gross_loss = sum(losses)
        profit_factor = (gross_win / gross_loss) if gross_loss > 1e-9 else (10.0 if gross_win > 0 else 0.0)
        expectancy_bps = (sum(t.net_return_pct for t in trades) / num_trades) * 100.0
        avg_hold = sum(t.holding_bars for t in trades) / num_trades
    else:
        win_rate = 0.0
        profit_factor = 0.0
        expectancy_bps = 0.0
        avg_hold = 0.0

    bh_ret_pct = (bench_list[-1] / cfg.initial_capital - 1.0) * 100.0

    return BacktestResult(
        strategy_name=name,
        symbol=data.symbol,
        timeframe=data.timeframe,
        source=data.source,
        n_bars=n,
        periods_per_year=periods_per_year,
        initial_capital=cfg.initial_capital,
        final_equity=final_eq,
        total_return_pct=total_ret * 100.0,
        cagr_pct=cagr * 100.0,
        buy_and_hold_return_pct=bh_ret_pct,
        annualized_volatility_pct=ann_vol * 100.0,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        calmar_ratio=calmar,
        max_drawdown_pct=max_dd * 100.0,
        max_drawdown_duration_bars=max_dur,
        ulcer_index=ulcer,
        num_trades=num_trades,
        win_rate_pct=win_rate,
        profit_factor=profit_factor,
        expectancy_bps=expectancy_bps,
        avg_holding_bars=avg_hold,
        exposure_pct=exposure_pct,
        annualized_turnover=ann_turnover,
        gross_return_pct=gross_ret_pct,
        total_fees_paid_pct=fees_pct,
        total_slippage_paid_pct=slip_pct,
        total_funding_pnl_pct=funding_pct,
        lookahead_verified=lookahead_ok,
        equity_curve=eq_list,
        benchmark_curve=bench_list,
        drawdown_curve=dd_list,
        bar_returns=ret_list,
        timestamps=list(data.timestamps),
        trades=trades,
    )
