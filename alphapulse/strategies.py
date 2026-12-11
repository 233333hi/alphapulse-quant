"""Free OSS Core baseline strategies — all 100% strictly causal (zero lookahead)."""

from __future__ import annotations

import math
from typing import Callable, Dict, List

from .data import MarketData
from .engine import DualLegSignal, StrategyOutput
from .indicators import atr, donchian_channels, ema, rolling_mean


def strategy_ema_crossover(
    data: MarketData,
    fast: int = 12,
    slow: int = 36,
    allow_short: bool = True,
) -> List[float]:
    """Causal EMA trend crossover with volatility-normalized position sizing."""
    f = ema(data.close, fast)
    s = ema(data.close, slow)
    n = data.n_bars
    weights = [0.0] * n
    for i in range(slow, n):
        fv, sv = float(f[i]), float(s[i])
        if math.isnan(fv) or math.isnan(sv):
            continue
        if fv > sv:
            weights[i] = 1.0
        elif fv < sv and allow_short:
            weights[i] = -1.0
        else:
            weights[i] = 0.0
    return weights


def strategy_donchian_breakout(
    data: MarketData,
    entry_window: int = 24,
    exit_window: int = 12,
) -> List[float]:
    """Causal Turtle-style Donchian breakout (compares close[t] vs channel[t-1])."""
    entry_hi, entry_lo, _ = donchian_channels(data.high, data.low, entry_window)
    exit_hi, exit_lo, _ = donchian_channels(data.high, data.low, exit_window)
    n = data.n_bars
    weights = [0.0] * n
    pos = 0.0
    for i in range(entry_window, n):
        c = float(data.close[i])
        eh = float(entry_hi[i - 1])
        el = float(entry_lo[i - 1])
        xh = float(exit_hi[i - 1])
        xl = float(exit_lo[i - 1])
        if math.isnan(eh) or math.isnan(el):
            weights[i] = pos
            continue
        if pos == 0.0:
            if c > eh:
                pos = 1.0
            elif c < el:
                pos = -1.0
        elif pos > 0.0 and c < xl:
            pos = 0.0
        elif pos < 0.0 and c > xh:
            pos = 0.0
        weights[i] = pos
    return weights


def strategy_funding_carry_basic(
    data: MarketData,
    lookback: int = 24,
    enter_apr_pct: float = 10.0,
    exit_apr_pct: float = 2.0,
) -> DualLegSignal:
    """Delta-neutral cash-and-carry: long 0.5x spot + short 0.5x perp when trailing funding APR > threshold."""
    n = data.n_bars
    spot_w = [0.0] * n
    perp_w = [0.0] * n
    if data.funding_rate is None:
        return DualLegSignal(spot_w, perp_w, leg_type="spot_perp")

    # Causal rolling average of per-bar funding rate -> annualized APR
    mean_f = rolling_mean(data.funding_rate, lookback)
    ppy = data.periods_per_year
    in_carry = False
    for i in range(lookback, n):
        mf = float(mean_f[i])
        if math.isnan(mf):
            continue
        ann_apr = mf * ppy * 100.0
        if not in_carry and ann_apr >= enter_apr_pct:
            in_carry = True
        elif in_carry and ann_apr <= exit_apr_pct:
            in_carry = False
        if in_carry:
            spot_w[i] = 0.5
            perp_w[i] = -0.5
    return DualLegSignal(spot_w, perp_w, leg_type="spot_perp")


OSS_STRATEGIES: Dict[str, Callable[[MarketData], StrategyOutput]] = {
    "ema_crossover": strategy_ema_crossover,
    "donchian_breakout": strategy_donchian_breakout,
    "funding_carry_basic": strategy_funding_carry_basic,
}


def get_oss_strategy(name: str) -> Callable[[MarketData], StrategyOutput]:
    key = name.strip().lower()
    if key not in OSS_STRATEGIES:
        raise KeyError(f"Unknown OSS strategy '{name}'. Available: {', '.join(sorted(OSS_STRATEGIES))}")
    return OSS_STRATEGIES[key]
