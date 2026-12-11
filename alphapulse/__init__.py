"""AlphaPulse OSS Core — Zero-lookahead vectorized quant backtester & funding toolkit.

Research & backtesting software only. Past backtest performance does not guarantee
future results; nothing in this package constitutes financial or investment advice.
"""

from .data import (
    FundingSnapshot,
    MarketData,
    fetch_live_funding_rates,
    fetch_live_ohlcv,
    generate_synthetic_ohlcv,
    load_ohlcv_csv,
)
from .engine import (
    BacktestConfig,
    BacktestResult,
    DualLegSignal,
    TradeRecord,
    run_backtest,
    verify_zero_lookahead,
)
from .indicators import (
    atr,
    bollinger_bands,
    donchian_channels,
    ema,
    realized_volatility,
    rolling_mean,
    rolling_std,
    rolling_zscore,
    rsi,
    sma,
    vwap,
)
from .strategies import (
    OSS_STRATEGIES,
    get_oss_strategy,
    strategy_donchian_breakout,
    strategy_ema_crossover,
    strategy_funding_carry_basic,
)
from .tearsheet import format_terminal_tearsheet, render_html_tearsheet

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "FundingSnapshot",
    "MarketData",
    "fetch_live_funding_rates",
    "fetch_live_ohlcv",
    "generate_synthetic_ohlcv",
    "load_ohlcv_csv",
    "BacktestConfig",
    "BacktestResult",
    "DualLegSignal",
    "TradeRecord",
    "run_backtest",
    "verify_zero_lookahead",
    "atr",
    "bollinger_bands",
    "donchian_channels",
    "ema",
    "realized_volatility",
    "rolling_mean",
    "rolling_std",
    "rolling_zscore",
    "rsi",
    "sma",
    "vwap",
    "OSS_STRATEGIES",
    "get_oss_strategy",
    "strategy_donchian_breakout",
    "strategy_ema_crossover",
    "strategy_funding_carry_basic",
    "format_terminal_tearsheet",
    "render_html_tearsheet",
]
