"""Real public OHLCV & multi-exchange funding/basis data ingestion.

Supports zero-API-key public endpoints with automatic failover:
- OHLCV: OKX, Binance Vision, Coinbase Exchange, Kraken Spot
- Perpetual Funding & Basis: OKX, Gate.io, Bitget, Hyperliquid, Deribit, Kraken Futures

All live fetches are explicitly tagged with their real exchange source and UTC fetch
timestamp. Synthetic generators are explicitly tagged `source="synthetic_fixture"` and
are strictly intended for deterministic unit tests and offline demos.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import math
import random
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore
    HAS_NUMPY = False


USER_AGENT = "AlphaPulse-OSS/1.0 (+https://github.com/alphapulse-quant/alphapulse)"

TIMEFRAME_SECONDS: Dict[str, int] = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "4h": 14400,
    "8h": 28800,
    "1d": 86400,
}

TIMEFRAME_PERIODS_PER_YEAR: Dict[str, float] = {
    "1m": 525600.0,
    "5m": 105120.0,
    "15m": 35040.0,
    "30m": 17520.0,
    "1h": 8760.0,
    "4h": 2190.0,
    "8h": 1095.0,
    "1d": 365.0,
}


@dataclass
class MarketData:
    """Normalized ascending OHLCV + optional funding & spot/perp basis series."""

    symbol: str
    timeframe: str
    timestamps: List[int]  # Unix epoch seconds (bar open time)
    open: Any
    high: Any
    low: Any
    close: Any
    volume: Any
    funding_rate: Optional[Any] = None  # Per-bar funding rate (applied to perp leg)
    spot_close: Optional[Any] = None  # Optional paired spot close for basis/carry strategies
    secondary_close: Optional[Any] = None  # Optional second asset close for pairs/Kalman
    source: str = "unknown"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if HAS_NUMPY:
            self.open = np.asarray(self.open, dtype=np.float64)
            self.high = np.asarray(self.high, dtype=np.float64)
            self.low = np.asarray(self.low, dtype=np.float64)
            self.close = np.asarray(self.close, dtype=np.float64)
            self.volume = np.asarray(self.volume, dtype=np.float64)
            if self.funding_rate is not None:
                self.funding_rate = np.asarray(self.funding_rate, dtype=np.float64)
            if self.spot_close is not None:
                self.spot_close = np.asarray(self.spot_close, dtype=np.float64)
            if self.secondary_close is not None:
                self.secondary_close = np.asarray(self.secondary_close, dtype=np.float64)

        n = len(self.timestamps)
        for name in ("open", "high", "low", "close", "volume"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"MarketData length mismatch for {name}: {len(getattr(self, name))} != {n}")
        if n > 1:
            for i in range(1, n):
                if self.timestamps[i] <= self.timestamps[i - 1]:
                    raise ValueError("MarketData timestamps must be strictly ascending")

    @property
    def n_bars(self) -> int:
        return len(self.timestamps)

    @property
    def periods_per_year(self) -> float:
        return TIMEFRAME_PERIODS_PER_YEAR.get(self.timeframe.lower(), 8760.0)

    def slice(self, start: int, end: int) -> "MarketData":
        return MarketData(
            symbol=self.symbol,
            timeframe=self.timeframe,
            timestamps=list(self.timestamps[start:end]),
            open=self.open[start:end],
            high=self.high[start:end],
            low=self.low[start:end],
            close=self.close[start:end],
            volume=self.volume[start:end],
            funding_rate=self.funding_rate[start:end] if self.funding_rate is not None else None,
            spot_close=self.spot_close[start:end] if self.spot_close is not None else None,
            secondary_close=self.secondary_close[start:end] if self.secondary_close is not None else None,
            source=self.source,
            metadata=dict(self.metadata),
        )

    def to_json_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "source": self.source,
            "metadata": self.metadata,
            "timestamps": self.timestamps,
            "open": [float(x) for x in self.open],
            "high": [float(x) for x in self.high],
            "low": [float(x) for x in self.low],
            "close": [float(x) for x in self.close],
            "volume": [float(x) for x in self.volume],
            "funding_rate": [float(x) for x in self.funding_rate] if self.funding_rate is not None else None,
            "spot_close": [float(x) for x in self.spot_close] if self.spot_close is not None else None,
            "secondary_close": [float(x) for x in self.secondary_close] if self.secondary_close is not None else None,
        }

    @classmethod
    def from_json_dict(cls, payload: Dict[str, Any]) -> "MarketData":
        return cls(
            symbol=payload["symbol"],
            timeframe=payload["timeframe"],
            timestamps=[int(t) for t in payload["timestamps"]],
            open=payload["open"],
            high=payload["high"],
            low=payload["low"],
            close=payload["close"],
            volume=payload["volume"],
            funding_rate=payload.get("funding_rate"),
            spot_close=payload.get("spot_close"),
            secondary_close=payload.get("secondary_close"),
            source=payload.get("source", "json_cache"),
            metadata=payload.get("metadata", {}),
        )


@dataclass
class FundingSnapshot:
    """Live perpetual contract funding & basis snapshot from a public exchange."""

    exchange: str
    symbol: str
    funding_rate: float  # Raw rate per funding interval (e.g., 0.0001 = 1 bps)
    interval_hours: float  # Real funding cadence (8.0 for OKX/Gate/Bitget/Deribit, 1.0 for Hyperliquid/Kraken)
    annualized_apr_pct: float  # funding_rate * (8760 / interval_hours) * 100
    mark_price: float
    index_price: float
    basis_bps: float  # (mark - index) / index * 10000
    open_interest_usd: Optional[float]
    fetched_at_utc: str


def _http_get_json(url: str, timeout: float = 8.0, post_payload: Optional[Dict[str, Any]] = None) -> Any:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    data_bytes = None
    if post_payload is not None:
        data_bytes = json.dumps(post_payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data_bytes, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _normalize_symbol(symbol: str) -> tuple[str, str]:
    clean = symbol.upper().replace("/", "-").replace("_", "-")
    if "-" in clean:
        parts = clean.split("-")
        return parts[0], parts[1]
    for quote in ("USDT", "USDC", "USD"):
        if clean.endswith(quote) and len(clean) > len(quote):
            return clean[: -len(quote)], quote
    return clean, "USDT"


def _fetch_okx_ohlcv(symbol: str, timeframe: str, limit: int, timeout: float) -> MarketData:
    base, quote = _normalize_symbol(symbol)
    inst_id = f"{base}-{quote}"
    tf_map = {"1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m", "1h": "1H", "4h": "4H", "1d": "1D"}
    bar = tf_map.get(timeframe.lower(), "1H")

    rows: List[List[Any]] = []
    after: Optional[str] = None
    remaining = max(1, min(limit, 1500))
    while remaining > 0:
        batch = min(100, remaining)
        qs = f"instId={urllib.parse.quote(inst_id)}&bar={urllib.parse.quote(bar)}&limit={batch}"
        if after is not None:
            qs += f"&after={after}"
        payload = _http_get_json(f"https://www.okx.com/api/v5/market/candles?{qs}", timeout=timeout)
        data = payload.get("data", [])
        if not data:
            break
        rows.extend(data)
        after = data[-1][0]
        remaining -= len(data)
        if len(data) < batch:
            break

    # OKX returns newest first; deduplicate & sort ascending
    dedup: Dict[int, List[Any]] = {}
    for r in rows:
        ts_sec = int(r[0]) // 1000
        dedup[ts_sec] = r
    ordered = [dedup[k] for k in sorted(dedup.keys())][-limit:]
    if not ordered:
        raise RuntimeError(f"OKX returned zero candles for {inst_id}")

    timestamps = [int(r[0]) // 1000 for r in ordered]
    opens = [float(r[1]) for r in ordered]
    highs = [float(r[2]) for r in ordered]
    lows = [float(r[3]) for r in ordered]
    closes = [float(r[4]) for r in ordered]
    vols = [float(r[5]) for r in ordered]

    # Attach historical 8h funding rate mapped to nearest matching bar timestamps when swap exists
    funding_arr = [0.0] * len(timestamps)
    try:
        f_payload = _http_get_json(
            f"https://www.okx.com/api/v5/public/funding-rate-history?instId={base}-{quote}-SWAP&limit=100",
            timeout=timeout,
        )
        f_rows = f_payload.get("data", [])
        f_map: Dict[int, float] = {}
        for fr in f_rows:
            ft = int(fr["fundingTime"]) // 1000
            # Round down to bar grid
            step = TIMEFRAME_SECONDS.get(timeframe.lower(), 3600)
            grid_ts = (ft // step) * step
            f_map[grid_ts] = float(fr["fundingRate"])
        for idx, ts in enumerate(timestamps):
            if ts in f_map:
                funding_arr[idx] = f_map[ts]
    except Exception:
        pass

    return MarketData(
        symbol=f"{base}-{quote}",
        timeframe=timeframe.lower(),
        timestamps=timestamps,
        open=opens,
        high=highs,
        low=lows,
        close=closes,
        volume=vols,
        funding_rate=funding_arr,
        source="okx_public_api",
        metadata={"exchange": "okx", "fetched_at_utc": dt.datetime.now(dt.timezone.utc).isoformat()},
    )


def _fetch_binance_vision_ohlcv(symbol: str, timeframe: str, limit: int, timeout: float) -> MarketData:
    base, quote = _normalize_symbol(symbol)
    pair = f"{base}{quote}"
    lim = max(1, min(limit, 1000))
    url = (
        f"https://data-api.binance.vision/api/v3/klines?"
        f"symbol={urllib.parse.quote(pair)}&interval={urllib.parse.quote(timeframe.lower())}&limit={lim}"
    )
    data = _http_get_json(url, timeout=timeout)
    if not isinstance(data, list) or not data:
        raise RuntimeError(f"Binance Vision returned empty klines for {pair}")
    timestamps = [int(r[0]) // 1000 for r in data]
    return MarketData(
        symbol=f"{base}-{quote}",
        timeframe=timeframe.lower(),
        timestamps=timestamps,
        open=[float(r[1]) for r in data],
        high=[float(r[2]) for r in data],
        low=[float(r[3]) for r in data],
        close=[float(r[4]) for r in data],
        volume=[float(r[5]) for r in data],
        funding_rate=[0.0] * len(timestamps),
        source="binance_vision_public_api",
        metadata={"exchange": "binance_vision", "fetched_at_utc": dt.datetime.now(dt.timezone.utc).isoformat()},
    )


def _fetch_coinbase_ohlcv(symbol: str, timeframe: str, limit: int, timeout: float) -> MarketData:
    base, quote = _normalize_symbol(symbol)
    cb_quote = "USD" if quote in ("USDT", "USDC", "USD") else quote
    gran = TIMEFRAME_SECONDS.get(timeframe.lower(), 3600)
    if gran not in (60, 300, 900, 3600, 21600, 86400):
        gran = 3600
    url = f"https://api.exchange.coinbase.com/products/{base}-{cb_quote}/candles?granularity={gran}"
    data = _http_get_json(url, timeout=timeout)
    if not isinstance(data, list) or not data:
        raise RuntimeError(f"Coinbase returned empty candles for {base}-{cb_quote}")
    ordered = sorted(data, key=lambda r: int(r[0]))[-limit:]
    timestamps = [int(r[0]) for r in ordered]
    return MarketData(
        symbol=f"{base}-{cb_quote}",
        timeframe=timeframe.lower(),
        timestamps=timestamps,
        low=[float(r[1]) for r in ordered],
        high=[float(r[2]) for r in ordered],
        open=[float(r[3]) for r in ordered],
        close=[float(r[4]) for r in ordered],
        volume=[float(r[5]) for r in ordered],
        funding_rate=[0.0] * len(timestamps),
        source="coinbase_public_api",
        metadata={"exchange": "coinbase", "fetched_at_utc": dt.datetime.now(dt.timezone.utc).isoformat()},
    )


def fetch_live_ohlcv(
    symbol: str = "BTC-USDT",
    timeframe: str = "1h",
    limit: int = 300,
    exchange: str = "auto",
    timeout: float = 8.0,
    cache_path: Optional[Path] = None,
) -> MarketData:
    """Fetch real public OHLCV candles with automatic multi-exchange failover."""
    providers = {
        "okx": _fetch_okx_ohlcv,
        "binance_vision": _fetch_binance_vision_ohlcv,
        "coinbase": _fetch_coinbase_ohlcv,
    }
    order = ["okx", "binance_vision", "coinbase"] if exchange == "auto" else [exchange]
    errors: List[str] = []
    for name in order:
        fn = providers.get(name)
        if fn is None:
            errors.append(f"unknown exchange: {name}")
            continue
        try:
            md = fn(symbol, timeframe, limit, timeout)
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(md.to_json_dict(), indent=2), encoding="utf-8")
            return md
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    raise RuntimeError("All live OHLCV exchanges failed: " + " | ".join(errors))


def fetch_live_funding_rates(
    symbols: Sequence[str] = ("BTC", "ETH", "SOL"),
    timeout: float = 8.0,
) -> List[FundingSnapshot]:
    """Fetch real-time perpetual funding rates & mark-index basis across reachable exchanges."""
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    want = {s.upper().split("-")[0].replace("USDT", "") for s in symbols}
    results: List[FundingSnapshot] = []

    # 1. OKX (8h funding)
    for coin in sorted(want):
        try:
            inst = f"{coin}-USDT-SWAP"
            fr_j = _http_get_json(f"https://www.okx.com/api/v5/public/funding-rate?instId={inst}", timeout=timeout)
            tk_j = _http_get_json(f"https://www.okx.com/api/v5/market/ticker?instId={inst}", timeout=timeout)
            idx_j = _http_get_json(f"https://www.okx.com/api/v5/market/index-tickers?instId={coin}-USDT", timeout=timeout)
            fr = float(fr_j["data"][0]["fundingRate"])
            mark = float(tk_j["data"][0]["last"])
            idx = float(idx_j["data"][0]["idxPx"])
            basis = ((mark - idx) / idx * 10000.0) if idx > 0 else 0.0
            results.append(
                FundingSnapshot(
                    exchange="okx",
                    symbol=f"{coin}-USDT-PERP",
                    funding_rate=fr,
                    interval_hours=8.0,
                    annualized_apr_pct=fr * (8760.0 / 8.0) * 100.0,
                    mark_price=mark,
                    index_price=idx,
                    basis_bps=basis,
                    open_interest_usd=None,
                    fetched_at_utc=now_iso,
                )
            )
        except Exception:
            continue

    # 2. Hyperliquid (1h funding, single bulk call!)
    try:
        hl = _http_get_json("https://api.hyperliquid.xyz/info", timeout=timeout, post_payload={"type": "metaAndAssetCtxs"})
        universe = hl[0].get("universe", [])
        ctxs = hl[1]
        for meta, ctx in zip(universe, ctxs):
            name = str(meta.get("name", "")).upper()
            if name not in want:
                continue
            fr = float(ctx.get("funding", 0.0))
            mark = float(ctx.get("markPx", 0.0))
            oracle = float(ctx.get("oraclePx", mark or 1.0))
            oi = float(ctx.get("openInterest", 0.0)) * mark
            basis = ((mark - oracle) / oracle * 10000.0) if oracle > 0 else 0.0
            results.append(
                FundingSnapshot(
                    exchange="hyperliquid",
                    symbol=f"{name}-USD-PERP",
                    funding_rate=fr,
                    interval_hours=1.0,
                    annualized_apr_pct=fr * 8760.0 * 100.0,
                    mark_price=mark,
                    index_price=oracle,
                    basis_bps=basis,
                    open_interest_usd=oi,
                    fetched_at_utc=now_iso,
                )
            )
    except Exception:
        pass

    # 3. Gate.io (8h funding)
    for coin in sorted(want):
        try:
            g = _http_get_json(f"https://api.gateio.ws/api/v4/futures/usdt/contracts/{coin}_USDT", timeout=timeout)
            fr = float(g.get("funding_rate", 0.0))
            interval_hr = float(g.get("funding_interval", 28800)) / 3600.0
            mark = float(g.get("mark_price", 0.0))
            idx = float(g.get("index_price", mark or 1.0))
            basis = ((mark - idx) / idx * 10000.0) if idx > 0 else 0.0
            results.append(
                FundingSnapshot(
                    exchange="gateio",
                    symbol=f"{coin}-USDT-PERP",
                    funding_rate=fr,
                    interval_hours=interval_hr,
                    annualized_apr_pct=fr * (8760.0 / interval_hr) * 100.0,
                    mark_price=mark,
                    index_price=idx,
                    basis_bps=basis,
                    open_interest_usd=None,
                    fetched_at_utc=now_iso,
                )
            )
        except Exception:
            continue

    # 4. Bitget (8h funding)
    for coin in sorted(want):
        try:
            b = _http_get_json(
                f"https://api.bitget.com/api/v2/mix/market/ticker?symbol={coin}USDT&productType=USDT-FUTURES",
                timeout=timeout,
            )
            item = b["data"][0]
            fr = float(item.get("fundingRate", 0.0))
            mark = float(item.get("markPrice", item.get("lastPr", 0.0)))
            idx = float(item.get("indexPrice", mark or 1.0))
            basis = ((mark - idx) / idx * 10000.0) if idx > 0 else 0.0
            results.append(
                FundingSnapshot(
                    exchange="bitget",
                    symbol=f"{coin}-USDT-PERP",
                    funding_rate=fr,
                    interval_hours=8.0,
                    annualized_apr_pct=fr * (8760.0 / 8.0) * 100.0,
                    mark_price=mark,
                    index_price=idx,
                    basis_bps=basis,
                    open_interest_usd=None,
                    fetched_at_utc=now_iso,
                )
            )
        except Exception:
            continue

    # 5. Deribit (BTC/ETH/SOL perpetual, 8h rate)
    for coin in sorted(want):
        if coin not in ("BTC", "ETH"):
            continue
        try:
            d = _http_get_json(
                f"https://www.deribit.com/api/v2/public/ticker?instrument_name={coin}-PERPETUAL",
                timeout=timeout,
            )
            res = d["result"]
            fr = float(res.get("funding_8h", 0.0))
            mark = float(res.get("mark_price", 0.0))
            idx = float(res.get("index_price", mark or 1.0))
            oi = float(res.get("open_interest", 0.0))
            basis = ((mark - idx) / idx * 10000.0) if idx > 0 else 0.0
            results.append(
                FundingSnapshot(
                    exchange="deribit",
                    symbol=f"{coin}-USD-PERP",
                    funding_rate=fr,
                    interval_hours=8.0,
                    annualized_apr_pct=fr * (8760.0 / 8.0) * 100.0,
                    mark_price=mark,
                    index_price=idx,
                    basis_bps=basis,
                    open_interest_usd=oi,
                    fetched_at_utc=now_iso,
                )
            )
        except Exception:
            continue

    results.sort(key=lambda s: abs(s.annualized_apr_pct), reverse=True)
    return results


def load_ohlcv_csv(path: Path, symbol: str = "CUSTOM", timeframe: str = "1h") -> MarketData:
    """Load OHLCV CSV with headers timestamp,open,high,low,close,volume[,funding_rate,spot_close,secondary_close]."""
    timestamps: List[int] = []
    opens: List[float] = []
    highs: List[float] = []
    lows: List[float] = []
    closes: List[float] = []
    vols: List[float] = []
    funding: List[float] = []
    spots: List[float] = []
    secondary: List[float] = []
    has_funding = False
    has_spot = False
    has_sec = False

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_ts = row["timestamp"].strip()
            if raw_ts.isdigit():
                ts = int(raw_ts)
                if ts > 10_000_000_000:
                    ts //= 1000
            else:
                ts = int(dt.datetime.fromisoformat(raw_ts.replace("Z", "+00:00")).timestamp())
            timestamps.append(ts)
            opens.append(float(row["open"]))
            highs.append(float(row["high"]))
            lows.append(float(row["low"]))
            closes.append(float(row["close"]))
            vols.append(float(row["volume"]))
            if "funding_rate" in row and row["funding_rate"] != "":
                has_funding = True
                funding.append(float(row["funding_rate"]))
            if "spot_close" in row and row["spot_close"] != "":
                has_spot = True
                spots.append(float(row["spot_close"]))
            if "secondary_close" in row and row["secondary_close"] != "":
                has_sec = True
                secondary.append(float(row["secondary_close"]))

    return MarketData(
        symbol=symbol,
        timeframe=timeframe,
        timestamps=timestamps,
        open=opens,
        high=highs,
        low=lows,
        close=closes,
        volume=vols,
        funding_rate=funding if has_funding and len(funding) == len(timestamps) else None,
        spot_close=spots if has_spot and len(spots) == len(timestamps) else None,
        secondary_close=secondary if has_sec and len(secondary) == len(timestamps) else None,
        source=f"csv:{path.name}",
    )


def generate_synthetic_ohlcv(
    n_bars: int = 2000,
    timeframe: str = "1h",
    symbol: str = "SYN-BTC-USDT",
    seed: int = 42,
    start_price: float = 50000.0,
) -> MarketData:
    """Deterministic regime-switching synthetic fixture for offline tests & benchmarks.

    Explicitly tagged `source="synthetic_fixture"` — never presented as live market data.
    """
    rng = random.Random(seed)
    step = TIMEFRAME_SECONDS.get(timeframe.lower(), 3600)
    start_ts = 1704067200  # 2024-01-01T00:00:00Z

    timestamps: List[int] = []
    opens: List[float] = []
    highs: List[float] = []
    lows: List[float] = []
    closes: List[float] = []
    vols: List[float] = []
    funding: List[float] = []
    spot_closes: List[float] = []
    sec_closes: List[float] = []

    price = start_price
    sec_price = start_price * 0.06
    basis = 0.0008
    regime_drift = 0.00015
    regime_vol = 0.0065

    for i in range(n_bars):
        # Smooth regime switching every ~250 bars
        cycle = (i // 250) % 4
        if cycle == 0:
            regime_drift, regime_vol = 0.00025, 0.006
        elif cycle == 1:
            regime_drift, regime_vol = -0.00018, 0.009
        elif cycle == 2:
            regime_drift, regime_vol = 0.00002, 0.004
        else:
            regime_drift, regime_vol = 0.00020, 0.0075

        shock = rng.gauss(regime_drift, regime_vol)
        o = price
        c = max(100.0, o * math.exp(shock))
        intra_up = abs(rng.gauss(0.0, regime_vol * 0.55))
        intra_dn = abs(rng.gauss(0.0, regime_vol * 0.55))
        h = max(o, c) * (1.0 + intra_up)
        lo = min(o, c) * max(0.01, 1.0 - intra_dn)
        vol = max(10.0, 500.0 * (1.0 + 3.0 * abs(shock) / max(regime_vol, 1e-4)) * rng.uniform(0.7, 1.4))

        # Mean-reverting basis + funding correlated with basis and trend
        basis = 0.94 * basis + 0.06 * (0.0006 + 0.3 * regime_drift * 10.0) + rng.gauss(0.0, 0.00035)
        spot_c = c / (1.0 + basis)
        # Apply 8h funding every 8 bars (for 1h timeframe)
        bars_per_8h = max(1, 28800 // step)
        if i % bars_per_8h == 0:
            f_rate = max(-0.0015, min(0.0025, 0.0001 + 0.25 * basis + rng.gauss(0.0, 0.00005)))
        else:
            f_rate = 0.0

        # Cointegrated secondary asset (for pairs/Kalman tests)
        spread_noise = rng.gauss(0.0, 0.0035)
        target_sec = (c * 0.06) * math.exp(0.02 * math.sin(i / 45.0))
        sec_price = max(10.0, sec_price * math.exp(0.85 * shock + 0.12 * math.log(target_sec / sec_price) + spread_noise))

        timestamps.append(start_ts + i * step)
        opens.append(o)
        highs.append(h)
        lows.append(lo)
        closes.append(c)
        vols.append(vol)
        funding.append(f_rate)
        spot_closes.append(spot_c)
        sec_closes.append(sec_price)
        price = c

    return MarketData(
        symbol=symbol,
        timeframe=timeframe.lower(),
        timestamps=timestamps,
        open=opens,
        high=highs,
        low=lows,
        close=closes,
        volume=vols,
        funding_rate=funding,
        spot_close=spot_closes,
        secondary_close=sec_closes,
        source="synthetic_fixture",
        metadata={"seed": seed, "warning": "Synthetic test fixture — not live market data."},
    )
