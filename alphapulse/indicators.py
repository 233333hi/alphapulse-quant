"""Strictly causal, vectorized technical & statistical indicators.

Every function in this module guarantees ZERO lookahead bias: output[t] depends
exclusively on input[0..t]. Uses NumPy when available for sub-millisecond speed
with automatic pure-Python fallback.
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore
    HAS_NUMPY = False


def _to_f64(values: Sequence[float]):
    if HAS_NUMPY:
        return np.asarray(values, dtype=np.float64)
    return [float(x) for x in values]


def rolling_mean(values: Sequence[float], window: int):
    """Strictly causal simple moving average over [t - window + 1, t]."""
    if window <= 0:
        raise ValueError("window must be positive")
    arr = _to_f64(values)
    n = len(arr)
    if HAS_NUMPY:
        out = np.full(n, np.nan, dtype=np.float64)
        if n < window:
            return out
        # Handle NaNs cleanly with valid count prefix sums
        valid = ~np.isnan(arr)
        clean = np.where(valid, arr, 0.0)
        csum = np.concatenate(([0.0], np.cumsum(clean)))
        ccnt = np.concatenate(([0], np.cumsum(valid.astype(np.int64))))
        w_sum = csum[window:] - csum[:-window]
        w_cnt = ccnt[window:] - ccnt[:-window]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[window - 1 :] = np.where(w_cnt == window, w_sum / window, np.nan)
        return out

    out = [math.nan] * n
    if n < window:
        return out
    running = 0.0
    nan_count = 0
    for i, x in enumerate(arr):
        if math.isnan(x):
            nan_count += 1
        else:
            running += x
        if i >= window:
            old = arr[i - window]
            if math.isnan(old):
                nan_count -= 1
            else:
                running -= old
        if i >= window - 1 and nan_count == 0:
            out[i] = running / window
    return out


sma = rolling_mean


def rolling_std(values: Sequence[float], window: int, ddof: int = 1):
    """Strictly causal rolling standard deviation over [t - window + 1, t]."""
    if window <= ddof:
        raise ValueError("window must be greater than ddof")
    arr = _to_f64(values)
    n = len(arr)
    if HAS_NUMPY:
        out = np.full(n, np.nan, dtype=np.float64)
        if n < window:
            return out
        # Numerically stable sliding window view (O(n*window) memory-free stride view)
        win = np.lib.stride_tricks.sliding_window_view(arr, window)
        # Strict causal alignment: win[i] = arr[i : i + window], placed at index i + window - 1
        out[window - 1 :] = np.std(win, axis=1, ddof=ddof)
        return out

    out = [math.nan] * n
    if n < window:
        return out
    for i in range(window - 1, n):
        seg = arr[i - window + 1 : i + 1]
        if any(math.isnan(x) for x in seg):
            continue
        m = sum(seg) / window
        var = sum((x - m) ** 2 for x in seg) / (window - ddof)
        out[i] = math.sqrt(max(0.0, var))
    return out


def ema(values: Sequence[float], span: int):
    """Strictly causal exponential moving average with alpha = 2 / (span + 1)."""
    if span <= 0:
        raise ValueError("span must be positive")
    arr = _to_f64(values)
    n = len(arr)
    alpha = 2.0 / (span + 1.0)
    one_minus = 1.0 - alpha

    if HAS_NUMPY:
        out = np.full(n, np.nan, dtype=np.float64)
        if n == 0:
            return out
        prev = math.nan
        for i in range(n):
            v = float(arr[i])
            if math.isnan(v):
                out[i] = prev
            elif math.isnan(prev):
                prev = v
                out[i] = v
            else:
                prev = alpha * v + one_minus * prev
                out[i] = prev
        return out

    out = [math.nan] * n
    prev = math.nan
    for i, v in enumerate(arr):
        if math.isnan(v):
            out[i] = prev
        elif math.isnan(prev):
            prev = v
            out[i] = v
        else:
            prev = alpha * v + one_minus * prev
            out[i] = prev
    return out


def rsi(close: Sequence[float], period: int = 14):
    """Strictly causal Wilder RSI (0..100)."""
    if period <= 0:
        raise ValueError("period must be positive")
    arr = _to_f64(close)
    n = len(arr)
    if HAS_NUMPY:
        out = np.full(n, np.nan, dtype=np.float64)
        if n <= period:
            return out
        deltas = np.diff(arr)
        gains = np.where(deltas > 0.0, deltas, 0.0)
        losses = np.where(deltas < 0.0, -deltas, 0.0)
        avg_gain = float(np.mean(gains[:period]))
        avg_loss = float(np.mean(losses[:period]))
        out[period] = 100.0 if avg_loss == 0.0 else 100.0 - (100.0 / (1.0 + avg_gain / avg_loss))
        inv_p = 1.0 / period
        keep = (period - 1.0) * inv_p
        for i in range(period, n - 1):
            avg_gain = avg_gain * keep + float(gains[i]) * inv_p
            avg_loss = avg_loss * keep + float(losses[i]) * inv_p
            if avg_loss == 0.0:
                out[i + 1] = 100.0 if avg_gain > 0.0 else 50.0
            else:
                rs = avg_gain / avg_loss
                out[i + 1] = 100.0 - (100.0 / (1.0 + rs))
        return out

    out = [math.nan] * n
    if n <= period:
        return out
    gains = [max(0.0, arr[i] - arr[i - 1]) for i in range(1, n)]
    losses = [max(0.0, arr[i - 1] - arr[i]) for i in range(1, n)]
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    out[period] = 100.0 if avg_loss == 0.0 else 100.0 - (100.0 / (1.0 + avg_gain / avg_loss))
    for i in range(period, n - 1):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        if avg_loss == 0.0:
            out[i + 1] = 100.0 if avg_gain > 0.0 else 50.0
        else:
            out[i + 1] = 100.0 - (100.0 / (1.0 + avg_gain / avg_loss))
    return out


def atr(high: Sequence[float], low: Sequence[float], close: Sequence[float], period: int = 14):
    """Strictly causal Wilder Average True Range."""
    if period <= 0:
        raise ValueError("period must be positive")
    h = _to_f64(high)
    l = _to_f64(low)
    c = _to_f64(close)
    n = len(c)
    if HAS_NUMPY:
        out = np.full(n, np.nan, dtype=np.float64)
        if n == 0:
            return out
        tr = np.empty(n, dtype=np.float64)
        tr[0] = h[0] - l[0]
        if n > 1:
            prev_c = c[:-1]
            tr[1:] = np.maximum(
                h[1:] - l[1:],
                np.maximum(np.abs(h[1:] - prev_c), np.abs(l[1:] - prev_c)),
            )
        if n < period:
            return out
        val = float(np.mean(tr[:period]))
        out[period - 1] = val
        inv_p = 1.0 / period
        keep = (period - 1.0) * inv_p
        for i in range(period, n):
            val = val * keep + float(tr[i]) * inv_p
            out[i] = val
        return out

    out = [math.nan] * n
    if n < period:
        return out
    tr = [h[0] - l[0]]
    for i in range(1, n):
        tr.append(max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])))
    val = sum(tr[:period]) / period
    out[period - 1] = val
    for i in range(period, n):
        val = (val * (period - 1) + tr[i]) / period
        out[i] = val
    return out


def bollinger_bands(close: Sequence[float], window: int = 20, num_std: float = 2.0) -> Tuple:
    """Strictly causal (middle, upper, lower) Bollinger Bands."""
    mid = rolling_mean(close, window)
    sd = rolling_std(close, window, ddof=1)
    if HAS_NUMPY:
        upper = mid + num_std * sd
        lower = mid - num_std * sd
        return mid, upper, lower
    upper = [m + num_std * s if not (math.isnan(m) or math.isnan(s)) else math.nan for m, s in zip(mid, sd)]
    lower = [m - num_std * s if not (math.isnan(m) or math.isnan(s)) else math.nan for m, s in zip(mid, sd)]
    return mid, upper, lower


def donchian_channels(high: Sequence[float], low: Sequence[float], window: int = 20) -> Tuple:
    """Strictly causal Donchian (upper, lower, middle) over [t - window + 1, t].

    Note: For breakout signals without self-inclusion, compare close[t] against
    upper[t - 1] / lower[t - 1].
    """
    if window <= 0:
        raise ValueError("window must be positive")
    h = _to_f64(high)
    l = _to_f64(low)
    n = len(h)
    if HAS_NUMPY:
        upper = np.full(n, np.nan, dtype=np.float64)
        lower = np.full(n, np.nan, dtype=np.float64)
        if n >= window:
            upper[window - 1 :] = np.max(np.lib.stride_tricks.sliding_window_view(h, window), axis=1)
            lower[window - 1 :] = np.min(np.lib.stride_tricks.sliding_window_view(l, window), axis=1)
        mid = 0.5 * (upper + lower)
        return upper, lower, mid

    upper = [math.nan] * n
    lower = [math.nan] * n
    mid = [math.nan] * n
    for i in range(window - 1, n):
        u = max(h[i - window + 1 : i + 1])
        lo = min(l[i - window + 1 : i + 1])
        upper[i] = u
        lower[i] = lo
        mid[i] = 0.5 * (u + lo)
    return upper, lower, mid


def vwap(
    high: Sequence[float],
    low: Sequence[float],
    close: Sequence[float],
    volume: Sequence[float],
    window: int = 24,
):
    """Strictly causal rolling VWAP over the past `window` bars."""
    if window <= 0:
        raise ValueError("window must be positive")
    h = _to_f64(high)
    l = _to_f64(low)
    c = _to_f64(close)
    v = _to_f64(volume)
    n = len(c)
    if HAS_NUMPY:
        tp = (h + l + c) / 3.0
        pv = tp * v
        out = np.full(n, np.nan, dtype=np.float64)
        if n < window:
            return out
        c_pv = np.concatenate(([0.0], np.cumsum(pv)))
        c_v = np.concatenate(([0.0], np.cumsum(v)))
        num = c_pv[window:] - c_pv[:-window]
        den = c_v[window:] - c_v[:-window]
        with np.errstate(divide="ignore", invalid="ignore"):
            out[window - 1 :] = np.where(den > 0.0, num / den, np.nan)
        return out

    out = [math.nan] * n
    tp = [(h[i] + l[i] + c[i]) / 3.0 for i in range(n)]
    for i in range(window - 1, n):
        num = sum(tp[j] * v[j] for j in range(i - window + 1, i + 1))
        den = sum(v[j] for j in range(i - window + 1, i + 1))
        out[i] = num / den if den > 0 else math.nan
    return out


def rolling_zscore(values: Sequence[float], window: int = 20):
    """Strictly causal rolling Z-score: (x[t] - mean[t]) / std[t]."""
    arr = _to_f64(values)
    m = rolling_mean(arr, window)
    s = rolling_std(arr, window, ddof=1)
    if HAS_NUMPY:
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where((~np.isnan(s)) & (s > 1e-12), (arr - m) / s, np.nan)
        return z
    out = []
    for x, mu, sd in zip(arr, m, s):
        if math.isnan(mu) or math.isnan(sd) or sd <= 1e-12:
            out.append(math.nan)
        else:
            out.append((x - mu) / sd)
    return out


def realized_volatility(close: Sequence[float], window: int = 24, periods_per_year: float = 8760.0):
    """Strictly causal annualized log-return realized volatility."""
    arr = _to_f64(close)
    n = len(arr)
    if HAS_NUMPY:
        log_ret = np.full(n, np.nan, dtype=np.float64)
        if n > 1:
            with np.errstate(divide="ignore", invalid="ignore"):
                log_ret[1:] = np.log(arr[1:] / arr[:-1])
        return rolling_std(log_ret, window, ddof=1) * math.sqrt(periods_per_year)

    log_ret = [math.nan] + [
        math.log(arr[i] / arr[i - 1]) if arr[i] > 0 and arr[i - 1] > 0 else math.nan
        for i in range(1, n)
    ]
    sd = rolling_std(log_ret, window, ddof=1)
    scale = math.sqrt(periods_per_year)
    return [x * scale if not math.isnan(x) else math.nan for x in sd]
