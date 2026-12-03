"""
core/strategy/library/_indicators.py — causal technical-indicator primitives.

Every function here returns, for bar ``t``, a value computed from bars ``0..t``
only. There are no centred windows and no ``shift(-n)``: a value that a trader
could not have known at the close of bar ``t`` is never used. Tests replay each
generator on a truncated frame and assert identical signals, so a look-ahead
introduced here would be caught (``tests/unit/test_strategy_library.py``).

This module is maths only; the signal rules built on it live in
``core/strategy/library/oscillators.py``.

Multi-asset note: every threshold expressed in price units is a parameter, so a
100 oz gold contract and a 100 000 unit FX pair use the same code.

Pure numpy / pandas. No broker, no torch.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from core.strategy.library._common import EPS, bollinger, ema, rsi


def _s(x) -> pd.Series:
    """Wrap an array-like as a Series, preserving an existing index."""
    return x if isinstance(x, pd.Series) else pd.Series(np.asarray(x, dtype=float))


def _like(values, ref) -> pd.Series:
    """Series of ``values`` on ``ref``'s index (index matters for alignment)."""
    idx = ref.index if isinstance(ref, pd.Series) else None
    return pd.Series(values, index=idx)


def _vol(volume, ref) -> pd.Series:
    """Volume as a Series on ``ref``'s index.

    ``_common.volume()`` returns a bare array; multiplying it by a price Series
    without re-indexing aligns nothing and silently produces NaN.
    """
    idx = ref.index if isinstance(ref, pd.Series) else None
    return pd.Series(np.asarray(volume, dtype=float), index=idx)


def _wsum(x, weights: np.ndarray) -> pd.Series:
    """Causal weighted rolling sum: value at t = sum_k w[k] * x[t-n+1+k].

    Implemented with ``np.convolve`` so it stays in C even on 100k bars.
    """
    arr = np.asarray(x, dtype=float)
    n = len(weights)
    out = np.full(len(arr), np.nan)
    if len(arr) >= n:
        out[n - 1:] = np.convolve(arr, weights[::-1], mode="valid")
    return pd.Series(out)


def _wma(x, n: int) -> pd.Series:
    """Weighted moving average, linear weights, newest bar heaviest."""
    w = np.arange(1, n + 1, dtype=float)
    return _wsum(x, w / w.sum())


# ── volatility / range ───────────────────────────────────────────────────────

def true_range(high, low, close) -> pd.Series:
    h, l, c = _s(high), _s(low), _s(close)
    pc = c.shift(1)
    return pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)


def atr(high, low, close, n: int = 14) -> pd.Series:
    """Wilder's average true range."""
    return true_range(high, low, close).ewm(alpha=1.0 / n, adjust=False,
                                            min_periods=n).mean()


def choppiness(high, low, close, n: int = 14) -> pd.Series:
    """Choppiness index, 0..100. Low = trending, high = range-bound."""
    h, l, c = _s(high), _s(low), _s(close)
    tr_sum = true_range(h, l, c).rolling(n).sum()
    span = h.rolling(n).max() - l.rolling(n).min()
    return 100.0 * np.log10(tr_sum / (span + EPS)) / np.log10(n)


def efficiency_ratio(close, n: int = 10) -> pd.Series:
    """Kaufman efficiency ratio: net move / sum of absolute moves, 0..1."""
    c = _s(close)
    return (c - c.shift(n)).abs() / (c.diff().abs().rolling(n).sum() + EPS)


# ── oscillators ──────────────────────────────────────────────────────────────

def stoch_k(high, low, close, n: int = 14) -> pd.Series:
    """Raw stochastic %K, 0..100."""
    h, l, c = _s(high), _s(low), _s(close)
    hh, ll = h.rolling(n).max(), l.rolling(n).min()
    return 100.0 * (c - ll) / (hh - ll + EPS)


def stoch_kd(high, low, close, n: int = 14, d: int = 3) -> Tuple[pd.Series, pd.Series]:
    """Slow stochastic: %K and its ``d``-bar average %D."""
    k = stoch_k(high, low, close, n)
    return k, k.rolling(d).mean()


def rsi_series(close, n: int = 14) -> pd.Series:
    """Alias so callers do not have to reach into ``_common`` for one indicator."""
    return rsi(close, n)


def stoch_rsi(close, n: int = 14, k: int = 3, d: int = 3) -> Tuple[pd.Series, pd.Series]:
    """Stochastic RSI: where the RSI sits inside its own recent range, 0..100."""
    r = rsi(close, n)
    lo, hi = r.rolling(n).min(), r.rolling(n).max()
    st = 100.0 * (r - lo) / (hi - lo + EPS)
    kk = st.rolling(k).mean()
    return kk, kk.rolling(d).mean()


def williams_r(high, low, close, n: int = 14) -> pd.Series:
    """Williams %R, −100..0."""
    h, l, c = _s(high), _s(low), _s(close)
    hh, ll = h.rolling(n).max(), l.rolling(n).min()
    return -100.0 * (hh - c) / (hh - ll + EPS)


def cci(high, low, close, n: int = 20) -> pd.Series:
    """Commodity Channel Index (mean absolute deviation around typical price)."""
    h, l, c = _s(high), _s(low), _s(close)
    tp = (h + l + c) / 3.0
    ma = tp.rolling(n).mean()
    mad = tp.rolling(n).apply(lambda a: float(np.abs(a - a.mean()).mean()), raw=True)
    return (tp - ma) / (0.015 * mad + EPS)


def ultimate_oscillator(high, low, close, n1: int = 7, n2: int = 14,
                        n3: int = 28) -> pd.Series:
    """Ultimate Oscillator across three horizons, 0..100."""
    h, l, c = _s(high), _s(low), _s(close)
    pc = c.shift(1)
    bp = c - pd.concat([l, pc], axis=1).min(axis=1)          # buying pressure
    tr = (pd.concat([h, pc], axis=1).max(axis=1)
          - pd.concat([l, pc], axis=1).min(axis=1))
    def avg(n: int) -> pd.Series:
        return bp.rolling(n).sum() / (tr.rolling(n).sum() + EPS)
    return 100.0 * (4.0 * avg(n1) + 2.0 * avg(n2) + avg(n3)) / 7.0


def roc(close, n: int = 12) -> pd.Series:
    """Rate of change in percent over ``n`` bars."""
    return _s(close).pct_change(n) * 100.0


def momentum(close, n: int = 10) -> pd.Series:
    """Absolute price change over ``n`` bars."""
    return _s(close).diff(n)


# ── trend ────────────────────────────────────────────────────────────────────

def macd(close, fast: int = 12, slow: int = 26,
         signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """MACD line, its signal EMA, and the histogram."""
    c = _s(close)
    line = ema(c, fast) - ema(c, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def aroon(high, low, n: int = 25) -> Tuple[pd.Series, pd.Series]:
    """Aroon up / down, 0..100: bars since the ``n``-bar extreme."""
    h, l = _s(high), _s(low)
    up = 100.0 * h.rolling(n + 1).apply(lambda a: float(np.argmax(a)), raw=True) / n
    dn = 100.0 * l.rolling(n + 1).apply(lambda a: float(np.argmin(a)), raw=True) / n
    return up, dn


def kama(close, n: int = 10, fast: int = 2, slow: int = 30) -> pd.Series:
    """Kaufman adaptive moving average (recursive, seeded at the first full bar)."""
    c = _s(close)
    arr = c.to_numpy(dtype=float)
    er = efficiency_ratio(c, n).to_numpy(dtype=float)
    sc = (er * (2.0 / (fast + 1) - 2.0 / (slow + 1)) + 2.0 / (slow + 1)) ** 2
    out = np.full(len(arr), np.nan)
    if len(arr) > n:
        out[n] = arr[n]
        for i in range(n + 1, len(arr)):
            prev = out[i - 1]
            out[i] = prev + sc[i] * (arr[i] - prev) if np.isfinite(prev) else arr[i]
    return _like(out, c)


def hma(close, n: int = 20) -> pd.Series:
    """Hull moving average: WMA(2·WMA(n/2) − WMA(n), sqrt(n))."""
    c = _s(close)
    half, root = max(1, n // 2), max(1, int(round(np.sqrt(n))))
    raw = 2.0 * _wma(c, half) - _wma(c, n)
    return _wma(raw.to_numpy(dtype=float), root)


def vwma(close, volume, n: int = 20) -> pd.Series:
    c = _s(close)
    v = _vol(volume, c)
    return (c * v).rolling(n).sum() / (v.rolling(n).sum() + EPS)


def trix(close, n: int = 15) -> pd.Series:
    """TRIX: percent rate of change of a triple-smoothed EMA."""
    e1 = ema(_s(close), n)
    return ema(ema(e1, n), n).pct_change() * 100.0


def linreg(close, n: int = 20) -> Tuple[pd.Series, pd.Series]:
    """Trailing linear-regression value at the current bar and its slope."""
    c = _s(close)
    arr = c.to_numpy(dtype=float)
    x = np.arange(n, dtype=float)
    xm = x.mean()
    sxx = float(((x - xm) ** 2).sum())
    sy = pd.Series(arr).rolling(n).sum().to_numpy()
    sxy = _wsum(arr, x).to_numpy()                 # sum x_k * y_{t-n+1+k}
    slope = (sxy - n * xm * (sy / n)) / sxx
    intercept = sy / n - slope * xm
    line = intercept + slope * (n - 1)             # fitted value at bar t
    return _like(line, c), _like(slope, c)


# ── bands / channels ─────────────────────────────────────────────────────────

def donchian(high, low, n: int = 20) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Previous-``n``-bar Donchian channel (shifted one bar, so the current bar
    can actually break it), its midline and lower band."""
    h, l = _s(high), _s(low)
    upper = h.rolling(n).max().shift(1)
    lower = l.rolling(n).min().shift(1)
    return upper, (upper + lower) / 2.0, lower


def keltner(high, low, close, n: int = 20,
            mult: float = 2.0) -> Tuple[pd.Series, pd.Series, pd.Series]:
    c = _s(close)
    mid = ema(c, n)
    band = atr(high, low, close, n) * mult
    return mid + band, mid, mid - band


def percent_b(close, n: int = 20, k: float = 2.0) -> pd.Series:
    """Position of price inside the Bollinger bands (0 = lower, 1 = upper)."""
    c = _s(close)
    lo, _mid, hi = bollinger(c, n, k)
    return (c - lo) / (hi - lo + EPS)


def bandwidth(close, n: int = 20, k: float = 2.0) -> pd.Series:
    """Bollinger bandwidth in percent of the midline."""
    _lo, mid, hi = bollinger(_s(close), n, k)
    return (hi - _lo) / (mid.abs() + EPS) * 100.0


def squeeze_on(high, low, close, n: int = 20, bb_k: float = 2.0,
               kc_mult: float = 1.5) -> pd.Series:
    """True while the Bollinger bands sit inside the Keltner channel (TTM squeeze)."""
    _lo, _mid, hi = bollinger(_s(close), n, bb_k)
    khi, _kmid, klo = keltner(high, low, close, n, kc_mult)
    return (hi < khi) & (_lo > klo)


def zscore(close, n: int = 20) -> pd.Series:
    """Distance from the rolling mean in standard deviations."""
    c = _s(close)
    return (c - c.rolling(n).mean()) / (c.rolling(n).std(ddof=0) + EPS)


# ── volume ───────────────────────────────────────────────────────────────────

def obv(close, volume) -> pd.Series:
    """On-balance volume: cumulative signed volume."""
    c = _s(close)
    v = _vol(volume, c)
    return (np.sign(c.diff()).fillna(0.0) * v).cumsum()


def adl(high, low, close, volume) -> pd.Series:
    """Accumulation / distribution line."""
    h, l, c = _s(high), _s(low), _s(close)
    v = _vol(volume, c)
    span = h - l
    mfm = ((2.0 * c - h - l) / (span + EPS)).clip(-1.0, 1.0).where(span > 0, 0.0)
    return (mfm * v).cumsum()


def cmf(high, low, close, volume, n: int = 20) -> pd.Series:
    """Chaikin money flow, −1..1."""
    h, l, c = _s(high), _s(low), _s(close)
    v = _vol(volume, c)
    span = h - l
    mfm = ((2.0 * c - h - l) / (span + EPS)).clip(-1.0, 1.0).where(span > 0, 0.0)
    return (mfm * v).rolling(n).sum() / (v.rolling(n).sum() + EPS)


def chaikin_oscillator(high, low, close, volume, fast: int = 3,
                       slow: int = 10) -> pd.Series:
    a = adl(high, low, close, volume)
    return ema(a, fast) - ema(a, slow)


def mfi(high, low, close, volume, n: int = 14) -> pd.Series:
    """Money Flow Index, 0..100 (volume-weighted RSI)."""
    h, l, c = _s(high), _s(low), _s(close)
    tp = (h + l + c) / 3.0
    flow = tp * _vol(volume, tp)
    pos = flow.where(tp > tp.shift(1), 0.0).rolling(n).sum()
    neg = flow.where(tp < tp.shift(1), 0.0).rolling(n).sum()
    return 100.0 - 100.0 / (1.0 + pos / (neg + EPS))


def force_index(close, volume, n: int = 13) -> pd.Series:
    """Elder's force index, smoothed."""
    c = _s(close)
    return ema(c.diff() * _vol(volume, c), n)


def elder_ray(high, low, close, n: int = 13) -> Tuple[pd.Series, pd.Series]:
    """Bull power (high − EMA) and bear power (low − EMA)."""
    e = ema(_s(close), n)
    return _s(high) - e, _s(low) - e
