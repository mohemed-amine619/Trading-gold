"""
core/strategy/library/oscillators.py — signal rules built on the shared,
causal indicator primitives in ``_indicators.py``.

Every function is ``(df, atr, cfg) -> int8 array``: +1 long, −1 short, 0
nothing, decided at the close of bar ``t`` from bars ``0..t`` only. Nothing here
looks at a later bar, so the look-ahead tests in
``tests/unit/test_strategy_library.py`` apply unchanged.

These are deliberately *rules*, not tuned parameters: each one is the textbook
cross / threshold that a trader would read off the indicator. Whether any of
them has an edge is left to the proof gate — this module adds no scoring and
cannot bypass it.

Pure numpy / pandas. No broker, no torch.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.strategy.library import _indicators as I
from core.strategy.library._common import (
    bollinger, cross_down, cross_up, ema, ohlc, to_signal, volume,
)


def _ohcl(df):
    o, h, l, c = ohlc(df)
    return o, h, l, c


# ── momentum oscillators ─────────────────────────────────────────────────────

def sig_macd_signal(df, atr, cfg):
    """MACD crosses its signal line *above* zero (below zero for shorts).

    Distinct from the classic ``macd_cross``, which takes every cross: this one
    only takes the continuation cross in the direction of the prevailing trend.
    """
    line, sig, _hist = I.macd(df["close"], 12, 26, 9)
    ln, sn = line.to_numpy(), sig.to_numpy()
    return to_signal(cross_up(ln, sn) & (ln > 0.0),
                     cross_down(ln, sn) & (ln < 0.0))


def sig_macd_zero(df, atr, cfg):
    """MACD line crosses zero (trend flip)."""
    line, _sig, _hist = I.macd(df["close"], 12, 26, 9)
    return to_signal(cross_up(line, 0.0), cross_down(line, 0.0))


def sig_stoch_kd(df, atr, cfg):
    """Slow stochastic %K crosses %D out of oversold / overbought."""
    o, h, l, c = _ohcl(df)
    k, d = I.stoch_kd(h, l, c, 14, 3)
    kn, dn = k.to_numpy(), d.to_numpy()
    return to_signal(cross_up(kn, dn) & (kn < 30.0),
                     cross_down(kn, dn) & (kn > 70.0))


def sig_cci_reversal(df, atr, cfg):
    """CCI crosses back through −100 / +100."""
    o, h, l, c = _ohcl(df)
    v = I.cci(h, l, c, 20).to_numpy()
    return to_signal(cross_up(v, -100.0), cross_down(v, 100.0))


def sig_williams_r(df, atr, cfg):
    """Williams %R crosses back out of −80 / −20."""
    o, h, l, c = _ohcl(df)
    v = I.williams_r(h, l, c, 14).to_numpy()
    return to_signal(cross_up(v, -80.0), cross_down(v, -20.0))


def sig_mfi(df, atr, cfg):
    """Money Flow Index crosses up through 20 / down through 80."""
    o, h, l, c = _ohcl(df)
    v = I.mfi(h, l, c, volume(df), 14).to_numpy()
    return to_signal(cross_up(v, 20.0), cross_down(v, 80.0))


def sig_stoch_rsi(df, atr, cfg):
    """Stochastic RSI %K crosses %D inside the extremes."""
    c = df["close"].to_numpy(dtype=float)
    k, d = I.stoch_rsi(df["close"], 14, 3, 3)
    kn, dn = k.to_numpy(), d.to_numpy()
    return to_signal(cross_up(kn, dn) & (kn < 20.0),
                     cross_down(kn, dn) & (kn > 80.0))


def sig_roc_zero(df, atr, cfg):
    """Rate of change crosses zero."""
    v = I.roc(df["close"], 12).to_numpy()
    return to_signal(cross_up(v, 0.0), cross_down(v, 0.0))


def sig_ultimate(df, atr, cfg):
    """Ultimate Oscillator crosses 30 / 70."""
    o, h, l, c = _ohcl(df)
    v = I.ultimate_oscillator(h, l, c).to_numpy()
    return to_signal(cross_up(v, 30.0), cross_down(v, 70.0))


# ── trend / moving averages ──────────────────────────────────────────────────

def sig_hma_trend(df, atr, cfg):
    """Price crosses the Hull MA while the Hull slope agrees."""
    c = df["close"].to_numpy(dtype=float)
    h_ = I.hma(df["close"], 20).to_numpy()
    slope = np.r_[np.nan, np.diff(h_)]
    return to_signal(cross_up(c, h_) & (slope > 0.0),
                     cross_down(c, h_) & (slope < 0.0))


def sig_kama_trend(df, atr, cfg):
    """Price crosses the Kaufman adaptive MA while the KAMA slope agrees."""
    c = df["close"].to_numpy(dtype=float)
    k = I.kama(df["close"], 10).to_numpy()
    slope = np.r_[np.nan, np.diff(k)]
    return to_signal(cross_up(c, k) & (slope > 0.0),
                     cross_down(c, k) & (slope < 0.0))


def sig_vwma_cross(df, atr, cfg):
    """Price crosses the volume-weighted MA."""
    c = df["close"].to_numpy(dtype=float)
    v = I.vwma(df["close"], volume(df), 20).to_numpy()
    return to_signal(cross_up(c, v), cross_down(c, v))


def sig_trix(df, atr, cfg):
    """TRIX crosses its own signal EMA."""
    t = I.trix(df["close"], 15)
    s = ema(t, 9)
    return to_signal(cross_up(t.to_numpy(), s.to_numpy()),
                     cross_down(t.to_numpy(), s.to_numpy()))


def sig_aroon_trend(df, atr, cfg):
    """Aroon up crosses 70 with Aroon down below 30 (and the mirror)."""
    o, h, l, c = _ohcl(df)
    up, dn = I.aroon(h, l, 25)
    u, d = up.to_numpy(), dn.to_numpy()
    return to_signal(cross_up(u, 70.0) & (d < 30.0),
                     cross_up(d, 70.0) & (u < 30.0))


def sig_donchian_mid(df, atr, cfg):
    """Price crosses the Donchian midline (mean of the prior channel)."""
    o, h, l, c = _ohcl(df)
    _upper, mid, _lower = I.donchian(h, l, 20)
    cn, mn = c, mid.to_numpy()
    return to_signal(cross_up(cn, mn), cross_down(cn, mn))


def sig_linreg_break(df, atr, cfg):
    """Price crosses the trailing regression line in the direction of its slope."""
    c = df["close"].to_numpy(dtype=float)
    line, slope = I.linreg(df["close"], 20)
    ln, sn = line.to_numpy(), slope.to_numpy()
    return to_signal(cross_up(c, ln) & (sn > 0.0),
                     cross_down(c, ln) & (sn < 0.0))


def sig_er_trend(df, atr, cfg):
    """Efficient (low-noise) move through the EMA20: high efficiency ratio only."""
    c = df["close"].to_numpy(dtype=float)
    er = I.efficiency_ratio(df["close"], 10).to_numpy()
    e = ema(df["close"], 20).to_numpy()
    strong = er > 0.35
    return to_signal(strong & cross_up(c, e), strong & cross_down(c, e))


# ── bands / breakouts ────────────────────────────────────────────────────────

def sig_percent_b(df, atr, cfg):
    """Bollinger %B crosses back inside 0.05 / 0.95 (band re-entry, with hysteresis)."""
    v = I.percent_b(df["close"], 20, 2.0).to_numpy()
    return to_signal(cross_up(v, 0.05), cross_down(v, 0.95))


def sig_squeeze_fire(df, atr, cfg):
    """A TTM squeeze in the last 5 bars, then a close outside the Bollinger band."""
    o, h, l, c = _ohcl(df)
    squeeze = I.squeeze_on(h, l, c, 20).to_numpy()
    recent = (pd.Series(squeeze.astype(float)).rolling(5).max().fillna(0.0)
              .to_numpy().astype(bool))
    lo, _mid, hi = bollinger(c, 20, 2.0)
    return to_signal(recent & cross_up(c, hi.to_numpy()),
                     recent & cross_down(c, lo.to_numpy()))


def sig_chop_break(df, atr, cfg):
    """Donchian break only while the market is trending (choppiness < 38)."""
    o, h, l, c = _ohcl(df)
    chop = I.choppiness(h, l, c, 14).to_numpy()
    upper, _mid, lower = I.donchian(h, l, 20)
    trending = chop < 38.0
    return to_signal(trending & cross_up(c, upper.to_numpy()),
                     trending & cross_down(c, lower.to_numpy()))


def sig_zscore_rev(df, atr, cfg):
    """Two-and-a-half sigma stretch, then a close back inside it."""
    v = I.zscore(df["close"], 20).to_numpy()
    return to_signal(cross_up(v, -2.5), cross_down(v, 2.5))


# ── volume / flow ────────────────────────────────────────────────────────────

def sig_obv_trend(df, atr, cfg):
    """OBV crosses its EMA20 in agreement with price vs its EMA50."""
    c = df["close"]
    obv = I.obv(c, volume(df))
    e = ema(obv, 20).to_numpy()
    trend = ema(c, 50).to_numpy()
    cn, on = c.to_numpy(dtype=float), obv.to_numpy()
    return to_signal(cross_up(on, e) & (cn > trend),
                     cross_down(on, e) & (cn < trend))


def sig_cmf_flow(df, atr, cfg):
    """Chaikin money flow crosses zero."""
    o, h, l, c = _ohcl(df)
    v = I.cmf(h, l, c, volume(df), 20).to_numpy()
    return to_signal(cross_up(v, 0.0), cross_down(v, 0.0))


def sig_force_zero(df, atr, cfg):
    """Smoothed force index crosses zero."""
    v = I.force_index(df["close"], volume(df), 13).to_numpy()
    return to_signal(cross_up(v, 0.0), cross_down(v, 0.0))


def sig_elder_ray(df, atr, cfg):
    """Bull power crosses 0 while bear power is still negative (and the mirror)."""
    o, h, l, c = _ohcl(df)
    bull, bear = I.elder_ray(h, l, c, 13)
    bn, brn = bull.to_numpy(), bear.to_numpy()
    return to_signal(cross_up(bn, 0.0) & (brn < 0.0),
                     cross_down(brn, 0.0) & (bn > 0.0))


GENERATORS = {
    "macd_signal": sig_macd_signal,
    "macd_zero": sig_macd_zero,
    "stoch_kd": sig_stoch_kd,
    "cci_reversal": sig_cci_reversal,
    "williams_r": sig_williams_r,
    "mfi": sig_mfi,
    "stoch_rsi": sig_stoch_rsi,
    "roc_zero": sig_roc_zero,
    "ultimate": sig_ultimate,
    "hma_trend": sig_hma_trend,
    "kama_trend": sig_kama_trend,
    "vwma_cross": sig_vwma_cross,
    "trix": sig_trix,
    "aroon_trend": sig_aroon_trend,
    "donchian_mid": sig_donchian_mid,
    "linreg_break": sig_linreg_break,
    "er_trend": sig_er_trend,
    "percent_b": sig_percent_b,
    "squeeze_fire": sig_squeeze_fire,
    "chop_break": sig_chop_break,
    "zscore_rev": sig_zscore_rev,
    "obv_trend": sig_obv_trend,
    "cmf_flow": sig_cmf_flow,
    "force_zero": sig_force_zero,
    "elder_ray": sig_elder_ray,
}
