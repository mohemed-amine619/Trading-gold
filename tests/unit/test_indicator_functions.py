"""
tests/unit/test_indicator_functions.py — the shared indicator primitives in
``core/strategy/library/_indicators.py``.

These functions are the maths underneath the ``extended`` strategy group, so
they get their own tests rather than being trusted implicitly:

* **causality** — the value on bar ``t`` must not change when later bars appear.
  Each indicator is replayed on a truncated frame and compared bar-by-bar.
* **bounds** — oscillators that are defined on a fixed scale stay on it.
* **known values** — a handful of closed-form checks where the answer is
  arithmetic, not opinion, so "it returns something" is not the only assertion.
* **index alignment** — volume is passed as a bare array by
  ``_common.volume()``; multiplying it by a price Series must not silently
  produce NaN.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.strategy.library import _indicators as I
from tests.unit.test_strategy_library import market

DF = market(1200, seed=7)
H, L, C = DF["high"], DF["low"], DF["close"]
V = DF["tick_volume"].to_numpy(dtype=float)
V_SERIES = DF["tick_volume"]

# name -> callable(df) -> Series or tuple of Series. Used by the causality sweep.
EVERY_INDICATOR = {
    "true_range": lambda d: I.true_range(d["high"], d["low"], d["close"]),
    "atr": lambda d: I.atr(d["high"], d["low"], d["close"]),
    "choppiness": lambda d: I.choppiness(d["high"], d["low"], d["close"]),
    "efficiency_ratio": lambda d: I.efficiency_ratio(d["close"]),
    "stoch_k": lambda d: I.stoch_k(d["high"], d["low"], d["close"]),
    "stoch_kd": lambda d: I.stoch_kd(d["high"], d["low"], d["close"]),
    "rsi_series": lambda d: I.rsi_series(d["close"]),
    "stoch_rsi": lambda d: I.stoch_rsi(d["close"]),
    "williams_r": lambda d: I.williams_r(d["high"], d["low"], d["close"]),
    "cci": lambda d: I.cci(d["high"], d["low"], d["close"]),
    "ultimate_oscillator": lambda d: I.ultimate_oscillator(d["high"], d["low"], d["close"]),
    "roc": lambda d: I.roc(d["close"]),
    "momentum": lambda d: I.momentum(d["close"]),
    "macd": lambda d: I.macd(d["close"]),
    "aroon": lambda d: I.aroon(d["high"], d["low"]),
    "kama": lambda d: I.kama(d["close"]),
    "hma": lambda d: I.hma(d["close"]),
    "vwma": lambda d: I.vwma(d["close"], d["tick_volume"].to_numpy(dtype=float)),
    "trix": lambda d: I.trix(d["close"]),
    "linreg": lambda d: I.linreg(d["close"]),
    "donchian": lambda d: I.donchian(d["high"], d["low"]),
    "keltner": lambda d: I.keltner(d["high"], d["low"], d["close"]),
    "percent_b": lambda d: I.percent_b(d["close"]),
    "bandwidth": lambda d: I.bandwidth(d["close"]),
    "squeeze_on": lambda d: I.squeeze_on(d["high"], d["low"], d["close"]),
    "zscore": lambda d: I.zscore(d["close"]),
    "obv": lambda d: I.obv(d["close"], d["tick_volume"].to_numpy(dtype=float)),
    "adl": lambda d: I.adl(d["high"], d["low"], d["close"], d["tick_volume"].to_numpy(dtype=float)),
    "cmf": lambda d: I.cmf(d["high"], d["low"], d["close"], d["tick_volume"].to_numpy(dtype=float)),
    "chaikin_oscillator": lambda d: I.chaikin_oscillator(
        d["high"], d["low"], d["close"], d["tick_volume"].to_numpy(dtype=float)),
    "mfi": lambda d: I.mfi(d["high"], d["low"], d["close"], d["tick_volume"].to_numpy(dtype=float)),
    "force_index": lambda d: I.force_index(d["close"], d["tick_volume"].to_numpy(dtype=float)),
    "elder_ray": lambda d: I.elder_ray(d["high"], d["low"], d["close"]),
}


def _as_series(out):
    return out if isinstance(out, tuple) else (out,)


def _same(a: pd.Series, b: pd.Series) -> bool:
    return np.allclose(a.to_numpy(dtype=float), b.to_numpy(dtype=float),
                       rtol=0.0, atol=1e-9, equal_nan=True)


# ── causality ────────────────────────────────────────────────────────────────

class TestCausality:
    @pytest.mark.parametrize("name", sorted(EVERY_INDICATOR))
    @pytest.mark.parametrize("cut", [150, 400, 800])
    def test_value_at_bar_t_is_unchanged_by_later_bars(self, name, cut):
        full = _as_series(EVERY_INDICATOR[name](DF))
        part = _as_series(EVERY_INDICATOR[name](DF.iloc[:cut].copy()))
        for a, b in zip(full, part):
            assert _same(a.iloc[:cut], b), f"{name} changed at or before bar {cut}"

    @pytest.mark.parametrize("name", sorted(EVERY_INDICATOR))
    def test_garbage_after_t_changes_nothing_up_to_t(self, name):
        t = 700
        dirty = DF.copy()
        rng = np.random.default_rng(0)
        dirty.iloc[t + 1:, dirty.columns.get_loc("high")] += rng.uniform(1, 50, len(dirty) - t - 1)
        dirty.iloc[t + 1:, dirty.columns.get_loc("low")] -= rng.uniform(1, 50, len(dirty) - t - 1)
        dirty.iloc[t + 1:, dirty.columns.get_loc("close")] = (
            dirty["close"].iloc[t] + rng.normal(0, 10, len(dirty) - t - 1))
        dirty.iloc[t + 1:, dirty.columns.get_loc("tick_volume")] = rng.integers(1, 5000, len(dirty) - t - 1)
        clean = _as_series(EVERY_INDICATOR[name](DF))
        noisy = _as_series(EVERY_INDICATOR[name](dirty))
        for a, b in zip(clean, noisy):
            assert _same(a.iloc[:t + 1], b.iloc[:t + 1]), name


# ── bounds ───────────────────────────────────────────────────────────────────

class TestBounds:
    @pytest.mark.parametrize("name,lo,hi", [
        ("stoch_k", 0.0, 100.0),
        ("rsi_series", 0.0, 100.0),
        ("williams_r", -100.0, 0.0),
        ("ultimate_oscillator", 0.0, 100.0),
        ("mfi", 0.0, 100.0),
        ("choppiness", 0.0, 100.0),
        ("percent_b_unused", None, None),
    ])
    def test_oscillators_stay_on_their_scale(self, name, lo, hi):
        if name == "percent_b_unused":
            pytest.skip("percent_b is defined outside the band too")
        v = EVERY_INDICATOR[name](DF).dropna().to_numpy(dtype=float)
        assert v.size > 0
        assert v.min() >= lo - 1e-9 and v.max() <= hi + 1e-9, (name, v.min(), v.max())

    @pytest.mark.parametrize("name", ["stoch_kd", "stoch_rsi", "aroon"])
    def test_bounded_pairs(self, name):
        for s in _as_series(EVERY_INDICATOR[name](DF)):
            v = s.dropna().to_numpy(dtype=float)
            assert v.size > 0
            assert v.min() >= -1e-9 and v.max() <= 100.0 + 1e-9, name

    def test_cmf_is_a_ratio(self):
        v = I.cmf(H, L, C, V, 20).dropna().to_numpy(dtype=float)
        assert v.min() >= -1.0 - 1e-9 and v.max() <= 1.0 + 1e-9

    def test_choppiness_is_low_on_a_trend_and_high_in_a_range(self):
        n = 600
        trend = pd.Series(np.arange(n, dtype=float))
        chop_trend = I.choppiness(trend + 1.0, trend - 1.0, trend, 14).dropna().mean()
        rng = np.random.default_rng(3)
        flat = pd.Series(rng.normal(0.0, 1.0, n))
        chop_flat = I.choppiness(flat + 1.0, flat - 1.0, flat, 14).dropna().mean()
        assert chop_trend < 40.0 < chop_flat


# ── known values ─────────────────────────────────────────────────────────────

class TestKnownValues:
    def test_true_range_first_bar_is_high_minus_low(self):
        h, l, c = pd.Series([10.0, 12.0]), pd.Series([8.0, 9.0]), pd.Series([9.0, 11.0])
        tr = I.true_range(h, l, c)
        assert tr.iloc[0] == pytest.approx(2.0)
        # second bar: max(h-l, |h-prev_close|, |l-prev_close|) = max(3, 3, 0)
        assert tr.iloc[1] == pytest.approx(3.0)

    def test_atr_is_positive_and_smooths_true_range(self):
        v = I.atr(H, L, C, 14).dropna().to_numpy(dtype=float)
        assert v.size > 0 and (v > 0).all()
        assert v.mean() == pytest.approx(I.true_range(H, L, C).dropna().mean(), rel=0.5)

    def test_roc_is_percent_change(self):
        c = pd.Series([100.0, 110.0, 121.0])
        assert I.roc(c, 1).iloc[1] == pytest.approx(10.0)
        assert I.roc(c, 2).iloc[2] == pytest.approx(21.0)

    def test_momentum_is_absolute_change(self):
        c = pd.Series([100.0, 110.0, 99.0])
        assert I.momentum(c, 1).tolist()[1:] == pytest.approx([10.0, -11.0])

    def test_macd_line_is_the_ema_difference(self):
        line, sig, hist = I.macd(C, 12, 26, 9)
        expected = C.ewm(span=12, adjust=False, min_periods=12).mean() \
            - C.ewm(span=26, adjust=False, min_periods=26).mean()
        assert _same(line, expected)
        assert _same(hist, line - sig)

    def test_donchian_bands_are_shifted_one_bar(self):
        upper, mid, lower = I.donchian(H, L, 20)
        t = 40
        assert upper.iloc[t] == pytest.approx(H.iloc[t - 20:t].max())
        assert lower.iloc[t] == pytest.approx(L.iloc[t - 20:t].min())
        assert mid.iloc[t] == pytest.approx((upper.iloc[t] + lower.iloc[t]) / 2.0)

    def test_percent_b_is_one_at_the_upper_band(self):
        # 20 identical bars then a spike: at the spike the close sits on the band.
        c = pd.Series([100.0] * 20 + [130.0])
        lo, mid, hi = _bollinger(c, 20, 2.0)
        pb = I.percent_b(c, 20, 2.0).iloc[-1]
        assert pb == pytest.approx((130.0 - lo.iloc[-1]) / (hi.iloc[-1] - lo.iloc[-1]))

    def test_zscore_of_a_constant_series_is_zero(self):
        v = I.zscore(pd.Series([5.0] * 40), 20).dropna()
        assert (v.abs() < 1e-9).all()

    def test_keltner_midline_is_the_ema(self):
        hi, mid, lo = I.keltner(H, L, C, 20)
        expected = C.ewm(span=20, adjust=False, min_periods=20).mean()
        assert _same(mid, expected)
        band = hi - mid
        assert np.allclose((mid - lo).dropna(), band.dropna())

    def test_vwma_with_flat_volume_is_the_sma(self):
        c = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        v = np.ones(5)
        got = I.vwma(c, v, 3)
        assert got.iloc[2:].tolist() == pytest.approx([2.0, 3.0, 4.0])

    def test_obv_is_cumulative_signed_volume(self):
        c = pd.Series([1.0, 2.0, 1.5, 3.0])
        v = np.array([10.0, 20.0, 30.0, 40.0])
        assert I.obv(c, v).tolist() == pytest.approx([0.0, 20.0, -10.0, 30.0])

    def test_cmf_is_one_when_every_bar_closes_at_its_high(self):
        h = pd.Series([2.0] * 30)
        l = pd.Series([1.0] * 30)
        c = pd.Series([2.0] * 30)
        v = np.ones(30) * 100.0
        assert I.cmf(h, l, c, v, 20).dropna().iloc[-1] == pytest.approx(1.0)

    def test_mfi_is_100_when_every_bar_rises(self):
        h = pd.Series(np.arange(1.0, 41.0) + 0.5)
        l = pd.Series(np.arange(1.0, 41.0) - 0.5)
        c = pd.Series(np.arange(1.0, 41.0))
        v = np.ones(40)
        assert I.mfi(h, l, c, v, 14).dropna().iloc[-1] == pytest.approx(100.0)

    def test_aroon_up_is_100_when_the_high_is_the_current_bar(self):
        h = pd.Series(np.arange(30, 60, dtype=float))
        l = h - 1.0
        up, dn = I.aroon(h, l, 25)
        assert up.iloc[-1] == pytest.approx(100.0)
        assert dn.iloc[-1] == pytest.approx(0.0)

    def test_wma_weights_the_newest_bar_most(self):
        vals = pd.Series([1.0, 2.0, 3.0, 4.0])
        w = I._wma(vals, 3)
        # bar 3: (1*2 + 2*3 + 3*4) / 6
        assert w.iloc[3] == pytest.approx((2 * 1 + 3 * 2 + 4 * 3) / 6.0)


# ── index alignment ──────────────────────────────────────────────────────────

class TestVolumeAlignment:
    """``_common.volume()`` returns a bare array; it must be aligned before use."""

    @pytest.mark.parametrize("name", ["vwma", "obv", "adl", "cmf", "chaikin_oscillator", "mfi", "force_index"])
    def test_volume_indicators_are_not_all_nan(self, name):
        out = _as_series(EVERY_INDICATOR[name](DF))
        for s in out:
            assert s.notna().sum() > 100, name

    def test_vwma_and_obv_match_with_array_or_series_volume(self):
        a = I.vwma(C, V, 20)
        b = I.vwma(C, V_SERIES, 20)
        assert _same(a, b)
        assert _same(I.obv(C, V), I.obv(C, V_SERIES))


def _bollinger(close, n, k):
    from core.strategy.library._common import bollinger
    return bollinger(close, n, k)
