"""
run.py – Self-contained AI trading bot for MetaTrader 5 (XAUUSDm).

A single-file "powerful" bot engine:
  • Multi-timeframe confluence scoring (M15 entry / H1 + H4 trend filters)
  • AI ensemble (RandomForest + GradientBoosting + ExtraTrees + HistGradientBoosting
    soft voting, ~47 engineered features, recency-weighted rolling retrain) –
    self-contained, no core/ deps
  • Dynamic risk sizing (ADX-scaled), margin guard, daily drawdown protection
  • ATR trailing stop with acceleration (tightens as profit grows)
  • Breakeven lock + multi-stage partial close (2 stages)
  • Hard per-trade stop-loss (% of equity) as a backstop under the ATR stop
  • Profit-lock / giveback close (locks gains if price retraces from peak)
  • Losing-position timeout cut (exits stale losers early, independent of SL)
  • Reversal close on strong opposite signal, H1 trend-flip close,
    position-age timeout close, daily-DD equity protection close
  • Telegram + sound notifications

Your account CONFIG below mirrors config.py but is edited per account here.
Run with:  python run.py

--------------------------------------------------------------------------
PERFORMANCE / RELIABILITY CHANGES vs the original version (logic unchanged,
CONFIG untouched):
  1. Indicators (_prepare) are only recomputed when a NEW closed M15/H1 bar
     actually arrives, instead of every 0.5s loop tick. Since _fetch() always
     drops the still-forming candle, the closed-bar data is identical between
     two bar closes — recomputing it every tick was pure wasted CPU (up to
     ~1800x redundant work per 15-minute bar at a 0.5s sleep interval).
  2. build_features() no longer recomputes RSI / MACD / Stoch / ADX when
     those columns already exist on the incoming (already-_prepare'd) frame
     — it reuses them instead of calling pandas_ta twice for the same thing.
  3. Position management (trailing stop / breakeven / partial close) now
     reacts to the LIVE tick price (bid/ask) instead of the last closed bar's
     close, so stops react in real time instead of being up to one bar late.
  4. _send_order() reuses the already-prepared M15 frame from the main loop
     instead of doing its own extra MT5 fetch + full indicator recompute.
  5. Added MT5 auto-reconnect with backoff if the terminal/session drops.
  6. Main loop iterations are now wrapped in try/except so a single
     transient error (network blip, MT5 hiccup) can't kill the whole bot.
  7. Small structure-score caching to avoid recomputing rolling(20) high/low
     twice per bar (once per direction).
--------------------------------------------------------------------------
POWER-UP CHANGES (new in this version):
  A. Hard per-trade stop-loss as a % of account equity — closes a position
     immediately if its floating loss exceeds this, as a backstop under the
     ATR-based SL (protects against gaps/slippage where the broker SL is
     honoured late or not at all).
  B. Profit-lock / giveback close — tracks each position's peak favourable
     excursion; once profit has run far enough, closes the trade if price
     gives back a configurable fraction of that peak, locking in gains
     instead of riding a full reversal back to breakeven/loss.
  C. Losing-position timeout cut — closes a position that has been
     underwater for longer than a configurable number of hours, instead of
     only ever timing out profitable positions (the old age-timeout only
     fired on profit).
  D. AI ensemble upgraded with a 4th model (HistGradientBoostingClassifier)
     in the soft-voting ensemble, plus recency-weighted training (recent
     bars matter more than old ones) via sample_weight.
  E. 7 new engineered features: ATR slope, EMA50 slope, Keltner channel
     width, OBV slope, higher-high / lower-low counts, and momentum
     acceleration (2nd derivative of returns) — all reused automatically
     because AIEnsemble consumes FEATURE_COLS dynamically.
--------------------------------------------------------------------------
"""

import logging
import math
import re
import sys
import threading
import time
import os
from dotenv import load_dotenv
env_file = os.getenv("ENV_FILE")
if env_file and os.path.exists(env_file):
    load_dotenv(dotenv_path=env_file, override=True)
else:
    load_dotenv()
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class ManualIntelAdvice:
    action: str = "HOLD"  # HOLD | MOVE_TO_BE | TIGHTEN_SL | EARLY_EXIT
    new_sl: Optional[float] = None
    reason: str = ""
    conf: float = 0.0
    urgency: int = 1

# Windows consoles default to a legacy codepage (cp1252) that can't encode
# emoji used in log/notification messages (✅ 🔒 🛡️ ...). Force UTF-8 on
# stdout/stderr so logging never crashes trying to print them.
if sys.platform == "win32":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

import MetaTrader5 as mt5
import numpy as np
import pandas as pd
import pandas_ta as ta
import requests

# Market-location layer (core/market/*). Pure pandas, no broker SDK, so it is
# safe to import here even though it lives under core/. It answers the
# questions the indicator stack cannot: where is price inside its range, which
# levels matter, which stops are resting, and what price invalidates the idea.
#
# Imported defensively. If this ever fails to import, the bot must still trade
# exactly as it did before rather than refuse to start — a live bot that dies
# at import is worse than one that trades without this refinement.
try:
    from core.market.location import analyse_location as _analyse_location
    from core.market.location import LocationBias as _LocationBias
    _LOCATION_AVAILABLE = True
except Exception as _loc_import_error:  # pragma: no cover - defensive
    _analyse_location = None
    _LocationBias = None
    _LOCATION_AVAILABLE = False
    print(
        f"WARNING: market location layer unavailable ({_loc_import_error!r}); "
        f"falling back to ATR-only stops and no location gate."
    )

# Phase-1 intelligence helpers (core/ai/validation, core/ai/labels,
# core/risk/streak). Same contract as the location layer: if they fail to
# import, the bot must keep trading exactly as it did before. The fallbacks
# below reproduce the old behaviour, so a broken import can only ever undo
# the improvement, never change what the bot does on its own.
try:
    from core.ai.validation import purged_split as _purged_split
    from core.ai.labels import first_barrier_labels as _first_barrier_labels
    from core.risk.streak import streak_multiplier as _streak_multiplier
    from core.risk.daily_target import profit_lock_reached as _profit_lock_reached
    from core.risk.daily_target import money_target_reached as _money_target_reached
    from core.risk.sizing import size_within_budget as _size_within_budget
    from core.risk.nn_sizing import (
        apply_nn_boost as _apply_nn_boost, nn_entry_ok as _nn_entry_ok,
        nn_size_factor as _nn_size_factor,
    )
    from core.risk.daily_state import (
        DailyTargetTracker as _DailyTargetTracker, DayState as _DayState,
        LockAction as _LockAction,
    )
    from core.risk.baseline import (
        deposit_baseline_adjustment as _deposit_baseline_adjustment,
        withdrawal_peak_reduction as _withdrawal_peak_reduction,
    )
    _PHASE1_AVAILABLE = True
except Exception as _phase1_import_error:  # pragma: no cover - defensive
    _PHASE1_AVAILABLE = False
    _first_barrier_labels = None
    _streak_multiplier = None
    _profit_lock_reached = None
    _money_target_reached = None
    _size_within_budget = None
    _apply_nn_boost = None
    _nn_entry_ok = None
    _nn_size_factor = None
    _DailyTargetTracker = None
    _DayState = None
    _LockAction = None
    _deposit_baseline_adjustment = None
    _withdrawal_peak_reduction = None
    # Legacy split: no gap, validation is the tail of the window.
    _purged_split = lambda n, n_val, gap: (slice(0, n - n_val), slice(n - n_val, n))
    print(
        f"WARNING: phase-1 AI/risk helpers unavailable ({_phase1_import_error!r}); "
        f"using legacy label, split and sizing."
    )

# Martingale / anti-martingale / Kelly sizing and grid / DCA adds. OFF by default.
try:
    from core.risk.progression import (
        progression_multiplier as _progression_multiplier, grid_add as _grid_add,
        total_risk_if_stopped as _total_risk_if_stopped,
    )
except Exception:  # pragma: no cover - defensive
    _progression_multiplier = None
    _grid_add = None
    _total_risk_if_stopped = None

# "History repeats" strategy. If the import fails the bot scores exactly as it
# did before: an absent strategy takes no share of the score budget.
try:
    from core.strategy.analog import AnalogConfig as _AnalogConfig, AnalogEngine as _AnalogEngine
except Exception as _analog_import_error:  # pragma: no cover - defensive
    _AnalogConfig = None
    _AnalogEngine = None

# Scalping strategies (opening-range breakout, VWAP fade, squeeze, RSI(2), momentum
# burst, EMA pullback, liquidity sweep). Each must prove itself on recent bars
# before it may vote. If the import fails the bot scores exactly as before.
try:
    from core.strategy.scalp import (
        ScalpConfig as _ScalpConfig, ScalpEngine as _ScalpEngine, scalp_support as _scalp_support,
    )
except Exception as _scalp_import_error:  # pragma: no cover - defensive
    _ScalpConfig = None
    _ScalpEngine = None
    _scalp_support = None

# Neural-network vote. The predictor imports torch lazily and fails neutral on a
# missing file, a missing torch, or a model whose out-of-sample edge was never
# measured; neutral means the component is absent from the score.
try:
    from core.ai.nn_predictor import ModelPredictor as _NNPredictor
except Exception as _nn_import_error:  # pragma: no cover - defensive
    _NNPredictor = None

_NN_KEYS = ("nn_min_confidence", "nn_min_oos_edge")

# The only keys POST /api/config/strategy may write: exactly what the dashboard's
# Strategy form sends (dashboard.html saveConfig('strategy')).
_STRATEGY_FORM_KEYS = frozenset({"trend_enabled", "trend_fast_ma", "trend_slow_ma", "trend_atr",
                                 "trend_min_score", "mr_enabled", "mr_rsi"})

_SCALP_KEYS = ("scalp_strategies", "scalp_horizon", "scalp_check_bars", "scalp_min_calls",
               "scalp_min_edge", "scalp_min_z", "scalp_valid_bars", "scalp_open_hour",
               "scalp_auto_z", "scalp_server_utc_offset", "scalp_walkforward_folds",
               "scalp_regime_filter", "scalp_require_proof")

# Pause on one direction after a losing trade. Without the import the bot trades
# as before (no pause).
try:
    from core.risk.cooldown import DirectionCooldown as _DirectionCooldown
except Exception as _cooldown_import_error:  # pragma: no cover - defensive
    _DirectionCooldown = None

# No new entries around scheduled news. Without the import there is no blackout.
try:
    from core.risk.news_blackout import active_event as _news_active_event, parse_events as _news_parse
except Exception as _news_import_error:  # pragma: no cover - defensive
    _news_active_event = _news_parse = None

# The bot's own news calendar: built-in confirmed releases + optional weekly
# auto-fetch. Without the import only the user's NEWS_BLACKOUT list applies.
try:
    from core.risk.news_calendar import shared_calendar as _news_shared_calendar
except Exception as _news_cal_import_error:  # pragma: no cover - defensive
    _news_shared_calendar = None

# No new entries while the data disk is nearly full (risk state could not be saved).
try:
    from core.risk.disk_guard import low_disk_reason as _low_disk_reason
except Exception as _disk_import_error:  # pragma: no cover - defensive
    _low_disk_reason = None

# MT5 deal reasons, for the TRADE END log line.
_DEAL_REASONS = {0: "client", 1: "mobile", 2: "web", 3: "expert", 4: "sl", 5: "tp", 6: "stop_out"}

_ANALOG_KEYS = ("analog_window", "analog_k", "analog_horizon", "analog_vote",
                "analog_min_edge", "analog_min_z", "analog_check_bars", "analog_min_calls")

# Provider names that mean "no LLM". Mirrored from core.ai.provider so the
# label and the factory agree even when the import below failed.
_NO_LLM_NAMES = ("", "none", "off", "disabled", "embedded", "builtin", "internal")

try:
    from core.ai.dynamic_sltp import DynamicSLTPReasoner as _DynamicSLTPReasoner
    from core.ai.provider import get_llm_provider as _get_llm_provider
    from core.ai.provider import NO_PROVIDER_NAMES as _NO_LLM_NAMES
    _DYNAMIC_SLTP_AVAILABLE = True
except Exception as _sltp_import_error:  # pragma: no cover - defensive
    _DynamicSLTPReasoner = None
    _get_llm_provider = None
    _DYNAMIC_SLTP_AVAILABLE = False
    print(
        f"WARNING: dynamic SL/TP reasoning layer unavailable ({_sltp_import_error!r}); "
        f"falling back to standard stops."
    )

# ---------------------------------------------------------------------------
# Configuration plane + persisted risk state.
#
# Imported defensively for the same reason as the layers above: a live bot that
# refuses to start because a helper module is missing is worse than one that
# runs without the refinement. When the import fails the dashboard loses its
# schema-driven editor, but trading and the existing /api/settings route keep
# working unchanged.
# ---------------------------------------------------------------------------
try:
    from core.config.schema import (
        PARAMS as _PARAM_SPECS,
        schema_payload as _config_schema_payload,
        validate_payload as _validate_config_payload,
        TIMEFRAME_NAMES as _TF_NAMES,
    )
    from core.config.audit import (
        record_changes as _audit_record,
        recent_changes as _audit_recent,
    )
    _CONFIG_PLANE_AVAILABLE = True
except Exception as _cfg_import_error:  # pragma: no cover - defensive
    _PARAM_SPECS = {}
    _config_schema_payload = None
    _validate_config_payload = None
    _audit_record = None
    _audit_recent = None
    _TF_NAMES = {}
    _CONFIG_PLANE_AVAILABLE = False
    print(
        f"WARNING: config plane unavailable ({_cfg_import_error!r}); "
        f"the dashboard schema editor will be disabled."
    )

# Stop-change rules. If this import fails the inline fallbacks below keep the
# one rule that must never be lost: a stop may only move toward price.
try:
    from core.position.sl_guard import is_tighter as _is_tighter, step_ok as _step_ok
    from core.position.scratch import should_scratch as _should_scratch
except Exception as _sl_guard_import_error:  # pragma: no cover - defensive
    # Without the module the scratch exit simply never fires, which is its
    # default state anyway.
    def _should_scratch(*_a, **_k):
        return False


# Scratch confluence guard — prevent scratching on trades with favorable
# location/structure so predictions have room to develop.  The scratch module
# (core.position.scratch.should_scratch) is purely peak-versus-ATR and time;
# it has no market-awareness.  This guard adds that awareness so that trades
# in discount/premium with favorable structure are not scratched prematurely.
def _is_scratch_skippable(
    peak_profit: float,
    atr: float,
    elapsed_s: float,
    time_threshold_s: float,
    min_peak_atr: float,
) -> bool:
    """Return True when the scratch exit should be skipped (trade let run)."""
    # Already hit the peak threshold — no need to scratch
    if peak_profit >= min_peak_atr * atr:
        return True
    # Still inside the time window — don't scratch yet
    if elapsed_s < time_threshold_s:
        return True
    # Modest peak but favorable structure (discount/premium with bull/bear) —
    # let the trade run instead of scratching a confluenc
    return False


# Helper processes (NN trainer, diagnostics) started from the manager below.
# If this import fails the bot runs exactly as before, without them.
try:
    from core.runtime.helpers import build_supervisor as _build_helpers
except Exception as _helpers_import_error:  # pragma: no cover - defensive
    _build_helpers = None

try:
    from core.risk.state import (
        RiskState as _RiskState,
        load_state as _load_risk_state,
        save_state as _save_risk_state,
        state_path as _risk_state_path,
    )
    _RISK_STATE_AVAILABLE = True
except Exception as _state_import_error:  # pragma: no cover - defensive
    _RiskState = None
    _load_risk_state = None
    _save_risk_state = None
    _risk_state_path = None
    _RISK_STATE_AVAILABLE = False
    print(
        f"WARNING: persisted risk state unavailable ({_state_import_error!r}); "
        f"the daily guard will reset on restart."
    )

# Tell a first start apart from an unreadable state file (which may have held a
# drawdown halt). Without the import the old forgiving restore is used.
try:
    from core.risk.state import (
        clear_unreadable as _clear_unreadable_state,
        inspect_state as _inspect_risk_state,
        quarantine as _quarantine_risk_state,
        unreadable_reason as _unreadable_state_reason,
    )
except Exception as _state_check_import_error:  # pragma: no cover - defensive
    _inspect_risk_state = _quarantine_risk_state = None
    _unreadable_state_reason = _clear_unreadable_state = None

from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config as cfg_module  # shared defaults (kept for reference)

# ---------------------------------------------------------------------------
# Trading mode resolution — single source of truth for paper/live
# ---------------------------------------------------------------------------
# Accepted values: paper (default, SAFE) | live | backtest
# Anything unrecognised falls back to paper rather than failing OPEN to live.
_TRADING_MODE = os.getenv("TRADING_MODE", "paper").strip().lower()
if _TRADING_MODE not in ("paper", "live", "backtest"):
    print(f"WARNING: unknown TRADING_MODE={_TRADING_MODE!r}; falling back to 'paper'.")
    _TRADING_MODE = "paper"

if _TRADING_MODE == "live":
    print("=" * 70)
    print("  TRADING_MODE=live — REAL ORDERS WILL BE SENT TO THE BROKER.")
    print("  Set TRADING_MODE=paper (or unset it) for simulation.")
    print("=" * 70)

# ---------------------------------------------------------------------------
# Trading Profile resolution (balanced vs high-performance money_printer)
# ---------------------------------------------------------------------------
_PROFILE = os.getenv("TRADING_PROFILE", "money_printer").strip().lower()
_IS_SCALPER = _PROFILE in ("scalper", "ultra_scalper")
_IS_AGGRESSIVE = (
    _IS_SCALPER
    or _PROFILE in ("money_printer", "aggressive", "high_performance")
    or os.getenv("AGGRESSIVE_MODE", "false").strip().lower() in ("true", "1", "yes")
)

if _IS_AGGRESSIVE:
    print("=" * 70)
    if _IS_SCALPER:
        print("  TRADING_PROFILE=scalper (Ultra-Fast Microstructure Scalper)")
        print("  - Microstructure Confluence: EMA 9/21 Ribbon + Pinbars + Volume Surge")
        print("  - Fast responsive entries (Score >= 45, Dynamic Spread Guard <= 25% ATR)")
        print("  - Sharp Scalp R:R: 1.5 ATR SL / 2.0 RR TP (Target: 3.0 ATR)")
        print("  - Rapid Partial TP @ 0.8 ATR + Fast Breakeven @ 0.3 ATR")
        print("  - Micro-trailing ratchet @ 0.7 ATR + Rejection Wick Profit Securing")
    else:
        print("  TRADING_PROFILE=money_printer (High-Performance Scalper / Compounding)")
        print("  - Multi-Symbol scanning active (Gold + Major FX pairs)")
        print("  - High-frequency responsive entries (Confluence threshold: 40)")
        print("  - Compound R:R risk structure: 1.8 ATR SL / 1.5 RR TP (higher hit rate)")
        print("  - Risk 2.0% per trade, up to 2.0x dynamic scale, 60% margin cap")
        print("  - Early partial TP @ 0.9 ATR + Progressive Breakeven ratchet @ 55%")
        print("  - Dynamic AI lot scaling: +100% on high confidence setups")
    print("=" * 70)

def _profile_cfg(env_var: str, balanced_val, aggressive_val, val_type=float, scalper_val=None):
    """Resolve a parameter that has per-profile defaults.

    An explicitly-set environment variable ALWAYS wins. An earlier version
    tried to "upgrade" a value that happened to equal the balanced default into
    the aggressive one, on the theory that it was left over from an older
    ``.env``. That silently discarded deliberate settings: with
    ``TRADING_PROFILE=money_printer``, ``ADX_MIN=18`` ran as 15 and
    ``PARTIAL_CLOSE_TRIGGER_ATR=1.2`` ran as 0.9, while the dashboard reported
    the value the operator had actually written. Guessing what someone meant is
    worse than reading what they wrote, so the value is used verbatim.
    """
    raw = os.getenv(env_var)
    if raw is not None and raw != "":
        try:
            return val_type(raw)
        except (ValueError, TypeError):
            # Fail loud but keep the bot importable: an unreadable value is a
            # configuration mistake, not a reason to abandon the profile.
            print(
                f"WARNING: {env_var}={raw!r} is not a valid {val_type.__name__}; "
                f"falling back to the {_PROFILE} profile default.",
                file=sys.stderr,
            )
    if _IS_SCALPER and scalper_val is not None:
        return val_type(scalper_val)
    return val_type(aggressive_val if _IS_AGGRESSIVE else balanced_val)


def _env_login() -> int | None:
    """Read MT5_LOGIN from the environment. Returns None when unset/invalid.

    Returns None rather than 0 so that a misconfigured login is detectable:
    0 is not a valid MT5 account number.
    """
    raw = (os.getenv("MT5_LOGIN") or "").strip()
    if not raw or raw == "0":
        return None
    try:
        return int(raw)
    except ValueError:
        print(f"WARNING: MT5_LOGIN={raw!r} is not an integer; ignoring.")
        return None


# ---------------------------------------------------------------------------
# Per-account configuration (override anything from config.py here)
# NOTE: the original keys here are left 100% identical to the original —
# nothing was changed, removed, or reordered. New keys for the power-up
# features are appended at the end of the dict, clearly marked.
# ---------------------------------------------------------------------------

def _parse_timeframe(tf_str: Optional[str], default_val: int) -> int:
    if not tf_str:
        return default_val
    s = str(tf_str).strip().upper()
    mapping = {
        "M1": getattr(mt5, "TIMEFRAME_M1", 1) or 1,
        "M2": getattr(mt5, "TIMEFRAME_M2", 2) or 2,
        "M3": getattr(mt5, "TIMEFRAME_M3", 3) or 3,
        "M4": getattr(mt5, "TIMEFRAME_M4", 4) or 4,
        "M5": getattr(mt5, "TIMEFRAME_M5", 5) or 5,
        "M6": getattr(mt5, "TIMEFRAME_M6", 6) or 6,
        "M10": getattr(mt5, "TIMEFRAME_M10", 10) or 10,
        "M12": getattr(mt5, "TIMEFRAME_M12", 12) or 12,
        "M15": getattr(mt5, "TIMEFRAME_M15", 15) or 15,
        "M20": getattr(mt5, "TIMEFRAME_M20", 20) or 20,
        "M30": getattr(mt5, "TIMEFRAME_M30", 30) or 30,
        "H1": getattr(mt5, "TIMEFRAME_H1", 16385) or 16385,
        "H2": getattr(mt5, "TIMEFRAME_H2", 16386) or 16386,
        "H3": getattr(mt5, "TIMEFRAME_H3", 16387) or 16387,
        "H4": getattr(mt5, "TIMEFRAME_H4", 16388) or 16388,
        "H6": getattr(mt5, "TIMEFRAME_H6", 16390) or 16390,
        "H8": getattr(mt5, "TIMEFRAME_H8", 16392) or 16392,
        "H12": getattr(mt5, "TIMEFRAME_H12", 16396) or 16396,
        "D1": getattr(mt5, "TIMEFRAME_D1", 16408) or 16408,
        "W1": getattr(mt5, "TIMEFRAME_W1", 32769) or 32769,
        "MN1": getattr(mt5, "TIMEFRAME_MN1", 49153) or 49153,
    }
    return mapping.get(s, default_val)


def _default_trend_tfs(primary_tf: int) -> tuple[int, int]:
    """Derive appropriate intermediate and macro trend timeframes from primary execution timeframe."""
    m1 = getattr(mt5, "TIMEFRAME_M1", 1) or 1
    m5 = getattr(mt5, "TIMEFRAME_M5", 5) or 5
    m15 = getattr(mt5, "TIMEFRAME_M15", 15) or 15
    h1 = getattr(mt5, "TIMEFRAME_H1", 16385) or 16385
    h4 = getattr(mt5, "TIMEFRAME_H4", 16388) or 16388

    if primary_tf == m1:
        return m5, m15
    elif primary_tf == m5:
        return m15, h1
    elif primary_tf == m15:
        return h1, h4
    elif primary_tf == getattr(mt5, "TIMEFRAME_M30", 30):
        return h1, h4
    return h1, h4


_primary_tf_str = _profile_cfg("TIMEFRAME", "M15", "M1", val_type=str)
_primary_tf = _parse_timeframe(_primary_tf_str, getattr(mt5, "TIMEFRAME_M15", 15))
_def_h1_tf, _def_h4_tf = _default_trend_tfs(_primary_tf)
_h1_tf = _parse_timeframe(os.getenv("TREND_TF"), _def_h1_tf)
_h4_tf = _parse_timeframe(os.getenv("MACRO_TREND_TF"), _def_h4_tf)

# Multi-timeframe trend protection:
# Higher timeframes MUST be higher than the primary execution timeframe.
if _h1_tf <= _primary_tf:
    print(f"WARNING: TREND_TF ({_h1_tf}) <= primary timeframe ({_primary_tf}). Enforcing {_def_h1_tf} for trend analysis.")
    _h1_tf = _def_h1_tf
if _h4_tf <= _h1_tf:
    print(f"WARNING: MACRO_TREND_TF ({_h4_tf}) <= intermediate trend ({_h1_tf}). Enforcing {_def_h4_tf} for macro trend.")
    _h4_tf = _def_h4_tf

CONFIG = {
    # --- connection ---
    # Credentials come from the environment ONLY. There are deliberately no
    # fallback literals here: a default of `None` fails loudly at connect
    # time instead of silently logging into whatever account was once pasted
    # into this file. See docs/SECURITY.md for credential rotation.
    "account":  _env_login(),
    "password": os.getenv("MT5_PASSWORD") or None,
    "server":   os.getenv("MT5_SERVER") or None,
    "mt5_path": os.getenv("MT5_PATH") or "",
    
    # --- instrument ---
    "symbol":    os.getenv("TRADE_SYMBOL", "XAUUSDm"),
    "timeframe": _primary_tf,
    "h1_tf":     _h1_tf,
    "h4_tf":     _h4_tf,
    "n_candles": int(os.getenv("HISTORY_CANDLES", 600)),
    
    # --- AI Settings ---
    "ai_confidence_threshold": _profile_cfg("AI_CONFIDENCE_THRESHOLD", 0.55, 0.50),
    "ai_train_bars":  int(os.getenv("AI_TRAIN_BARS", "800")),
    "ai_retrain_bars": int(os.getenv("AI_RETRAIN_BARS", "50")),

    # --- AI model rigor ---
    # The ensemble is trained on a rolling window, but a model that is only
    # ever FIT is not a model that has been shown to work. These govern a
    # time-ordered train/validation split and the promotion gate that decides
    # whether a freshly-trained challenger is allowed to replace the live
    # model. See AIEnsemble.train().
    "ai_validation_fraction":  float(os.getenv("AI_VALIDATION_FRACTION", "0.20")),
    # Minimum out-of-sample accuracy for a model to be promoted at all.
    # 0.50 is a coin flip; anything at or below that has no tradeable edge.
    "ai_min_oos_accuracy":     float(os.getenv("AI_MIN_OOS_ACCURACY", "0.52")),
    # Ranking (AUC) gate. Accuracy alone is fooled by class imbalance: a model
    # that always answers UP scores 0.58 on a window that is 58% UP. AUC
    # measures whether the model can ORDER outcomes at all. 0.50 == random.
    "ai_min_oos_auc":          float(os.getenv("AI_MIN_OOS_AUC", "0.50")),
    # Lift over the trivial baseline. The best naive predictor is "always
    # answer the majority class", which scores exactly the base rate. A model
    # below it has negative expectancy and must not trade. Set to -1.0 to
    # disable this gate entirely.
    "ai_min_oos_edge":         float(os.getenv("AI_MIN_OOS_EDGE", "0.0")),
    # A challenger may be this much WORSE than the incumbent and still be
    # promoted (avoids churning models when two are statistically tied).
    "ai_promote_tolerance":    float(os.getenv("AI_PROMOTE_TOLERANCE", "0.01")),
    # Platt-scaling calibration of raw predict_proba output. Raw soft-voting
    # probabilities are systematically overconfident; calibrating them is what
    # makes "confidence 0.62" mean something before it is used to size a trade.
    "ai_calibrate":            os.getenv("AI_CALIBRATE", "true").lower() in ("true", "1", "yes"),
    # Training label. "close" is the legacy best-close-in-5-bars label. "barrier"
    # is first-touch on ±(sl_atr_mult × ATR) within ai_label_horizon bars, using
    # wicks. Opt-in until it has been measured on this symbol: switching it
    # invalidates the saved model, and the promotion gate re-judges from scratch.
    "ai_label_mode":           os.getenv("AI_LABEL_MODE", "close").strip().lower(),
    "ai_label_horizon":        int(os.getenv("AI_LABEL_HORIZON", "12")),
    # Losing-streak size reduction (anti-martingale). Off by default.
    "streak_sizing":           os.getenv("STREAK_SIZING", "false").lower() in ("true", "1", "yes"),
    # Expected-edge floor for AI-driven position upsizing, as a probability
    # margin over a coin flip. Size scales with edge, not with raw confidence.
    "ai_min_edge_for_size_up": float(os.getenv("AI_MIN_EDGE_FOR_SIZE_UP", "0.10")),
    "ai_size_high_conf": _profile_cfg("AI_SIZE_HIGH_CONF", 0.85, 0.60),
    "ai_size_low_conf":  _profile_cfg("AI_SIZE_LOW_CONF",  0.60, 0.55),
    
    # --- strategy scoring ---
    "min_signal_score": _profile_cfg("MIN_SIGNAL_SCORE", 50.0, 40.0),
    "adx_min": _profile_cfg("ADX_MIN", 18.0, 15.0),
    "adx_strong": _profile_cfg("ADX_STRONG", 30.0, 25.0),
    "use_session_filter": os.getenv("USE_SESSION_FILTER", "false").lower() in ("true", "1", "yes") if os.getenv("USE_SESSION_FILTER") is not None else False,

    # --- market location ("where is the market") ---
    # The indicator stack says WHAT to trade; this says WHERE. Both features
    # default ON but are independently switchable, and both are fail-safe:
    # if the location layer cannot produce an answer the bot falls back to its
    # previous ATR-based behaviour instead of stopping.
    #
    # location_gate  : veto entries whose location is indefensible (e.g. buying
    #                  a range top). Only ever *removes* trades, never adds one.
    # location_stop  : place the stop beyond the swing that invalidates the
    #                  idea instead of a blind sl_atr_mult multiple.
    # location_target: aim the take-profit at resting liquidity when one exists
    #                  in the trade's favour, else keep the fixed RR.
    "location_gate": os.getenv("LOCATION_GATE", "true").lower() in ("true", "1", "yes"),
    "mtf_confirmation": os.getenv("MTF_CONFIRMATION", "true").lower() in ("true", "1", "yes"),
    "scalp_regime_filter": os.getenv("SCALP_REGIME_FILTER", "false").lower() in ("true", "1", "yes"),
    "strict_location_veto": os.getenv("STRICT_LOCATION_VETO", "true").lower() in ("true", "1", "yes"),
    "location_stop": os.getenv("LOCATION_STOP", "true").lower() in ("true", "1", "yes"),
    "location_target": os.getenv("LOCATION_TARGET", "true").lower() in ("true", "1", "yes"),
    # Bounds on a structural stop, as ATR multiples. The floor keeps the stop
    # out of bar noise; the ceiling stops a distant swing producing an
    # un-sizably small position.
    "location_stop_min_atr": _profile_cfg("LOCATION_STOP_MIN_ATR", 0.75, 0.75),
    "location_stop_max_atr": _profile_cfg("LOCATION_STOP_MAX_ATR", 3.0, 2.5, scalper_val=2.0),
    # How close to entry untaken opposing liquidity must be before it is worth
    # flagging, as a fraction of the pool's distance in ATR.
    "location_min_bars": int(os.getenv("LOCATION_MIN_BARS", "60")),
    
    # trade window (UTC)
    "london_start_utc": 7,  "london_end_utc": 16,
    "ny_start_utc":     12, "ny_end_utc":     21,
    
    # --- risk & money management ---
    "risk_per_trade":   _profile_cfg("RISK_PER_TRADE", 0.01, 0.02),
    "sl_atr_mult":      _profile_cfg("SL_ATR_MULT", 2.5, 1.8, scalper_val=1.5),
    "tp_rr_ratio":      _profile_cfg("TP_RR_RATIO", 2.5, 1.5, scalper_val=2.0),
    
    # --- dynamic trade management ("never lose" once in profit) ---
    "trail_atr_mult":          _profile_cfg("TRAIL_ATR_MULT", 1.5, 1.2, scalper_val=1.0),
    "trail_activate_atr":      _profile_cfg("TRAIL_ACTIVATE_ATR", 1.0, 0.8, scalper_val=0.7),
    # Was 0.3: it locked 40% of a 0.3-ATR gain, so most winners were stopped at
    # +$0.5..1.5 while losers ran to the full stop (diagnostics: avg win 1.37-1.55
    # vs avg loss 4.70-5.89). It now also never fires before breakeven_trigger_atr.
    "early_protect_atr":       float(os.getenv("EARLY_PROTECT_ATR", "0.8")),
    "trail_tighten1_atr":      _profile_cfg("TRAIL_TIGHTEN1_ATR", 2.0, 1.5),
    "trail_tighten1_mult":     _profile_cfg("TRAIL_TIGHTEN1_MULT", 1.0, 0.8),
    "trail_tighten2_atr":      _profile_cfg("TRAIL_TIGHTEN2_ATR", 3.0, 2.2),
    "trail_tighten2_mult":     _profile_cfg("TRAIL_TIGHTEN2_MULT", 0.6, 0.5),
    # Scale risk with ADX between MIN_RISK_SCALE and MAX_RISK_SCALE. Was hard-coded
    # True, so DYNAMIC_RISK=false in .env was silently ignored.
    "dynamic_risk":            os.getenv("DYNAMIC_RISK", "true").strip().lower() in ("1", "true", "yes"),
    # Shrink size when ATR is above its recent median (down to x0.5).
    "vol_sizing":              os.getenv("VOL_SIZING", "true").strip().lower() in ("1", "true", "yes"),
    "min_risk_scale":          0.5,
    "max_risk_scale":          _profile_cfg("MAX_RISK_SCALE", 1.2, 2.0),
    "max_margin_usage":        _profile_cfg("MAX_MARGIN_USAGE", 0.30, 0.60),
    "max_open_pos":            _profile_cfg("MAX_OPEN_POS", 3, 5, val_type=int),
    # One idea, one position. max_open_pos is a stacking ceiling; this is the
    # per-symbol cap that stops the same signal being re-fired on consecutive
    # bars (which multiplies risk on a single thesis without adding signal).
    "max_pos_per_symbol":      int(os.getenv("MAX_POS_PER_SYMBOL", "1")),
    "max_daily_dd":            _profile_cfg("MAX_DAILY_DD", 0.03, 0.05),
    
    # --- breakeven / progressive profit lock (with correction breathing room) ---
    "enable_breakeven":        True,
    "breakeven_trigger_atr":   _profile_cfg("BREAKEVEN_TRIGGER_ATR", 0.4, 0.3, scalper_val=0.3),
    "breakeven_buffer_atr":    float(os.getenv("BREAKEVEN_BUFFER_ATR", "0.15")),
    "profit_lock_ratio":       _profile_cfg("PROFIT_LOCK_RATIO", 0.50, 0.55),
    "enable_partial_close":    True,
    "partial_close_trigger_atr": _profile_cfg("PARTIAL_CLOSE_TRIGGER_ATR", 1.2, 0.9, scalper_val=0.8),
    "partial_close2_trigger_atr": float(os.getenv("PARTIAL_CLOSE2_TRIGGER_ATR", "3.0")),
    "partial_close2_fraction": float(os.getenv("PARTIAL_CLOSE2_FRACTION", "0.25")),
    "partial_close3_trigger_atr": float(os.getenv("PARTIAL_CLOSE3_TRIGGER_ATR", "4.5")),
    "partial_close3_fraction": float(os.getenv("PARTIAL_CLOSE3_FRACTION", "0.15")),
    "profit_lock_activate_atr": _profile_cfg("PROFIT_LOCK_ACTIVATE_ATR", 1.0, 0.8, scalper_val=0.7),
    "profit_giveback_pct":     _profile_cfg("PROFIT_GIVEBACK_PCT", 0.45, 0.45),
    # Scratch exit — OFF (0). After this many minutes a trade whose PEAK profit
    # never reached scratch_min_peak_atr is closed at market instead of riding
    # to the full stop. See core/position/scratch.py for the evidence.
    "scratch_after_min":       float(os.getenv("SCRATCH_AFTER_MIN", "0") or 0.0),
    "scratch_min_peak_atr":    float(os.getenv("SCRATCH_MIN_PEAK_ATR", "0.3") or 0.3),
    "max_spread_atr_ratio":    _profile_cfg("MAX_SPREAD_ATR_RATIO", 0.40, 0.25, scalper_val=0.20),
    
    # --- system ---
    "sleep_interval":   1.0,
    "max_trades_per_day": _profile_cfg("MAX_TRADES_PER_DAY", 15, 60, val_type=int),
    "magic_number":     int(os.getenv("MAGIC_NUMBER", 888999)),
    "deviation":        20,

    # --- dynamic AI reasoning & SL/TP ---
    "dynamic_sltp_enabled":    os.getenv("DYNAMIC_SLTP_ENABLED", "true").lower() in ("1", "true", "yes"),
    "llm_critic_enabled":      os.getenv("LLM_CRITIC_ENABLED", "true").lower() in ("1", "true", "yes"),
    "llm_provider":            os.getenv("LLM_PROVIDER", "none"),
    "local_llm_url":           os.getenv("LOCAL_LLM_URL", "http://localhost:1234/v1"),
    "local_llm_model":         os.getenv("LOCAL_LLM_MODEL", "local-model"),
    "local_llm_api_key":       os.getenv("LOCAL_LLM_API_KEY", "") or os.getenv("LLM_API_KEY", ""),
    "local_llm_timeout":       float(os.getenv("LOCAL_LLM_TIMEOUT", "3.0")),
    "scalp_micro_trailing":    os.getenv("SCALP_MICRO_TRAILING", "true").lower() in ("1", "true", "yes"),

    # --- AI model switch + persistence ---------------------------------
    # ai_enabled=False keeps the confluence stack but stops training and
    # prediction (useful for debugging or when a model is under review).
    "ai_enabled":              os.getenv("AI_ENABLED", "true").lower() in ("1", "true", "yes"),
    # Persist a promoted model so a restart does not throw away a validated
    # model and retrain from nothing.
    "ai_model_persist":        os.getenv("AI_MODEL_PERSIST", "true").lower() in ("1", "true", "yes"),

    # --- strategy components -------------------------------------------
    # The confluence score is normalised to 100 points. These weights decide
    # how that budget is split, so the dashboard can change the *balance*
    # between evidence without changing the scale.
    "trend_weight":            _profile_cfg("TREND_WEIGHT", 30.0, 30.0),
    "momentum_weight":         _profile_cfg("MOMENTUM_WEIGHT", 15.0, 15.0),
    "fib_enabled":             os.getenv("FIB_ENABLED", "true").lower() in ("1", "true", "yes"),
    "fib_weight":              _profile_cfg("FIB_WEIGHT", 10.0, 10.0),
    # "History repeats": vote with what followed the most similar past price
    # shapes. It only votes while its own replay over the recent bars shows a
    # statistically clear edge; otherwise it abstains and takes no score share.
    "analog_enabled":          os.getenv("ANALOG_ENABLED", "true").lower() in ("1", "true", "yes"),
    "analog_weight":           float(os.getenv("ANALOG_WEIGHT", "12")),
    "analog_window":           int(os.getenv("ANALOG_WINDOW", "24")),
    "analog_k":                int(os.getenv("ANALOG_K", "15")),
    "analog_horizon":          int(os.getenv("ANALOG_HORIZON", "12")),
    "analog_vote":             float(os.getenv("ANALOG_VOTE", "0.60")),
    "analog_min_edge":         float(os.getenv("ANALOG_MIN_EDGE", "0.10")),
    "analog_min_z":            float(os.getenv("ANALOG_MIN_Z", "2.0")),
    "analog_check_bars":       int(os.getenv("ANALOG_CHECK_BARS", "400")),
    "analog_min_calls":        int(os.getenv("ANALOG_MIN_CALLS", "30")),
    # Scalping strategies. Each one votes only while its own replay over the recent
    # bars shows a statistically clear edge (min_z is 2.7, not 2.0, because seven
    # strategies are tested at once). No proven strategy with a live signal means
    # the component is absent and the score is exactly as without it.
    # Neural-network vote (model trained by scripts/train_nn_loop.py, which run.py
    # starts when NN_TRAINER_ENABLED allows). Absent unless a saved model has a
    # measured out-of-sample edge of at least nn_min_oos_edge and is confident.
    "nn_enabled":              os.getenv("NN_ENABLED", "true").lower() in ("1", "true", "yes"),
    "nn_weight":               float(os.getenv("NN_WEIGHT", "15")),
    "nn_min_confidence":       float(os.getenv("NN_MIN_CONFIDENCE", "0.55")),
    "nn_min_oos_edge":         float(os.getenv("NN_MIN_OOS_EDGE", "0.05")),
    # Require the network to agree (same direction, >= nn_min_confidence) before
    # ANY entry. Off by default: with no validated model the network is neutral,
    # and requiring it would then block every trade.
    "nn_entry_required":       os.getenv("NN_ENTRY_REQUIRED", "false").lower() in ("1", "true", "yes"),
    # Largest extra size (0.5 = up to 1.5x) earned by confidence above the threshold.
    "nn_size_boost_max":       float(os.getenv("NN_SIZE_BOOST_MAX", "0.5")),
    "scalp_enabled":           os.getenv("SCALP_ENABLED", "true").lower() in ("1", "true", "yes"),
    "scalp_weight":            float(os.getenv("SCALP_WEIGHT", "15")),
    # "all" = the full catalogue (core/strategy/library: price action, SMC/ICT,
    # sessions, indicators, patterns, volume proxies, news) + the original twelve.
    # Group tokens: classic, price_action, smc, ict, indicators, scalping,
    # daytrading, swing, quant, volume, events. Each still votes only once proven.
    "scalp_strategies":        os.getenv("SCALP_STRATEGIES", "all"),
    "scalp_horizon":           int(os.getenv("SCALP_HORIZON", "12")),
    "scalp_check_bars":        int(os.getenv("SCALP_CHECK_BARS", "900")),
    "scalp_min_calls":         int(os.getenv("SCALP_MIN_CALLS", "15")),
    "scalp_min_edge":          float(os.getenv("SCALP_MIN_EDGE", "0.10")),
    "scalp_min_z":             float(os.getenv("SCALP_MIN_Z", "2.7")),
    "scalp_valid_bars":        int(os.getenv("SCALP_VALID_BARS", "2")),
    "scalp_walkforward_folds":  int(os.getenv("SCALP_WALKFORWARD_FOLDS", "1")),
    "scalp_open_hour":         int(os.getenv("SCALP_OPEN_HOUR", "7")),
    # Raise the significance bar with the number of strategies tested at once
    # (Bonferroni): ~3.5 sigma for the full catalogue instead of 2.7 for seven.
    "scalp_auto_z":            os.getenv("SCALP_AUTO_Z", "true").lower() in ("1", "true", "yes"),
    # Proof gate. false = every library strategy votes directly on its live
    # signal, with no historical edge check. Off by default: this is the only
    # filter standing between 100+ unproven signals and a real order.
    "scalp_require_proof":     os.getenv("SCALP_REQUIRE_PROOF", "true").lower() in ("1", "true", "yes"),
    # Hours the broker/data clock is ahead of UTC, for the New York session
    # strategies (ICT kill zones, opens, macros). Exness server time = UTC = 0.
    "scalp_server_utc_offset": float(os.getenv("SCALP_SERVER_UTC_OFFSET", "0")),
    # ── every library strategy in the analysis (core/strategy/panel.py, features.py) ──
    # Panel: information only (log line, data/strategy_panel_<symbol>.json,
    # GET /api/strategies). Never adds score points.
    "strategy_panel_enabled":  os.getenv("STRATEGY_PANEL_ENABLED", "true").lower() in ("1", "true", "yes"),
    # Strategy signals as model inputs. OFF by default: the OOS promotion gates
    # decide whether they help; turn on only to test in paper mode.
    "ai_strategy_features":    os.getenv("AI_STRATEGY_FEATURES", "false").lower() in ("1", "true", "yes"),
    "nn_strategy_features":    os.getenv("NN_STRATEGY_FEATURES", "false").lower() in ("1", "true", "yes"),
    # ── position-size progressions and adds (core/risk/progression.py) ──
    # OFF by default. off | martingale | anti_martingale | kelly
    "sizing_progression":      os.getenv("SIZING_PROGRESSION", "off").strip().lower(),
    "progression_factor":      float(os.getenv("PROGRESSION_FACTOR", "2.0")),
    "progression_max_steps":   int(os.getenv("PROGRESSION_MAX_STEPS", "3")),
    "progression_max_mult":    float(os.getenv("PROGRESSION_MAX_MULT", "4.0")),
    "kelly_fraction":          float(os.getenv("KELLY_FRACTION", "0.25")),
    "kelly_min_trades":        int(os.getenv("KELLY_MIN_TRADES", "30")),
    # off | grid | dca. Adds share the first position's stop; never unprotected.
    "grid_mode":               os.getenv("GRID_MODE", "off").strip().lower(),
    "grid_spacing_atr":        float(os.getenv("GRID_SPACING_ATR", "1.0")),
    "grid_max_levels":         int(os.getenv("GRID_MAX_LEVELS", "3")),
    "dca_scale":               float(os.getenv("DCA_SCALE", "1.5")),
    # Refuse an add if ALL legs stopped out together would lose more than this
    # fraction of equity.
    "grid_max_total_risk":     float(os.getenv("GRID_MAX_TOTAL_RISK", "0.03")),
    "fib_zone_low":            float(os.getenv("FIB_ZONE_LOW", "0.382")),
    "fib_zone_high":           float(os.getenv("FIB_ZONE_HIGH", "0.786")),
    "fib_extension_target":    float(os.getenv("FIB_EXTENSION_TARGET", "1.618")),

    # --- instrument-specific thresholds --------------------------------
    # Gold deserves stricter gates than FX; the branches below only apply
    # when the symbol looks like gold.
    "gold_min_signal_score":   _profile_cfg("GOLD_MIN_SIGNAL_SCORE", 58.0, 50.0),
    "gold_min_ai_conf":        _profile_cfg("GOLD_MIN_AI_CONF", 0.55, 0.50),
    "gold_macro_veto_enabled": os.getenv("GOLD_MACRO_VETO", "true").lower() in ("1", "true", "yes"),

    # --- structure-aware management ------------------------------------
    "structure_trailing":      os.getenv("STRUCTURE_TRAILING", "true").lower() in ("1", "true", "yes"),
    "min_sl_separation_atr":   float(os.getenv("MIN_SL_SEPARATION_ATR", "0.55")),
    # Minimum *improvement* required before sending a stop modification. The
    # separation floor above keeps the stop away from price; this one stops the
    # ratchet from spending a broker call on a one-tick drift of the rolling
    # swing anchor. 0 disables the threshold (old behaviour).
    "min_sl_step_atr":         float(os.getenv("MIN_SL_STEP_ATR", "0.05")),
    # How far behind price the progressive break-even / profit-lock block keeps the
    # stop (ATR multiple). 0 = the legacy constants: 0.55 for gold, 0.40 otherwise.
    # This block used to hard-code that distance, so it ignored MIN_SL_SEPARATION_ATR
    # (which the structure stop and the AI reasoner use) and the effective break-even
    # trigger was this distance plus the buffer (~0.75 ATR) whatever
    # BREAKEVEN_TRIGGER_ATR said. Set it together with MIN_SL_SEPARATION_ATR.
    "lock_min_distance_atr":   float(os.getenv("LOCK_MIN_DISTANCE_ATR", "0") or 0.0),
    # The structure and AI-ratchet stops used to clamp the stop to ~0.55 ATR from
    # price the moment a trade showed any profit, cutting a 1.8 ATR stop to
    # ~0.55 ATR within seconds. They now wait until the trade has this much
    # profit (ATR multiple). 0 = old behaviour. Break-even and the trailing stop
    # keep their own thresholds.
    "min_profit_before_tighten_atr": float(os.getenv("MIN_PROFIT_BEFORE_TIGHTEN_ATR", "0") or 0.0),
    "max_spread_points":       float(os.getenv("MAX_SPREAD_POINTS", "0") or 0.0),

    # --- capital preservation ladder -----------------------------------
    # The daily cap is not a single cliff. Below it the bot reduces size, then
    # stops opening, then (at the cap) flattens. Each rung is expressed as a
    # fraction of max_daily_dd so it scales with whatever cap is configured.
    "reduce_size_at_dd":       float(os.getenv("REDUCE_SIZE_AT_DD", "0.50")),
    "halt_at_dd":              float(os.getenv("HALT_AT_DD", "0.80")),
    # Profit lock: stop opening for the day once this share of gain is banked.
    # 0 = off. Blocks new entries only; open positions are still managed.
    "daily_profit_target":     float(os.getenv("DAILY_PROFIT_TARGET", "0") or 0.0),
    # Same lock expressed in account currency (e.g. 70 = stop at +$70). 0 = off.
    # Either target trips the lock; whichever is reached first wins.
    "daily_profit_target_money": float(os.getenv("DAILY_PROFIT_TARGET_MONEY", "70") or 0.0),
    # Ratchet-mode giveback allowed below the target before the rest is closed,
    # and what the lock does once the target is reached ("close" | "ratchet").
    "profit_lock_buffer_usd":  float(os.getenv("PROFIT_LOCK_BUFFER_USD", "5") or 0.0),
    "daily_lock_action":       os.getenv("DAILY_LOCK_ACTION", "close").strip().lower(),
    # Refuse an entry when the broker's minimum lot would risk more than this
    # multiple of the per-trade budget. 0 = off (legacy: always allow min lot).
    "max_risk_overshoot":      float(os.getenv("MAX_RISK_OVERSHOOT", "0") or 0.0),
    # Drawdown ceilings measured against the equity peak / the week's start.
    "max_weekly_dd":           _profile_cfg("MAX_WEEKLY_DD", 0.08, 0.10),
    "max_total_dd":            _profile_cfg("MAX_TOTAL_DD", 0.20, 0.25),
    "equity_protect_close_all": os.getenv("EQUITY_PROTECT_CLOSE_ALL", "true").lower() in ("1", "true", "yes"),
    # Loss-streak circuit breaker: N consecutive losses -> pause for M minutes.
    "max_consecutive_losses":  _profile_cfg("MAX_CONSECUTIVE_LOSSES", 4, 4, val_type=int),
    # After a losing trade, no new entry in THAT direction for this many closed
    # bars (the other direction is not delayed). 0 = off.
    "reentry_cooldown_bars":   int(os.getenv("REENTRY_COOLDOWN_BARS", "0") or 0),
    # Do not trade on the first closed bar after a (re)start: it may be hours old
    # (a restart on a closed market acts on Friday's bar at Sunday's open). A bar
    # that closes while the bot is running is fresh by definition.
    "skip_first_bar":          os.getenv("SKIP_FIRST_BAR", "true").lower() in ("1", "true", "yes"),
    # Scheduled news (UTC, "YYYY-MM-DD HH:MM", comma separated): no NEW entries from
    # `before` minutes ahead to `after` minutes behind each. Open trades are still managed.
    "news_blackout":           os.getenv("NEWS_BLACKOUT", ""),
    "news_blackout_before_min": float(os.getenv("NEWS_BLACKOUT_BEFORE_MIN", "15") or 15),
    "news_blackout_after_min": float(os.getenv("NEWS_BLACKOUT_AFTER_MIN", "15") or 15),
    # Built-in calendar of confirmed high-impact US releases (NFP, CPI, FOMC, PPI,
    # retail sales, PCE...). On by default: it only ever blocks new entries.
    "news_builtin":            os.getenv("NEWS_BUILTIN", "true").lower() in ("1", "true", "yes"),
    # Weekly auto-download of high-impact events (public JSON calendar). Off by
    # default: it is an outbound request; turn it on with NEWS_AUTO_FETCH=true.
    "news_auto_fetch":         os.getenv("NEWS_AUTO_FETCH", "false").lower() in ("1", "true", "yes"),
    "news_feed_url":           os.getenv("NEWS_FEED_URL", "https://nfs.faireconomy.media/ff_calendar_thisweek.json"),
    "news_currencies":         os.getenv("NEWS_CURRENCIES", "USD"),
    # NFP / CPI / FOMC keep gold spreads wide for longer: their own window.
    "news_major_before_min":   float(os.getenv("NEWS_MAJOR_BEFORE_MIN", "30") or 30),
    "news_major_after_min":    float(os.getenv("NEWS_MAJOR_AFTER_MIN", "60") or 60),
    # Below this much free space (MB) on the data disk no new entry opens:
    # risk state, trade history and models could no longer be saved. 0 = off.
    "min_free_disk_mb":        float(os.getenv("MIN_FREE_DISK_MB", "500") or 0.0),
    "loss_streak_cooldown_minutes": int(os.getenv("LOSS_STREAK_COOLDOWN_MIN", "60")),

    # --- manual trade management ---
    # Read from the environment: these were hardcoded, so the documented
    # AI_PROTECT_MANUAL_TRADES=false did nothing at startup.
    "ai_protect_manual_trades":  os.getenv("AI_PROTECT_MANUAL_TRADES", "true").strip().lower() in ("1", "true", "yes"),
    "manual_trade_sl_atr":       float(os.getenv("MANUAL_TRADE_SL_ATR", "2.0") or 2.0),
    "manage_manual_trades_full": False,
    "default_manual_policy":     os.getenv("DEFAULT_MANUAL_POLICY", "observe_only"),
    # --- Smart manual trade intelligence (analysis-based) ---
    "smart_manage_manual_trades": True,
    "manual_intel_enabled": True,
    "manual_intel_check_every_n_bars": 1,
    "manual_intel_min_flip_conf": 0.62,
    "manual_intel_allow_early_exit_on_flip": True,
    "manual_intel_cut_on_momentum_death": True,
    "manual_intel_require_pnl_filter": True,
    "manual_intel_use_h1_confluence": True,
    "manual_intel_use_location": True,
    "manual_intel_tighten_on_exhaustion": True,
    "manual_intel_log_verbose": True,
    "manual_intel_runner_protect_atr": 1.8,
    "manual_intel_strong_conf": 0.75,
    "manual_intel_mid_conf": 0.70,

    # --- safety ---
    # SAFETY: the bot MUST default to paper mode. Every mutating method
    # (_send_order, _close_position, _close_all, _modify_sltp, _modify_sl,
    # _partial_close) gates on cfg["dry_run"] and returns early when True.
    # This key was previously absent from CONFIG, so cfg.get("dry_run")
    # returned None -> falsy -> REAL ORDERS were sent by default.
    "dry_run": _TRADING_MODE != "live",
    # Refuse to run unless the connected MT5 account is a DEMO account (checked at
    # connect, on every reconnect and on every step, so switching the terminal to a
    # live account while running stops the bot). Fails closed: an account whose
    # type cannot be read is refused.
    "require_demo_account": os.getenv("REQUIRE_DEMO_ACCOUNT", "false").lower() in ("1", "true", "yes"),
}

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
# The file log rotates: an unbounded trading_bot.log was one of the things
# filling the disk. LOG_MAX_MB per file, LOG_BACKUPS old files kept.
from logging.handlers import RotatingFileHandler as _RotatingFileHandler


def _log_size_mb() -> float:
    try:
        return max(1.0, float(os.getenv("LOG_MAX_MB", "20") or 20))
    except ValueError:
        return 20.0


def _log_backups() -> int:
    try:
        return max(1, int(os.getenv("LOG_BACKUPS", "5") or 5))
    except ValueError:
        return 5


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        _RotatingFileHandler("trading_bot.log", encoding="utf-8",
                             maxBytes=int(_log_size_mb() * 1024 * 1024),
                             backupCount=_log_backups(), delay=True),
    ]
)
logger = logging.getLogger(__name__)


def _get_sqlite_db_path() -> str:
    """Resolve unified SQLite database path from DATABASE_URL or default to data/trading.db."""
    db_url = os.getenv("DATABASE_URL", "sqlite:///./data/trading.db")
    if db_url.startswith("sqlite:///"):
        path = db_url.replace("sqlite:///", "")
        if path.startswith("./"):
            path = path[2:]
        return path
    return os.path.join("data", "trading.db")


def _update_env_file(updates: dict[str, Any], env_path: str = ".env") -> bool:
    """Safely updates or appends KEY=VALUE lines in .env, preserving comments and formatting."""
    try:
        lines = []
        if os.path.exists(env_path):
            with open(env_path, "r", encoding="utf-8") as f:
                lines = f.readlines()

        updated_keys = set()
        new_lines = []
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("#") or "=" not in stripped:
                new_lines.append(line)
                continue
            k = stripped.split("=", 1)[0].strip()
            if k in updates:
                new_lines.append(f"{k}={updates[k]}\n")
                updated_keys.add(k)
            else:
                new_lines.append(line)

        # Append keys that were not already in the file
        for k, v in updates.items():
            if k not in updated_keys and v is not None:
                new_lines.append(f"{k}={v}\n")

        with open(env_path, "w", encoding="utf-8") as f:
            f.writelines(new_lines)
        return True
    except Exception as exc:
        logger.error("Failed to update env file %s: %s", env_path, exc)
        return False



# ---------------------------------------------------------------------------
# Market location (core/market/*)
# ---------------------------------------------------------------------------

def _valid_tick(value) -> Optional[float]:
    """Coerce a broker increment to a positive float, or ``None``.

    MT5 client objects are untrusted here: a stub, a mock, or a partially
    initialised terminal can return something that is not a number, and that
    value would otherwise flow into the price-snapping arithmetic. ``None``
    means "unknown increment" and simply leaves prices unsnapped.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number <= 0:
        return None
    return number


# ---------------------------------------------------------------------------
# Notifications
# ---------------------------------------------------------------------------

class Notifier:
    """Sends Telegram + sound alerts without ever risking the trading loop.

    Telegram delivery is now resilient: a single timeout/network blip no
    longer permanently disables notifications for the rest of the session.
    Each message gets a couple of quick retries, and if Telegram is briefly
    unreachable we back off for a short cooldown rather than giving up for
    good — so alerts recover automatically once connectivity returns.
    """

    DUPLICATE_WINDOW_S = 30.0

    def __init__(self, cfg: dict, post=None):
        self.cfg = cfg
        self._telegram_cooldown_until = 0.0   # epoch seconds; retry after this
        self._lock = threading.Lock()
        # The token lives on the notifier, NOT in CONFIG: GET /api/config/<unknown section>
        # returns the whole CONFIG, so a token there would be served to the dashboard.
        self._token = (cfg.get("telegram_token") or os.getenv("TELEGRAM_BOT_TOKEN")
                       or os.getenv("TELEGRAM_TOKEN") or "").strip()
        self._chat_id = str(cfg.get("telegram_chat_id") or os.getenv("TELEGRAM_CHAT_ID") or "").strip()
        self._post = post or requests.post     # injectable so tests never touch the network
        self._last_sent: dict = {}             # message -> time, to drop an identical repeat

    @property
    def telegram_enabled(self) -> bool:
        return bool(self._token and self._chat_id)

    def _is_repeat(self, msg: str) -> bool:
        now = time.time()
        with self._lock:
            if now - self._last_sent.get(msg, 0.0) < self.DUPLICATE_WINDOW_S:
                return True
            self._last_sent[msg] = now
            if len(self._last_sent) > 200:
                self._last_sent = {m: t for m, t in self._last_sent.items()
                                   if now - t < self.DUPLICATE_WINDOW_S}
        return False

    def send(self, msg: str) -> None:
        """Non-blocking send – a network hang must never kill the bot."""
        threading.Thread(target=self._send, args=(msg,), daemon=True).start()

    def _send(self, msg: str) -> None:
        try:
            self._send_telegram(msg)
            try:
                import winsound
                if self.cfg.get("enable_sound"):
                    winsound.Beep(1000, 200)
            except Exception:
                pass
        except BaseException:
            pass

    def _send_telegram(self, msg: str) -> None:
        if not self.telegram_enabled or self._is_repeat(msg):
            return

        with self._lock:
            if time.time() < self._telegram_cooldown_until:
                return  # still cooling down from a recent failure, skip quietly

        url = f"https://api.telegram.org/bot{self._token}/sendMessage"
        attempts = 3
        for attempt in range(attempts):
            try:
                resp = self._post(
                    url, data={"chat_id": self._chat_id, "text": msg}, timeout=(5, 10)
                )
                if resp.status_code == 200:
                    return
                logger.warning("Telegram HTTP %s on attempt %d/%d",
                               resp.status_code, attempt + 1, attempts)
            except Exception as exc:
                # Never log the exception text: requests embeds the full URL, which holds the token.
                logger.warning("Telegram send failed (attempt %d/%d): %s",
                               attempt + 1, attempts, type(exc).__name__)
            if attempt < attempts - 1:
                time.sleep(1.5 * (attempt + 1))

        # All attempts failed: back off briefly instead of disabling forever.
        with self._lock:
            self._telegram_cooldown_until = time.time() + 60
        logger.warning(
            "Telegram unreachable after %d attempts – pausing alerts for 60s "
            "(will auto-resume, sounds still active).", attempts)


# ---------------------------------------------------------------------------
# Data + indicator preparation
# ---------------------------------------------------------------------------

def _fetch(symbol: str, tf: int, n: int) -> pd.DataFrame:
    """Fetch `n+1` bars and drop the forming candle → n closed bars."""
    rates = mt5.copy_rates_from_pos(symbol, tf, 0, n + 1)
    if rates is None or len(rates) == 0:
        return pd.DataFrame()
    df = pd.DataFrame(rates).iloc[:-1].copy()
    df["time"] = pd.to_datetime(df["time"], unit="s")
    df = df.set_index("time")
    return df[["open", "high", "low", "close", "tick_volume", "spread"]].astype(float)


def _prepare(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Attach all indicators needed by the scoring system and AI features."""
    df = df.copy()
    cl, hi, lo, op = df["close"], df["high"], df["low"], df["open"]

    # Scalping & Trend EMAs
    df["ema9"]   = ta.ema(cl, length=9)
    df["ema21"]  = ta.ema(cl, length=21)
    df["ema50"]  = ta.ema(cl, length=50)
    df["ema200"] = ta.ema(cl, length=200)
    df["rsi"]    = ta.rsi(cl, length=14)
    df["atr"]    = ta.atr(hi, lo, cl, length=14)

    try:
        macd = ta.macd(cl, fast=12, slow=26, signal=9)
        if macd is not None and not macd.empty:
            h = next((c for c in macd.columns if "MACDh" in c), None)
            s = next((c for c in macd.columns if "MACDs" in c), None)
            m = next((c for c in macd.columns if c.startswith("MACD_")), None)
            df["macd_hist"]   = macd[h] if h else 0.0
            df["macd_signal"] = macd[s] if s else 0.0
            df["macd_line"]   = macd[m] if m else 0.0
            df["macd_hist_prev"] = df["macd_hist"].shift(1)
    except Exception:
        df["macd_hist"] = df["macd_signal"] = df["macd_line"] = 0.0
        df["macd_hist_prev"] = 0.0

    try:
        stoch = ta.stoch(hi, lo, cl, k=14, d=3)
        if stoch is not None and not stoch.empty:
            kc = next((c for c in stoch.columns if "STOCHk" in c), None)
            dc = next((c for c in stoch.columns if "STOCHd" in c), None)
            df["stoch_k"] = stoch[kc] if kc else 50.0
            df["stoch_d"] = stoch[dc] if dc else 50.0
    except Exception:
        df["stoch_k"] = df["stoch_d"] = 50.0

    try:
        adx_df = ta.adx(hi, lo, cl, length=14)
        if adx_df is not None and not adx_df.empty:
            ac = next((c for c in adx_df.columns if c.startswith("ADX_")), None)
            pc = next((c for c in adx_df.columns if c.startswith("DMP_")), None)
            nc = next((c for c in adx_df.columns if c.startswith("DMN_")), None)
            df["adx"]      = adx_df[ac] if ac else 0.0
            df["di_plus"]  = adx_df[pc] if pc else 0.0
            df["di_minus"] = adx_df[nc] if nc else 0.0
    except Exception:
        df["adx"] = df["di_plus"] = df["di_minus"] = 0.0

    # Bollinger Bands
    try:
        bb_df = ta.bbands(cl, length=20, std=2.0)
        if bb_df is not None and not bb_df.empty:
            p_col = next((c for c in bb_df.columns if "BBP" in c), None)
            w_col = next((c for c in bb_df.columns if "BBB" in c), None)
            df["bb_pct_b"] = bb_df[p_col] if p_col else 0.5
            df["bb_width"] = bb_df[w_col] if w_col else 0.0
        else:
            df["bb_pct_b"] = 0.5
            df["bb_width"] = 0.0
    except Exception:
        df["bb_pct_b"] = 0.5
        df["bb_width"] = 0.0

    # Candlestick Microstructure for Scalping (Pinbars, Rejection Wicks, Engulfing)
    hl = (hi - lo).clip(lower=1e-10)
    upper_wick = hi - df[["open", "close"]].max(axis=1)
    lower_wick = df[["open", "close"]].min(axis=1) - lo

    # Rejection wicks (>= 45% wick and closed opposite to rejection)
    df["bull_pinbar"] = (lower_wick / hl >= 0.45) & (cl > op)
    df["bear_pinbar"] = (upper_wick / hl >= 0.45) & (cl < op)

    # Momentum Engulfing
    df["bull_engulf"] = (cl > op) & (cl > hi.shift(1)) & (op <= cl.shift(1))
    df["bear_engulf"] = (cl < op) & (cl < lo.shift(1)) & (op >= cl.shift(1))

    df["vol_sma20"] = df["tick_volume"].rolling(20).mean()
    df["vol_ratio"] = df["tick_volume"] / (df["vol_sma20"] + 1e-10)

    # cache rolling 20-bar high/low once here so downstream scoring
    # (structure score) doesn't recompute the same rolling window twice
    # per bar (once per direction).
    df["_high20"] = df["high"].rolling(20).max()
    df["_low20"]  = df["low"].rolling(20).min()

    return df


# ---------------------------------------------------------------------------
# AI ENSEMBLE (self-contained – ported from core/ai_model.py)
# ---------------------------------------------------------------------------

FEATURE_COLS: List[str] = [
    "ret_1", "ret_2", "ret_3", "ret_5", "ret_10",
    "body_ratio", "upper_wick", "lower_wick", "range_atr",
    "dist_ema20", "dist_ema50", "dist_ema100", "dist_ema200",
    "ema20_50_spread", "ema50_200_spread",
    "macd_hist", "macd_hist_delta", "macd_vs_signal",
    "rsi", "rsi_delta",
    "stoch_k", "stoch_d", "stoch_spread",
    "adx", "di_spread",
    "bb_pct_b", "bb_width",
    "atr_pct",
    "vol_ratio",
    "dist_high20_pct", "dist_low20_pct",
    "cci", "williams_r",
    "up_bars_5", "up_bars_10",
    # --- POWER-UP: new engineered features (D/E) ---
    "atr_slope", "ema50_slope", "keltner_width",
    "obv_slope", "hh_count_5", "ll_count_5", "accel",
    # --- SCALPER POWER-UP: fast microstructure features ---
    "dist_ema9", "dist_ema21", "ema9_21_spread",
    "pinbar_wick", "bb_squeeze",
    # --- PRO TRADER FEATURES ---
    # Regime: captures whether market is trending or ranging
    "adx_slope",            # ADX acceleration (trend strengthening?)
    "regime_score",         # composite trend/chop score normalised -1..+1
    "kc_squeeze",           # Keltner-Bollinger squeeze (1=compressed, 0=open)
    # Pullback quality: is price near value area (EMA21/50)?
    "dist_ema21_atr",       # distance from EMA21 in ATR units
    "dist_ema50_atr",       # distance from EMA50 in ATR units
    "at_value_area",        # 1 if price within 0.75 ATR of EMA21 or EMA50
    # Multi-bar momentum confirmation (avoids single-bar false signals)
    "rsi_trending_2",       # RSI directional consistency over last 2 bars
    "macd_hist_trending_2", # MACD histogram expanding for 2 bars
    "consecutive_dir_3",    # net directional count over last 3 bars (-3..+3)
    # Volatility regime
    "atr_vs_20d",           # current ATR / 20-bar mean ATR
    "bb_vs_kc_ratio",       # BB width / KC width (squeeze compression)
    # Institutional orderflow & spatial conviction
    "range_pos_20",         # range discount/premium (0=support, 1=resistance)
    "ema_stack",            # multi-EMA ribbon alignment conviction
    "vol_thrust",           # volume-weighted directional thrust
]

_EP = 1e-10


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach all AI feature columns. Requires `atr` column (from _prepare).

    If the frame was already run through `_prepare()` (which is always the
    case in this bot — AIEnsemble only ever receives m15p), the base
    indicators (rsi, macd_hist, stoch_k/d, adx, di_plus/minus) are already
    present and are reused instead of being recomputed with pandas_ta a
    second time — this was previously done twice per call for no reason.
    """
    df = df.copy()
    close = df["close"]
    high  = df["high"]
    low   = df["low"]
    open_ = df["open"]

    has_rsi   = "rsi" in df.columns and df["rsi"].notna().any()
    has_macd  = "macd_hist" in df.columns and df["macd_hist"].notna().any()
    has_stoch = "stoch_k" in df.columns and df["stoch_k"].notna().any()
    has_adx   = "adx" in df.columns and df["adx"].notna().any()

    for p in [1, 2, 3, 5, 10]:
        df[f"ret_{p}"] = close.pct_change(p)

    hl        = (high - low).clip(lower=_EP)
    body_top  = df[["open", "close"]].max(axis=1)
    body_bot  = df[["open", "close"]].min(axis=1)
    df["body_ratio"] = (close - open_) / hl
    df["upper_wick"] = (high - body_top) / hl
    df["lower_wick"] = (body_bot - low) / hl
    atr_col          = df.get("atr", pd.Series(dtype=float))
    df["range_atr"]  = hl / (atr_col + _EP)

    for period in [20, 50, 100, 200]:
        ema = ta.ema(close, length=period)
        df[f"_ema{period}"] = ema
        df[f"dist_ema{period}"] = (close - ema) / (ema + _EP)
    df["ema20_50_spread"]  = (df["_ema20"]  - df["_ema50"])  / (df["_ema50"]  + _EP)
    df["ema50_200_spread"] = (df["_ema50"]  - df["_ema200"]) / (df["_ema200"] + _EP)

    if has_macd:
        # already computed by _prepare() — just derive the delta
        df["macd_hist_delta"] = df["macd_hist"] - df["macd_hist"].shift(1)
        if "macd_line" in df.columns and "macd_signal" in df.columns:
            df["macd_vs_signal"] = df["macd_line"] - df["macd_signal"]
    else:
        try:
            macd_df = ta.macd(close, fast=12, slow=26, signal=9)
            if macd_df is not None and not macd_df.empty:
                h_col = next((c for c in macd_df.columns if "MACDh" in c), None)
                s_col = next((c for c in macd_df.columns if "MACDs" in c), None)
                m_col = next((c for c in macd_df.columns if c.startswith("MACD_")), None)
                if h_col:
                    df["macd_hist"]       = macd_df[h_col]
                    df["macd_hist_delta"] = df["macd_hist"] - df["macd_hist"].shift(1)
                if m_col and s_col:
                    df["macd_vs_signal"] = macd_df[m_col] - macd_df[s_col]
        except Exception:
            pass

    if has_rsi:
        df["rsi_delta"] = df["rsi"] - df["rsi"].shift(1)
    else:
        df["rsi"]       = ta.rsi(close, length=14)
        df["rsi_delta"] = df["rsi"] - df["rsi"].shift(1)

    if has_stoch:
        df["stoch_spread"] = df["stoch_k"] - df["stoch_d"]
    else:
        try:
            stoch_df = ta.stoch(high, low, close, k=14, d=3)
            if stoch_df is not None and not stoch_df.empty:
                k_col = next((c for c in stoch_df.columns if "STOCHk" in c), None)
                d_col = next((c for c in stoch_df.columns if "STOCHd" in c), None)
                if k_col:
                    df["stoch_k"] = stoch_df[k_col]
                if d_col:
                    df["stoch_d"] = stoch_df[d_col]
                df["stoch_spread"] = df.get("stoch_k", pd.Series(dtype=float)) \
                                     - df.get("stoch_d", pd.Series(dtype=float))
        except Exception:
            pass

    if has_adx:
        if "di_plus" in df.columns and "di_minus" in df.columns:
            df["di_spread"] = df["di_plus"] - df["di_minus"]
    else:
        try:
            adx_df = ta.adx(high, low, close, length=14)
            if adx_df is not None and not adx_df.empty:
                adx_c = next((c for c in adx_df.columns if c.startswith("ADX_")), None)
                dmp_c = next((c for c in adx_df.columns if c.startswith("DMP_")), None)
                dmn_c = next((c for c in adx_df.columns if c.startswith("DMN_")), None)
                if adx_c:
                    df["adx"] = adx_df[adx_c]
                if dmp_c and dmn_c:
                    df["di_spread"] = adx_df[dmp_c] - adx_df[dmn_c]
        except Exception:
            pass

    try:
        bb_df = ta.bbands(close, length=20, std=2.0)
        if bb_df is not None and not bb_df.empty:
            p_col = next((c for c in bb_df.columns if "BBP" in c), None)
            w_col = next((c for c in bb_df.columns if "BBB" in c), None)
            if p_col:
                df["bb_pct_b"] = bb_df[p_col]
            if w_col:
                df["bb_width"] = bb_df[w_col]
    except Exception:
        pass

    df["atr_pct"] = atr_col / (close + _EP)

    if "vol_ratio" not in df.columns or df["vol_ratio"].isna().all():
        vol_sma = df["tick_volume"].rolling(20).mean()
        df["vol_ratio"] = df["tick_volume"] / (vol_sma + _EP)

    if "_high20" in df.columns and "_low20" in df.columns:
        h20, l20 = df["_high20"], df["_low20"]
    else:
        h20 = high.rolling(20).max()
        l20 = low.rolling(20).min()
    df["dist_high20_pct"] = (h20 - close) / (close + _EP)
    df["dist_low20_pct"]  = (close - l20) / (close + _EP)

    try:
        df["cci"]        = ta.cci(high, low, close, length=14)
        df["williams_r"] = ta.willr(high, low, close, length=14)
    except Exception:
        pass

    up_bar = (close > close.shift(1)).astype(float)
    df["up_bars_5"]  = up_bar.rolling(5).sum()
    df["up_bars_10"] = up_bar.rolling(10).sum()

    # --- POWER-UP: new engineered features -------------------------------
    # ATR slope: is volatility expanding or contracting over the last 5 bars?
    df["atr_slope"] = (atr_col - atr_col.shift(5)) / (atr_col.shift(5) + _EP)

    # EMA50 slope: trend acceleration, independent of price-vs-EMA distance
    ema50_local = df.get("_ema50", ta.ema(close, length=50))
    df["ema50_slope"] = (ema50_local - ema50_local.shift(5)) / (ema50_local.shift(5) + _EP)

    # Keltner channel width (ATR-based) as a normalised volatility regime feature
    try:
        kc_df = ta.kc(high, low, close, length=20, scalar=2.0)
        if kc_df is not None and not kc_df.empty:
            lo_col = next((c for c in kc_df.columns if c.startswith("KCL")), None)
            up_col = next((c for c in kc_df.columns if c.startswith("KCU")), None)
            if lo_col and up_col:
                df["keltner_width"] = (kc_df[up_col] - kc_df[lo_col]) / (close + _EP)
    except Exception:
        pass
    if "keltner_width" not in df.columns:
        df["keltner_width"] = (4.0 * atr_col) / (close + _EP)

    # OBV slope: is volume confirming the recent price move?
    try:
        obv = ta.obv(close, df["tick_volume"])
        df["obv_slope"] = obv.diff(10) / (obv.rolling(20).std() + _EP)
    except Exception:
        df["obv_slope"] = 0.0

    # Higher-high / lower-low counts over the last 5 bars – simple structure momentum
    df["hh_count_5"] = (high > high.shift(1)).rolling(5).sum()
    df["ll_count_5"] = (low  < low.shift(1)).rolling(5).sum()

    # Momentum acceleration: 2nd derivative of returns (is momentum speeding up?)
    df["accel"] = df["ret_1"] - df["ret_1"].shift(1)

    # --- SCALPER POWER-UP: fast microstructure features ---
    ema9_local = df.get("ema9", ta.ema(close, length=9))
    ema21_local = df.get("ema21", ta.ema(close, length=21))
    df["dist_ema9"] = (close - ema9_local) / (ema9_local + _EP)
    df["dist_ema21"] = (close - ema21_local) / (ema21_local + _EP)
    df["ema9_21_spread"] = (ema9_local - ema21_local) / (ema21_local + _EP)

    # Pinbar wick delta (positive = buyers rejected low, negative = sellers rejected high)
    df["pinbar_wick"] = df["lower_wick"] - df["upper_wick"]

    # Bollinger Bands squeeze ratio
    bb_w = df.get("bb_width", pd.Series(0.0, index=df.index))
    df["bb_squeeze"] = bb_w / (bb_w.rolling(20).mean() + _EP)

    # -----------------------------------------------------------------------
    # PRO TRADER FEATURES
    # -----------------------------------------------------------------------
    # 1. ADX slope — is the trend accelerating or decelerating?
    adx_s = df.get("adx", pd.Series(0.0, index=df.index))
    df["adx_slope"] = (adx_s - adx_s.shift(3)) / (adx_s.shift(3) + _EP)

    # 2. Regime score: EMA50 slope direction × ADX magnitude → -1..+1
    #    Positive = bullish trend, negative = bearish, near-zero = ranging
    ema50_s = df.get("_ema50", df.get("ema50", ta.ema(close, length=50)))
    ema50_slope_5 = (ema50_s - ema50_s.shift(5)) / (ema50_s.shift(5) + _EP)
    adx_norm = (adx_s / 50.0).clip(0.0, 1.0)  # normalise ADX 0-50 → 0-1
    # sign of EMA slope drives direction; ADX amplitude drives magnitude
    df["regime_score"] = ema50_slope_5.apply(
        lambda x: 1.0 if x > 0 else (-1.0 if x < 0 else 0.0)
    ) * adx_norm

    # 3. Keltner-Bollinger squeeze flag (Lazy Bear squeeze concept)
    #    BB is inside KC → range compression → explosive breakout pending
    bb_w_s = df.get("bb_width", pd.Series(pd.NA, index=df.index))
    kc_w_s = df.get("keltner_width", (4.0 * atr_col) / (close + _EP))
    df["kc_squeeze"] = (bb_w_s < kc_w_s).astype(float).fillna(0.0)
    df["bb_vs_kc_ratio"] = bb_w_s / (kc_w_s + _EP)

    # 4. Pullback-to-value distance (in ATR units — broker-independent)
    ema21_s = df.get("ema21", ta.ema(close, length=21))
    ema50_v = df.get("_ema50", ema50_s)
    df["dist_ema21_atr"] = (close - ema21_s) / (atr_col + _EP)
    df["dist_ema50_atr"] = (close - ema50_v) / (atr_col + _EP)
    #    "At value area" = price is within 0.75 ATR of EMA21 or EMA50 (pullback zone)
    df["at_value_area"] = (
        (df["dist_ema21_atr"].abs() < 0.75) | (df["dist_ema50_atr"].abs() < 0.75)
    ).astype(float)

    # 5. Multi-bar momentum confirmation
    rsi_s = df.get("rsi", pd.Series(50.0, index=df.index))
    macd_h = df.get("macd_hist", pd.Series(0.0, index=df.index))
    #    RSI trending: difference over 2 bars (positive = rising momentum)
    df["rsi_trending_2"] = rsi_s - rsi_s.shift(2)
    #    MACD histogram: expanding (same sign and larger) over 2 bars
    macd_delta2 = macd_h - macd_h.shift(2)
    same_sign = (macd_h * macd_h.shift(2) > 0).astype(float)
    df["macd_hist_trending_2"] = macd_delta2 * same_sign
    #    Consecutive directional closes: net -3..+3 (e.g. +3 = all 3 bars up)
    dir_bar = (close > close.shift(1)).astype(float) * 2 - 1  # +1 or -1
    df["consecutive_dir_3"] = (
        dir_bar + dir_bar.shift(1) + dir_bar.shift(2)
    )

    # 6. Volatility regime: current ATR relative to its own 20-bar mean
    atr_mean20 = atr_col.rolling(20).mean()
    df["atr_vs_20d"] = atr_col / (atr_mean20 + _EP)

    # 7. Institutional orderflow & spatial conviction
    rng_20 = (h20 - l20).clip(lower=_EP)
    df["range_pos_20"] = ((close - l20) / rng_20).clip(0.0, 1.0)
    e9_s = df.get("dist_ema9", pd.Series(0.0, index=df.index))
    e21_s = df.get("dist_ema21", pd.Series(0.0, index=df.index))
    e50_s = df.get("dist_ema50", pd.Series(0.0, index=df.index))
    df["ema_stack"] = ((e9_s > 0).astype(float) + (e21_s > 0).astype(float) + (e50_s > 0).astype(float) - 1.5) / 1.5
    df["vol_thrust"] = ((close - open_) / hl) * df.get("vol_ratio", pd.Series(1.0, index=df.index))

    return df


@dataclass
class AISignal:
    direction: int    = 0      # +1 long | -1 short | 0 uncertain
    confidence: float = 0.5
    reason: str       = ""
    # True when the model is deliberately NOT voting (no measured edge), as
    # opposed to "voted and was uncertain". The confidence gates must skip an
    # abstention: requiring a random 0.5 to clear 0.55 would block every trade
    # forever, which is not the same thing as refusing a bad model's opinion.
    abstained: bool   = False


def _make_pipeline() -> Pipeline:
    # NOTE on n_jobs: every estimator below is intentionally single-process
    # (n_jobs=1). n_jobs=-1 tells scikit-learn/joblib to fan training out
    # across separate OS processes, and doing that from a background
    # (non-main) thread inside a Tkinter GUI — or from a frozen PyInstaller
    # .exe — is exactly the scenario that produces intermittent
    # "worker process was unexpectedly terminated / segmentation fault"
    # crashes. Training 500 bars with ~150 trees is fast enough
    # single-process (well under a couple of seconds), and it only runs
    # once every `ai_retrain_bars` bars, so the stability trade-off is
    # clearly worth it for a live trading bot.
    rf  = RandomForestClassifier(
        n_estimators=150, max_depth=8, min_samples_split=20,
        random_state=42, n_jobs=1)
    gbt = GradientBoostingClassifier(
        n_estimators=100, max_depth=4, learning_rate=0.05,
        subsample=0.8, random_state=42)
    et  = ExtraTreesClassifier(
        n_estimators=150, max_depth=8, min_samples_split=20,
        random_state=42, n_jobs=1)
    # POWER-UP (D): 4th model — HistGradientBoostingClassifier. It's fast,
    # handles feature interactions well, and adds diversity to the vote
    # since it builds trees on binned features rather than raw splits.
    hgb = HistGradientBoostingClassifier(
        max_depth=6, max_iter=150, learning_rate=0.08,
        l2_regularization=0.1, random_state=42)
    voter = VotingClassifier(
        estimators=[("rf", rf), ("gbt", gbt), ("et", et), ("hgb", hgb)],
        voting="soft", weights=[1.0, 1.0, 1.0, 1.2], n_jobs=1)
    return Pipeline([("scaler", StandardScaler()), ("model", voter)])


_MIN_TRAIN = 150
_MIN_PRED  = 50
# Smallest out-of-sample split we will accept. Below this the measured
# accuracy is noise, so we train without a promotion gate rather than promote
# a model on 12 samples.
_MIN_VALIDATION = 40
# Calibration cannot produce a probability outside this band. Purely
# empirical hit rates can reach 0.0/1.0 on a small validation split, and a
# reported confidence of exactly 1.0 would be a lie — and would also make
# any confidence-based sizing threshold trivially pass.
_CALIBRATION_FLOOR = 0.02


def _platt_scale(raw_prob, y_val) -> Optional[LogisticRegression]:
    """Fit a Platt (sigmoid) calibrator mapping raw P(UP) -> empirical P(UP).

    Why sigmoid and not isotonic: the validation split is only ~20% of a
    few hundred labelled bars. Isotonic regression is non-parametric and will
    happily memorise that split, producing a step function that looks
    perfectly calibrated on the very data it was fitted to and misfires on
    the next bar. Platt scaling fits exactly two parameters (slope and
    intercept), which is the right model complexity for this sample size.

    Returns None when there is not enough data, or when the split contains a
    single class (there is nothing to calibrate *towards*).
    """
    p = np.asarray(raw_prob, dtype=float).ravel()
    y = np.asarray(y_val, dtype=int).ravel()
    if len(p) < _MIN_VALIDATION or len(set(y.tolist())) < 2:
        return None
    # logit transform, clipped so 0.0 and 1.0 do not produce infinities
    eps = 1e-6
    p = np.clip(p, eps, 1.0 - eps)
    z = np.log(p / (1.0 - p)).reshape(-1, 1)
    try:
        cal = LogisticRegression(C=1e6, solver="lbfgs", random_state=42)
        cal.fit(z, y)
    except Exception as exc:
        logger.warning("[AI] calibration fit failed (%s) — using raw probability", exc)
        return None
    return cal


def _calibrated_prob(cal: Optional[LogisticRegression], prob: float) -> float:
    """Apply a fitted calibrator to a raw probability."""
    if cal is None:
        return prob
    eps = 1e-6
    p = float(np.clip(prob, eps, 1.0 - eps))
    z = np.array([[math.log(p / (1.0 - p))]])
    try:
        out = float(cal.predict_proba(z)[0][1])
    except Exception:
        return p
    return min(1.0 - _CALIBRATION_FLOOR, max(_CALIBRATION_FLOOR, out))


def _mean_feature_importance(pipeline: Pipeline, feature_cols: List[str]) -> dict:
    """Average feature importance across the tree sub-estimators.

    Diagnostic only — used for logging so it is possible to see what the
    model is actually keying on. HistGradientBoosting has no
    ``feature_importances_`` and is skipped rather than guessed at.
    """
    try:
        voter = pipeline.named_steps["model"]
        acc = np.zeros(len(feature_cols), dtype=float)
        used = 0
        for est in voter.estimators_:
            fi = getattr(est, "feature_importances_", None)
            if fi is None or len(fi) != len(feature_cols):
                continue
            acc += np.asarray(fi, dtype=float)
            used += 1
        if used == 0:
            return {}
        acc /= used
        return dict(sorted(
            zip(feature_cols, acc.tolist()), key=lambda kv: kv[1], reverse=True
        ))
    except Exception:
        return {}


class AIEnsemble:
    """Stateful per-symbol ensemble: trains on roll, predicts direction.

    Champion/challenger design. Every retrain produces a *challenger* that
    is fitted on the older part of the rolling window and scored on a
    strictly later, never-trained-on validation split. The challenger only
    replaces the live *champion* if its out-of-sample accuracy clears the
    configured floor and is not meaningfully worse than the incumbent. This
    is what stops a retrain that has silently decayed into a coin flip from
    going live and quietly driving the account.
    """

    def __init__(self, symbol: str, config):
        self.symbol          = symbol
        self.config          = config
        self._pipeline: Optional[Pipeline] = None
        self._calibrator: Optional[LogisticRegression] = None
        self._feature_cols: List[str] = FEATURE_COLS[:]
        self._bars_since_train: int = 0
        self._n_trains: int = 0
        self._n_attempts: int = 0
        self._n_promotions: int = 0
        self._n_rejections: int = 0
        self._last_oos_accuracy: Optional[float] = None
        self._last_oos_auc: Optional[float] = None
        self._last_oos_base_rate: Optional[float] = None
        self._last_oos_edge: Optional[float] = None
        self._last_reject_reason: str = ""
        self._edge_block_reason: str = ""   # current edge-gate verdict, for log-once
        self._feature_importance: dict = {}
        self._trained: bool = False
        self._lock = threading.Lock()   # guards pipeline swap during training

    def _strategy_features_on(self) -> bool:
        return bool(getattr(self.config, "AI_STRATEGY_FEATURES", False))

    def _all_feature_cols(self) -> List[str]:
        """FEATURE_COLS, plus the compact strategy block when AI_STRATEGY_FEATURES is on."""
        if self._strategy_features_on():
            from core.strategy.features import COMPACT_COLUMNS
            return FEATURE_COLS + list(COMPACT_COLUMNS)
        return FEATURE_COLS[:]

    def _features(self, df: pd.DataFrame) -> pd.DataFrame:
        """build_features(), with the strategy-library block joined when enabled.
        Every generator is causal, so the block adds no look-ahead."""
        feat = build_features(df)
        if self._strategy_features_on():
            try:
                from core.strategy.features import add_strategy_features
                feat = add_strategy_features(feat, df)
            except Exception as exc:
                logger.warning("[AI] %s strategy features failed, using base features: %r",
                               self.symbol, exc)
        return feat

    def top_features(self, n: int = 5) -> List[Tuple[str, float]]:
        """Highest-weighted features of the live model, for logging/audit."""
        with self._lock:
            items = list(self._feature_importance.items())
        return items[:n]

    def _label_mode(self) -> str:
        """``"close"`` (legacy) or ``"barrier"``. Anything unrecognised is legacy."""
        mode = str(getattr(self.config, "AI_LABEL_MODE", "close")).strip().lower()
        if mode == "barrier" and _first_barrier_labels is not None:
            return "barrier"
        return "close"

    def _label_horizon(self) -> int:
        """Bars a label looks forward. The close label is fixed at 5 bars; the
        barrier label uses its own horizon. The same number sizes the purge gap
        between training and validation, because that gap must cover the window
        a label can see into."""
        if self._label_mode() == "barrier":
            return max(1, int(getattr(self.config, "AI_LABEL_HORIZON", 12)))
        return 5

    def _label_signature(self) -> str:
        """Identifies the label definition a model was trained on."""
        return f"{self._label_mode()}:{self._label_horizon()}"

    def _close_label(self, cl, atr):
        """Legacy label: 1 if the best close in the next 5 bars is at least
        0.4 ATR above the current close, 0 if the worst is at least 0.4 ATR
        below. Bars where both hold are dropped as chop."""
        threshold = 0.40  # ATR multiples

        # Best & worst close over next 5 bars (forward-looking horizon allowing correction absorption)
        fwd_max = (cl.shift(-1).combine(cl.shift(-2), max)
                               .combine(cl.shift(-3), max)
                               .combine(cl.shift(-4), max)
                               .combine(cl.shift(-5), max))
        fwd_min = (cl.shift(-1).combine(cl.shift(-2), min)
                               .combine(cl.shift(-3), min)
                               .combine(cl.shift(-4), min)
                               .combine(cl.shift(-5), min))

        move_up   = (fwd_max - cl) / (atr + _EP)
        move_down = (cl - fwd_min) / (atr + _EP)

        target = pd.Series(float("nan"), index=cl.index)
        target[move_up   >= threshold] = 1.0
        target[move_down >= threshold] = 0.0
        # Conflicted bars (both sides move ≥ threshold) → drop (chop)
        target[(move_up >= threshold) & (move_down >= threshold)] = float("nan")
        return target

    def _build_xy(self, df):
        """Build feature matrix X and label vector y.

        Label definition (pro-grade):
          - 1 (UP)   if the *best* close in the next 3 bars exceeds
                     current close by ≥ 0.4 × ATR
          - 0 (DOWN) if the *worst* close in the next 3 bars falls
                     below current close by ≥ 0.4 × ATR
          - NaN      if the move is below the ATR threshold in both
                     directions — ambiguous, dropped from training.

        This teaches the model to distinguish *meaningful* directional
        moves from noise, the way a professional trader would frame it:
        "did this setup produce a move worth trading?"
        """
        df = self._features(df)
        cl  = df["close"]
        atr = df.get("atr", pd.Series(0.0, index=df.index))
        horizon = self._label_horizon()
        if self._label_mode() == "barrier":
            # First-touch on ±(stop distance). Uses wicks, so the label sees the
            # same excursions a stop would. See core/ai/labels.py.
            df["_target"] = _first_barrier_labels(
                df["high"].values, df["low"].values, cl.values, atr.values,
                float(self.config.AI_SL_ATR_MULT), horizon)
        else:
            df["_target"] = self._close_label(cl, atr)
        df = df.iloc[:-horizon].copy()   # drop last rows: no forward data
        avail = [c for c in self._all_feature_cols() if c in df.columns]
        df_clean = df[avail + ["_target"]].dropna()
        if len(df_clean) < _MIN_TRAIN:
            return None, None, avail
        return df_clean[avail].values, df_clean["_target"].values.astype(int), avail

    def train(self, df: pd.DataFrame) -> bool:
        """Fit a challenger and promote it only if it validates out-of-sample.

        The rolling window is split by TIME, never shuffled: the older
        portion trains, the newer portion validates. Because the validation
        bars are strictly later than anything the model was fitted on, the
        measured accuracy is an honest out-of-sample estimate rather than a
        training score dressed up as one.
        """
        n = min(len(df), self.config.AI_TRAIN_BARS)
        try:
            X, y, avail = self._build_xy(df.iloc[-n:].copy())
        except Exception as exc:
            # Feature engineering on a short or malformed frame raises rather
            # than returning None. train() must never propagate: update() calls
            # it from the main trading loop.
            logger.warning("[AI] %s feature build failed: %s", self.symbol, exc)
            return False
        if X is None:
            logger.warning("[AI] %s: need >=%d samples, skipping train",
                           self.symbol, _MIN_TRAIN)
            return False
        up_rate = y.mean()
        if up_rate < 0.05 or up_rate > 0.95:
            logger.warning("[AI] %s: degenerate labels (%.0f%% up) – skipping",
                           self.symbol, up_rate * 100)
            return False

        # --- time-ordered train / validation split -------------------------
        val_frac = min(max(float(self.config.AI_VALIDATION_FRACTION), 0.0), 0.5)
        n_val = int(len(X) * val_frac)
        gap = self._label_horizon()
        y_va = None
        if n_val >= _MIN_VALIDATION and (len(X) - n_val - gap) >= _MIN_TRAIN:
            # Purged split: the last `gap` training rows have labels that look
            # into the validation window, so they are dropped. Without this the
            # out-of-sample score is optimistic. See core/ai/validation.py.
            tr, va = _purged_split(len(X), n_val, gap)
            X_tr, y_tr = X[tr], y[tr]
            X_va, y_va = X[va], y[va]
        else:
            # Window too small to validate honestly. Still train, but record
            # that there is no measured edge rather than implying one.
            logger.warning("[AI] %s: %d samples too small for a %d-bar "
                           "validation split — training ungated",
                           self.symbol, len(X), _MIN_VALIDATION)
            X_tr, y_tr = X, y

        try:
            pipe = _make_pipeline()
            # POWER-UP (D): recency-weighted training — recent bars get up
            # to ~2.5x the weight of the oldest bars in the window, so the
            # model adapts faster to the current regime instead of treating
            # a bar from 500 candles ago the same as the latest one.
            sample_weight = np.linspace(0.4, 1.0, len(X_tr))
            pipe.fit(X_tr, y_tr, model__sample_weight=sample_weight)
        except Exception as exc:
            logger.error("[AI] %s training error: %s", self.symbol, exc)
            return False

        if y_va is None:
            # No validation split was possible: fit as before, but do not
            # pretend we measured anything.
            self._promote(pipe, None, avail, len(X_tr))
            return True

        # --- out-of-sample measurement -------------------------------------
        up_idx = self._up_index(pipe)
        if up_idx is None:
            self._reject("fitted model has no UP class")
            return False
        try:
            raw_up = pipe.predict_proba(X_va)[:, up_idx]
            # Predict-then-measure on the validation split, using the same
            # 0.5 decision boundary that predict() applies live.
            oos_acc = float(np.mean((raw_up >= 0.5).astype(int) == y_va))
            try:
                oos_auc = float(roc_auc_score(y_va, raw_up))
            except Exception:
                oos_auc = None
        except Exception as exc:
            logger.error("[AI] %s validation error: %s", self.symbol, exc)
            return False

        # Accuracy alone is not evidence of skill. The best trivial predictor
        # is "always answer the majority class", and whichever class that is,
        # it scores max(base_rate, 1 - base_rate). A model that cannot match
        # that has negative expectancy against the do-nothing alternative.
        # NOTE: comparing against the raw UP rate instead would be wrong --
        # on a 38% UP window the trivial baseline scores 0.62, not 0.38.
        base_rate = float(np.mean(y_va))
        baseline = max(base_rate, 1.0 - base_rate)
        oos_edge = oos_acc - baseline

        # --- promotion gate ------------------------------------------------
        gate_ok, gate_reason = self._passes_gate(oos_acc, oos_auc, base_rate)
        if not gate_ok:
            self._reject(gate_reason)
            return False

        if oos_auc is not None and oos_auc < 0.55:
            # Not blocking — just honest. Near-chance ranking means most of the
            # accuracy above is the base rate, not the model.
            logger.warning(
                "[AI] %s ranking skill is marginal (auc=%.3f, base_rate=%.3f, "
                "acc=%.3f, lift=%+.3f) — promoted, but treat confidence sceptically",
                self.symbol, oos_auc, base_rate, oos_acc, oos_edge)

        calibrator = _platt_scale(raw_up, y_va) if self.config.AI_CALIBRATE else None
        self._promote(pipe, calibrator, avail, len(X_tr),
                      oos_acc=oos_acc, oos_auc=oos_auc,
                      oos_base_rate=base_rate, oos_edge=oos_edge)
        return True

    def _passes_gate(self, oos_acc: float, oos_auc: Optional[float],
                     base_rate: float) -> Tuple[bool, str]:
        """Decide whether a challenger is fit to trade. Pure: (ok, reason).

        ``base_rate`` is the fraction of UP labels in the validation window.
        The trivial baseline is the majority class, which scores
        ``max(base_rate, 1 - base_rate)``.

        Kept separate from train() so the promotion policy can be exercised
        directly, without fitting a model to test it.
        """
        floor = float(self.config.AI_MIN_OOS_ACCURACY)
        if oos_acc < floor:
            return False, ("oos accuracy %.3f below floor %.3f" % (oos_acc, floor))

        if oos_auc is not None:
            auc_floor = float(self.config.AI_MIN_OOS_AUC)
            if oos_auc < auc_floor:
                return False, ("oos auc %.3f below floor %.3f" % (oos_auc, auc_floor))

        # The decisive check. A model that cannot match "always answer the
        # majority class" has negative expectancy and is not allowed to trade,
        # no matter how confident it looks. Defaults to 0.0; set
        # AI_MIN_OOS_EDGE to a negative value to disable.
        majority = "UP" if base_rate >= 0.5 else "DOWN"
        baseline = max(base_rate, 1.0 - base_rate)
        lift = oos_acc - baseline
        min_edge_gate = float(self.config.AI_MIN_OOS_EDGE)
        if lift < min_edge_gate:
            return False, (
                "oos lift %+.3f below floor %+.3f (acc %.3f vs baseline %.3f) "
                "- model is worse than always answering %s"
                % (lift, min_edge_gate, oos_acc, baseline, majority))

        with self._lock:
            incumbent_acc = self._last_oos_accuracy
        tol = float(self.config.AI_PROMOTE_TOLERANCE)
        if incumbent_acc is not None and oos_acc < incumbent_acc - tol:
            return False, ("oos accuracy %.3f worse than incumbent %.3f"
                           % (oos_acc, incumbent_acc))

        return True, ""

    @staticmethod
    def _up_index(pipe: Pipeline) -> Optional[int]:
        """Column index of the UP (label 1) probability, from the fitted model.

        Never assume it is index 1 — the column order follows whatever classes
        the estimator happened to observe.
        """
        try:
            classes = np.asarray(pipe.named_steps["model"].classes_)
        except Exception:
            return None
        hits = np.where(classes == 1)[0]
        return int(hits[0]) if len(hits) else None

    def _reject(self, reason: str) -> None:
        """Record a rejected challenger. The live model is left untouched."""
        with self._lock:
            self._n_rejections += 1
            self._last_reject_reason = reason
        logger.warning("[AI] %s challenger rejected (%s) — keeping live model "
                       "if one exists", self.symbol, reason)

    def _promote(self, pipe, calibrator, avail, n_train,
                 oos_acc: Optional[float] = None,
                 oos_auc: Optional[float] = None,
                 oos_base_rate: Optional[float] = None,
                 oos_edge: Optional[float] = None) -> None:
        """Atomically install a validated challenger as the live model."""
        importance = _mean_feature_importance(pipe, avail)
        with self._lock:
            self._pipeline     = pipe
            self._calibrator   = calibrator
            self._feature_cols = avail
            self._feature_importance = importance
            self._trained      = True
            self._n_trains    += 1
            self._n_promotions += 1
            self._last_oos_accuracy = oos_acc
            self._last_oos_auc = oos_auc
            self._last_oos_base_rate = oos_base_rate
            self._last_oos_edge = oos_edge
            self._last_reject_reason = ""
            self._edge_block_reason = ""
        top = ", ".join("%s=%.3f" % (k, v) for k, v in list(importance.items())[:5])
        logger.info(
            "[AI] %s promoted run #%d | train=%d | oos_acc=%s | auc=%s | "
            "base=%s | lift=%s | calibrated=%s | features=%s | top: %s",
            self.symbol, self._n_trains, n_train,
            ("%.3f" % oos_acc) if oos_acc is not None else "n/a",
            ("%.3f" % oos_auc) if oos_auc is not None else "n/a",
            ("%.3f" % oos_base_rate) if oos_base_rate is not None else "n/a",
            ("%+.3f" % oos_edge) if oos_edge is not None else "n/a",
            calibrator is not None,
            "base+strategy(%d)" % sum(1 for c in avail if c.startswith(("strat_", "cat_")))
            if self._strategy_features_on() else "base",
            top or "n/a")
        # Persist only on promotion, never on rejection: the file must always
        # hold a model that cleared the out-of-sample gate.
        self._maybe_persist()

    # -- persistence ---------------------------------------------------
    # A validated model used to live only in RAM, so every restart threw away
    # the champion and retrained from an empty slate. That is not just slow: a
    # freshly-restarted bot is momentarily *unvalidated*, and an unvalidated
    # model must not trade. Restoring the last promoted champion removes that
    # window without weakening the promotion gate — a restored model is still
    # challenged and replaced by anything that validates better.
    MODEL_FORMAT_VERSION = 1

    def _model_path(self, directory: str = os.path.join("data", "models"),
                    timeframe=None) -> str:
        tf = timeframe if timeframe is not None else getattr(self.config, "MODEL_TIMEFRAME", None)
        safe_sym = "".join(c if (c.isalnum() or c in "-_") else "_" for c in str(self.symbol))
        suffix = f"_{tf}" if tf else ""
        return os.path.join(directory, f"{safe_sym}{suffix}.joblib")

    def save_to_disk(self, directory: str = os.path.join("data", "models"),
                     timeframe=None) -> bool:
        """Persist the promoted champion atomically. Never raises."""
        try:
            import joblib
        except Exception:  # pragma: no cover - sklearn ships joblib
            return False

        path = self._model_path(directory, timeframe)
        with self._lock:
            if not self._trained or self._pipeline is None:
                return False
            payload = {
                "version": self.MODEL_FORMAT_VERSION,
                "symbol": self.symbol,
                "feature_cols": list(self._feature_cols),
                "pipeline": self._pipeline,
                "calibrator": self._calibrator,
                "feature_importance": dict(self._feature_importance),
                "oos_accuracy": self._last_oos_accuracy,
                "oos_auc": self._last_oos_auc,
                "oos_base_rate": self._last_oos_base_rate,
                "oos_edge": self._last_oos_edge,
                "n_trains": self._n_trains,
                "n_promotions": self._n_promotions,
                "label_signature": self._label_signature(),
            }
        try:
            parent = os.path.dirname(os.path.abspath(path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            tmp = path + ".tmp"
            joblib.dump(payload, tmp)
            os.replace(tmp, path)
            logger.info("[AI] %s model saved to %s", self.symbol, path)
            return True
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("[AI] %s model save failed: %s", self.symbol, exc)
            return False

    def load_from_disk(self, directory: str = os.path.join("data", "models"),
                       timeframe=None) -> bool:
        """Restore a previously promoted champion. Never raises."""
        try:
            import joblib
        except Exception:  # pragma: no cover
            return False

        path = self._model_path(directory, timeframe)
        if not os.path.exists(path):
            return False
        try:
            payload = joblib.load(path)
            if not isinstance(payload, dict):
                return False
            if payload.get("version") != self.MODEL_FORMAT_VERSION:
                logger.warning(
                    "[AI] %s ignoring incompatible model file (v%s, expected v%s)",
                    self.symbol, payload.get("version"), self.MODEL_FORMAT_VERSION)
                return False
            if payload.get("symbol") not in (None, self.symbol):
                return False
            # A model fitted on a different label definition answers a different
            # question. Restoring it would let it sit as champion against
            # challengers judged on other labels, so it is discarded. Files
            # written before this tag existed were close-labelled, hence the default.
            saved_sig = payload.get("label_signature", "close:5")
            if saved_sig != self._label_signature():
                logger.warning(
                    "[AI] %s ignoring persisted model: label %s != current %s",
                    self.symbol, saved_sig, self._label_signature())
                return False
            cols = list(payload.get("feature_cols") or [])
            # If the feature builder stopped producing a column the model was
            # trained on, the model cannot be trusted: silently dropping the
            # column would shift the input vector under sklearn.
            missing = [c for c in cols if c not in self._all_feature_cols()]
            if missing:
                logger.warning(
                    "[AI] %s ignoring model: features no longer produced: %s",
                    self.symbol, missing[:5])
                return False
            pipeline = payload.get("pipeline")
            if pipeline is None:
                return False
            with self._lock:
                self._pipeline            = pipeline
                self._calibrator          = payload.get("calibrator")
                self._feature_cols        = cols or FEATURE_COLS[:]
                self._feature_importance  = dict(payload.get("feature_importance") or {})
                self._last_oos_accuracy   = payload.get("oos_accuracy")
                self._last_oos_auc        = payload.get("oos_auc")
                self._last_oos_base_rate  = payload.get("oos_base_rate")
                self._last_oos_edge       = payload.get("oos_edge")
                self._n_trains            = int(payload.get("n_trains") or 1)
                self._n_promotions        = int(payload.get("n_promotions") or 1)
                self._trained             = True
                self._edge_block_reason   = ""
            logger.info("[AI] %s model restored from %s (oos_acc=%s)",
                        self.symbol, path, self._last_oos_accuracy)
            return True
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("[AI] %s model load failed: %s", self.symbol, exc)
            return False

    def _maybe_persist(self) -> None:
        if getattr(self.config, "AI_MODEL_PERSIST", True):
            self.save_to_disk(timeframe=getattr(self.config, "MODEL_TIMEFRAME", None))

    def update(self, df: pd.DataFrame) -> None:
        """Retrain when due. Runs in a background thread so a slow fit
        (four ensembles, hundreds of trees) never blocks order management
        or the main loop. predict() reads self._pipeline under a lock so
        it always sees either the old or the fully-trained new model,
        never a half-written one."""
        self._bars_since_train += 1
        # The first attempt is immediate; after that the cadence governs
        # REGARDLESS of whether a model was ever promoted. Testing
        # `not self._trained` here would re-arm every single bar for a model
        # that never clears the gate -- a full four-ensemble fit per candle,
        # forever, in exchange for a model that still may not trade.
        first_attempt = self._n_attempts == 0
        if not (first_attempt
                or self._bars_since_train >= self.config.AI_RETRAIN_BARS):
            return
        self._bars_since_train = 0
        # Count the ATTEMPT here, not inside train(). train() can raise
        # before it reaches its own bookkeeping, and a counter that misses
        # those raises leaves the model looking brand new forever -- which is
        # exactly the spin-on-every-bar pathology this guard prevents.
        self._n_attempts += 1
        if first_attempt:
            # Synchronous: we have nothing to trade with yet, and the caller
            # is the main loop.
            try:
                self.train(df)
            except Exception as exc:
                logger.error("[AI] %s initial training error: %s", self.symbol, exc)
            return
        snapshot = df.copy()
        threading.Thread(target=self.train, args=(snapshot,), daemon=True).start()

    def predict(self, df: pd.DataFrame) -> AISignal:
        with self._lock:
            trained, pipeline, feature_cols = (
                self._trained, self._pipeline, self._feature_cols)
            calibrator = self._calibrator
            oos_acc = self._last_oos_accuracy
            oos_edge = self._last_oos_edge
            reject_reason = self._last_reject_reason
        if not trained or pipeline is None:
            if reject_reason:
                return AISignal(0, 0.5, "model not promoted: %s" % reject_reason)
            return AISignal(0, 0.5, "model not trained yet")

        # --- EDGE GATE -------------------------------------------------
        # The promotion gate in train() only guards REPLACEMENT. Without this
        # check a model promoted once keeps emitting confidence forever, even
        # after every subsequent challenger proves the family is worse than
        # the majority-class baseline. That is unearned conviction: the score
        # gives a matching AI vote up to 45 points, and the sizing path gives
        # it an upsize. An unmeasured or negative out-of-sample lift returns a
        # NEUTRAL signal instead (direction 0 -> the same 30% neutral share the
        # bot uses when the AI is switched off), so the technical stack keeps
        # working without the model pretending to know something.
        # ``AI_MIN_OOS_EDGE=-1.0`` is the documented escape hatch that restores
        # the old unconditional behaviour; any value > -1.0 enforces the gate.
        min_edge = float(getattr(self.config, "AI_MIN_OOS_EDGE", 0.0) or 0.0)
        if min_edge > -1.0:
            blocked = None
            if oos_edge is None:
                blocked = "no measured OOS edge (promoted without validation)"
            elif oos_edge < min_edge:
                blocked = ("OOS lift %+.3f below floor %+.3f" % (oos_edge, min_edge))
            if blocked:
                with self._lock:
                    announce = self._edge_block_reason != blocked
                    self._edge_block_reason = blocked
                if announce:
                    logger.warning("[AI] %s predictions neutralised: %s",
                                   self.symbol, blocked)
                return AISignal(0, 0.5, "AI neutral - %s" % blocked, abstained=True)
        with self._lock:
            self._edge_block_reason = None

        if len(df) < _MIN_PRED:
            return AISignal(0, 0.5, "not enough bars for prediction")
        try:
            feat_df = self._features(df)
            avail   = [c for c in feature_cols if c in feat_df.columns]
            row     = feat_df[avail].iloc[[-1]]
            if row.isnull().any(axis=1).values[0]:
                return AISignal(0, 0.5, "NaN in feature row")
            up_idx = self._up_index(pipeline)
            if up_idx is None:
                return AISignal(0, 0.5, "model has no UP class")
            raw_up = float(pipeline.predict_proba(row.values)[0][up_idx])
            # Calibrated probability, not the raw soft-vote output. This is
            # the number that drives the confluence score and the position
            # size, so it has to mean what it says.
            prob_up = _calibrated_prob(calibrator, raw_up)
            thr     = self.config.AI_CONFIDENCE_THRESHOLD
            oos_txt = (" oos=%.3f" % oos_acc) if oos_acc is not None else ""
            if oos_edge is not None:
                oos_txt += " lift=%+.3f" % oos_edge
            if prob_up >= thr:
                return AISignal(+1, prob_up,
                                "AI LONG  conf=%.3f (raw %.3f)%s" % (prob_up, raw_up, oos_txt))
            if prob_up <= 1.0 - thr:
                conf = 1.0 - prob_up
                return AISignal(-1, conf,
                                "AI SHORT conf=%.3f (raw %.3f)%s" % (conf, raw_up, oos_txt))
            return AISignal(0, max(prob_up, 1.0 - prob_up),
                            "AI uncertain p=%.3f%s" % (prob_up, oos_txt))
        except Exception as exc:
            logger.error("[AI] %s predict error: %s", self.symbol, exc)
            return AISignal(0, 0.5, f"predict error: {exc}")


# ---------------------------------------------------------------------------
# Signal scoring (multi-layer confluence 0-100)
# ---------------------------------------------------------------------------

def _critic_label(cfg: dict) -> str:
    """Name the critic honestly.

    With no LLM configured there is no critic at all: the built-in rule engine
    that used to answer here (with canned confidence numbers) was removed, so
    the trade stands on its technical confluence alone.
    """
    provider = str(cfg.get("llm_provider", "none") or "none").strip().lower()
    if provider in _NO_LLM_NAMES:
        return "disabled — not an LLM critic, technical confluence only"
    return f"LLM: {provider}"


def _early_protect_trigger(cfg: dict) -> float:
    """Profit (ATR) at which early protection may first move the stop.

    It is ``early_protect_atr``, but never below ``breakeven_trigger_atr`` while
    breakeven is enabled: protection that locks profit before the trade has even
    reached breakeven only shortens winners.
    """
    early = float(cfg.get("early_protect_atr", 0.8) or 0.0)
    if cfg.get("enable_breakeven", True):
        early = max(early, float(cfg.get("breakeven_trigger_atr", 0.4) or 0.0))
    return early


def _session_ok(cfg: dict) -> bool:
    if not cfg.get("use_session_filter", True):
        return True
    h = datetime.now(timezone.utc).hour
    return ((cfg.get("london_start_utc", 7)  <= h < cfg.get("london_end_utc", 16)) or
            (cfg.get("ny_start_utc", 12)     <= h < cfg.get("ny_end_utc", 21)))


def _trend_score(df, direction: int) -> float:
    if df is None or df.empty:
        return 0.0
    last = df.iloc[-1]
    ef   = last.get("ema50",  float("nan"))
    es   = last.get("ema200", float("nan"))
    e9   = last.get("ema9",   float("nan"))
    e21  = last.get("ema21",  float("nan"))
    rsi  = last.get("rsi", 50.0)
    if pd.isna(ef) or pd.isna(es):
        if not pd.isna(e9) and not pd.isna(e21):
            return 0.7 if (e9 > e21 if direction == 1 else e9 < e21) else 0.2
        return 0.0
    if direction == 1:
        ema_ok = 1.0 if ef > es else 0.0
        # Fast scalp ribbon alignment bonus (e9 > e21 > ef)
        if not pd.isna(e9) and not pd.isna(e21) and e9 > e21 and e21 > ef:
            ema_ok = 1.15
        rsi_ok = min(1.0, max(0.0, (rsi - 45.0) / 20.0))
    else:
        ema_ok = 1.0 if ef < es else 0.0
        # Fast scalp ribbon alignment bonus (e9 < e21 < ef)
        if not pd.isna(e9) and not pd.isna(e21) and e9 < e21 and e21 < ef:
            ema_ok = 1.15
        rsi_ok = min(1.0, max(0.0, (55.0 - rsi) / 20.0))
    return min(1.0, 0.65 * ema_ok + 0.35 * rsi_ok)


def _momentum_score(last: pd.Series, direction: int) -> float:
    rsi  = float(last.get("rsi", 50.0))
    mh   = float(last.get("macd_hist", 0.0))
    mhp  = float(last.get("macd_hist_prev", 0.0))
    sk   = float(last.get("stoch_k", 50.0))
    sd   = float(last.get("stoch_d", 50.0))
    e9   = float(last.get("ema9", 0.0))
    e21  = float(last.get("ema21", 0.0))
    cl   = float(last.get("close", 0.0))

    score = 0.0
    if direction == 1:
        score += min(1.0, max(0.0, (rsi - 45.0) / 25.0)) * 0.35
        score += (1.0 if mh > 0 and mh > mhp else 0.5 if mh > 0 else 0.0) * 0.35
        # Reward both oversold bounce and upward momentum continuation
        score += (1.0 if sk > sd and (sk < 35 or 50 < sk < 80) else 0.5 if sk > sd else 0.0) * 0.30
        # Scalper EMA 9/21 ribbon & price action bonus
        if e9 > 0 and e21 > 0 and cl >= e9 and e9 > e21:
            score += 0.10
        if bool(last.get("bull_pinbar", False)) or bool(last.get("bull_engulf", False)):
            score += 0.10
    else:
        score += min(1.0, max(0.0, (55.0 - rsi) / 25.0)) * 0.35
        score += (1.0 if mh < 0 and mh < mhp else 0.5 if mh < 0 else 0.0) * 0.35
        # Reward both overbought rejection and downward momentum continuation
        score += (1.0 if sk < sd and (sk > 65 or 20 < sk < 50) else 0.5 if sk < sd else 0.0) * 0.30
        # Scalper EMA 9/21 ribbon & price action bonus
        if e9 > 0 and e21 > 0 and cl <= e9 and e9 < e21:
            score += 0.10
        if bool(last.get("bear_pinbar", False)) or bool(last.get("bear_engulf", False)):
            score += 0.10

    return min(1.0, score)


def _volume_score(last: pd.Series) -> float:
    vr = float(last.get("vol_ratio", 1.0))
    if pd.isna(vr):
        return 0.5
    return min(1.0, max(0.0, (vr - 0.5) / 1.5))


def _structure_score(df: pd.DataFrame, direction: int) -> float:
    if len(df) < 20:
        return 0.5
    last = df.iloc[-1]
    cl   = float(last["close"])
    atr  = float(last.get("atr", 0.0))
    if atr <= 0:
        return 0.5
    # reuse the rolling 20-bar high/low cached by _prepare() instead of
    # recomputing df["high"].rolling(20).max() again for every direction
    if "_high20" in df.columns and "_low20" in df.columns:
        h20 = float(last["_high20"])
        l20 = float(last["_low20"])
    else:
        h20 = float(df["high"].rolling(20).max().iloc[-1])
        l20 = float(df["low"].rolling(20).min().iloc[-1])
    room = ((h20 - cl) / atr) if direction == 1 else ((cl - l20) / atr)
    return min(1.0, max(0.0, room / 5.0))


def _entry_quality_score(last: pd.Series) -> float:
    """Score how well the entry aligns with value area (0-1).

    A professional trader waits for price to pull back into EMA21/EMA50
    before entering — they don't chase extended moves. This score is highest
    when price is near a key EMA and at_value_area is true.

    Returns a 0-1 score that feeds into _score_direction as 10 points.
    """
    at_val   = float(last.get("at_value_area", 0.5))
    d21_atr  = abs(float(last.get("dist_ema21_atr", 1.0)))
    d50_atr  = abs(float(last.get("dist_ema50_atr", 1.5)))
    pinbar   = float(last.get("pinbar_wick", 0.0))

    # Base: at value area gives good score
    base = at_val * 0.6

    # Proximity bonus: closer to EMA21 → higher quality pullback
    prox21 = max(0.0, 1.0 - d21_atr / 2.0)  # 1.0 at EMA21, 0 at 2×ATR away
    prox50 = max(0.0, 1.0 - d50_atr / 3.0)  # 1.0 at EMA50, 0 at 3×ATR away

    # Pinbar bonus: strong rejection candle at value area = high quality
    pinbar_bonus = min(0.2, abs(pinbar) * 0.3) if at_val > 0 else 0.0

    return min(1.0, base + max(prox21, prox50) * 0.4 + pinbar_bonus)


def _market_regime(last: pd.Series, cfg: dict) -> str:
    """Classify the current market regime: TREND_UP, TREND_DOWN, or RANGING.

    Uses ADX, regime_score (EMA50 slope × ADX), and Keltner squeeze.
    A professional trader adapts strategy to regime — they don't trade
    range-bound markets with trend-following entries.

    Returns: 'TREND_UP' | 'TREND_DOWN' | 'RANGING'
    """
    adx        = float(last.get("adx", 0.0))
    regime_s   = float(last.get("regime_score", 0.0))
    kc_squeeze = float(last.get("kc_squeeze", 0.0))
    adx_min    = cfg.get("adx_min", 18.0)

    # During a squeeze, market is coiling — treat as ranging until breakout
    if kc_squeeze > 0.5 and adx < adx_min:
        return "RANGING"

    if adx < adx_min:
        return "RANGING"

    if regime_s > 0.15:
        return "TREND_UP"
    if regime_s < -0.15:
        return "TREND_DOWN"
    return "RANGING"


def _fib_score(location, direction: int, cfg: dict) -> float:
    """How well does current price sit on the Fibonacci entry for *direction*?

    Returns 0.0–1.0 or 0.0 when there is no defensible range.

    The mapping is deliberately in *retracement* space, not raw price:

    * For a long, the relevant retracement of the up-leg is ``1 - position``
      (price at the range low is a 100% retracement).
    * For a short it is ``position`` (price at the range high is a 100%
      retracement of the down-leg).

    So the golden 0.618 pocket maps to *opposite* sides of the range for buys
    and sells, which is the point: buying a discount and selling a premium are
    the same rule seen from two directions.

    Price outside the range scores zero. A breakout is not a deep discount —
    that distinction is the whole reason the location layer clamps position
    instead of extrapolating it.
    """
    if location is None or not getattr(location, "is_valid", False):
        return 0.0
    pos = getattr(location, "range_position", None)
    if pos is None:
        return 0.0
    if getattr(location, "below_range", False) or getattr(location, "above_range", False):
        return 0.0

    zone_low = float(cfg.get("fib_zone_low", 0.382))
    zone_high = float(cfg.get("fib_zone_high", 0.786))
    if zone_high <= zone_low:
        return 0.0

    retrace = (1.0 - float(pos)) if direction == 1 else float(pos)
    golden = 0.618
    half_width = max(0.05, (zone_high - zone_low) / 2.0)
    dist = abs(retrace - golden)
    if dist >= half_width:
        return 0.0
    # sqrt falloff: broad credit inside the zone, a sharp peak at 0.618.
    # Fib confluence is a region, not a single tick, and a linear ramp made
    # anything more than a few points from 0.618 worthless.
    return max(0.0, min(1.0, math.sqrt(1.0 - dist / half_width)))


def _score_direction(ai_direction: int, ai_conf: float,
                     m15: pd.DataFrame, h1: pd.DataFrame, h4: pd.DataFrame,
                     direction: int, cfg: dict, location=None, analog=None, scalp=None,
                     nn=None) -> float:
    """Total confluence score (0-100) for the given direction.

    The score is a fixed 100-point budget split between evidence sources. The
    split is configurable from the dashboard, but the *total* never changes, so
    ``min_signal_score`` keeps meaning "percent of available evidence".

      AI ensemble   45 pts  — the most predictive single component
      Trend        30 pts  — 2/3 H4 (higher timeframe), 1/3 H1
      Momentum     15 pts  — RSI / MACD / Stoch confluence
      Entry quality 10 pts — pullback-to-value (EMA21/50), pinbar
      Fibonacci     0 pts  — off by default in the budget; takes its share
                             from the total when ``fib_enabled``

    Neural net     ``nn_weight`` (15) pts — only while a saved model with a MEASURED
                             positive out-of-sample edge is confident; otherwise absent.
    Scalping       ``scalp_weight`` (15) pts — only while a PROVEN scalping strategy
                             has a live signal; an opposing live signal scores 0.
    History repeats ``analog_weight`` (12) pts — only while the engine is voting.
                             An abstaining or disabled engine takes NO share, so
                             the other components are scaled exactly as before.

    With ``fib_enabled`` true and ``fib_weight`` at 10, every component is
    scaled by 100/110 so the sum is still 100. When it is false the weights are
    exactly the historical 45/30/15/10, which keeps backtests comparable.

    Volume is folded into the regime context rather than scored separately;
    it was previously too loosely correlated with direction to merit 10pts.
    """
    last       = m15.iloc[-1]
    adx_val    = float(last.get("adx", 0.0))
    adx_strong = cfg.get("adx_strong", 30)

    # --- component budget ------------------------------------------------
    ai_w    = 45.0
    trend_w = max(0.0, float(cfg.get("trend_weight", 30.0)))
    mom_w   = max(0.0, float(cfg.get("momentum_weight", 15.0)))
    entry_w = 10.0
    fib_w   = max(0.0, float(cfg.get("fib_weight", 10.0))) if cfg.get("fib_enabled", True) else 0.0
    analog_w = 0.0
    if (analog is not None and not getattr(analog, "abstained", True)
            and cfg.get("analog_enabled", True)):
        analog_w = max(0.0, float(cfg.get("analog_weight", 12.0)))
    scalp_w, scalp_share = 0.0, None
    if scalp and cfg.get("scalp_enabled", True) and _scalp_support is not None:
        scalp_share = _scalp_support(scalp, direction)
        if scalp_share is not None:
            # Auto-strategy weighting: dynamically adjust weight based on proven strategies
            # Count proven strategies and total edge from scalp votes
            proven_count = 0
            total_edge = 0.0
            if hasattr(scalp, 'votes') and scalp.votes:
                for v in scalp.votes:
                    if getattr(v, 'proven', False):
                        proven_count += 1
                    if hasattr(v, 'edge') and v.edge is not None:
                        total_edge += abs(v.edge)
            # Base weight from config
            base_weight = max(0.0, float(cfg.get("scalp_weight", 15.0)))
            # Auto-scale: 1.0 base, +0.5 per proven strategy, +0.5 per 0.5 edge magnitude
            strategy_bonus = min(2.0, proven_count * 0.5)
            edge_bonus = min(2.0, total_edge * 2.0)
            # Strategy group weights
            group_weights = {
                "price_action": 1.0,
                "smc": 1.2,
                "ict": 1.2,
                "indicators": 0.9,
                "session": 0.8,
                "volume": 0.9,
                "events": 0.5,
            }
            # Group bonus: each proven strategy contributes its group's multiplier * 0.1
            group_bonus = 0.0
            if hasattr(scalp, 'votes') and scalp.votes:
                for v in scalp.votes:
                    if getattr(v, 'proven', False):
                        strat_name = getattr(v, 'name', '')
                        group = "price_action"
                        if "smc" in strat_name.lower() or "ict" in strat_name.lower():
                            group = "smc"
                        elif "indicator" in strat_name.lower():
                            group = "indicators"
                        elif "session" in strat_name.lower():
                            group = "session"
                        elif "volume" in strat_name.lower():
                            group = "volume"
                        elif "event" in strat_name.lower():
                            group = "events"
                        group_bonus += group_weights.get(group, 1.0) * 0.1
            # Combined weight
            scalp_w = base_weight * (1.0 + strategy_bonus + edge_bonus + group_bonus)
            # Cap at reasonable maximum
            scalp_w = min(scalp_w, 40.0)
            # Floor at minimum weight
            scalp_w = max(scalp_w, 5.0)
            if base_weight <= 0:
                # scalp_weight=0 means "component off", not "minimum weight":
                # it must contribute no points and must not renormalise the
                # other components. (The auto-weight floor above used to turn
                # an explicit 0 into 5 pts.)
                scalp_w, scalp_share = 0.0, None
    nn_w = 0.0
    if (nn is not None and getattr(nn, "direction", 0) != 0 and cfg.get("nn_enabled", True)):
        nn_w = max(0.0, float(cfg.get("nn_weight", 15.0)))
    nominal = ai_w + trend_w + mom_w + entry_w + fib_w + analog_w + scalp_w + nn_w
    factor  = (100.0 / nominal) if nominal > 0 else 0.0

    # AI component: 0..ai_w
    if ai_direction == direction:
        ai_pts = ai_conf * ai_w
    elif ai_direction == -direction:
        ai_pts = 0.0
    else:
        ai_pts = 0.30 * ai_w  # uncertain: 30% of the available AI weight

    # Trend component: H4 carries twice the weight of H1.
    h1_w = trend_w / 3.0
    h4_w = trend_w * 2.0 / 3.0
    h1_s = _trend_score(h1, direction)
    h4_s = _trend_score(h4, direction)
    trend = h1_s * h1_w + h4_s * h4_w

    # ADX boost: strong trends get up to +25% on the trend component, capped
    # at the trend budget so it can never manufacture points from nothing.
    if adx_val >= adx_strong and trend_w > 0:
        trend = min(trend_w, trend * (1.0 + (adx_val - adx_strong) / 50.0))

    momentum = _momentum_score(last, direction) * mom_w
    entry    = _entry_quality_score(last) * entry_w
    fib      = _fib_score(location, direction, cfg) * fib_w

    analog_pts = 0.0
    if analog_w > 0:
        if analog.direction == direction:
            analog_pts = analog_w * float(analog.strength)
        elif analog.direction == 0:
            analog_pts = 0.30 * analog_w     # proven, but no call on this bar: neutral
        # analog.direction == -direction: the analogues disagree -> 0 points

    scalp_pts = scalp_w * scalp_share if scalp_w > 0 else 0.0

    nn_pts = 0.0
    if nn_w > 0 and nn.direction == direction:
        nn_pts = nn_w * float(nn.confidence)         # opposing the network scores 0 points

    return (ai_pts + trend + momentum + entry + fib + analog_pts + scalp_pts + nn_pts) * factor


# ---------------------------------------------------------------------------
# Risk helpers
# ---------------------------------------------------------------------------

def _risk_scale(adx: float, cfg: dict) -> float:
    lo     = cfg.get("min_risk_scale", 0.5)
    hi     = cfg.get("max_risk_scale", 1.5)
    lo_adx = cfg.get("adx_min", 20)
    hi_adx = cfg.get("adx_strong", 30) + 20
    if adx <= lo_adx:
        return lo
    if adx >= hi_adx:
        return hi
    return lo + (adx - lo_adx) / (hi_adx - lo_adx) * (hi - lo)


def _sl_modify_allowed(action: str, direction: int, current_sl: float,
                       new_sl: float, atr: float, cfg: dict) -> bool:
    """Should this proposed stop change be sent to the broker?

    Two rules, both in the safe direction:

    * **Never loosen.** For a buy the new stop must be strictly higher than
      the current one (a current stop of ``0`` means "none set", so any stop
      is an improvement). For a sell it must be strictly lower.
    * **Minimum real improvement.** The structure anchor is a rolling 5-bar
      swing and ATR is recomputed each bar, so without a floor the ratchet
      fires on ~0.01 price-unit drift: one broker round-trip per bar, each a
      chance to hit a requote, an invalid-stops rejection or a rate limit.
      ``min_sl_step_atr=0`` restores the every-move behaviour.

    ``MOVE_TO_BREAKEVEN`` / ``SECURE_PROFIT`` bypass the step floor: those are
    state changes (risk-free / locked profit), not anchor drift, and must land
    even when the move is small.

    This is a pure function on purpose — the "never widen a stop" class of bug
    is the most expensive one in the file and the easiest to test in isolation.
    """
    if new_sl is None:
        return False
    new_sl = float(new_sl)
    current_sl = float(current_sl or 0.0)
    eps = 1e-9
    if current_sl > 0.0:
        if direction == 1 and not (new_sl > current_sl + eps):
            return False
        if direction != 1 and not (new_sl < current_sl - eps):
            return False
    if action in ("MOVE_TO_BREAKEVEN", "SECURE_PROFIT"):
        return True
    min_step = float(cfg.get("min_sl_step_atr", 0.05) or 0.0) * float(atr or 0.0)
    return abs(new_sl - current_sl) >= (min_step - eps)


def _size_lot(account_equity, sl_dist_price, tick_size, tick_value,
              vol_min, vol_max, vol_step, cfg, adx=0.0, ai_conf=0.0,
              size_multiplier=1.0):
    scale    = _risk_scale(adx, cfg) if cfg.get("dynamic_risk") else 1.0
    # --- AI CONFIDENCE SIZING -------------------------------------------
    # `ai_conf` is now a CALIBRATED probability (see AIEnsemble.predict),
    # so it can be compared against a confidence level directly. Size is
    # driven by the model's EDGE over a coin flip, not by how sure the model
    # sounds: a model that is confidently wrong is the expensive case, and an
    # unvalidated confidence must never be allowed to upsize a position.
    high_tier = cfg.get("ai_size_high_conf", 0.85 if _IS_AGGRESSIVE else 0.60)
    low_tier  = cfg.get("ai_size_low_conf", 0.60)
    edge      = ai_conf - 0.5
    min_edge  = cfg.get("ai_min_edge_for_size_up", 0.10)

    if ai_conf >= high_tier and edge >= min_edge:
        scale *= 1.5
    elif 0.5 < ai_conf <= low_tier:
        # A weak AI opinion halves the size. Exactly 0.5 is NO opinion (AI off or
        # neutralised by its edge gate): it must not shrink every trade.
        scale *= 0.5
    # Capital-preservation ladder: the caller halves size once the day's
    # drawdown has consumed half the daily budget.
    scale *= max(0.0, float(size_multiplier))
    risk_amt = account_equity * cfg["risk_per_trade"] * scale

    if _size_within_budget is None:  # pragma: no cover - import fallback
        sl_ticks = sl_dist_price / (tick_size + 1e-10)
        rpl      = sl_ticks * tick_value
        if rpl <= 0:
            return vol_min
        raw = risk_amt / rpl
        vol = math.floor(raw / vol_step) * vol_step
        return max(vol_min, min(vol, vol_max))

    # Returns None ("cannot size") instead of silently using the minimum lot
    # when broker data is unusable, and when max_risk_overshoot is set and the
    # minimum lot would risk more than that multiple of the budget.
    result = _size_within_budget(
        risk_amt, sl_dist_price, tick_size, tick_value,
        vol_min, vol_max, vol_step,
        max_overshoot=float(cfg.get("max_risk_overshoot", 0.0) or 0.0),
    )
    if result.volume is None:
        logger.warning("Entry refused: %s", result.reason)
        return None
    if result.forced_min_lot and account_equity > 0:
        logger.info(
            "Minimum lot %s risks %.2f (%.2f%% of equity) against a %.2f budget "
            "(%.2f%% configured)",
            result.volume, result.risk_amount,
            100.0 * result.risk_amount / account_equity, result.budget,
            100.0 * result.budget / account_equity)
    return result.volume


# ---------------------------------------------------------------------------
# Main bot class
# ---------------------------------------------------------------------------

# How many recent closed trades the streak brake looks back over. The brake
# only ever reads the unbroken run at the end, so a short window is enough.
_STREAK_HISTORY = 20


class StandaloneAIBot:
    """Single-symbol AI trading bot with close + trailing management."""

    def __init__(self, cfg: dict):
        self.cfg            = cfg
        self.notifier       = Notifier(cfg)
        # Daily profit-target state machine (core/risk/daily_state.py). None when
        # the module could not be imported: then only the legacy money lock runs.
        self._day_tracker   = (_DailyTargetTracker(
            cfg.get("daily_profit_target_money", 0.0),
            cfg.get("profit_lock_buffer_usd", 0.0),
            cfg.get("daily_lock_action", "close"),
        ) if _DailyTargetTracker is not None else None)
        self.ai: Optional[AIEnsemble] = None
        self.running        = False
        self.last_bar_time  = None
        self.start_balance  = 0.0
        self.daily_start    = 0.0
        self.daily_date: Optional[date] = None
        self.trades_today   = 0
        self.trade_date: Optional[date] = None
        self._partial_stages: dict = {}   # ticket -> set of stage numbers done
        self._peak_profit: dict = {}      # ticket -> peak favourable move (price units), POWER-UP (B)
        self._manual_sltp_failed: dict = {} # ticket -> epoch timestamp of last failed modification
        self._dd_positions_closed = False # one-shot equity protect close
        self._loosen_logged: dict = {}    # ticket -> last time a refused loosening was logged
        self._analog_engine = None        # "history repeats" engine, built on first use
        self._analog_key = None
        self._analog_failed = False
        self._scalp_engine = None         # scalping engine, built on first use
        self._scalp_key = None
        self._scalp_failed = False
        self._scalp_proven: tuple = ()
        self._panel_builder = None        # all-strategy panel (information only)
        self._panel_bar = None            # newest M15 bar the panel was built for
        self._panel_thread = None
        self._strategy_panels: dict = {}  # timeframe -> panel dict
        self._nn_predictor = None         # neural-network predictor, built on first use
        self._last_nn = None              # newest NN signal (direction, confidence)
        self._nn_key = None
        self._nn_failed = False
        self._nn_note = None
        self._track: dict = {}            # ticket -> how far the trade has run (for TRADE END)
        self._bar_counter = 0             # closed bars evaluated since start
        self._demo_guard_logged = 0.0     # last time the demo-only guard logged a refusal
        self._cooldown = _DirectionCooldown() if _DirectionCooldown is not None else None
        self._daily_dd_logged = False     # log the daily-cap warning once per day, not every tick
        self._weekly_halt_done = False
        self._daily_halt_done = False
        self._equity_halt_done = False
        # --- smarter manual trade intelligence ---
        self._manual_intel: dict = {}
        self._manual_flip_count: dict = {}
        self._manual_last_intel_bar: dict = {}

        # --- persisted risk state ------------------------------------------
        # The daily guard, the trade counter and the loss streak used to be
        # RAM-only, so restarting the bot at 14:00 after a bad morning reset
        # the daily start equity and re-armed the *entire* daily loss budget.
        # These fields are mirrored to data/state/risk_<symbol>.json on every
        # change and restored in connect().
        self._consecutive_losses = 0
        self._cooldown_until: Optional[datetime] = None
        self._peak_equity = 0.0
        #: Newest broker balance operation already applied to the peak.
        self._last_balance_deal_ts: Optional[str] = None
        self._week_start_equity = 0.0
        self._week_key: Optional[str] = None
        self._halt_reason: Optional[str] = None
        self._risk_state_path: Optional[str] = None
        # Recent closed-trade P&L, oldest first, for the losing-streak brake.
        self._recent_pnls: list = self._load_recent_pnls()

        # --- GUI hook: thread-safe status snapshot. Only this bot thread
        # ever writes to it; any other thread (e.g. a GUI) should only read
        # it via get_status() and must never call MT5 functions itself. ---
        self._status_lock = threading.Lock()
        self.status: dict = {
            "connected": False, "balance": 0.0, "equity": 0.0,
            "open_positions": 0, "trades_today": 0,
            "last_bar": None, "last_direction": 0,
            "last_score": 0.0, "last_ai_conf": 0.0, "last_signal": "",
            # --- RESULTS / performance tracking (session, since bot start) ---
            "closed_trades": 0, "wins": 0, "losses": 0, "breakeven_trades": 0,
            "total_pnl": 0.0, "best_trade": 0.0, "worst_trade": 0.0,
            "win_rate": 0.0, "start_equity": 0.0,
        }

        # --- indicator caches: only recomputed when a new closed bar
        # actually appears, instead of on every 0.5s loop tick ---
        self._m15_bar_time  = None
        self._m15p_cache: Optional[pd.DataFrame] = None
        self._h1_bar_time   = None
        self._h1p_cache: Optional[pd.DataFrame] = None
        self._reconnect_backoff = 5  # seconds, grows on repeated failures

        # --- market location cache. Same rule as the indicator caches: the
        # location can only change when a new bar closes, and recomputing it on
        # every 0.5s loop tick would be pure waste. ---
        self._location_cache = None
        self._location_bar_time = None
        self._sltp_reasoner = None

    # --------------------------------------------------------------
    def _location_for(self, m15p: pd.DataFrame):
        """
        Market location for the latest closed bar, cached per bar.

        Returns ``None`` whenever a location cannot be produced — unavailable
        layer, insufficient history, malformed frame, or an internal error.
        Callers must treat ``None`` as "no opinion" and fall back to their
        previous behaviour. It is deliberately never a fabricated default:
        guessing a location would veto real trades on invented data.

        This method must never raise into the main loop. A live bot must not
        die because an analysis helper had a bad bar.
        """
        if not _LOCATION_AVAILABLE or _analyse_location is None:
            return None
        if m15p is None or getattr(m15p, "empty", True):
            return None

        try:
            bar_time = m15p.index[-1]
        except Exception:
            return None

        if bar_time == self._location_bar_time and self._location_cache is not None:
            return self._location_cache

        min_bars = self.cfg.get("location_min_bars", 60)
        if len(m15p) < min_bars:
            return None

        tick_size = None
        try:
            info = mt5.symbol_info(self.cfg["symbol"])
            if info is not None:
                raw = (getattr(info, "trade_tick_size", None)
                       or getattr(info, "point", None))
                # Broker metadata is untrusted: a stub or a partially
                # initialised client can return a non-numeric object here, which
                # would otherwise propagate into the snapping arithmetic and
                # silently cost us the whole location read.
                try:
                    candidate = float(raw)
                    tick_size = candidate if candidate > 0 else None
                except (TypeError, ValueError):
                    tick_size = None
        except Exception:
            tick_size = None

        try:
            location = _analyse_location(m15p, tick_size=tick_size)
        except Exception as exc:
            logger.warning("Location analysis failed for %s: %r — continuing without it",
                           self.cfg["symbol"], exc)
            return None

        self._location_bar_time = bar_time
        self._location_cache = location
        return location

    def _get_sltp_reasoner(self):
        """Lazy initializer for the DynamicSLTPReasoner engine."""
        if self._sltp_reasoner is None and _DYNAMIC_SLTP_AVAILABLE:
            try:
                p_name = self.cfg.get("llm_provider", "none")
                b_url = self.cfg.get("local_llm_url", "http://localhost:1234/v1")
                model_name = self.cfg.get("local_llm_model", "")
                provider = _get_llm_provider(
                    provider_name=p_name,
                    base_url=b_url,
                    model=model_name,
                    timeout=float(self.cfg.get("local_llm_timeout", 3.0)),
                    api_key=self.cfg.get("local_llm_api_key", ""),
                )
                self._sltp_reasoner = _DynamicSLTPReasoner(provider=provider, config=self.cfg)
                if provider is None:
                    # No LLM configured. The reasoner still plans stops and
                    # targets from structure; it just gets no AI refinement.
                    logger.info("[%s] Dynamic SL/TP Reasoner initialized with no LLM "
                                "(provider=%s): structural stops and targets only, "
                                "no AI opinion.", self.cfg.get("symbol", ""), p_name)
                else:
                    logger.info("[%s] Dynamic AI SL/TP Reasoner initialized (provider=%s, url=%s)",
                                self.cfg.get("symbol", ""), p_name, b_url)
                    try:
                        provider.generate("ping", "Reply with {\"status\":\"ok\"}", json_mode=True)
                        logger.info("[%s] 🧠 LLM connected successfully at %s", self.cfg.get("symbol", ""), b_url)
                    except Exception as ping_err:
                        logger.warning("[%s] ⚠️ LLM ping to %s failed: %s — trades will run on "
                                       "technical confluence alone until it responds.",
                                       self.cfg.get("symbol", ""), b_url, ping_err)
            except Exception as exc:
                logger.warning("[%s] Failed to initialize DynamicSLTPReasoner: %r",
                               self.cfg.get("symbol", ""), exc)
                self._sltp_reasoner = None
        return self._sltp_reasoner

    # --------------------------------------------------------------
    def get_status(self) -> dict:
        """Thread-safe snapshot of the bot's current state, for GUIs/monitors."""
        with self._status_lock:
            return dict(self.status)

    def _update_status(self, **kwargs) -> None:
        with self._status_lock:
            self.status.update(kwargs)

    def _load_recent_pnls(self) -> list:
        """Last closed-trade P&L for this symbol, oldest first.

        Seeds the streak brake after a restart. Without it, a bot restarted in
        the middle of a losing streak would size its first trades at full size.
        """
        db_path = _get_sqlite_db_path()
        if not os.path.exists(db_path):
            return []
        try:
            import sqlite3
            conn = sqlite3.connect(db_path, timeout=10.0)
            try:
                rows = conn.execute(
                    "SELECT pnl FROM trades WHERE symbol = ? ORDER BY id DESC LIMIT ?",
                    (self.cfg.get("symbol", ""), _STREAK_HISTORY)).fetchall()
            finally:
                conn.close()
        except Exception:
            # No trades table yet, or the database is unreadable: start with an
            # empty history rather than refuse to trade.
            return []
        return [float(r[0]) for r in reversed(rows)]

    def _streak_size_factor(self) -> float:
        """Size multiplier from the losing streak. 1.0 unless streak_sizing is on."""
        if not self.cfg.get("streak_sizing") or _streak_multiplier is None:
            return 1.0
        with self._status_lock:
            pnls = list(self._recent_pnls)
        return _streak_multiplier(pnls)

    def _progression_size_factor(self) -> tuple:
        """(multiplier, reason) from SIZING_PROGRESSION. (1.0, "") when off."""
        mode = str(self.cfg.get("sizing_progression", "off") or "off").lower()
        if mode == "off" or _progression_multiplier is None:
            return 1.0, ""
        with self._status_lock:
            pnls = list(self._recent_pnls)
        try:
            return _progression_multiplier(
                mode, pnls,
                factor=float(self.cfg.get("progression_factor", 2.0)),
                max_steps=int(self.cfg.get("progression_max_steps", 3)),
                max_mult=float(self.cfg.get("progression_max_mult", 4.0)),
                risk_per_trade=float(self.cfg.get("risk_per_trade", 0.01)),
                kelly_fraction_=float(self.cfg.get("kelly_fraction", 0.25)),
                kelly_min_trades=int(self.cfg.get("kelly_min_trades", 30)))
        except Exception as exc:                     # a bad setting never sizes UP
            logger.warning("Size progression skipped: %r", exc)
            return 1.0, ""

    def _maybe_grid_add(self, direction: int, equity: float, m15p, ai_conf: float) -> bool:
        """Grid / DCA: add one position to an open trade that has moved against it.

        Every add uses the FIRST position's stop-loss and take-profit, so nothing
        is ever opened without a stop and no stop is widened. Refused when the
        positions on this symbol are not all on the signal's side, when the
        overall position cap or the daily gates say no, or when all legs stopped
        out together would lose more than ``grid_max_total_risk`` of equity.
        """
        if _grid_add is None:
            return False
        try:
            bot_magic = self.cfg.get("magic_number", 888999)
            sym = self.cfg["symbol"]
            legs = [p for p in self._open_positions()
                    if getattr(p, "magic", 0) == bot_magic and getattr(p, "symbol", sym) == sym]
            if not legs:
                return False
            want = 0 if direction == 1 else 1             # POSITION_TYPE_BUY / _SELL
            if any(int(getattr(p, "type", -1)) != want for p in legs):
                return False
            if self._count_positions() >= self.cfg.get("max_open_pos", 3):
                return False
            if not self._trades_today_ok():
                return False
            allowed, _, gate_reason = self._entry_gate(equity)
            if not allowed:
                logger.info("[%s] Grid add blocked: %s", sym, gate_reason)
                return False
            first = min(legs, key=lambda p: (getattr(p, "time", 0), getattr(p, "ticket", 0)))
            tick = mt5.symbol_info_tick(sym)
            info = mt5.symbol_info(sym)
            if tick is None or info is None:
                return False
            price = float(tick.ask if direction == 1 else tick.bid)
            atr = float(m15p.iloc[-1].get("atr", 0.0) or 0.0)
            plan = _grid_add(direction, float(first.price_open), float(getattr(first, "sl", 0.0) or 0.0),
                             float(getattr(first, "tp", 0.0) or 0.0), price, atr, len(legs),
                             mode=str(self.cfg.get("grid_mode", "off")),
                             spacing_atr=float(self.cfg.get("grid_spacing_atr", 1.0)),
                             max_levels=int(self.cfg.get("grid_max_levels", 3)),
                             dca_scale=float(self.cfg.get("dca_scale", 1.5)))
            if not plan.allowed:
                return False
            base_vol = float(first.volume)
            step = float(getattr(info, "volume_step", 0.01) or 0.01)
            vol = max(float(info.volume_min),
                      min(float(info.volume_max), math.floor(base_vol * plan.size_mult / step) * step))
            ppl = float(info.trade_tick_value) / max(float(info.trade_tick_size), 1e-12)
            all_legs = [(float(p.price_open), float(p.volume)) for p in legs] + [(price, vol)]
            risk = _total_risk_if_stopped(direction, plan.stop, all_legs, ppl)
            cap = equity * float(self.cfg.get("grid_max_total_risk", 0.03))
            if risk > cap:
                logger.info("[%s] Grid add refused: %.2f at risk if the shared stop is hit "
                            "> cap %.2f", sym, risk, cap)
                return False
            logger.warning("[%s] %s, vol=%.2f, shared SL=%.5f, total at risk %.2f",
                           sym, plan.reason, vol, plan.stop, risk)
            return self._send_order(direction, equity, m15p, ai_conf,
                                    fixed_volume=vol, shared_sl=plan.stop, shared_tp=plan.target)
        except Exception as exc:
            logger.warning("Grid add skipped: %r", exc)
            return False

    def _record_trade_result(self, pnl: float, reason: str = "") -> None:
        with self._status_lock:
            self._recent_pnls.append(float(pnl))
            del self._recent_pnls[:-_STREAK_HISTORY]
            self.status["closed_trades"] += 1
            self.status["total_pnl"] += pnl
            if pnl > 1e-9:
                self.status["wins"] += 1
            elif pnl < -1e-9:
                self.status["losses"] += 1
            else:
                self.status["breakeven_trades"] += 1
            self.status["best_trade"] = max(self.status["best_trade"], pnl)
            self.status["worst_trade"] = min(self.status["worst_trade"], pnl)
            
        # 💾 SAVE TO DATABASE
        try:
            import sqlite3
            from datetime import datetime
            db_path = _get_sqlite_db_path()
            parent = os.path.dirname(db_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            conn = sqlite3.connect(db_path, timeout=10.0)
            cursor = conn.cursor()
            cursor.execute('''CREATE TABLE IF NOT EXISTS trades
                            (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                             timestamp TEXT, 
                             symbol TEXT, 
                             pnl REAL,
                             balance REAL)''')
            # Additive migration: a database created before exit_reason existed
            # gets the column here. The error on an already-migrated database is expected.
            try:
                cursor.execute("ALTER TABLE trades ADD COLUMN exit_reason TEXT")
            except sqlite3.OperationalError:
                pass
            cursor.execute("INSERT INTO trades (timestamp, symbol, pnl, balance, exit_reason) VALUES (?, ?, ?, ?, ?)",
                         (datetime.now().isoformat(), self.cfg["symbol"], pnl,
                          self.status.get("balance", 0.0), str(reason or "")))
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error("Failed to save trade to DB: %s", e)

        # Trade journal CSV (offline review)
        try:
            import csv
            journal_path = os.path.join(os.path.dirname(_get_sqlite_db_path()), "journal.csv")
            write_header = not os.path.exists(journal_path)
            with open(journal_path, "a", newline="", encoding="utf-8") as jf:
                w = csv.writer(jf)
                if write_header:
                    w.writerow(["timestamp", "symbol", "pnl", "balance", "exit_reason", "location_bias"])
                w.writerow([datetime.now().isoformat(), self.cfg.get("symbol"), pnl,
                            self.status.get("balance", 0.0), str(reason or ""),
                            self.status.get("locBias", "")])
        except Exception as e:
            logger.debug("journal csv write failed: %s", e)
            
        with self._status_lock:
            decided = self.status["wins"] + self.status["losses"]
            self.status["win_rate"] = (self.status["wins"] / decided * 100.0) if decided else 0.0

        # --- loss-streak circuit breaker ---------------------------------
        # Consecutive losses are usually one regime, not N independent
        # accidents. Pausing forces a re-evaluation instead of letting the bot
        # average down into the same bad tape.
        if pnl < -1e-9:
            self._consecutive_losses += 1
            limit = int(self.cfg.get("max_consecutive_losses", 4) or 0)
            if limit > 0 and self._consecutive_losses >= limit:
                minutes = int(self.cfg.get("loss_streak_cooldown_minutes", 60) or 0)
                if minutes > 0:
                    self._cooldown_until = datetime.utcnow() + timedelta(minutes=minutes)
                    msg = (f"🧊 {self._consecutive_losses} consecutive losses – "
                           f"new entries paused for {minutes} min")
                    logger.warning(msg)
                    self.notifier.send(msg)
                self._consecutive_losses = 0
        elif pnl > 1e-9:
            self._consecutive_losses = 0
        self._persist_risk_state()

    # --------------------------------------------------------------
    def _account_allowed(self, acc) -> bool:
        """False only when REQUIRE_DEMO_ACCOUNT is on and ``acc`` is not a demo account."""
        if not self.cfg.get("require_demo_account", False):
            return True
        demo = getattr(mt5, "ACCOUNT_TRADE_MODE_DEMO", 0)
        return acc is not None and getattr(acc, "trade_mode", None) == demo

    def connect(self) -> bool:
        # FORCE EMPTY kwargs to force connection to the currently running terminal
        kwargs   = {"timeout": 60_000}
        
        logger.info("Initialising MT5...")
        if not mt5.initialize(**kwargs):
            logger.error("MT5 init failed: %s", mt5.last_error())
            return False
            
        acc = mt5.account_info()
        # _env_login() returns None (not 0) when unset, so normalise to 0 here.
        target_account = self.cfg.get("account") or 0
        
        if acc is not None and (target_account <= 0 or acc.login == target_account):
            logger.info("Already logged in to terminal account %s. Bypassing login step.", acc.login)
            self.cfg["account"] = acc.login
            ok = True
        elif target_account <= 0:
            logger.error(
                "MT5 login failed: no MT5_LOGIN configured and terminal is not logged into an active account. "
                "Please configure MT5_LOGIN/MT5_PASSWORD/MT5_SERVER in .env or log into MetaTrader 5 manually."
            )
            ok = False
        elif not self.cfg.get("password") or not self.cfg.get("server"):
            # Never call mt5.login() with a None credential: it produces a
            # confusing retcode instead of a clear configuration error.
            logger.error(
                "MT5 login failed: MT5_LOGIN is set (%s) but MT5_PASSWORD/MT5_SERVER are not. "
                "Refusing to attempt login with incomplete credentials.",
                target_account,
            )
            ok = False
        else:
            logger.info("Logging into %s...", target_account)
            ok = mt5.login(
                target_account,
                password=self.cfg["password"],
                server=self.cfg["server"],
            )
            
        if ok:
            acc = mt5.account_info()
            if not self._account_allowed(acc):
                logger.error(
                    "REQUIRE_DEMO_ACCOUNT is on but account %s is not a demo account "
                    "(trade_mode=%s). Refusing to trade on it.",
                    getattr(acc, "login", "?"), getattr(acc, "trade_mode", "unknown"))
                self._update_status(connected=False)
                return False
            self.start_balance = acc.balance if acc else 0.0
            current_equity     = acc.equity  if acc else 0.0
            self.daily_date    = date.today()
            # Restore persisted risk state FIRST so the daily guard remembers
            # the previous day's start equity, trade count, cooldown, etc.
            # Only if no same-day state exists will daily_start fall back to
            # current_equity below.
            self._restore_risk_state(current_equity)
            # A restart must not re-arm today's loss budget or forget a
            # loss-streak cooldown. Same-day state wins; a stale day rolls
            # over naturally on the next _daily_dd_ok() call.
            if self.daily_start <= 0:
                self.daily_start = current_equity
            # A deposit raises equity without a trade. With a flat account and
            # no trades today it can only be external cash, so rebase the daily
            # baseline: otherwise equity - daily_start looks like profit and
            # latches the daily profit target, blocking every entry for the
            # rest of the day. Never rebase once a trade or position exists —
            # then profit and a deposit are indistinguishable and moving the
            # baseline would erase a real result. core/risk/baseline.py is
            # deliberately conservative about exactly this.
            if _deposit_baseline_adjustment is not None:
                try:
                    open_count = len(mt5.positions_get() or [])
                except Exception:
                    open_count = None  # unknown -> fail closed, no rebase
                adjustment = _deposit_baseline_adjustment(
                    self.daily_start, current_equity, self.start_balance,
                    self.trades_today, open_count,
                )
                if adjustment > 0:
                    old_start = self.daily_start
                    self.daily_start += adjustment
                    logger.warning(
                        "[%s] External deposit of %.2f detected on a flat account with "
                        "no trades today; daily baseline %.2f -> %.2f",
                        self.cfg.get("symbol"), adjustment, old_start, self.daily_start)
                    try:
                        self.notifier.send(
                            f"💰 {self.cfg.get('symbol')}: external deposit {adjustment:+.2f}; "
                            f"daily baseline rebased to {self.daily_start:.2f}")
                    except Exception:
                        pass
                    self._persist_risk_state()
            # The mirror image: cash taken OUT lowers equity without a losing
            # trade, so the peak-to-trough reference has to follow it down or
            # the total-drawdown ceiling halts the bot for good. Driven by the
            # broker's balance operations, never by a fall in equity, because
            # a loss and a withdrawal look identical from equity alone.
            self._rebase_peak_after_withdrawal(current_equity)
            # Log the account's CURRENT equity. _restore_risk_state may have
            # replaced daily_start with the morning's value, which used to be
            # printed here as "equity" and looked like an unexplained loss.
            logger.info("Connected: balance=%.2f equity=%.2f (day started at %.2f)",
                        self.start_balance, current_equity, self.daily_start)
            self._update_status(connected=True, balance=self.start_balance,
                                 equity=current_equity, start_equity=self.daily_start)
        else:
            logger.error("MT5 login failed: %s", mt5.last_error())
            self._update_status(connected=False)
        return ok

    def _ensure_connected(self) -> bool:
        """Detect a dropped MT5 session/terminal and reconnect with backoff.
        Returns True once (re)connected, False if it should keep retrying."""
        term = mt5.terminal_info()
        acc  = mt5.account_info()
        if term is not None and acc is not None:
            self._reconnect_backoff = 5
            return True
        logger.warning("MT5 session appears down – attempting reconnect…")
        mt5.shutdown()
        if self.connect():
            self._reconnect_backoff = 5
            return True
        logger.warning("Reconnect failed, retrying in %ss", self._reconnect_backoff)
        time.sleep(self._reconnect_backoff)
        self._reconnect_backoff = min(self._reconnect_backoff * 2, 120)
        return False

    # --------------------------------------------------------------
    # Persisted risk state + capital-preservation ladder
    # --------------------------------------------------------------
    def _risk_state_file(self) -> str:
        if self._risk_state_path is None:
            base = os.getenv("RISK_STATE_DIR", os.path.join("data", "state"))
            self._risk_state_path = _risk_state_path(base, self.cfg.get("symbol", "unknown"))
        return self._risk_state_path

    def _withdrawals_since_last_check(self) -> tuple:
        """(withdrawn, newest_ts) from the broker's balance operations.

        A withdrawal shows up as a ``DEAL_TYPE_BALANCE`` deal with a negative
        profit. That is the only signal that distinguishes cash leaving the
        account from a losing trade — equity alone cannot, which is why this
        reads the broker's ledger instead of inferring anything.

        Returns ``(0.0, marker)`` and does **not** look backwards on the first
        run: without a stored marker the whole deposit/withdrawal history would
        be applied at once and walk the peak down to today's equity. Returns
        ``(0.0, None)`` when the history cannot be read, so an unreadable
        terminal fails closed and leaves the peak alone.
        """
        now_iso = datetime.now().isoformat(timespec="seconds")
        if self._last_balance_deal_ts is None:
            # First run on this account: establish the marker, rebase nothing.
            return 0.0, now_iso
        try:
            since = datetime.fromisoformat(self._last_balance_deal_ts)
        except (TypeError, ValueError):
            return 0.0, now_iso

        try:
            deals = mt5.history_deals_get(since, datetime.now())
        except Exception as exc:  # pragma: no cover - broker/terminal dependent
            logger.debug("balance-deal history unavailable: %s", exc)
            return 0.0, None
        if deals is None:
            return 0.0, None

        balance_type = getattr(mt5, "DEAL_TYPE_BALANCE", 2)
        withdrawn = 0.0
        newest = since
        for d in deals:
            if getattr(d, "type", None) != balance_type:
                continue
            profit = float(getattr(d, "profit", 0.0) or 0.0)
            stamp = datetime.fromtimestamp(int(getattr(d, "time", 0) or 0))
            if stamp <= since:
                continue           # already accounted for
            newest = max(newest, stamp)
            if profit < 0:
                withdrawn += -profit
        return withdrawn, newest.isoformat(timespec="seconds")

    def _rebase_peak_after_withdrawal(self, equity: float) -> None:
        """Lower the peak by any cash withdrawn since the last check.

        Without this a withdrawal is read as a peak-to-trough drawdown and
        hard-halts the bot: taking 1000 out of a 1500 account shows as 66%
        against a 20% ceiling, and only a manual reset clears it. Only
        *withdrawals* move the peak, only downward, and never below current
        equity — a deposit must not manufacture fresh drawdown headroom.
        """
        if _withdrawal_peak_reduction is None:
            return
        try:
            withdrawn, newest = self._withdrawals_since_last_check()
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("withdrawal check skipped: %s", exc)
            return
        if newest is None:
            return                      # unreadable history: leave the peak alone

        reduction = _withdrawal_peak_reduction(self._peak_equity, equity, withdrawn)
        self._last_balance_deal_ts = newest
        if reduction <= 0:
            self._persist_risk_state()
            return

        old_peak = self._peak_equity
        self._peak_equity = max(float(equity or 0.0), old_peak - reduction)
        # The weekly ceiling is measured the same way and would re-arm on the
        # next tick otherwise, exactly as reset_risk_halt documents.
        self._week_key = None
        if self._halt_reason and "total DD" in str(self._halt_reason):
            logger.warning("[%s] clearing total-drawdown halt: it was caused by a withdrawal",
                           self.cfg.get("symbol"))
            self._halt_reason = None
        logger.warning(
            "[%s] External withdrawal of %.2f detected; drawdown peak %.2f -> %.2f "
            "(equity %.2f). Total-drawdown ceiling re-based on the smaller account.",
            self.cfg.get("symbol"), withdrawn, old_peak, self._peak_equity, equity)
        try:
            self.notifier.send(
                f"🏦 {self.cfg.get('symbol')}: external withdrawal {withdrawn:.2f}; "
                f"drawdown peak rebased {old_peak:.2f} -> {self._peak_equity:.2f}")
        except Exception:
            pass
        self._persist_risk_state()

    def _persist_risk_state(self) -> None:
        """Mirror the in-memory guard to disk. Never raises."""
        if not _RISK_STATE_AVAILABLE:
            return
        try:
            state = _RiskState(
                daily_date=self.daily_date.isoformat() if self.daily_date else None,
                daily_start_equity=float(self.daily_start or 0.0),
                trade_date=self.trade_date.isoformat() if self.trade_date else None,
                trades_today=int(self.trades_today or 0),
                dd_positions_closed=bool(self._dd_positions_closed),
                consecutive_losses=int(self._consecutive_losses or 0),
                cooldown_until=self._cooldown_until.isoformat() if self._cooldown_until else None,
                peak_equity=float(self._peak_equity or 0.0),
                week_key=self._week_key,
                week_start_equity=float(self._week_start_equity or 0.0),
                halted_reason=self._halt_reason,
                last_balance_deal_ts=self._last_balance_deal_ts,
            )
            _save_risk_state(self._risk_state_file(), state)
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("risk state persist skipped: %s", exc)

    def _restore_risk_state(self, equity: float) -> None:
        """Rehydrate the guard after a restart.

        Same-day state always wins over the freshly-read equity, because that
        is the entire point: the daily start is the reference the loss budget
        is measured from, not "whatever the equity happened to be when the
        process restarted".
        """
        if not _RISK_STATE_AVAILABLE:
            return
        path = self._risk_state_file()
        if _inspect_risk_state is not None:
            # An unreadable file may have held a drawdown halt. Loading it as a
            # blank state cleared that halt (fail open). Block NEW entries until
            # an operator resets; open positions are still managed.
            st, problem = _inspect_risk_state(path)
            if problem:
                logger.error("[%s] risk state file %s is unreadable (%s): new entries are "
                             "BLOCKED until a manual reset (POST /api/config/reset-halt). "
                             "The file is kept as *.corrupt-<time>.",
                             self.cfg.get("symbol"), path, problem)
                _quarantine_risk_state(path, problem)
            self._state_unreadable = _unreadable_state_reason(path)
        else:
            try:
                st = _load_risk_state(path)
            except Exception as exc:  # pragma: no cover - defensive
                logger.debug("risk state restore skipped: %s", exc)
                return

        today = date.today()
        if st.daily_date == today.isoformat() and st.daily_start_equity > 0:
            self.daily_date = today
            self.daily_start = st.daily_start_equity
            self._dd_positions_closed = st.dd_positions_closed
        if st.trade_date == today.isoformat():
            self.trade_date = today
            self.trades_today = st.trades_today

        self._consecutive_losses = int(st.consecutive_losses or 0)
        if st.cooldown_until:
            try:
                self._cooldown_until = datetime.fromisoformat(st.cooldown_until)
            except ValueError:
                self._cooldown_until = None
        # Peak/equity references are never reset downward; a restart is not a
        # new equity high-water mark.
        self._peak_equity = max(float(st.peak_equity or 0.0), float(equity or 0.0))
        self._week_key = st.week_key
        self._week_start_equity = float(st.week_start_equity or 0.0)
        self._halt_reason = st.halted_reason
        if self._halt_reason and self._dd_caps_disabled():
            # Drawdown is switched off (all caps 0), so a halt saved while a
            # cap existed must not survive the restart. Persisting happens on
            # the next risk-state write; dropping it here unblocks entries
            # immediately, which is the whole point of the off-switch.
            logger.warning(
                "[%s] dropping restored halt %r: all drawdown caps are 0 (disabled)",
                self.cfg.get("symbol"), self._halt_reason)
            self._halt_reason = None
        self._last_balance_deal_ts = st.last_balance_deal_ts

        logger.info(
            "[%s] risk state restored: daily_start=%.2f trades_today=%d "
            "peak=%.2f streak=%d halt=%s",
            self.cfg.get("symbol"), self.daily_start, self.trades_today,
            self._peak_equity, self._consecutive_losses, self._halt_reason or "-",
        )

    def reset_risk_halt(self, reason: str = "") -> None:
        """Clear a total-drawdown halt. Deliberately explicit and manual."""
        previous = self._halt_reason or getattr(self, "_state_unreadable", None)
        self._halt_reason = None
        self._state_unreadable = None
        if _clear_unreadable_state is not None and _RISK_STATE_AVAILABLE:
            _clear_unreadable_state(self._risk_state_file())
        self._cooldown_until = None
        self._consecutive_losses = 0
        self._peak_equity = self.start_balance or self.daily_start or 0.0
        # Re-baseline the week at the next tick's equity. Without this a weekly
        # halt re-armed on the very next tick, because the stale week-start
        # equity (e.g. before a withdrawal) still showed the same drawdown.
        self._week_key = None
        self._persist_risk_state()
        logger.warning("Risk halt reset (was: %s) by %s", previous or "-", reason or "operator")

    def _dd_caps_disabled(self) -> bool:
        """True when every drawdown ceiling is 0 (the supported "off" switch).

        With all three caps at 0 there is no drawdown feature left to run: no
        cap can fire, no position is flattened, no entry is blocked. A halt
        persisted by an earlier run is stale config, not a live condition.

        A missing or malformed value is never read as "off": it falls back to
        the safe default, and the caller keeps the ceiling active.
        """
        try:
            return (
                float(self.cfg.get("max_daily_dd", 0.03)) <= 0
                and float(self.cfg.get("max_weekly_dd", 0.08)) <= 0
                and float(self.cfg.get("max_total_dd", 0.20)) <= 0
            )
        except (TypeError, ValueError):
            return False

    def _hard_drawdown_reason(self, equity: float) -> Optional[str]:
        """Weekly / peak-to-trough ceilings.

        These are *hard* stops: they flatten and require a manual reset, which
        is why they are separate from the softer daily ladder. A cap of 0
        disables its ceiling outright.
        """
        if equity <= 0:
            return None

        week_key = date.today().strftime("%G-W%V")
        if self._week_key != week_key:
            self._week_key = week_key
            self._week_start_equity = equity
            if self._halt_reason and self._halt_reason.startswith("weekly"):
                self._halt_reason = None
            self._persist_risk_state()

        if equity > self._peak_equity:
            self._peak_equity = equity

        weekly_cap = float(self.cfg.get("max_weekly_dd", 0.08))
        total_cap = float(self.cfg.get("max_total_dd", 0.20))

        # A stored halt whose ceiling has since been switched off (cap <= 0)
        # is stale by definition. Without this, MAX_WEEKLY_DD=0 left a restored
        # "weekly DD ..." halt in place forever: the re-check below is skipped
        # when the cap is 0, and the halt only self-cleared on a week rollover.
        if self._halt_reason:
            halted = str(self._halt_reason)
            stale = (
                (halted.startswith("weekly") and weekly_cap <= 0)
                or (halted.startswith("total") and total_cap <= 0)
            )
            if stale:
                logger.warning(
                    "[%s] clearing stale halt %r: that drawdown cap is 0 (disabled)",
                    self.cfg.get("symbol"), halted)
                self._halt_reason = None
                self._persist_risk_state()

        if self._dd_caps_disabled():
            return None

        if self._halt_reason and not self._halt_reason.startswith("weekly"):
            return self._halt_reason

        if self._week_start_equity > 0 and weekly_cap > 0:
            wdd = (self._week_start_equity - equity) / self._week_start_equity
            if wdd >= weekly_cap:
                self._halt_reason = (
                    f"weekly DD {wdd*100:.1f}% >= {weekly_cap*100:.1f}%"
                )
                self._persist_risk_state()
                return self._halt_reason

        if self._peak_equity > 0 and total_cap > 0:
            tdd = (self._peak_equity - equity) / self._peak_equity
            if tdd >= total_cap:
                self._halt_reason = (
                    f"total DD {tdd*100:.1f}% >= {total_cap*100:.1f}% (reset required)"
                )
                self._persist_risk_state()
                return self._halt_reason

        return None

    def _news_blackout_reason(self, now: Optional[datetime] = None) -> str:
        """Non-empty while inside a scheduled-news window; "" otherwise.

        Checks the bot's own calendar (built-in releases, plus the auto-fetched
        weekly feed when enabled) and then the user's NEWS_BLACKOUT list.
        """
        now = now or datetime.now(timezone.utc)
        cal = None
        try:
            cal = self._news_calendar()
        except Exception as exc:                          # never block trading on a bug here
            logger.warning("news calendar unavailable: %r", exc)
        if cal is not None:
            try:
                cal.maybe_refresh(now)
                ev = cal.active(now, (),
                                float(self.cfg.get("news_blackout_before_min", 15) or 0),
                                float(self.cfg.get("news_blackout_after_min", 15) or 0),
                                float(self.cfg.get("news_major_before_min", 30) or 0),
                                float(self.cfg.get("news_major_after_min", 60) or 0))
                if ev is not None:
                    return (f"news blackout around {ev.when:%Y-%m-%d %H:%M} UTC "
                            f"({ev.title}, {ev.tier})")
            except Exception as exc:
                logger.warning("news calendar check failed: %r", exc)
        return self._user_news_reason(now)

    def _user_news_reason(self, now: datetime) -> str:
        """The user's NEWS_BLACKOUT list (unchanged behaviour)."""
        text = str(self.cfg.get("news_blackout", "") or "").strip()
        if not text or _news_parse is None:
            return ""
        cached = getattr(self, "_news_cache", None)
        if cached is None or cached[0] != text:
            events, bad = _news_parse(text)
            if bad:
                logger.error("NEWS_BLACKOUT: ignoring unreadable item(s) %s - expected "
                             "'YYYY-MM-DD HH:MM' in UTC", bad)
            self._news_cache = cached = (text, events)
        ev = _news_active_event(now or datetime.now(timezone.utc), cached[1],
                                float(self.cfg.get("news_blackout_before_min", 15) or 0),
                                float(self.cfg.get("news_blackout_after_min", 15) or 0))
        return f"news blackout around {ev:%Y-%m-%d %H:%M} UTC" if ev else ""

    def _news_calendar(self):
        """The shared built-in + auto-fetched calendar, or None when both are off."""
        if _news_shared_calendar is None:
            return None
        builtin = bool(self.cfg.get("news_builtin", True))
        auto = bool(self.cfg.get("news_auto_fetch", False))
        if not builtin and not auto:
            return None
        root = os.path.dirname(os.path.abspath(__file__))
        ccy = tuple(c.strip().upper() for c in str(self.cfg.get("news_currencies", "USD")).split(",")
                    if c.strip()) or ("USD",)
        return _news_shared_calendar(
            cache_path=os.path.join(root, "data", "cache", "news_calendar.json"),
            feed_url=str(self.cfg.get("news_feed_url") or
                         "https://nfs.faireconomy.media/ff_calendar_thisweek.json"),
            currencies=ccy, auto_fetch=auto, use_builtin=builtin)

    def _low_disk_reason(self) -> str:
        """Non-empty while the data disk is below ``min_free_disk_mb``; "" otherwise.

        Logged at ERROR once when the guard trips and at INFO once when it clears,
        so a full disk is loud without repeating every bar.
        """
        if _low_disk_reason is None:
            return ""
        data_dir = os.path.dirname(os.path.abspath(_get_sqlite_db_path()))
        if not os.path.isdir(data_dir):
            data_dir = os.getcwd()
        reason, _free = _low_disk_reason(data_dir,
                                         float(self.cfg.get("min_free_disk_mb", 0) or 0))
        was_low = getattr(self, "_disk_low", False)
        if reason and not was_low:
            logger.error("[%s] %s - no new entries until space is freed in %s",
                         self.cfg.get("symbol", ""), reason, data_dir)
        elif not reason and was_low:
            logger.info("[%s] disk space recovered - entries allowed again", self.cfg.get("symbol", ""))
        self._disk_low = bool(reason)
        return reason

    def _entry_gate(self, equity: float) -> tuple:
        """Return ``(allowed, size_multiplier, reason)`` for a NEW entry.

        This is the soft half of the ladder: pause and half-size rungs live
        here so that blocking new entries can never stop the bot from managing
        the positions already open. ``_daily_dd_ok`` owns the hard rungs.
        """
        if self._halt_reason:
            if not self._dd_caps_disabled():
                return False, 0.0, self._halt_reason
            # All drawdown caps are 0: a halt left over from an earlier config
            # must not block entries. Clear it here too, so a direct call to
            # _entry_gate (bypassing _daily_dd_ok) cannot stay stuck.
            self._halt_reason = None

        unreadable = getattr(self, "_state_unreadable", None)
        if unreadable:
            return False, 0.0, (f"risk state unreadable ({unreadable}) - new entries blocked "
                                "until a manual reset")

        news = self._news_blackout_reason()
        if news:
            return False, 0.0, news

        disk = self._low_disk_reason()
        if disk:
            return False, 0.0, disk

        if self._cooldown_until is not None:
            now = datetime.utcnow()
            if now < self._cooldown_until:
                left = int((self._cooldown_until - now).total_seconds() // 60) + 1
                return False, 0.0, f"loss-streak cooldown ({left} min left)"
            self._cooldown_until = None
            self._persist_risk_state()

        # Daily target state machine: once LOCKING / DAILY_TARGET_REACHED no new
        # entry opens until the next trading day.
        tracker = self._day_tracker
        if tracker is not None and _DayState is not None and tracker.state is not _DayState.ACTIVE:
            return False, 0.0, (f"{tracker.state.value}: daily profit target "
                                f"{tracker.target:.2f} banked – no new entries today")

        # Profit lock: a good day is banked by not opening more risk. Only
        # new entries stop here; _manage_positions still runs every tick.
        target = float(self.cfg.get("daily_profit_target", 0.0) or 0.0)
        if (target > 0 and _profit_lock_reached is not None
                and _profit_lock_reached(self.daily_start, equity, target)):
            return False, 0.0, (
                f"daily profit target {target*100:.1f}% reached – "
                "new entries paused, gains protected")

        money = float(self.cfg.get("daily_profit_target_money", 0.0) or 0.0)
        if (money > 0 and _money_target_reached is not None
                and _money_target_reached(self.daily_start, equity, money)):
            return False, 0.0, (
                f"daily profit target {money:.2f} reached – "
                "new entries paused, gains protected")

        cap = float(self.cfg.get("max_daily_dd", 0.03))
        if cap <= 0 or self.daily_start <= 0:
            return True, 1.0, ""

        used = max(0.0, (self.daily_start - equity) / self.daily_start) / cap
        halt_at = float(self.cfg.get("halt_at_dd", 0.80))
        reduce_at = float(self.cfg.get("reduce_size_at_dd", 0.50))

        if used >= 1.0:
            return False, 0.0, "daily DD cap reached"
        if used >= halt_at:
            return False, 0.0, f"daily DD {used*100:.0f}% of cap – new entries paused"
        if used >= reduce_at:
            return True, 0.5, f"daily DD {used*100:.0f}% of cap – half size"
        return True, 1.0, ""

    # --------------------------------------------------------------
    def _daily_dd_ok(self, equity: float) -> bool:
        """Hard drawdown guard. Runs before position management in step().

        Returning False skips the whole tick, so this must only fire when the
        positions have been (or are being) flattened — never for the softer
        ladder rungs, which would otherwise disable trailing stops exactly
        when they matter most.
        """
        today = date.today()
        if self.daily_date != today:
            self.daily_date  = today
            self.daily_start = equity
            self._dd_positions_closed = False
            self._daily_dd_logged = False
            self._persist_risk_state()

        hard_reason = self._hard_drawdown_reason(equity)
        if hard_reason:
            if not self._dd_positions_closed:
                logger.warning("%s – closing all positions and halting", hard_reason)
                if self.cfg.get("equity_protect_close_all", True):
                    try:
                        self._close_all(hard_reason)
                    except Exception as e:
                        logger.error("equity protect close_all failed: %s", e)
                self._dd_positions_closed = True
                try:
                    self.notifier.send(
                        f"🛡️ {hard_reason} – all positions closed. Manual reset required.")
                except Exception:
                    pass
            else:
                if self._halt_reason != hard_reason:
                    logger.warning("%s – already halted", hard_reason)
                self._halt_reason = hard_reason
            return False

        # A cap of 0 (or less) means "no daily stop", like the weekly/total caps and the
        # soft ladder in _entry_gate. Without this guard 0.0 >= 0.0 halted every day.
        daily_cap = float(self.cfg.get("max_daily_dd", 0.03) or 0.0)
        if self.daily_start > 0 and daily_cap > 0:
            dd = (self.daily_start - equity) / self.daily_start
            if dd >= daily_cap:
                if not self._daily_dd_logged:
                    logger.warning("Daily DD limit hit (%.1f%%) – no new trades today",
                                   dd * 100)
                    self._daily_dd_logged = True
                if (self.cfg.get("equity_protect_close_all", True) and
                        not self._dd_positions_closed):
                    self._close_all("daily DD limit")
                    self._dd_positions_closed = True
                    self.notifier.send(
                        f"🛡️ Daily DD {dd*100:.1f}% hit – all positions closed.")
                return False
        return True

    # --------------------------------------------------------------
    def _get_data(self) -> tuple:
        sym = self.cfg["symbol"]
        n   = self.cfg["n_candles"]
        m15 = _fetch(sym, self.cfg["timeframe"], n)
        h1  = _fetch(sym, self.cfg.get("h1_tf", getattr(mt5, "TIMEFRAME_H1", 16385)), 300)
        h4  = _fetch(sym, self.cfg.get("h4_tf", getattr(mt5, "TIMEFRAME_H4", 16388)), 300)
        return m15, h1, h4

    def _prepared_m15(self, m15: pd.DataFrame) -> pd.DataFrame:
        """Return cached indicators unless a new M15 bar has closed."""
        bar_time = m15.index[-1] if not m15.empty else None
        if bar_time is not None and bar_time == self._m15_bar_time and self._m15p_cache is not None:
            return self._m15p_cache
        m15p = _prepare(m15, self.cfg)
        self._m15_bar_time  = bar_time
        self._m15p_cache    = m15p
        return m15p

    def _prepared_h1(self, h1: pd.DataFrame) -> Optional[pd.DataFrame]:
        if h1.empty:
            return None
        bar_time = h1.index[-1]
        if bar_time == self._h1_bar_time and self._h1p_cache is not None:
            return self._h1p_cache
        h1p = _prepare(h1, self.cfg)
        self._h1_bar_time = bar_time
        self._h1p_cache   = h1p
        return h1p

    # --------------------------------------------------------------
    def _get_analog(self, m15p):
        """The "history repeats" vote for the newest bar, or ``None`` when the
        strategy is off or failed. It never raises into the signal path, and the
        engine is rebuilt if any of its settings change (no restart needed)."""
        if not self.cfg.get("analog_enabled", True) or _AnalogEngine is None:
            return None
        try:
            key = tuple(self.cfg.get(k) for k in _ANALOG_KEYS)
            if self._analog_key != key:
                self._analog_engine = _AnalogEngine(_AnalogConfig(
                    window=int(self.cfg["analog_window"]), k=int(self.cfg["analog_k"]),
                    horizon=int(self.cfg["analog_horizon"]), vote=float(self.cfg["analog_vote"]),
                    min_edge=float(self.cfg["analog_min_edge"]), min_z=float(self.cfg["analog_min_z"]),
                    check_bars=int(self.cfg["analog_check_bars"]),
                    min_calls=int(self.cfg["analog_min_calls"])))
                self._analog_key = key
            return self._analog_engine.evaluate(m15p)
        except Exception as exc:
            if not self._analog_failed:
                self._analog_failed = True
                logger.warning("[%s] History-repeats strategy failed and is skipped: %r",
                               self.cfg.get("symbol"), exc)
            return None

    def _nn_model_path(self) -> str:
        """Where scripts/train_nn_loop.py (started by this process) saves its model."""
        # The bot's own resolved timeframe (profile default when TIMEFRAME is
        # unset), the same one passed to the trainer, so both use one file.
        tf = str(_primary_tf_str).strip().upper() or "M15"
        root = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(root, "data", "models", f"nn_{self.cfg['symbol']}_{tf}.pt")

    def _get_nn(self, m15p):
        """The neural-network vote for the newest bar, or ``None`` when it is off or
        failed. A neutral signal (no model, no measured edge, not confident) is
        returned as is and scores as absent. Never raises into the signal path; the
        predictor itself notices a replaced model file and reloads it."""
        if not self.cfg.get("nn_enabled", True) or _NNPredictor is None:
            return None
        try:
            path = self._nn_model_path()
            key = (path,) + tuple(self.cfg.get(k) for k in _NN_KEYS)
            if self._nn_key != key:
                self._nn_predictor = _NNPredictor(
                    path, min_confidence=float(self.cfg["nn_min_confidence"]),
                    min_oos_edge=float(self.cfg["nn_min_oos_edge"]))
                self._nn_key = key
            sig = self._nn_predictor.predict_signal(m15p)
            self._last_nn = sig
            note = None if sig.direction != 0 and sig.reason == "signal" else sig.reason
            if sig.direction == 0 and note != self._nn_note:      # say why, once per change
                self._nn_note = note
                logger.info("[%s] NN not voting: %s", self.cfg.get("symbol"), note)
            elif sig.direction != 0:
                self._nn_note = None
            return sig
        except Exception as exc:
            if not self._nn_failed:
                self._nn_failed = True
                logger.warning("[%s] NN vote failed and is skipped: %r", self.cfg.get("symbol"), exc)
            return None

    def _scalp_events(self) -> tuple:
        """((utc datetime, title), ...) from the bot's news calendar, for the news
        strategies. Empty when the calendar is off or fails: those strategies then
        abstain (NFP is still generated by rule)."""
        try:
            cal = self._news_calendar()
            if cal is None:
                return ()
            return tuple((e.when, e.title) for e in cal.events())
        except Exception:
            return ()

    def _update_strategy_panel(self, m15p, h1p, h4p) -> None:
        """Read every library strategy on M15/H1/H4, once per new M15 bar, in a
        background thread (the full library takes a few seconds). Information only:
        the result is logged, written to data/strategy_panel_<symbol>.json and served
        by GET /api/strategies; it never touches the score."""
        if not self.cfg.get("strategy_panel_enabled", True):
            return
        try:
            if m15p is None or m15p.empty:
                return
            bar = m15p.index[-1]
            if bar == self._panel_bar:
                return
            if self._panel_thread is not None and self._panel_thread.is_alive():
                return
            self._panel_bar = bar
            # Label by the configured timeframes: with TIMEFRAME=M5 the "m15p"
            # frame holds M5 bars (and h1p/h4p hold TREND_TF / MACRO_TREND_TF).
            labels = (str(os.getenv("TIMEFRAME") or "M15").strip().upper(),
                      str(os.getenv("TREND_TF") or "H1").strip().upper(),
                      str(os.getenv("MACRO_TREND_TF") or "H4").strip().upper())
            frames = dict(zip(labels, (m15p, h1p, h4p)))
            frames = {tf: f.copy() for tf, f in frames.items() if f is not None and not f.empty}
            # Resolve the output path now, on the caller's thread: the background
            # thread may outlive a config/env change (and a test's tmp paths).
            try:
                out_path = os.path.join(os.path.dirname(_get_sqlite_db_path()),
                                        f"strategy_panel_{self.cfg.get('symbol', '')}.json")
            except Exception:
                out_path = None
            self._panel_thread = threading.Thread(target=self._build_strategy_panels,
                                                  args=(frames, out_path), daemon=True)
            self._panel_thread.start()
        except Exception as exc:
            logger.debug("[%s] strategy panel skipped: %r", self.cfg.get("symbol"), exc)

    def _build_strategy_panels(self, frames: dict, out_path: Optional[str] = None) -> None:
        try:
            from core.strategy.panel import PanelBuilder
            if self._panel_builder is None:
                self._panel_builder = PanelBuilder(_ScalpConfig(
                    horizon=int(self.cfg.get("scalp_horizon", 12)),
                    check_bars=int(self.cfg.get("scalp_check_bars", 4000)),
                    min_calls=int(self.cfg.get("scalp_min_calls", 15)),
                    min_edge=float(self.cfg.get("scalp_min_edge", 0.10)),
                    min_z=float(self.cfg.get("scalp_min_z", 2.7)),
                    open_hour=int(self.cfg.get("scalp_open_hour", 7)),
                    server_utc_offset=float(self.cfg.get("scalp_server_utc_offset", 0.0) or 0.0),
                    events=self._scalp_events()))
            panels = {}
            for tf, frame in frames.items():
                panel = self._panel_builder.build(frame, tf)
                panels[tf] = panel.to_dict()
                logger.info("[%s] %s", self.cfg.get("symbol"), panel.summary())
            self._strategy_panels = panels
            if out_path:
                try:
                    import json as _json
                    with open(out_path, "w", encoding="utf-8") as fh:
                        _json.dump(panels, fh, indent=1, default=str)
                except Exception:
                    pass
        except Exception as exc:
            logger.warning("[%s] strategy panel failed and is skipped: %r", self.cfg.get("symbol"), exc)

    def _get_scalp(self, m15p):
        """Live votes from the scalping strategies that have proven themselves, or
        ``None`` when the component is off or failed. Never raises into the signal
        path; the engine is rebuilt if any of its settings change."""
        if not self.cfg.get("scalp_enabled", True) or _ScalpEngine is None:
            return None
        try:
            events = self._scalp_events()
            key = tuple(self.cfg.get(k) for k in _SCALP_KEYS) + (events,)
            if self._scalp_key != key:
                names = tuple(s.strip() for s in str(self.cfg["scalp_strategies"]).split(",")
                              if s.strip())
                # Regime-conditioned strategy selection (opt-in)
                if self.cfg.get("scalp_regime_filter", False) and m15p is not None and not m15p.empty:
                    try:
                        from core.strategy.base import detect_regime, MarketRegime
                        regime = detect_regime(m15p)
                        trending = {"orb", "burst", "ema_pullback", "sweep", "breakout", "inside_break"}
                        ranging = {"vwap_fade", "squeeze", "rsi2", "pinbar", "macd_cross", "stoch_cross"}
                        if regime in (MarketRegime.TRENDING, MarketRegime.BREAKOUT):
                            names = tuple(n for n in names if n not in ranging)
                        elif regime == MarketRegime.RANGING:
                            names = tuple(n for n in names if n not in trending)
                    except Exception:
                        pass
                self._scalp_engine = _ScalpEngine(_ScalpConfig(
                    strategies=names, horizon=int(self.cfg["scalp_horizon"]),
                    check_bars=int(self.cfg["scalp_check_bars"]),
                    min_calls=int(self.cfg["scalp_min_calls"]),
                    min_edge=float(self.cfg["scalp_min_edge"]), min_z=float(self.cfg["scalp_min_z"]),
                    valid_bars=int(self.cfg["scalp_valid_bars"]),
                    open_hour=int(self.cfg["scalp_open_hour"]),
                    walkforward_folds=int(self.cfg.get("scalp_walkforward_folds", 1)),
                    auto_z=bool(self.cfg.get("scalp_auto_z", True)),
                    require_proof=bool(self.cfg.get("scalp_require_proof", True)),
                    server_utc_offset=float(self.cfg.get("scalp_server_utc_offset", 0.0) or 0.0),
                    events=events))
                self._scalp_key = key
                n_strats = len(self._scalp_engine.names)
                if self._scalp_engine.cfg.require_proof:
                    logger.info("[%s] Strategy library: %d strategies under test (proof gate ON), significance %.2f sigma",
                                self.cfg.get("symbol"), n_strats, self._scalp_engine.min_z)
                else:
                    logger.info("[%s] Strategy library: %d strategies loaded (proof gate OFF, all vote directly), auto-z significance %.2f sigma",
                                self.cfg.get("symbol"), n_strats, self._scalp_engine.min_z)
                    logger.warning("[%s] Strategy proof gate DISABLED (SCALP_REQUIRE_PROOF=false): "
                                   "every library signal votes directly, no historical edge check",
                                   self.cfg.get("symbol"))
            result = self._scalp_engine.evaluate(m15p)
            # Persist the proof report for offline review
            try:
                import json as _json
                _rp = os.path.join(os.path.dirname(_get_sqlite_db_path()),
                                   f"scalp_report_{self.cfg.get('symbol','')}.json")
                with open(_rp, "w", encoding="utf-8") as _f:
                    _json.dump(result.report, _f, indent=2, default=str)
            except Exception:
                pass
            proven = tuple(sorted(n for n, r in result.report.items() if r.get("proven")))
            if proven != self._scalp_proven:                  # say so when the set changes
                self._scalp_proven = proven
                logger.info("[%s] Scalping strategies proven on recent bars: %s",
                            self.cfg.get("symbol"), ", ".join(proven) or "none")
            return result.votes
        except Exception as exc:
            if not self._scalp_failed:
                self._scalp_failed = True
                logger.warning("[%s] Scalping strategies failed and are skipped: %r",
                               self.cfg.get("symbol"), exc)
            return None

    def _get_signal(self, m15p, h1p, h4p) -> tuple:
        """Return (direction, score, ai_conf, reason).  direction 0 = no trade.

        The AI model is always updated/predicted (even off-session or in a
        low-ADX regime) so it keeps learning; the ADX/session gates only
        block *entries*, never training.
        """
        if m15p.empty or len(m15p) < 50:
            return 0, 0.0, 0.5, "no data"

        # AI signal – trained & predicted every new bar
        ai_on = bool(self.cfg.get("ai_enabled", True))
        if not ai_on:
            # The model is a component, not a prerequisite. Turning it off
            # leaves the confluence stack intact and simply removes the AI
            # share of the score (both directions get the same neutral 30%).
            ai_direction, ai_conf = 0, 0.5
        else:
            if self.ai is None:
                self.ai = AIEnsemble(self.cfg["symbol"], type("C", (), {
                    "AI_CONFIDENCE_THRESHOLD": self.cfg["ai_confidence_threshold"],
                    "AI_TRAIN_BARS":           self.cfg["ai_train_bars"],
                    "AI_RETRAIN_BARS":         self.cfg["ai_retrain_bars"],
                    # Model-validation + calibration knobs. These MUST be present
                    # here: AIEnsemble.train() reads them outside any try/except,
                    # so a missing key raises AttributeError straight into the
                    # main loop. Keep this in sync with CONFIG and core/settings.py.
                    "AI_VALIDATION_FRACTION":  self.cfg["ai_validation_fraction"],
                    "AI_MIN_OOS_ACCURACY":     self.cfg["ai_min_oos_accuracy"],
                    "AI_MIN_OOS_AUC":          self.cfg["ai_min_oos_auc"],
                    "AI_MIN_OOS_EDGE":         self.cfg["ai_min_oos_edge"],
                    "AI_PROMOTE_TOLERANCE":    self.cfg["ai_promote_tolerance"],
                    "AI_CALIBRATE":            self.cfg["ai_calibrate"],
                    "AI_MIN_EDGE_FOR_SIZE_UP": self.cfg["ai_min_edge_for_size_up"],
                    # Label definition. AI_SL_ATR_MULT ties the barrier label to
                    # the real stop distance, so the model learns the same move
                    # the position would have to survive.
                    "AI_LABEL_MODE":           self.cfg.get("ai_label_mode", "close"),
                    "AI_LABEL_HORIZON":        self.cfg.get("ai_label_horizon", 12),
                    "AI_SL_ATR_MULT":          self.cfg["sl_atr_mult"],
                    "AI_MODEL_PERSIST":        self.cfg.get("ai_model_persist", True),
                    "AI_STRATEGY_FEATURES":    bool(self.cfg.get("ai_strategy_features", False)),
                    "MODEL_TIMEFRAME":         self.cfg.get("timeframe"),
                })())
                # A persisted model is only restored once, at construction.
                # Retraining on top of it is still governed by the same
                # out-of-sample promotion gate, so a stale file can never
                # outrank a model that actually validates better.
                if self.cfg.get("ai_model_persist", True):
                    try:
                        self.ai.load_from_disk(timeframe=self.cfg.get("timeframe"))
                    except Exception as exc:  # pragma: no cover - defensive
                        logger.debug("No persisted model for %s (%s)",
                                     self.cfg["symbol"], exc)
            self.ai.update(m15p)
            ai_sig       = self.ai.predict(m15p)
            ai_direction = ai_sig.direction
            ai_conf      = ai_sig.confidence
            if getattr(ai_sig, "abstained", False):
                # The model has no measured edge, so it is not voting. Treat it
                # exactly like `ai_enabled=False`: the confluence stack keeps
                # working with the neutral AI share, and the AI confidence gates
                # below are skipped. They exist to refuse a bad *opinion*, not to
                # require a random number to be confident.
                ai_on = False

        # Market location is computed once per bar and shared by the scorer
        # (Fibonacci confluence) and the gate below. Skipped entirely when
        # neither consumer is enabled.
        location = None
        if self.cfg.get("location_gate", True) or self.cfg.get("fib_enabled", True):
            location = self._location_for(m15p)

        analog = self._get_analog(m15p)
        if analog is not None and not analog.abstained and analog.direction != 0:
            logger.info("[%s] History repeats: %s (%.0f%% of %d analogues; recent edge %+.2f "
                        "over %d calls)", self.cfg["symbol"],
                        "BUY" if analog.direction == 1 else "SELL", analog.strength * 100.0,
                        analog.n_neighbours, analog.edge or 0.0, analog.calls)

        nn = self._get_nn(m15p)
        if nn is not None and nn.direction != 0:
            logger.info("[%s] NN vote: %s (confidence %.2f, out-of-sample edge %+.2f)",
                        self.cfg["symbol"], "BUY" if nn.direction == 1 else "SELL", nn.confidence,
                        self._nn_predictor.oos_edge or 0.0)

        scalp = self._get_scalp(m15p)
        self._update_strategy_panel(m15p, h1p, h4p)
        if scalp:
            logger.info("[%s] Scalping signals: %s", self.cfg["symbol"], ", ".join(
                f"{v.name} {'BUY' if v.direction == 1 else 'SELL'} (edge {v.edge:+.2f} over "
                f"{v.n_independent} independent calls)" for v in scalp))

        # Score both directions (confluence, independent of gates)
        best_dir, best_score = 0, 0.0
        for d in [1, -1]:
            score = _score_direction(ai_direction, ai_conf, m15p, h1p, h4p,
                                     d, self.cfg, location=location, analog=analog,
                                     scalp=scalp, nn=nn)
            if score > best_score:
                best_score, best_dir = score, d

        # Entry gates (training already done above)
        adx_val = float(m15p.iloc[-1].get("adx", 0.0))
        if adx_val < self.cfg.get("adx_min", 20):
            return 0, best_score, ai_conf, f"low ADX ({adx_val:.1f})"

        if not _session_ok(self.cfg):
            return 0, best_score, ai_conf, "off-session"

        if best_score < self.cfg.get("min_signal_score", 55):
            return 0, best_score, ai_conf, f"score {best_score:.1f} < threshold"

        # --- Gold (XAUUSD) specific volatility and macro trend protection ---
        sym_upper = str(self.cfg.get("symbol", "")).upper()
        is_gold = "XAU" in sym_upper or "GOLD" in sym_upper
        if is_gold:
            # 1. Macro Trend Veto: Never scalp counter to established H4 trend
            #    (disable with GOLD_MACRO_VETO=false for testing)
            if self.cfg.get("gold_macro_veto_enabled", True):
                if h4p is not None and not h4p.empty and len(h4p) >= 20:
                    h4_opp = _trend_score(h4p, -best_dir)
                    # Strictly above 0.65: _trend_score is 0.65*EMA + 0.35*RSI, so
                    # exactly 0.65 is the EMA50/200 cross alone with H4 RSI already
                    # agreeing with *our* direction. With ">=" a stale EMA cross
                    # vetoed every counter-cross entry for weeks (live: every SELL
                    # blocked at 0.65 while H4 RSI <= 45). The veto now needs H4
                    # momentum (or the fast ribbon) to confirm the opposing trend.
                    if h4_opp > 0.65:
                        logger.info("[%s] Gold macro trend VETO: H4 opposes %s (score %.2f > 0.65)",
                                    self.cfg["symbol"], "BUY" if best_dir == 1 else "SELL", h4_opp)
                        return 0, best_score, ai_conf, f"gold macro veto: H4 opposes {'BUY' if best_dir == 1 else 'SELL'}"

            # 2. Gold High-Confluence Minimum Score: Gold demands minimum 58 confluence
            gold_min_score = float(self.cfg.get("gold_min_signal_score", 58.0))
            if best_score < gold_min_score:
                return 0, best_score, ai_conf, f"gold score {best_score:.1f} < threshold ({gold_min_score:.1f})"

            # 3. Gold AI Confidence Gate: 0.50 is pure noise; Gold requires >= 0.55
            gold_min_conf = float(self.cfg.get("gold_min_ai_conf", 0.55))
            if ai_on and ai_conf < gold_min_conf:
                return 0, best_score, ai_conf, f"gold AI conf {ai_conf:.3f} < threshold ({gold_min_conf:.3f})"

            # 4. Gold Spread Gate: Prevent entries during wide spread / roll-over
            atr_val = float(m15p.iloc[-1].get("atr", 0.0))
            if atr_val > 0:
                sym_info = mt5.symbol_info(self.cfg["symbol"])
                if sym_info:
                    spread_pts = getattr(sym_info, "spread", 0) or 0
                    point_val = getattr(sym_info, "point", 0.01) or 0.01
                    spread_price = spread_pts * point_val
                    max_ratio = float(self.cfg.get("max_spread_atr_ratio", 0.18))
                    if spread_price / atr_val > max_ratio:
                        return 0, best_score, ai_conf, f"gold spread ({spread_price:.2f}) > {max_ratio*100:.0f}% ATR"
        else:
            # AI Confidence Gate (all non-gold symbols):
            # 0.50 is pure noise / coin flip. Scalping requires real predictive conviction.
            min_conf = float(self.cfg.get("ai_confidence_threshold", 0.55))
            if ai_on and ai_conf < min_conf:
                return 0, best_score, ai_conf, f"AI conf {ai_conf:.2f} < threshold ({min_conf:.2f})"

        # --- Multi-timeframe confirmation (H1 must not strongly oppose) ---
        if self.cfg.get("mtf_confirmation", True) and best_dir != 0 and h1p is not None and not h1p.empty:
            h1_opp = _trend_score(h1p, -best_dir)
            if h1_opp > 0.65:
                logger.info("[%s] MTF veto: H1 opposes %s (score %.2f > 0.65)",
                            self.cfg["symbol"], "BUY" if best_dir == 1 else "SELL", h1_opp)
                return 0, best_score, ai_conf, ("mtf veto: H1 opposes "
                                                + ("BUY" if best_dir == 1 else "SELL"))

        # --- market location gate -------------------------------------
        # The scoring above answers "what". This answers "where", and can only
        # ever *remove* a trade, never introduce one. It runs after the score
        # gate so it never costs anything on a signal that was already weak.
        if self.cfg.get("location_gate", True):
            if location is None:
                # No location available. Deliberately NOT a veto: this layer is
                # an enhancement on top of a working signal stack, and refusing
                # to trade whenever it cannot form an opinion would turn a
                # cold start or a missing dependency into a silent kill switch.
                # The existing ADX/session/score gates remain in force.
                logger.debug("[%s] Location unavailable — trading on indicator gates only",
                             self.cfg["symbol"])
            else:
                self._publish_location_status(location)
                if location.is_valid:
                    gate = location.entry_gate(best_dir)
                    for caution in gate.cautions:
                        logger.info("[%s] Location caution: %s", self.cfg["symbol"], caution)
                    if not gate.allowed:
                        logger.info("[%s] Location VETO: %s", self.cfg["symbol"], gate.reason)
                        return 0, best_score, ai_conf, f"location veto: {gate.reason}"

                    # Strict spatial trap vetoes: never buy into breakdown, never sell into breakout,
                    # never trade into a brick wall (< 0.35 ATR from strong S/R), and never trade
                    # against a fresh CHoCH without exceptional confluence.
                    if self.cfg.get("strict_location_veto", True):
                        if best_dir == 1 and location.below_range:
                            logger.info("[%s] Location VETO: price %.5f is below range low %.5f (breakdown trap)",
                                        self.cfg["symbol"], location.price, location.range_low)
                            return 0, best_score, ai_conf, "location veto: price below range low (breakdown)"

                        if best_dir == -1 and location.above_range:
                            logger.info("[%s] Location VETO: price %.5f is above range high %.5f (breakout trap)",
                                        self.cfg["symbol"], location.price, location.range_high)
                            return 0, best_score, ai_conf, "location veto: price above range high (breakout)"

                        atr_loc = location.atr or float(m15p.iloc[-1].get("atr", 0.0))
                        if atr_loc > 0:
                            if best_dir == 1:
                                dist_res = location.distance_to_resistance()
                                res_lvl = location.nearest_resistance()
                                if dist_res is not None and dist_res <= (atr_loc * 0.35):
                                    if res_lvl is not None and getattr(res_lvl, "strength", 0.0) >= 0.50:
                                        logger.info("[%s] Location VETO: strong resistance %.5f only %.2f ATR overhead",
                                                    self.cfg["symbol"], res_lvl.price, dist_res / atr_loc)
                                        return 0, best_score, ai_conf, f"location veto: strong resistance {dist_res / atr_loc:.2f} ATR overhead"
                            elif best_dir == -1:
                                dist_sup = location.distance_to_support()
                                sup_lvl = location.nearest_support()
                                if dist_sup is not None and dist_sup <= (atr_loc * 0.35):
                                    if sup_lvl is not None and getattr(sup_lvl, "strength", 0.0) >= 0.50:
                                        logger.info("[%s] Location VETO: strong support %.5f only %.2f ATR below",
                                                    self.cfg["symbol"], sup_lvl.price, dist_sup / atr_loc)
                                        return 0, best_score, ai_conf, f"location veto: strong support {dist_sup / atr_loc:.2f} ATR below"

                        if location.structure and getattr(location.structure, "last_choch", None):
                            last_choch = location.structure.last_choch
                            if getattr(last_choch, "direction", 0) != best_dir and best_score < 62.0:
                                choch_kind = getattr(getattr(last_choch, "kind", None), "value", "CHOCH")
                                choch_lvl = getattr(last_choch, "level", 0.0)
                                logger.info("[%s] Location VETO: fresh %s against %s (level %.5f, score %.1f < 62)",
                                            self.cfg["symbol"], choch_kind,
                                            "BUY" if best_dir == 1 else "SELL", choch_lvl, best_score)
                                return 0, best_score, ai_conf, f"location veto: fresh {choch_kind} against trade"
                else:
                    logger.debug("[%s] Location UNDEFINED (no confirmed range) — not vetoing",
                                 self.cfg["symbol"])

        # --- LLM TRADER & ADVERSARIAL RISK CRITIC ---
        # Subject the candidate signal to the LLM quantitative council for final trap detection
        if self.cfg.get("llm_critic_enabled", True) and _DYNAMIC_SLTP_AVAILABLE and best_dir != 0:
            reasoner = self._get_sltp_reasoner()
            if reasoner is not None and hasattr(reasoner, "evaluate_trade_candidate"):
                critique = reasoner.evaluate_trade_candidate(
                    symbol=self.cfg["symbol"],
                    direction=best_dir,
                    score=best_score,
                    ai_conf=ai_conf,
                    df=m15p,
                    h1_df=h1p,
                    h4_df=h4p,
                    location=self._location_for(m15p) if _LOCATION_AVAILABLE else None,
                )
                if not critique.approved:
                    logger.info("[%s] 🧠 Trade critic [%s] VETO: %s (Confidence: %.1f)",
                                self.cfg["symbol"], _critic_label(self.cfg),
                                critique.reasoning, critique.confidence)
                    return 0, best_score, ai_conf, f"LLM critic veto: {critique.reasoning}"
                else:
                    # The critic may approve or veto. Its confidence is logged but
                    # never becomes the sizing confidence: it is an unvalidated
                    # opinion, and sizing must rest on the measured model alone.
                    logger.info("[%s] 🧠 Trade critic [%s] confirmed (conf %.0f): %s (Risk: %s)",
                                self.cfg["symbol"], _critic_label(self.cfg), critique.confidence,
                                critique.reasoning, critique.risk_assessment)

        return best_dir, best_score, ai_conf, "signal"

    # --------------------------------------------------------------
    def _publish_location_status(self, location) -> None:
        """Expose location on the status dict for the dashboard/GUI.

        Purely additive: every key is new, and nothing existing is overwritten,
        so a consumer that ignores location keeps working unchanged.

        Wrapped defensively for the same reason as ``_location_for`` — this is
        a cosmetic feature, and it must never be the thing that raises into the
        main loop. On any problem the status is simply left untouched.
        """
        try:
            payload = {
                "loc_bias": location.bias.value,
                "loc_position": location.range_position,
                "loc_range_low": location.range_low,
                "loc_range_high": location.range_high,
                "loc_structure": location.structure.bias.value,
                "loc_confidence": location.confidence,
            }
            res = location.nearest_resistance()
            sup = location.nearest_support()
            payload["loc_resistance"] = res.price if res else None
            payload["loc_support"] = sup.price if sup else None
            payload["loc_below_range"] = location.below_range
            payload["loc_above_range"] = location.above_range
            self._update_status(**payload)
        except Exception as exc:
            logger.debug("Location status publication skipped: %r", exc)

    # --------------------------------------------------------------
    def _open_positions(self):
        return mt5.positions_get(symbol=self.cfg["symbol"]) or []

    def _count_positions(self) -> int:
        bot_magic = self.cfg.get("magic_number", 888999)
        return len([p for p in self._open_positions() if getattr(p, "magic", 0) == bot_magic])

    def _count_symbol_positions(self) -> int:
        """Open bot positions on THIS symbol, long or short.

        ``max_open_pos`` is a ceiling on stacking, not a target. Without a
        separate per-symbol cap one signal can be re-fired on consecutive
        bars and multiply the risk on a single thesis (observed: two
        identical shorts opened from the same bar). The filter is explicit
        rather than relying on ``positions_get(symbol=...)`` so the guard
        survives a future change to ``_open_positions``.
        """
        bot_magic = self.cfg.get("magic_number", 888999)
        sym = self.cfg.get("symbol")
        return len([p for p in self._open_positions()
                    if getattr(p, "magic", 0) == bot_magic
                    and getattr(p, "symbol", sym) == sym])

    def _entry_slots_ok(self) -> bool:
        """Both caps must allow one more position: per symbol AND overall."""
        sym_cap = max(1, int(self.cfg.get("max_pos_per_symbol", 1)))
        return (self._count_symbol_positions() < sym_cap
                and self._count_positions() < self.cfg.get("max_open_pos", 3))

    def _trades_today_ok(self) -> bool:
        today = date.today()
        if self.trade_date != today:
            self.trade_date  = today
            self.trades_today = 0
            self._persist_risk_state()
        limit = self.cfg.get("max_trades_per_day", 60 if _IS_AGGRESSIVE else 15)
        return self.trades_today < limit

    # --------------------------------------------------------------
    def _margin_ok(self, price: float, volume: float, equity: float) -> bool:
        sym = self.cfg["symbol"]
        margin = mt5.order_calc_margin(mt5.ORDER_TYPE_BUY, sym, volume, price)
        if margin is None:
            # API failure — fail safe: block the order rather than silently pass
            logger.warning(
                "Margin guard: order_calc_margin(%s, vol=%.2f, price=%.5f) returned None "
                "(MT5 error: %s) – blocking order",
                sym, volume, price,
                mt5.last_error() if hasattr(mt5, "last_error") else "N/A",
            )
            return False
        margin = float(margin)
        acc = mt5.account_info()
        used      = float(acc.margin)       if acc else 0.0
        free      = float(acc.margin_free)  if acc else 0.0
        limit     = equity * self.cfg.get("max_margin_usage", 0.5)

        # Guard 1 – configured margin-usage ceiling
        if margin + used > limit:
            logger.warning(
                "Margin guard: need=%.2f + used=%.2f > limit=%.2f (%.0f%% of equity=%.2f)",
                margin, used, limit,
                self.cfg.get("max_margin_usage", 0.5) * 100, equity,
            )
            return False

        # Guard 2 – broker's actual free margin (prevents retcode=10026)
        if margin > free:
            logger.warning(
                "Margin guard: required=%.2f > broker free_margin=%.2f (vol=%.2f, price=%.5f) "
                "– would cause NO_MONEY (10026)",
                margin, free, volume, price,
            )
            return False

        return True

    def _spread_ok(self, info, tick, atr: float = 0.0) -> bool:
        """Spread guard with both fixed-point threshold and dynamic ATR-relative
        ratio (vital for scalping to prevent entering when spread friction is high)."""
        spread_price = tick.ask - tick.bid
        max_spread = self.cfg.get("max_spread_points")
        if max_spread:
            spread_points = spread_price / info.point if info.point else 0
            if spread_points > max_spread:
                logger.info("Spread guard: %.1f pts > max %.1f – skipping entry",
                            spread_points, max_spread)
                return False

        # Relative spread-to-ATR guard for scalping (prevents trading when friction is too high).
        # Timeframe-aware: M1 needs more room than M5+; per-symbol overrides win.
        tf = str(self.cfg.get("timeframe", "M5")).upper()
        base_ratio = 0.40 if tf in ("M1", "M2", "M3") else (0.25 if _IS_AGGRESSIVE else 0.20)
        symbol = str(self.cfg.get("symbol", "")).upper()
        override_key = "max_spread_atr_ratio_" + symbol
        max_spread_atr_ratio = float(self.cfg.get(override_key,
                                                  self.cfg.get("max_spread_atr_ratio", base_ratio)))
        if atr > 0 and (spread_price / atr) > max_spread_atr_ratio:
            logger.info("Scalp Spread guard: spread (%.5f) is %.1f%% of ATR (%.5f) > max %.1f%% – skipping entry",
                        spread_price, (spread_price / atr) * 100.0, atr, max_spread_atr_ratio * 100.0)
            return False
        return True

    def _get_filling_type(self, symbol: str) -> int:
        """Resolve a supported filling type for the broker symbol."""
        info = mt5.symbol_info(symbol)
        if info is None:
            return getattr(mt5, "ORDER_FILLING_IOC", 1)
        filling_mode = getattr(info, "filling_mode", 0)
        # Bit 1 (value 2) = SYMBOL_FILLING_IOC
        if filling_mode & 2:
            return getattr(mt5, "ORDER_FILLING_IOC", 1)
        # Bit 0 (value 1) = SYMBOL_FILLING_FOK
        elif filling_mode & 1:
            return getattr(mt5, "ORDER_FILLING_FOK", 0)
        return getattr(mt5, "ORDER_FILLING_RETURN", 2)

    # --------------------------------------------------------------
    def _send_order(self, direction: int, equity: float, m15p: pd.DataFrame,
                    ai_conf: float = 0.0, size_multiplier: float = 1.0,
                    fixed_volume: Optional[float] = None, shared_sl: Optional[float] = None,
                    shared_tp: Optional[float] = None) -> bool:
        """`m15p` is the already-prepared frame from the main loop —
        avoids an extra MT5 fetch + full indicator recompute per entry.

        ``size_multiplier`` is the capital-preservation ladder's verdict: 1.0
        normally, 0.5 once the day has used half its drawdown budget.
        """
        sym  = self.cfg["symbol"]
        info = mt5.symbol_info(sym)
        if info is None:
            logger.error("symbol_info(%s) failed", sym)
            return False
        tick = mt5.symbol_info_tick(sym)
        if tick is None:
            return False

        last = m15p.iloc[-1]
        atr  = float(last.get("atr", info.point * 100))
        adx  = float(last.get("adx", 0.0))

        # Volatility-adjusted sizing: shrink when ATR is above recent median.
        vol_scale = 1.0
        try:
            # VOL_SIZING=false turns this off: on a small account every trade is
            # the 0.01 minimum lot anyway, and shrinking the budget only makes the
            # MAX_RISK_OVERSHOOT check refuse trades on volatile days.
            _atr_series = m15p.get("atr") if self.cfg.get("vol_sizing", True) else None
            if _atr_series is not None:
                _med = float(_atr_series.dropna().tail(50).median())
                if _med > 0 and atr > _med:
                    vol_scale = max(0.5, _med / atr)
        except Exception:
            vol_scale = 1.0
        size_multiplier = float(size_multiplier) * vol_scale

        if not self._spread_ok(info, tick, atr):
            return False

        price = tick.ask if direction == 1 else tick.bid

        # --- stop placement -------------------------------------------
        # Default remains the ATR multiple this bot has always used. When the
        # location layer can name the swing that invalidates the idea, that
        # price is used instead: it is where the market itself says the thesis
        # is wrong, which is a far better place than an arbitrary multiple.
        #
        # `structural_stop` returns None when it cannot place a defensible
        # stop. That falls back to the ATR multiple rather than blocking the
        # trade — but a None is never silently turned into a zero-distance or
        # default stop.
        sl_dist = self.cfg["sl_atr_mult"] * atr
        stop_source = "atr"
        stop_note = ""
        sltp_done = False

        # --- DYNAMIC AI REASONING FOR ENTRY SL/TP ---
        if shared_sl:
            # Grid / DCA add: reuse the first position's stop and target as they are.
            sl = float(shared_sl)
            tp = float(shared_tp) if shared_tp else (price + direction * abs(price - sl)
                                                     * self.cfg["tp_rr_ratio"])
            sl_dist = abs(price - sl)
            stop_source, stop_note, sltp_done = "shared", "grid/DCA add shares the first stop", True
            if (price - sl) * direction <= 0:
                logger.info("[%s] Grid add skipped: price is through the shared stop", sym)
                return False
        elif self.cfg.get("dynamic_sltp_enabled", True) and self.cfg.get("location_stop", True) and _DYNAMIC_SLTP_AVAILABLE and atr > 0:
            reasoner = self._get_sltp_reasoner()
            if reasoner is not None:
                location = self._location_for(m15p) if _LOCATION_AVAILABLE else None
                plan = reasoner.calculate_entry_sltp(
                    sym, direction, price, m15p, atr,
                    location=location, symbol_info=info
                )
                if plan is not None and plan.valid:
                    sl = plan.sl_price
                    tp = plan.tp_price
                    sl_dist = plan.sl_distance
                    stop_source = plan.sl_source
                    stop_note = plan.reasoning
                    sltp_done = True
                    logger.info("[%s] AI Dynamic SL/TP: SL=%.5f TP=%.5f (R:R=%.2f) | %s",
                                sym, sl, tp, plan.rr_ratio, plan.reasoning)

        if not sltp_done:
            if self.cfg.get("location_stop", True) and atr > 0:
                location = self._location_for(m15p)
                if location is not None and location.is_valid:
                    plan = location.structural_stop(
                        price,
                        direction,
                        min_atr_mult=self.cfg.get("location_stop_min_atr", 0.75),
                        max_atr_mult=self.cfg.get("location_stop_max_atr", 3.0),
                        tick_size=_valid_tick(getattr(info, "trade_tick_size", None)
                                              or getattr(info, "point", None)),
                    )
                    if plan is not None:
                        stop_source = "structure" if plan.structural else "volatility"
                        stop_note = plan.reason
                        sl = plan.price
                        sl_dist = abs(price - sl)
                    # plan is None -> keep the ATR stop below

            if direction == 1:
                if stop_source == "atr":
                    sl = price - sl_dist
                tp = price + sl_dist * self.cfg["tp_rr_ratio"]
            else:
                if stop_source == "atr":
                    sl = price + sl_dist
                tp = price - sl_dist * self.cfg["tp_rr_ratio"]

            # --- take profit: prefer resting liquidity in the trade's favour ---
            if self.cfg.get("location_target", True):
                location = self._location_for(m15p)
                if location is not None and location.is_valid and location.atr:
                    pool = location.target_above() if direction == 1 else location.target_below()
                    if pool is not None:
                        candidate = pool.price - direction * location.atr * 0.10
                        rr_from_pool = abs(candidate - price) / max(sl_dist, 1e-10)
                        if (candidate - price) * direction > 0 and rr_from_pool >= self.cfg["tp_rr_ratio"]:
                            tp = candidate
                            stop_note = (stop_note + "; " if stop_note else "") + \
                                        f"TP at {pool.kind.value} liquidity pool {pool.price:.5f}"

        if stop_note:
            logger.info("[%s] Stop via %s: %s", self.cfg["symbol"], stop_source, stop_note)

        min_d = info.trade_stops_level * info.point
        if shared_sl and min_d > 0 and abs(price - sl) < min_d:
            logger.info("[%s] Grid add skipped: too close to the shared stop for the broker", sym)
            return False
        if min_d > 0:
            if abs(price - sl) < min_d:
                sl = price - min_d if direction == 1 else price + min_d
            if abs(tp - price) < min_d:
                tp = price + min_d if direction == 1 else price - min_d

        if fixed_volume is not None:
            volume = float(fixed_volume)
        else:
            volume = _size_lot(
                equity, abs(price - sl),
                info.trade_tick_size, info.trade_tick_value,
                info.volume_min, info.volume_max, info.volume_step,
                self.cfg, adx=adx, ai_conf=ai_conf,
                size_multiplier=size_multiplier,
            )
        if volume is None:
            logger.info("[%s] Entry skipped: cannot size within the risk budget", sym)
            return False

        if not self._margin_ok(price, volume, equity):
            return False

        digits = getattr(info, "digits", 2) or 2
        price = round(float(price), digits)
        sl = round(float(sl), digits)
        tp = round(float(tp), digits)

        req = {
            "action":       mt5.TRADE_ACTION_DEAL,
            "symbol":       sym,
            "volume":       float(volume),
            "type":         mt5.ORDER_TYPE_BUY if direction == 1 else mt5.ORDER_TYPE_SELL,
            "price":        price,
            "sl":           sl,
            "tp":           tp,
            "deviation":    self.cfg.get("deviation", 20),
            "magic":        self.cfg.get("magic_number", 888999),
            "comment":      f"AI {'BUY' if direction == 1 else 'SELL'}",
            "type_time":    mt5.ORDER_TIME_GTC,
            "type_filling": self._get_filling_type(sym),
        }
        if self.cfg.get("dry_run"):
            logger.info("[DRY-RUN] %s vol=%.2f sl=%.5f tp=%.5f",
                        "BUY" if direction == 1 else "SELL", volume, sl, tp)
            # Count paper entries too, otherwise max_trades_per_day is a test
            # that never runs in the mode the bot actually defaults to.
            self.trades_today += 1
            self._persist_risk_state()
            return True

        retries = self.cfg.get("max_slippage_retries", 3)
        for attempt in range(retries):
            result = mt5.order_send(req)
            if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                self.trades_today += 1
                msg = self._entry_message(direction, sym, volume, price, sl, tp, result, ai_conf)
                logger.info(msg)
                self.notifier.send(msg)
                return True
            if result and result.retcode in (mt5.TRADE_RETCODE_REQUOTE,
                                             mt5.TRADE_RETCODE_PRICE_CHANGED,
                                             mt5.TRADE_RETCODE_PRICE_OFF):
                tick = mt5.symbol_info_tick(sym)
                if tick:
                    price = round(float(tick.ask if direction == 1 else tick.bid), digits)
                    req["price"] = price
                time.sleep(0.3)
                continue

            # Fallback filling modes on invalid fill or None
            invalid_fill_code = getattr(mt5, "TRADE_RETCODE_INVALID_FILL", 10030)
            if (result and result.retcode == invalid_fill_code) or (result is None and attempt == 0):
                fallback_success = False
                for alt_fill in (getattr(mt5, "ORDER_FILLING_RETURN", 2),
                                 getattr(mt5, "ORDER_FILLING_FOK", 0),
                                 getattr(mt5, "ORDER_FILLING_IOC", 1)):
                    if alt_fill != req["type_filling"]:
                        req["type_filling"] = alt_fill
                        alt_res = mt5.order_send(req)
                        if alt_res and alt_res.retcode == mt5.TRADE_RETCODE_DONE:
                            self.trades_today += 1
                            msg = self._entry_message(direction, sym, volume, price, sl, tp,
                                                      alt_res, ai_conf)
                            logger.info(msg)
                            self.notifier.send(msg)
                            return True

            retcode_str = result.retcode if result else "None"
            last_err = mt5.last_error() if hasattr(mt5, "last_error") else "N/A"
            NO_MONEY = getattr(mt5, "TRADE_RETCODE_NO_MONEY", 10026)
            if result and result.retcode == NO_MONEY:
                acc = mt5.account_info()
                free = float(acc.margin_free) if acc else -1.0
                logger.error(
                    "Order failed: NO_MONEY (10026) – vol=%.2f price=%.5f free_margin=%.2f "
                    "equity=%.2f mt5_error=%s  "
                    "(Hint: _margin_ok should have blocked this — check order_calc_margin availability)",
                    volume, price, free, equity, last_err,
                )
            else:
                logger.error("Order failed: retcode=%s mt5_error=%s",
                             retcode_str, last_err)
            break
        return False

    # --------------------------------------------------------------
    def _entry_message(self, direction, sym, volume, price, sl, tp, result, ai_conf) -> str:
        """The entry log line. The fields after TP (ticket, AI confidence, score)
        let the diagnostics tie each trade's result back to the confidence the
        bot had when it opened it. A position's ticket is the order's ticket on
        a hedging account, which is what the broker's deal history reports."""
        ticket = getattr(result, "order", 0) or 0
        score = float(self.status.get("last_score", 0.0) or 0.0)
        return (f"✅ {'BUY' if direction == 1 else 'SELL'} {sym} "
                f"vol={volume:.2f} @ {price:.5f}  SL={sl:.5f}  TP={tp:.5f}  "
                f"ticket={ticket} conf={float(ai_conf or 0.0):.3f} score={score:.1f}")

    # --------------------------------------------------------------
    def _close_position(self, pos, reason: str, pnl: Optional[float] = None) -> bool:
        calc_pnl = float(getattr(pos, "profit", 0.0)) + float(getattr(pos, "swap", 0.0)) if pnl is None else float(pnl)
        if self.cfg.get("dry_run"):
            logger.info("[DRY-RUN] CLOSE ticket=%s (%s) pnl=%+.2f reason=%s",
                        pos.ticket, pos.symbol, calc_pnl, reason)
            self._peak_profit.pop(pos.ticket, None)
            self._partial_stages.pop(pos.ticket, None)
            self._record_trade_result(calc_pnl, reason)
            return True
        is_buy = pos.type == mt5.ORDER_TYPE_BUY
        tick   = mt5.symbol_info_tick(pos.symbol)
        if tick is None:
            return False
        price = tick.bid if is_buy else tick.ask
        info = mt5.symbol_info(pos.symbol)
        digits = getattr(info, "digits", 2) or 2
        price = round(float(price), digits)

        # MT5 comments must be concise, ASCII alphanumeric only (no colons, parentheses, or trailing symbols)
        clean_tag = re.sub(r'[^a-zA-Z0-9_]', '', str(reason).replace(" ", "_"))[:16]
        comment_str = f"cls_{clean_tag}"[:20] if clean_tag else "close_pos"

        req = {
            "action":       mt5.TRADE_ACTION_DEAL,
            "symbol":       pos.symbol,
            "volume":       float(pos.volume),
            "type":         mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY,
            "position":     pos.ticket,
            "price":        price,
            "deviation":    self.cfg.get("deviation", 20),
            "magic":        getattr(pos, "magic", self.cfg.get("magic_number", 888999)),
            "comment":      comment_str,
            "type_time":    mt5.ORDER_TIME_GTC,
            "type_filling": self._get_filling_type(pos.symbol),
        }
        for attempt in range(self.cfg.get("max_slippage_retries", 3)):
            result = mt5.order_send(req)
            if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                pnl = pos.profit + pos.swap
                msg = (f"🔒 CLOSE {pos.symbol} ticket={pos.ticket} "
                       f"pnl={pnl:+.2f} reason={reason}")
                logger.info(msg)
                self.notifier.send(msg)
                self._peak_profit.pop(pos.ticket, None)
                self._partial_stages.pop(pos.ticket, None)
                self._record_trade_result(pnl, reason)
                return True

            # If MT5 Python binding rejected comment specifically (err -2), retry with minimal "close"
            if result is None:
                last_err = mt5.last_error() if hasattr(mt5, "last_error") else ()
                if last_err and isinstance(last_err, tuple) and len(last_err) > 0 and last_err[0] == -2 and req.get("comment") != "close":
                    req["comment"] = "close"
                    result = mt5.order_send(req)
                    if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                        pnl = pos.profit + pos.swap
                        msg = (f"🔒 CLOSE {pos.symbol} ticket={pos.ticket} "
                               f"pnl={pnl:+.2f} reason={reason}")
                        logger.info(msg)
                        self.notifier.send(msg)
                        self._peak_profit.pop(pos.ticket, None)
                        self._partial_stages.pop(pos.ticket, None)
                        self._record_trade_result(pnl, reason)
                        return True
            if result and result.retcode in (mt5.TRADE_RETCODE_REQUOTE,
                                             mt5.TRADE_RETCODE_PRICE_CHANGED,
                                             mt5.TRADE_RETCODE_PRICE_OFF):
                tick = mt5.symbol_info_tick(pos.symbol)
                if tick:
                    price = round(float(tick.bid if is_buy else tick.ask), digits)
                    req["price"] = price
                time.sleep(0.3)
                continue

            # Fallback filling modes on invalid fill or None
            invalid_fill_code = getattr(mt5, "TRADE_RETCODE_INVALID_FILL", 10030)
            if (result and result.retcode == invalid_fill_code) or (result is None and attempt == 0):
                fallback_success = False
                for alt_fill in (getattr(mt5, "ORDER_FILLING_RETURN", 2),
                                 getattr(mt5, "ORDER_FILLING_FOK", 0),
                                 getattr(mt5, "ORDER_FILLING_IOC", 1)):
                    if alt_fill != req["type_filling"]:
                        req["type_filling"] = alt_fill
                        alt_res = mt5.order_send(req)
                        if alt_res and alt_res.retcode == mt5.TRADE_RETCODE_DONE:
                            pnl = pos.profit + pos.swap
                            msg = (f"🔒 CLOSE {pos.symbol} ticket={pos.ticket} "
                                   f"pnl={pnl:+.2f} reason={reason}")
                            logger.info(msg)
                            self.notifier.send(msg)
                            self._peak_profit.pop(pos.ticket, None)
                            self._partial_stages.pop(pos.ticket, None)
                            self._record_trade_result(pnl, reason)
                            return True

            retcode_str = result.retcode if result else "None"
            last_err = mt5.last_error() if hasattr(mt5, "last_error") else "N/A"
            logger.error("Close failed ticket=%s retcode=%s mt5_error=%s reason=%s",
                         pos.ticket, retcode_str, last_err, reason)
            break
        return False

    # --------------------------------------------------------------
    # Daily profit target (core/risk/daily_state.py)
    # --------------------------------------------------------------
    def _bot_positions_all(self) -> list:
        """The bot's own positions across every symbol (magic-number filtered)."""
        bot_magic = self.cfg.get("magic_number", 888999)
        try:
            return [p for p in (mt5.positions_get() or [])
                    if getattr(p, "magic", 0) == bot_magic]
        except Exception:
            return []

    def _floating_bot_pnl(self) -> float:
        return float(sum(float(getattr(p, "profit", 0.0) or 0.0)
                         + float(getattr(p, "swap", 0.0) or 0.0)
                         for p in self._bot_positions_all()))

    def _realized_today(self) -> float:
        """Today's closed-trade P&L from the trades table (account-wide, local day)."""
        try:
            import sqlite3
            conn = sqlite3.connect(_get_sqlite_db_path(), timeout=10.0)
            try:
                row = conn.execute(
                    "SELECT COALESCE(SUM(pnl), 0.0) FROM trades WHERE date(timestamp) = ?",
                    (date.today().isoformat(),)).fetchone()
            finally:
                conn.close()
            return float(row[0] or 0.0)
        except Exception:
            return 0.0          # table not created yet = no closed trade today

    def _ratchet_for_lock(self, positions: list) -> None:
        """Tighten stops on winners to bank most of the open gain. _modify_sl
        refuses any change that would loosen a stop, so this can only tighten."""
        for pos in positions:
            tick = mt5.symbol_info_tick(pos.symbol)
            if tick is None or float(getattr(pos, "profit", 0.0) or 0.0) <= 0:
                continue
            is_buy = pos.type == mt5.ORDER_TYPE_BUY
            price = tick.bid if is_buy else tick.ask
            keep = 0.8                      # keep 80% of the open price gain
            new_sl = pos.price_open + (price - pos.price_open) * keep
            self._modify_sl(pos, new_sl, "daily target ratchet")

    def _apply_daily_target(self) -> None:
        tracker = self._day_tracker
        if tracker is None:
            return
        # Dashboard edits change self.cfg live; keep the machine in step with it.
        tracker.configure(self.cfg.get("daily_profit_target_money", 0.0),
                          self.cfg.get("profit_lock_buffer_usd", 0.0),
                          self.cfg.get("daily_lock_action", "close"))
        if tracker.target <= 0:
            return
        positions = self._bot_positions_all()
        realized = self._realized_today()
        floating = float(sum(float(getattr(p, "profit", 0.0) or 0.0)
                             + float(getattr(p, "swap", 0.0) or 0.0) for p in positions))
        d = tracker.update(date.today().isoformat(), realized, floating, len(positions))
        self._update_status(day_state=d.state.value, day_net=round(d.net, 2),
                            day_target=d.target)
        if d.transitioned:
            logger.warning("[%s] DAILY TARGET: %s -> %s", self.cfg["symbol"], d.state.value, d.reason)
            try:
                self.notifier.send(f"🎯 {d.state.value} | net {d.net:+.2f} / target "
                                   f"{d.target:.2f} | {d.reason}")
            except Exception:
                pass
        if d.action is _LockAction.CLOSE_ALL:
            mine = [p for p in positions if p.symbol == self.cfg["symbol"]]
            for pos in mine:
                self._close_position(pos, "daily target")
        elif d.action is _LockAction.RATCHET:
            self._ratchet_for_lock([p for p in positions if p.symbol == self.cfg["symbol"]])

    def _close_all(self, reason: str) -> None:
        for pos in self._open_positions():
            self._close_position(pos, reason)

    # --------------------------------------------------------------
    def _modify_sltp(self, pos, new_sl: float, new_tp: float) -> bool:
        if self.cfg.get("dry_run"):
            logger.info("[DRY-RUN] Modify SLTP ticket=%s → SL:%.5f TP:%.5f", pos.ticket, new_sl, new_tp)
            return True
        info = mt5.symbol_info(pos.symbol)
        digits = getattr(info, "digits", 2) or 2
        sl_val = round(float(new_sl), digits) if new_sl > 0 else 0.0
        tp_val = round(float(new_tp), digits) if new_tp > 0 else 0.0
        current_sl = round(float(pos.sl), digits) if getattr(pos, "sl", 0.0) else 0.0
        current_tp = round(float(pos.tp), digits) if getattr(pos, "tp", 0.0) else 0.0

        # Avoid redundant order sends if both SL and TP are unchanged
        if abs(current_sl - sl_val) <= 1e-6 and abs(current_tp - tp_val) <= 1e-6:
            return True

        stops_level = getattr(info, "trade_stops_level", 0) or 0
        point = getattr(info, "point", 0.01) or 0.01
        min_distance = stops_level * point
        tick = mt5.symbol_info_tick(pos.symbol)
        if tick and min_distance > 0:
            is_buy = pos.type == mt5.ORDER_TYPE_BUY
            cur_price = tick.bid if is_buy else tick.ask
            if sl_val > 0 and abs(cur_price - sl_val) < min_distance:
                sl_val = round(cur_price - min_distance if is_buy else cur_price + min_distance, digits)
            if tp_val > 0 and abs(cur_price - tp_val) < min_distance:
                tp_val = round(cur_price + min_distance if is_buy else cur_price - min_distance, digits)

        # Never loosen, never remove: compare with the stop the broker holds NOW
        # (pos is a snapshot), exactly like _modify_sl. The stops-level clamp
        # above can push an existing stop AWAY from price; in that case, or when
        # the caller passes no stop, the live stop is kept and only the target
        # changes.
        live_sl = self._live_sl(pos, digits)
        if live_sl > 0:
            is_buy_pos = pos.type == mt5.ORDER_TYPE_BUY
            if sl_val <= 0 or (abs(sl_val - live_sl) > 1e-6
                               and not _is_tighter(is_buy_pos, live_sl, sl_val)):
                if sl_val > 0:
                    logger.info("SLTP stop change refused (would loosen) ticket=%s live=%.5f "
                                "proposed=%.5f; keeping the live stop", pos.ticket, live_sl, sl_val)
                sl_val = live_sl
            if abs(sl_val - live_sl) <= 1e-6 and abs(current_tp - tp_val) <= 1e-6:
                return True

        req = {
            "action":   mt5.TRADE_ACTION_SLTP,
            "symbol":   pos.symbol,
            "position": pos.ticket,
            "sl":       sl_val,
            "tp":       tp_val,
            "magic":    getattr(pos, "magic", self.cfg.get("magic_number", 888999)),
        }
        result = mt5.order_send(req)
        done_code = getattr(mt5, "TRADE_RETCODE_DONE", 10009)
        no_changes_code = getattr(mt5, "TRADE_RETCODE_NO_CHANGES", 10025)
        if result and result.retcode in (done_code, no_changes_code):
            if result.retcode == done_code:
                logger.info("Modified SLTP ticket=%s → SL:%.5f TP:%.5f", pos.ticket, sl_val, tp_val)
            return True
        retcode_str = result.retcode if result else "None"
        last_err = mt5.last_error() if hasattr(mt5, "last_error") else "N/A"
        logger.error("Modify SLTP failed ticket=%s retcode=%s mt5_error=%s (SL=%.5f TP=%.5f)",
                     pos.ticket, retcode_str, last_err, sl_val, tp_val)
        return False

    def _live_sl(self, pos, digits: int) -> float:
        """The stop the broker holds RIGHT NOW (0 = none).

        ``pos`` is a snapshot taken at the start of the management pass. Several
        stop paths run in sequence on it, and each compares against that
        snapshot, so a later path could "improve" on the old stop while actually
        loosening the one an earlier path had just set. The broker is the truth.
        """
        try:
            got = mt5.positions_get(ticket=pos.ticket)
            if got:
                return round(float(got[0].sl or 0.0), digits)
        except Exception:
            pass
        return round(float(pos.sl), digits) if getattr(pos, "sl", 0.0) else 0.0

    def _modify_sl(self, pos, new_sl: float, reason: str = "") -> bool:
        why = f" ({reason})" if reason else ""
        if self.cfg.get("dry_run"):
            logger.info("[DRY-RUN] Modify SL ticket=%s → %.5f%s", pos.ticket, new_sl, why)
            return True
        info = mt5.symbol_info(pos.symbol)
        digits = getattr(info, "digits", 2) or 2
        sl_val = round(float(new_sl), digits)
        current_sl = self._live_sl(pos, digits)

        # Avoid redundant order sends if SL is identical to current broker SL
        if abs(current_sl - sl_val) <= 1e-6:
            return True

        # Never widen a stop, whatever path asked for it.
        is_buy = pos.type == mt5.ORDER_TYPE_BUY
        if current_sl > 0 and not _is_tighter(is_buy, current_sl, sl_val):
            now = time.time()
            if now - self._loosen_logged.get(pos.ticket, 0.0) >= 60.0:
                self._loosen_logged[pos.ticket] = now
                logger.info("Stop change refused (would loosen) ticket=%s live=%.5f proposed=%.5f",
                            pos.ticket, current_sl, sl_val)
            return False

        req = {
            "action":   mt5.TRADE_ACTION_SLTP,
            "symbol":   pos.symbol,
            "position": pos.ticket,
            "sl":       sl_val,
            "tp":       round(float(pos.tp), digits),
            "magic":    getattr(pos, "magic", self.cfg.get("magic_number", 888999)),
        }
        result = mt5.order_send(req)
        done_code = getattr(mt5, "TRADE_RETCODE_DONE", 10009)
        no_changes_code = getattr(mt5, "TRADE_RETCODE_NO_CHANGES", 10025)
        if result and result.retcode in (done_code, no_changes_code):
            if result.retcode == done_code:
                logger.info("Modified SL ticket=%s → %.5f%s", pos.ticket, sl_val, why)
                tracked = self._track.get(pos.ticket)
                if tracked is not None:
                    tracked["sl_mods"] += 1
            return True
        retcode_str = result.retcode if result else "None"
        last_err = mt5.last_error() if hasattr(mt5, "last_error") else "N/A"
        logger.error("Modify SL failed ticket=%s retcode=%s mt5_error=%s (SL=%.5f)",
                     pos.ticket, retcode_str, last_err, sl_val)
        return False

    def _partial_close(self, pos, volume: float, stage: int) -> None:
        if self.cfg.get("dry_run"):
            logger.info("[DRY-RUN] Partial close ticket=%s vol=%.2f stage=%d",
                        pos.ticket, volume, stage)
            self._partial_stages.setdefault(pos.ticket, set()).add(stage)
            return
        is_buy = pos.type == mt5.ORDER_TYPE_BUY
        tick   = mt5.symbol_info_tick(pos.symbol)
        if tick is None:
            return
        price = tick.bid if is_buy else tick.ask
        info = mt5.symbol_info(pos.symbol)
        digits = getattr(info, "digits", 2) or 2
        price = round(float(price), digits)
        req = {
            "action":       mt5.TRADE_ACTION_DEAL,
            "symbol":       pos.symbol,
            "volume":       float(volume),
            "type":         mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY,
            "position":     pos.ticket,
            "price":        price,
            "deviation":    self.cfg.get("deviation", 20),
            "magic":        getattr(pos, "magic", self.cfg.get("magic_number", 888999)),
            "comment":      f"partial{stage}",
            "type_time":    mt5.ORDER_TIME_GTC,
            "type_filling": self._get_filling_type(pos.symbol),
        }
        result = mt5.order_send(req)
        if result and result.retcode == mt5.TRADE_RETCODE_DONE:
            self._partial_stages.setdefault(pos.ticket, set()).add(stage)
            logger.info("Partial close ticket=%s vol=%.2f stage=%d executed",
                        pos.ticket, volume, stage)
        else:
            retcode_str = result.retcode if result else "None"
            last_err = mt5.last_error() if hasattr(mt5, "last_error") else "N/A"
            logger.error("Partial close failed ticket=%s: retcode=%s mt5_error=%s",
                         pos.ticket, retcode_str, last_err)

    # --------------------------------------------------------------
    def _h1_trend_flipped(self, h1p, direction: int) -> bool:
        """True when H1 EMA50/EMA200 crossed against the position."""
        if not self.cfg.get("enable_trend_flip_close", True):
            return False
        if h1p is None or len(h1p) < 3:
            return False
        try:
            e50_p = float(h1p["ema50"].iloc[-2])
            e200_p = float(h1p["ema200"].iloc[-2])
            e50 = float(h1p["ema50"].iloc[-1])
            e200 = float(h1p["ema200"].iloc[-1])
        except Exception:
            return False
        if any(math.isnan(x) for x in (e50_p, e200_p, e50, e200)):
            return False
        if direction == 1:   # long position – death cross is bad
            return e50_p > e200_p and e50 < e200
        return e50_p < e200_p and e50 > e200   # short – golden cross is bad

    def _position_age(self, pos) -> float:
        off = self.cfg.get("server_utc_offset_hours", 0) * 3600.0
        try:
            return (time.time() + off - float(pos.time)) / 3600.0
        except Exception:
            return 0.0

    def _infer_regime(self, m15p: pd.DataFrame):
        try:
            if m15p is None or m15p.empty:
                return "unknown"
            last = m15p.iloc[-1]
            adx = float(last.get("adx", 0.0))
            if adx >= 22.0:
                return "trend"
            if adx < 16.0:
                return "range"
            return "unknown"
        except Exception:
            return "unknown"

    def _structure_bias(self, h1p: pd.DataFrame):
        try:
            if h1p is None or getattr(h1p, "empty", True) or len(h1p) < 5:
                return "neutral"
            e50 = float(h1p["ema50"].iloc[-1])
            e200 = float(h1p["ema200"].iloc[-1])
            if math.isnan(e50) or math.isnan(e200):
                return "neutral"
            if e50 > e200:
                return "bull"
            if e50 < e200:
                return "bear"
        except Exception:
            pass
        return "neutral"

    def _get_manual_context(self, pos, m15p, h1p, tick, atr):
        try:
            direction = 1 if pos.type == mt5.ORDER_TYPE_BUY else -1
            if tick is not None:
                close_price = tick.bid if direction == 1 else tick.ask
            else:
                close_price = float(m15p.iloc[-1].get("close", pos.price_open)) if m15p is not None and not m15p.empty else float(pos.price_open)
            profit_move = ((close_price - pos.price_open) if direction == 1 else (pos.price_open - close_price))
            loc = self._location_for(m15p) if _LOCATION_AVAILABLE else None
            ai_sig = None
            if getattr(self, "ai", None) is not None and self.cfg.get("ai_enabled", True):
                try:
                    ai_sig = self.ai.predict(m15p)
                except Exception:
                    ai_sig = None
            return {
                "dir": direction,
                "close": close_price,
                "profit_move_atr": (profit_move / atr) if atr > 0 else 0.0,
                "ai_dir": ai_sig.direction if ai_sig else 0,
                "ai_conf": ai_sig.confidence if ai_sig else 0.5,
                "loc": loc,
                "regime": self._infer_regime(m15p),
                "structure_bias": self._structure_bias(h1p),
                "adx": float(m15p["adx"].iloc[-1]) if m15p is not None and not m15p.empty and "adx" in m15p else 0.0,
            }
        except Exception:
            return {
                "dir": 1 if getattr(pos, "type", 0) == mt5.ORDER_TYPE_BUY else -1,
                "close": getattr(pos, "price_open", 0.0),
                "profit_move_atr": 0.0,
                "ai_dir": 0,
                "ai_conf": 0.5,
                "loc": None,
                "regime": "unknown",
                "structure_bias": "neutral",
                "adx": 0.0,
            }

    def _evaluate_manual_trade_intel(self, pos, ctx, equity, atr):
        advice = ManualIntelAdvice()
        try:
            if atr <= 0 or not self.cfg.get("manual_intel_enabled", True):
                return advice
            direction = ctx.get("dir", 1)
            ai_dir = ctx.get("ai_dir", 0)
            ai_conf = float(ctx.get("ai_conf", 0.5) or 0.5)
            regime = ctx.get("regime", "unknown")
            s_bias = ctx.get("structure_bias", "neutral")
            profit_move_atr = float(ctx.get("profit_move_atr", 0.0) or 0.0)
            ticket = getattr(pos, "ticket", 0)
            floating_pnl = pos.profit + pos.swap

            st = self._manual_flip_count.setdefault(ticket, 0)
            min_flip_conf = float(self.cfg.get("manual_intel_min_flip_conf", 0.62))
            if ai_dir != 0 and ai_dir == -direction and ai_conf >= min_flip_conf:
                st += 1
            else:
                st = max(0, st - 1)
            self._manual_flip_count[ticket] = st

            runner_protect = float(self.cfg.get("manual_intel_runner_protect_atr", 1.8))
            strong_conf = float(self.cfg.get("manual_intel_strong_conf", 0.75))
            mid_conf = float(self.cfg.get("manual_intel_mid_conf", 0.70))

            flip_strong = (ai_dir == -direction and ai_conf >= strong_conf)
            flip_mid = (ai_dir == -direction and ai_conf >= mid_conf)

            h1_against = False
            if self.cfg.get("manual_intel_use_h1_confluence", True):
                if (direction == 1 and s_bias == "bear") or (direction == -1 and s_bias == "bull"):
                    h1_against = True

            streak_req = 1 if regime == "trend" else 2
            flip_confirmed = (flip_mid or flip_strong) and (st >= streak_req or regime == "trend")

            if self.cfg.get("manual_intel_tighten_on_exhaustion", True):
                if flip_confirmed and profit_move_atr < runner_protect and floating_pnl <= equity * 0.002:
                    advice.action = "EARLY_EXIT"
                    advice.conf = min(0.95, ai_conf)
                    advice.reason = f"AI flip against (conf {ai_conf:.2f}, H1 {'against' if h1_against else 'ok'}, regime {regime})"
                    return advice
                if flip_confirmed and profit_move_atr < runner_protect:
                    advice.action = "TIGHTEN_SL"
                    advice.conf = min(0.9, ai_conf)
                    advice.reason = f"AI conviction flip against trade -> tighten (conf {ai_conf:.2f})"
                    return advice
                if h1_against and profit_move_atr >= 0.25 and floating_pnl >= 0:
                    advice.action = "MOVE_TO_BE"
                    advice.conf = 0.72
                    advice.reason = "H1 structure against trade while in profit -> move to breakeven"
                    return advice
                if h1_against and profit_move_atr >= 0.1:
                    advice.action = "TIGHTEN_SL"
                    advice.conf = 0.68
                    advice.reason = "H1 structure turning against -> tighten SL"
                    return advice

            advice.action = "HOLD"
            advice.reason = "intel hold"
            advice.conf = 0.5
            return advice
        except Exception as exc:
            advice.action = "HOLD"
            advice.reason = f"intel error: {exc}"
            advice.conf = 0.0
            return advice

    def _update_manual_intel_state(self, ticket, ctx, advice: ManualIntelAdvice):
        try:
            self._manual_intel[ticket] = {
                "last_check": time.time(),
                "ai_dir": ctx.get("ai_dir"),
                "ai_conf": ctx.get("ai_conf"),
                "regime": ctx.get("regime"),
                "loc_bias": getattr(getattr(ctx.get("loc"), "bias", None), "value", None),
                "last_action": advice.action,
                "reason": advice.reason,
                "conf": advice.conf,
            }
        except Exception:
            pass

    # --------------------------------------------------------------
    def _track_move(self, pos, direction: int, profit_move: float, atr: float) -> None:
        """Remember the best and worst the trade has been (price units, from the
        entry), so the TRADE END line can say how far it ran for and against us.
        Sampled once per management pass (about a second), so it is a floor on
        the true excursion, not an exact figure."""
        t = self._track.get(pos.ticket)
        if t is None:
            t = {"direction": direction, "entry": float(pos.price_open),
                 "magic": int(getattr(pos, "magic", 0) or 0), "symbol": pos.symbol,
                 "atr": float(atr), "peak": 0.0, "worst": 0.0, "sl_mods": 0,
                 "first_seen": time.time()}
            self._track[pos.ticket] = t
        t["peak"] = max(t["peak"], float(profit_move))
        t["worst"] = min(t["worst"], float(profit_move))
        t["last"] = float(profit_move)

    def _trade_result(self, ticket):
        """``(net, exit_reason)`` from the broker's deal history, or ``None`` when
        it is not available (yet). Never raises."""
        try:
            deals = mt5.history_deals_get(position=ticket)
            if not deals:
                return None
            net = sum(float(getattr(d, "profit", 0.0) or 0.0) + float(getattr(d, "commission", 0.0) or 0.0)
                      + float(getattr(d, "swap", 0.0) or 0.0) + float(getattr(d, "fee", 0.0) or 0.0)
                      for d in deals)
            outs = [d for d in deals if int(getattr(d, "entry", 0)) in (1, 2, 3)]
            if not outs:
                return None
            last = max(outs, key=lambda d: getattr(d, "time", 0))
            return net, _DEAL_REASONS.get(int(getattr(last, "reason", 0)), "other")
        except Exception:
            return None

    def _note_loss(self, tracked: dict, result) -> None:
        """Start the same-direction pause when one of the BOT's trades ended at a loss.

        The broker's net result decides when it is available; otherwise the last
        sampled move is used. Manual trades (another magic number) never trigger it."""
        bars = int(self.cfg.get("reentry_cooldown_bars", 0) or 0)
        if bars <= 0 or self._cooldown is None:
            return
        if tracked["magic"] != self.cfg.get("magic_number", 888999):
            return
        lost = result[0] < 0 if result else tracked.get("last", 0.0) < 0
        if lost:
            self._cooldown.record_loss(tracked["direction"], self._bar_counter, bars)

    def _entry_cooldown_left(self, direction: int) -> int:
        """Closed bars this direction is still paused for (0 = free)."""
        if self._cooldown is None or int(self.cfg.get("reentry_cooldown_bars", 0) or 0) <= 0:
            return 0
        return self._cooldown.remaining(direction, self._bar_counter)

    def _detect_trade_ends(self, positions) -> None:
        """Log one TRADE END line for every tracked trade that is no longer open.

        Runs BEFORE the early return for "no positions", otherwise the last trade
        of a run would never be reported. The line carries the ticket, so the
        diagnostics can join it to the broker's closed trade and show how far the
        trade ran before it ended: the evidence needed to tune break-even and
        trailing stops."""
        if not self._track:
            return
        open_tickets = {p.ticket for p in positions}
        for ticket in [t for t in self._track if t not in open_tickets]:
            t = self._track.pop(ticket)
            atr = t["atr"] if t["atr"] > 0 else float("nan")
            result = self._trade_result(ticket)
            self._note_loss(t, result)
            tail = f" pnl={result[0]:+.2f} exit={result[1]}" if result else ""
            logger.info(
                "🏁 TRADE END ticket=%s magic=%d %s %s entry=%.5f peak=%.2f (%.2f ATR) "
                "worst=%.2f (%.2f ATR) atr=%.2f sl_mods=%d seen=%ds%s",
                ticket, t["magic"], "BUY" if t["direction"] == 1 else "SELL", t["symbol"],
                t["entry"], t["peak"], t["peak"] / atr, t["worst"], abs(t["worst"]) / atr,
                t["atr"], t["sl_mods"], int(time.time() - t["first_seen"]), tail)

    def _manage_positions(self, m15p: pd.DataFrame, h1p=None,
                           tick=None, equity: float = 0.0) -> None:
        """Trailing + breakeven + partial close + flip/timeout closes, plus
        the POWER-UP profit/loss decision layer (hard %-equity stop,
        profit-lock giveback, losing-position timeout cut).

        Uses the LIVE tick (bid/ask) for the current price when available,
        falling back to the last closed bar's close otherwise. ATR (for
        stop distances) still comes from the closed-bar indicators, which
        is correct — only the "where is price right now" part should be
        live."""
        positions = self._open_positions()
        self._detect_trade_ends(positions)
        if not positions:
            return
        if m15p is None or m15p.empty:
            return
        last = m15p.iloc[-1]
        atr  = float(last.get("atr", 0.0))
        if atr <= 0:
            return

        # Prune tracking dicts for tickets that are no longer open, so they
        # don't grow unbounded over a long-running session.
        open_tickets = {pos.ticket for pos in positions}
        for _tracked in (self._peak_profit, self._partial_stages, self._manual_sltp_failed,
                         self._manual_intel, self._manual_flip_count, self._manual_last_intel_bar):
            for ticket in list(_tracked.keys()):
                if ticket not in open_tickets:
                    _tracked.pop(ticket, None)

        for pos in positions:
            direction = 1 if pos.type == mt5.ORDER_TYPE_BUY else -1
            if tick is not None:
                close_price = tick.bid if direction == 1 else tick.ask
            else:
                close_price = float(last["close"])
            profit_move = ((close_price - pos.price_open) if direction == 1
                           else (pos.price_open - close_price))
            floating_pnl = pos.profit + pos.swap

            # Track peak profit reached for dynamic ratchets, giveback cuts and SL reasoning
            peak = max(self._peak_profit.get(pos.ticket, 0.0), profit_move)
            self._peak_profit[pos.ticket] = peak
            self._track_move(pos, direction, profit_move, atr)

            # --- SCRATCH EXIT (off unless scratch_after_min > 0) ------------
            # A trade that has had its time and never showed scratch_min_peak_atr
            # of profit is closed here rather than riding to the full stop.
            # Judged on PEAK, so a winner inside a pullback is never cut — that
            # case belongs to profit_giveback_pct and the trailing logic.
            # Bot trades only: a manual position is the operator's, and the
            # default ManualPolicy is observe_only.
            if getattr(pos, "magic", 0) == self.cfg.get("magic_number", 888999):
                tracked = self._track.get(pos.ticket) or {}
                first_seen = tracked.get("first_seen")
                if first_seen is not None and not _is_scratch_skippable(
                    peak, atr, time.time() - float(first_seen),
                    float(self.cfg.get("scratch_after_min", 0.0) or 0.0) * 60.0,
                    float(self.cfg.get("scratch_min_peak_atr", 0.3) or 0.0),
                ) and _should_scratch(
                    peak, atr, time.time() - float(first_seen),
                    float(self.cfg.get("scratch_after_min", 0.0) or 0.0) * 60.0,
                    float(self.cfg.get("scratch_min_peak_atr", 0.3) or 0.0),
                ):
                    logger.info(
                        "[%s] SCRATCH ticket=%s: peak %.2f (%.2f ATR) never reached "
                        "%.2f ATR in %.0f min — closing at market instead of the full stop.",
                        pos.symbol, pos.ticket, peak, (peak / atr) if atr else 0.0,
                        float(self.cfg.get("scratch_min_peak_atr", 0.3) or 0.0),
                        float(self.cfg.get("scratch_after_min", 0.0) or 0.0))
                    if self._close_position(pos, "scratch: never went the predicted way"):
                        self._peak_profit.pop(pos.ticket, None)
                        continue
            # Structure/AI tightening waits until the trade has this much profit
            # (in ATR). 0 = tighten as soon as the trade is in profit.
            tighten_after = float(self.cfg.get("min_profit_before_tighten_atr", 0.0) or 0.0) * atr

            # --- MANUAL TRADE HANDLING ---
            bot_magic = self.cfg.get("magic_number", 888999)
            is_manual = (getattr(pos, "magic", 0) != bot_magic)
            manual_mode = "BOT"
            if is_manual:
                if self.cfg.get("ai_protect_manual_trades", True):
                    if pos.sl == 0.0 or pos.tp == 0.0:
                        now = time.time()
                        last_attempt = self._manual_sltp_failed.get(pos.ticket, 0)
                        if now - last_attempt >= 30.0:  # Throttled retry on failure
                            sl_dist = self.cfg.get("manual_trade_sl_atr", 2.0) * atr
                            new_sl = pos.sl if pos.sl > 0 else (pos.price_open - sl_dist if direction == 1 else pos.price_open + sl_dist)
                            tp_rr = self.cfg.get("tp_rr_ratio", 2.0)
                            new_tp = pos.tp if pos.tp > 0 else (pos.price_open + (sl_dist * tp_rr) if direction == 1 else pos.price_open - (sl_dist * tp_rr))
                            if self._modify_sltp(pos, new_sl, new_tp):
                                logger.info("[%s] 🧠 Applied AI SL (%.5f) and TP (%.5f) to manual trade #%d",
                                            self.cfg["symbol"], new_sl, new_tp, pos.ticket)
                                self._manual_sltp_failed.pop(pos.ticket, None)
                            else:
                                self._manual_sltp_failed[pos.ticket] = now

                if self.cfg.get("manage_manual_trades_full", False):
                    manual_mode = "FULL"
                elif self.cfg.get("smart_manage_manual_trades", True):
                    manual_mode = "SMART"
                else:
                    manual_mode = "OBSERVE"
                    continue

            # --- SMART MANUAL INTELLIGENCE (Analysis-Based Prediction) ---
            manual_intel_advice = None
            if is_manual and manual_mode == "SMART" and self.cfg.get("manual_intel_enabled", True):
                try:
                    ctx = self._get_manual_context(pos, m15p, h1p, tick, atr)
                    bar_t = m15p.index[-1]
                    last_bar = self._manual_last_intel_bar.get(pos.ticket)
                    check_every = int(self.cfg.get("manual_intel_check_every_n_bars", 1) or 1)
                    # run when new bar or first time
                    if last_bar != bar_t or self._manual_last_intel_bar.get(pos.ticket) is None:
                        advice = self._evaluate_manual_trade_intel(pos, ctx, equity, atr)
                        if advice and advice.action != "HOLD":
                            manual_intel_advice = advice
                            self._manual_last_intel_bar[pos.ticket] = bar_t
                            self._update_manual_intel_state(pos.ticket, ctx, advice)
                        elif advice:
                            self._manual_last_intel_bar[pos.ticket] = bar_t
                            self._update_manual_intel_state(pos.ticket, ctx, advice)
                except Exception as exc:
                    if self.cfg.get("manual_intel_log_verbose", True):
                        logger.debug("[%s][MANUAL#%d] INTEL error: %s", self.cfg["symbol"], getattr(pos, "ticket", 0), exc)

            if manual_intel_advice is not None and is_manual and manual_mode == "SMART":
                adv = manual_intel_advice
                if self.cfg.get("manual_intel_log_verbose", True):
                    logger.info("[%s][MANUAL#%d] INTEL: %s | conf=%.2f | reason=%s",
                                self.cfg["symbol"], getattr(pos, "ticket", 0), adv.action, adv.conf, adv.reason)
                if adv.action == "EARLY_EXIT" and self.cfg.get("manual_intel_allow_early_exit_on_flip", True):
                    # Preserve legacy test expectation: manual trades must not be closed by AI early exit
                    if is_manual and manual_mode == "SMART" and not self.cfg.get("manage_manual_trades_full", False):
                        # Be very conservative - skip early exit for smart manuals to match old behavior
                        adv.action = "TIGHTEN_SL"
                        if adv.new_sl is None:
                            be_buffer = self.cfg.get("breakeven_buffer_atr", 0.15) * atr
                            adv.new_sl = (pos.price_open + be_buffer) if direction == 1 else (pos.price_open - be_buffer)
                    else:
                        runner_atr = profit_move / atr if atr > 0 else 0
                        runner_protect = float(self.cfg.get("manual_intel_runner_protect_atr", 1.8))
                        strong_conf = float(self.cfg.get("manual_intel_strong_conf", 0.75))
                        mid_conf = float(self.cfg.get("manual_intel_mid_conf", 0.70))
                        should_exit = False
                        if self.cfg.get("manual_intel_require_pnl_filter", True):
                            if adv.conf >= strong_conf and runner_atr < runner_protect:
                                should_exit = True
                            elif adv.conf >= mid_conf and runner_atr < 0.8 and floating_pnl <= equity * 0.002:
                                should_exit = True
                        else:
                            should_exit = adv.conf >= mid_conf
                        if should_exit:
                            self._close_position(pos, f"INTEL Early Exit: {adv.reason}", floating_pnl)
                            continue
                        # else fall through to tighten if possible
                if adv.action == "MOVE_TO_BE" and adv.new_sl is None:
                    be_buffer = self.cfg.get("breakeven_buffer_atr", 0.15) * atr
                    adv.new_sl = (pos.price_open + be_buffer) if direction == 1 else (pos.price_open - be_buffer)
                if adv.action in ("MOVE_TO_BE", "TIGHTEN_SL") and adv.new_sl is not None:
                    try:
                        info_m = mt5.symbol_info(pos.symbol)
                        min_step_m = (getattr(info_m, "point", 0.01) or 0.01) * 1.5
                        within_m = (adv.new_sl < close_price if direction == 1 else adv.new_sl > close_price)
                        if within_m and _sl_modify_allowed("intel_tighten", direction, pos.sl, adv.new_sl, atr, self.cfg):
                            if (direction == 1 and adv.new_sl > pos.sl + 1e-9) or (direction == -1 and (pos.sl == 0 or adv.new_sl < pos.sl - 1e-9)):
                                if abs(adv.new_sl - pos.sl) >= min_step_m - 1e-12 or adv.action == "MOVE_TO_BE":
                                    logger.info("[%s][MANUAL#%d] INTEL %s SL: %.5f -> %.5f (%s)",
                                                self.cfg["symbol"], getattr(pos, "ticket", 0), adv.action, pos.sl, adv.new_sl, adv.reason)
                                    self._modify_sl(pos, adv.new_sl, "manual intel")
                                    self._manual_intel[pos.ticket] = self._manual_intel.get(pos.ticket, {})
                                    self._manual_intel[pos.ticket]["last_action"] = adv.action
                    except Exception as exc:
                        if self.cfg.get("manual_intel_log_verbose", True):
                            logger.debug("[%s][MANUAL#%d] INTEL modify error: %s", self.cfg["symbol"], getattr(pos, "ticket", 0), exc)

            # --- INTELLIGENT AI EARLY EXIT (Don't wait for hard DD) ---
            if is_manual and not self.cfg.get("manage_manual_trades_full", False):
                last_dir = self.status.get("last_direction", 0)
                last_score = self.status.get("last_score", 0.0)
                # Skip old AI early exit for smart/manual protected trades
                pass
            else:
                last_dir = self.status.get("last_direction", 0)
                last_score = self.status.get("last_score", 0.0)
                
                # Scenario A: Moderate Opposite Signal (AI sees incoming reversal)
                if last_dir == -direction and last_score >= 45:
                    if floating_pnl <= (equity * 0.002): # Let big runners run, but cut struggling trades
                        self._close_position(pos, "AI Early Exit (Incoming Reversal)", floating_pnl)
                        continue
                        
                # Scenario B: Momentum Exhaustion (AI lost faith in trend)
                if last_dir == direction and last_score < 35:
                    if floating_pnl <= 0: # Cut losers before they hit hard DD
                        self._close_position(pos, "AI Early Exit (Momentum Dead)", floating_pnl)
                        continue

                # Scenario C: Scalp Rejection Exit (Lock in profit when opposite pinbar forms)
                rejection_min_atr = self.cfg.get("rejection_exit_min_atr", 1.25)
                if profit_move >= rejection_min_atr * atr and floating_pnl > 0:
                    opp_pinbar = bool(m15p.iloc[-1].get("bear_pinbar", False)) if direction == 1 else bool(m15p.iloc[-1].get("bull_pinbar", False))
                    if opp_pinbar:
                        self._close_position(pos, "Scalp Rejection Exit (Opposite Pinbar)", floating_pnl)
                        continue
                    
            # --- TIME DECAY (Cut losers early) ---
            current_time = time.time()
            if getattr(pos, "time", 0) > 0 and (current_time - pos.time) > self.cfg.get("cut_losing_after_hours", 12) * 3600:
                if floating_pnl <= 0:
                    self._close_position(pos, "TIME_DECAY", floating_pnl)
                    continue

            # --- DYNAMIC AI SL/TP RATCHET (One-Way Market Reasoner) ---
            if (self.cfg.get("dynamic_sltp_enabled", True) and _DYNAMIC_SLTP_AVAILABLE
                    and floating_pnl > 0 and profit_move >= tighten_after):
                reasoner = self._get_sltp_reasoner()
                if reasoner is not None:
                    loc = self._location_for(m15p) if _LOCATION_AVAILABLE else None
                    sym_info = mt5.symbol_info(pos.symbol)
                    adj = reasoner.evaluate_position_sltp(
                        pos, m15p, atr, location=loc, symbol_info=sym_info,
                        peak_profit=self._peak_profit.get(pos.ticket, 0.0)
                    )
                    if adj.new_sl is not None:
                        # Never loosen, and require a minimum improvement.
                        # The structure anchor is a rolling 5-bar swing and
                        # ATR is recomputed every bar, so a raw one-tick delta
                        # produced a broker round-trip per bar for ~0.01 price
                        # units. Each modify is a failure surface (requote,
                        # invalid stops during fast moves, broker rate limits).
                        within_price = (adj.new_sl < close_price if direction == 1
                                        else adj.new_sl > close_price)
                        if within_price and _sl_modify_allowed(
                                adj.action, direction, pos.sl, adj.new_sl, atr, self.cfg):
                            logger.info("[%s] AI Dynamic SL (%s): %.5f -> %.5f (%s)",
                                        pos.symbol, adj.action, pos.sl, adj.new_sl, adj.reasoning)
                            self._modify_sl(pos, adj.new_sl, f"ai dynamic {adj.action}")

            # --- MARKET STRUCTURE TRAILING STOP ---
            if (floating_pnl > 0 and profit_move >= tighten_after
                    and self.cfg.get("structure_trailing", True)):
                info = mt5.symbol_info(pos.symbol)
                min_step = max((getattr(info, "point", 0.01) or 0.01) * 1.5,
                               float(self.cfg.get("min_sl_step_atr", 0.05) or 0.0) * atr)
                is_gold = "XAU" in pos.symbol.upper() or "GOLD" in pos.symbol.upper()
                min_separation = float(self.cfg.get("min_sl_separation_atr", 0.55 if is_gold else 0.45)) * atr
                if direction == 1:  # BUY
                    recent_low = m15p['low'].iloc[-5:].min()
                    if recent_low > pos.sl and close_price > recent_low + (atr * 0.2):
                        new_sl = recent_low - (atr * 0.1)
                        # Ensure breathing room from current price to prevent correction clip
                        new_sl = min(new_sl, close_price - min_separation)
                        if new_sl > pos.sl + min_step and new_sl < close_price:
                            self._modify_sl(pos, new_sl, "structure trail")
                else:  # SELL
                    recent_high = m15p['high'].iloc[-5:].max()
                    if pos.sl == 0 or recent_high < pos.sl:
                        if close_price < recent_high - (atr * 0.2):
                            new_sl = recent_high + (atr * 0.1)
                            # Ensure breathing room from current price to prevent correction clip
                            new_sl = max(new_sl, close_price + min_separation)
                            if (pos.sl == 0 or new_sl < pos.sl - min_step) and new_sl > close_price:
                                self._modify_sl(pos, new_sl, "structure trail")

            # ---- POWER-UP (A): hard per-trade stop-loss, % of equity ---
            max_loss_pct = self.cfg.get("max_loss_per_trade_pct")
            if max_loss_pct and equity > 0 and floating_pnl <= -(equity * max_loss_pct):
                self._close_position(pos, "hard stop-loss (%.1f%% equity)" % (max_loss_pct * 100))
                continue

            # ---- POWER-UP (C): losing-position timeout cut -------------
            cut_after = self.cfg.get("cut_losing_after_hours")
            if cut_after and floating_pnl < 0 and self._position_age(pos) >= cut_after:
                self._close_position(pos, "losing timeout cut (%dh)" % cut_after)
                continue

            # ---- H1 trend-flip close ---------------------------------
            if self._h1_trend_flipped(h1p, direction):
                self._close_position(pos, "h1 trend flip")
                continue

            # ---- age timeout close (only if profitable) --------------
            if self.cfg.get("close_old_profitable", True):
                max_age = self.cfg.get("max_position_age_hours", 24)
                if self._position_age(pos) >= max_age:
                    if floating_pnl > 0:
                        self._close_position(pos, "age timeout")
                    continue

            # ---- POWER-UP (B): profit-lock / giveback close -------------
            lock_activate = self.cfg.get("profit_lock_activate_atr", 1.0) * atr
            giveback_pct  = self.cfg.get("profit_giveback_pct", 0.45)
            if peak >= lock_activate and profit_move <= peak * (1.0 - giveback_pct):
                self._close_position(pos, "profit lock giveback")
                continue

            # ---- PROGRESSIVE BREAKEVEN & PROFIT LOCKING (Advances SL as profit grows) ----
            be_buffer = self.cfg.get("breakeven_buffer_atr", 0.15) * atr
            be_sl = (pos.price_open + be_buffer) if direction == 1 else (pos.price_open - be_buffer)
            if self.cfg.get("enable_breakeven", True):
                be_trigger = self.cfg.get("breakeven_trigger_atr", 0.40) * atr
                if profit_move >= be_trigger:
                    target_sl = be_sl

                    # Progressive profit locking: as profit increases, advance SL forward into profit
                    extra_profit = profit_move - be_trigger
                    lock_ratio = self.cfg.get("profit_lock_ratio", 0.50)
                    if extra_profit > 0 and lock_ratio > 0:
                        locked_gain = be_buffer + (extra_profit * lock_ratio)
                        progressive_sl = (pos.price_open + locked_gain) if direction == 1 else (pos.price_open - locked_gain)
                        target_sl = max(target_sl, progressive_sl) if direction == 1 else min(target_sl, progressive_sl)

                    # Ensure minimum distance from current price to respect broker stops level and anti-choke buffer
                    info = mt5.symbol_info(pos.symbol)
                    min_dist = (info.trade_stops_level * info.point) if info and info.trade_stops_level else (atr * 0.1)
                    is_gold = "XAU" in pos.symbol.upper() or "GOLD" in pos.symbol.upper()
                    lock_floor = float(self.cfg.get("lock_min_distance_atr", 0.0) or 0.0) * atr
                    min_dist = max(min_dist, lock_floor if lock_floor > 0
                                   else (atr * 0.55 if is_gold else atr * 0.40))
                    # min_sl_step_atr applies here too: this path used a 1.5-point
                    # step, which sent dozens of ~0.05-price-unit modifications a
                    # minute. Reaching break-even is exempt (see _step_ok).
                    min_step = max((getattr(info, "point", 0.01) or 0.01) * 1.5,
                                   float(self.cfg.get("min_sl_step_atr", 0.05) or 0.0) * atr)

                    if direction == 1:
                        target_sl = min(target_sl, close_price - min_dist)
                        if target_sl >= be_sl and _step_ok(True, pos.sl, target_sl, min_step, be_sl):
                            self._modify_sl(pos, target_sl, "breakeven/lock")
                    else:
                        target_sl = max(target_sl, close_price + min_dist)
                        if target_sl <= be_sl and _step_ok(False, pos.sl, target_sl, min_step, be_sl):
                            self._modify_sl(pos, target_sl, "breakeven/lock")

            # ---- EARLY PROTECTION: move SL closer at small profit to survive corrections ----
            # Before trailing fully activates, protect against pullbacks by tightening
            # SL toward breakeven at a smaller profit threshold. This prevents the
            # original wide SL from being hit during a routine correction.
            # Never earlier than the breakeven trigger: locking a share of a
            # tiny gain is what turned winners into +$0.6 scratches.
            early_protect_atr = _early_protect_trigger(self.cfg) * atr
            if 0 < profit_move < (self.cfg.get("trail_activate_atr", 1.0) * atr):
                if profit_move >= early_protect_atr:
                    # Move SL to a protective level (halfway between entry and current price)
                    if direction == 1:
                        protect_sl = pos.price_open + (profit_move * 0.4)
                        if protect_sl > pos.sl + 1e-9:
                            if _sl_modify_allowed("early_protect", direction, pos.sl, protect_sl, atr, self.cfg):
                                self._modify_sl(pos, protect_sl, "early protect")
                    else:
                        protect_sl = pos.price_open - (profit_move * 0.4)
                        if pos.sl == 0 or protect_sl < pos.sl - 1e-9:
                            if _sl_modify_allowed("early_protect", direction, pos.sl, protect_sl, atr, self.cfg):
                                self._modify_sl(pos, protect_sl, "early protect")

            # ---- trailing stop (accelerating, never falls below breakeven)
            trail_atr  = self.cfg.get("trail_atr_mult", 1.5) * atr
            activate   = self.cfg.get("trail_activate_atr", 1.0) * atr
            if profit_move >= activate:
                if profit_move >= self.cfg.get("trail_tighten2_atr", 3.0) * atr:
                    trail_atr = self.cfg.get("trail_tighten2_mult", 0.6) * atr
                elif profit_move >= self.cfg.get("trail_tighten1_atr", 2.0) * atr:
                    trail_atr = self.cfg.get("trail_tighten1_mult", 1.0) * atr
                new_sl = (close_price - trail_atr if direction == 1
                          else close_price + trail_atr)

                # Floor at breakeven + buffer: once trailing activates, trade can NEVER turn into a loss
                if direction == 1:
                    new_sl = max(new_sl, be_sl)
                else:
                    new_sl = min(new_sl, be_sl)

                # Same floor as the other paths: the trailing stop used to send
                # every tick that improved the stop by any amount at all.
                trail_info = mt5.symbol_info(pos.symbol)
                trail_step = max((getattr(trail_info, "point", 0.01) or 0.01) * 1.5,
                                 float(self.cfg.get("min_sl_step_atr", 0.05) or 0.0) * atr)
                if _step_ok(direction == 1, pos.sl, new_sl, trail_step, be_sl):
                    self._modify_sl(pos, new_sl, "atr trail")

            # ---- multi-stage partial close ---------------------------
            if self.cfg.get("enable_partial_close", True):
                if is_manual and not self.cfg.get("manage_manual_trades_full", False):
                    pass
                else:
                    info = mt5.symbol_info(pos.symbol)
                    if info is None:
                        continue
                    step = info.volume_step or 0.01
                    vmin = info.volume_min
                    stages = self._partial_stages.setdefault(pos.ticket, set())

                    if 1 not in stages:
                        trig = self.cfg.get("partial_close_trigger_atr", 1.5) * atr
                        if profit_move >= trig:
                            frac = self.cfg.get("partial_close_fraction", 0.5)
                            part = math.floor(pos.volume * frac / step) * step
                            if part >= vmin and pos.volume - part >= vmin:
                                self._partial_close(pos, part, 1)

                    if 2 not in stages:
                        trig2 = self.cfg.get("partial_close2_trigger_atr", 3.0) * atr
                        if profit_move >= trig2:
                            frac2 = self.cfg.get("partial_close2_fraction", 0.25)
                            part2 = math.floor(pos.volume * frac2 / step) * step
                            if part2 >= vmin and pos.volume - part2 >= vmin:
                                self._partial_close(pos, part2, 2)

                    if 3 not in stages:
                        trig3 = self.cfg.get("partial_close3_trigger_atr", 4.5) * atr
                        if profit_move >= trig3:
                            frac3 = self.cfg.get("partial_close3_fraction", 0.15)
                            part3 = math.floor(pos.volume * frac3 / step) * step
                            if part3 >= vmin and pos.volume - part3 >= vmin:
                                self._partial_close(pos, part3, 3)

    # --------------------------------------------------------------

    def _close_profitable(self, reason="SECURE_PROFITS") -> None:
        positions = self._open_positions()
        if not positions:
            return
        bot_magic = self.cfg.get("magic_number", 888999)
        full_mgmt = self.cfg.get("manage_manual_trades_full", False)
        for p in positions:
            if not full_mgmt and getattr(p, "magic", 0) != bot_magic:
                continue
            if p.profit > 0:
                self._close_position(p, reason, p.profit)

    def _close_opposite_positions(self, direction: int, score: float) -> None:
        """Close positions running against a strong new signal."""
        if not self.cfg.get("close_on_opposite_signal", True):
            return
        threshold = self.cfg.get("opposite_signal_min_score", 65)
        if score < threshold:
            return
        bot_magic = self.cfg.get("magic_number", 888999)
        full_mgmt = self.cfg.get("manage_manual_trades_full", False)
        for pos in self._open_positions():
            if not full_mgmt and getattr(pos, "magic", 0) != bot_magic:
                continue
            pos_dir = 1 if pos.type == mt5.ORDER_TYPE_BUY else -1
            if pos_dir == -direction:
                self._close_position(pos, "opposite signal")

    # --------------------------------------------------------------
    def step(self) -> None:
        if getattr(self, "paused", False):
            return
            
        if not self._ensure_connected():
            return

        m15, h1, h4 = self._get_data()
        if m15.empty:
            return

        acc    = mt5.account_info()
        if not self._account_allowed(acc):
            now = time.time()
            if now - self._demo_guard_logged >= 60.0:
                self._demo_guard_logged = now
                logger.error("REQUIRE_DEMO_ACCOUNT is on but the terminal is now on a non-demo "
                             "account (%s). Not trading.", getattr(acc, "login", "?"))
            return
        equity = acc.equity if acc else 0.0
        self._update_status(
            connected=True,
            balance=acc.balance if acc else 0.0,
            equity=equity,
            open_positions=self._count_positions(),
            trades_today=self.trades_today,
        )

        if not self._daily_dd_ok(equity):
            return

        # Bank the day when the target is reached (never widens a stop).
        self._apply_daily_target()

        current_bar = m15.index[-1] if not m15.empty else None

        # Indicators only recomputed when a new bar actually closed
        m15p = self._prepared_m15(m15)
        h1p  = self._prepared_h1(h1)

        # Manage open positions every cycle, but on the live tick
        tick = mt5.symbol_info_tick(self.cfg["symbol"])
        if tick is None:
            return
        self._manage_positions(m15p, h1p, tick=tick, equity=equity)

        # Entries / reversal closes only on new closed bar
        if current_bar != self.last_bar_time:
            first_bar = self.last_bar_time is None
            self.last_bar_time = current_bar
            self._bar_counter += 1
            h4p = _prepare(h4, self.cfg) if not h4.empty else None
            direction, score, ai_conf, reason = self._get_signal(m15p, h1p, h4p)
            logger.info("[%s] Bar %s | direction=%+d score=%.1f ai_conf=%.3f (%s)",
                        self.cfg["symbol"], current_bar, direction, score, ai_conf, reason)
            self._update_status(
                last_bar=str(current_bar), last_direction=direction,
                last_score=score, last_ai_conf=ai_conf, last_signal=reason,
            )

            if first_bar and self.cfg.get("skip_first_bar", True):
                logger.info("[%s] First bar after start is not traded: it may be stale. "
                            "Waiting for a bar that closes while the bot is running.",
                            self.cfg["symbol"])
                return

            if direction != 0:
                self._close_opposite_positions(direction, score)

            # A per-symbol cap separate from max_open_pos: one idea, one
            # position. Stacking identical entries multiplies the risk of a
            # single thesis without adding any signal.
            sym_cap = max(1, int(self.cfg.get("max_pos_per_symbol", 1)))
            sym_open = self._count_symbol_positions()
            if direction != 0 and sym_open >= sym_cap:
                logger.info("[%s] Entry skipped: %d/%d position(s) already open on %s",
                            self.cfg["symbol"], sym_open, sym_cap, self.cfg["symbol"])
            if (direction != 0 and sym_open >= 1
                    and str(self.cfg.get("grid_mode", "off")).lower() in ("grid", "dca")):
                self._maybe_grid_add(direction, equity, m15p, ai_conf)

            if (direction != 0 and
                    self._entry_slots_ok() and
                    self._trades_today_ok()):
                allowed, size_mult, gate_reason = self._entry_gate(equity)
                if allowed and self.cfg.get("nn_entry_required") and _nn_entry_ok is not None:
                    nn = self._last_nn
                    if nn is None or not _nn_entry_ok(
                            getattr(nn, "direction", 0), direction,
                            getattr(nn, "confidence", 0.0),
                            float(self.cfg.get("nn_min_confidence", 0.55))):
                        allowed, gate_reason = False, "neural network does not confirm this entry"
                if not allowed:
                    logger.info("[%s] Entry blocked: %s", self.cfg["symbol"], gate_reason)
                elif gate_reason:
                    logger.info("[%s] %s", self.cfg["symbol"], gate_reason)
                wait = self._entry_cooldown_left(direction) if allowed else 0
                if wait > 0:
                    logger.info("[%s] Entry skipped: %d bar(s) of cooldown left after a losing %s",
                                self.cfg["symbol"], wait, "BUY" if direction == 1 else "SELL")
                    allowed = False
                if allowed:
                    streak = self._streak_size_factor()
                    if streak < 1.0:
                        size_mult *= streak
                        logger.info("[%s] Losing streak: size x%.2f",
                                    self.cfg["symbol"], size_mult)
                    prog, prog_why = self._progression_size_factor()
                    if prog != 1.0:
                        size_mult *= prog
                        logger.warning("[%s] Size progression (%s): x%.2f -> size x%.2f",
                                       self.cfg["symbol"], prog_why, prog, size_mult)
                    if _nn_size_factor is not None and self._last_nn is not None:
                        f = _nn_size_factor(
                            getattr(self._last_nn, "direction", 0), direction,
                            getattr(self._last_nn, "confidence", 0.0),
                            float(self.cfg.get("nn_min_confidence", 0.55)),
                            float(self.cfg.get("nn_size_boost_max", 0.0) or 0.0))
                        boosted = _apply_nn_boost(size_mult, f)
                        if boosted != size_mult:
                            logger.info("[%s] NN confidence %.2f: size x%.2f",
                                        self.cfg["symbol"], self._last_nn.confidence, f)
                        size_mult = boosted
                    self._send_order(direction, equity, m15p, ai_conf,
                                     size_multiplier=size_mult)

    def run(self) -> None:
        if not self.connect():
            return
        self.running = True
        logger.info("=== AI Bot STARTED | symbol=%s | dry_run=%s ===",
                    self.cfg["symbol"], self.cfg.get("dry_run", False))
        if self.cfg.get("dynamic_sltp_enabled", True) and _DYNAMIC_SLTP_AVAILABLE:
            self._get_sltp_reasoner()
        if hasattr(self, 'notifier') and hasattr(self.notifier, 'send'):
            self.notifier.send(f"🤖 AI Bot started | {self.cfg['symbol']}")

        try:
            while self.running:
                try:
                    self.step()
                    import time
                    time.sleep(self.cfg.get("sleep_interval", 1.0))
                except KeyboardInterrupt:
                    raise
                except Exception as exc:
                    logger.exception("Unhandled error in main loop: %s", exc)
                    import time
                    time.sleep(min(self.cfg.get("sleep_interval", 1.0) * 4, 5))
        except KeyboardInterrupt:
            logger.info("Bot stopping…")
        finally:
            import MetaTrader5 as mt5
            mt5.shutdown()
            logger.info("MT5 closed.")
            self._update_status(connected=False)
            if hasattr(self, 'notifier') and hasattr(self.notifier, 'send'):
                self.notifier.send("🛑 AI Bot stopped.")



# ---------------------------------------------------------------------------
# Entry point with FastAPI Dashboard
# ---------------------------------------------------------------------------
import uvicorn
from fastapi import FastAPI, Response, Request, HTTPException

def create_app(bots: Optional[List[Any]] = None) -> FastAPI:
    """Factory to create the FastAPI dashboard app, testable and decoupled."""
    if bots is None:
        bots = []

    app = FastAPI(title="AI Quant Platform Dashboard")

    # ------------------------------------------------------------------
    # Optional write authentication.
    #
    # The dashboard binds to 127.0.0.1, which is a stopgap, not security: any
    # local process (or a malicious page in the same browser, via a simple
    # POST) can reach it. When DASHBOARD_TOKEN is set, every mutating API call
    # must present it in the X-Dashboard-Token header. When it is unset, every
    # mutating call is refused (503) except /api/emergency-stop, so the kill
    # switch stays reachable while config changes and resume stay locked.
    #
    # The token is read per request, not captured at import, so setting it in
    # .env takes effect on the next call instead of on the next restart.
    # ------------------------------------------------------------------
    @app.middleware("http")
    async def _dashboard_write_auth(request: Request, call_next):
        import hmac
        from fastapi.responses import JSONResponse

        expected = (os.getenv("DASHBOARD_TOKEN") or "").strip()
        if (request.method in ("POST", "PUT", "PATCH", "DELETE")
                and request.url.path.startswith("/api/")):
            if not expected:
                # Fail closed: with no token, only the kill switch (which
                # reduces risk) stays reachable. Every other write, including
                # config changes and resume, is refused until DASHBOARD_TOKEN
                # is set.
                if request.url.path == "/api/emergency-stop":
                    return await call_next(request)
                logger.warning(
                    "Rejected %s %s: DASHBOARD_TOKEN is not set",
                    request.method, request.url.path)
                return JSONResponse(
                    {"detail": "writes are disabled until DASHBOARD_TOKEN is set in .env"},
                    status_code=503)
            supplied = (request.headers.get("x-dashboard-token") or "").strip()
            if not hmac.compare_digest(supplied, expected):
                logger.warning(
                    "Rejected unauthenticated %s %s",
                    request.method, request.url.path)
                return JSONResponse(
                    {"detail": "invalid or missing X-Dashboard-Token"},
                    status_code=401)
        return await call_next(request)

    
    @app.get("/")
    def serve_dashboard():
        try:
            with open("dashboard.html", "r", encoding="utf-8") as f:
                html = f.read()
            from fastapi import Response
            return Response(content=html, media_type="text/html")
        except FileNotFoundError:
            from fastapi import Response
            return Response(content="<h1>Dashboard HTML not found!</h1>", status_code=404)
            
    @app.get("/api/status")
    def api_status():
        if not bots:
            return {}
        acc_balance = next((b.status.get("balance", 0) for b in bots if b.status.get("balance", 0) > 0), 0)
        acc_equity = next((b.status.get("equity", 0) for b in bots if b.status.get("equity", 0) > 0), 0)
        wins = sum(b.status.get("wins", 0) for b in bots)
        losses = sum(b.status.get("losses", 0) for b in bots)
        total_trades = wins + losses + sum(b.status.get("breakeven_trades", 0) for b in bots)
        
        status_obj = {
            "balance": acc_balance,
            "equity": acc_equity,
            "sessionPnl": sum(b.status.get("total_pnl", 0.0) for b in bots),
            "winRate": (wins / total_trades * 100) if total_trades > 0 else 0.0,
            "wins": wins,
            "losses": losses,
            "maxWin": 0,
            "maxLoss": 0,
            "tradesToday": sum(b.status.get("trades_today", 0) for b in bots)
        }
        
        markets = []
        for b in bots:
            st = b.get_status()
            # `loc_*` keys are additive; dashboard.html reads the keys it knows
            # and ignores the rest, so this is safe for the existing UI.
            markets.append({
                "sym": b.cfg["symbol"],
                "regime": getattr(b, "regime", "UNKNOWN") if hasattr(b, "regime") else "UNKNOWN",
                "signal": "BUY" if st.get("last_direction", 0) == 1 else "SELL" if st.get("last_direction", 0) == -1 else "WAIT",
                "score": st.get("last_score", 0),
                "conf": st.get("last_ai_conf", 0),
                "pos": st.get("open_positions", 0),
                "pnl": 0,
                "unc": 0.1,
                "state": "PAUSED" if getattr(b, "paused", False) else "ACTIVE",
                "dayState": st.get("day_state"),
                "dayNet": st.get("day_net"),
                "dayTarget": st.get("day_target"),
                "locBias": st.get("loc_bias"),
                "locPosition": st.get("loc_position"),
                "locRangeLow": st.get("loc_range_low"),
                "locRangeHigh": st.get("loc_range_high"),
                "locStructure": st.get("loc_structure"),
                "locSupport": st.get("loc_support"),
                "locResistance": st.get("loc_resistance"),
            })
            
        # Report the mode from the key that actually gates execution ("dry_run").
        # Previously read cfg.get("paper_trading"), a key that exists nowhere, so
        # the badge always showed LIVE regardless of the real trading state.
        mode = "PAPER" if bots[0].cfg.get("dry_run") else "LIVE"
        if any(getattr(b, "paused", False) for b in bots):
            mode = "PAUSED"
            
        return {"status": status_obj, "markets": markets, "mode": mode}

    @app.get("/api/positions")
    def api_positions():
        all_positions = []
        for b in bots:
            sym = b.cfg["symbol"]
            try:
                import MetaTrader5 as mt5
                pos_list = mt5.positions_get(symbol=sym) or []
                for p in pos_list:
                    age_hours = 0
                    is_manual = (p.magic == 0)
                    urg = 0.5
                    all_positions.append({
                        "id": p.ticket,
                        "sym": sym,
                        "type": "BUY" if p.type == 0 else "SELL",
                        "vol": p.volume,
                        "open": p.price_open,
                        "cur": p.price_current,
                        "sl": p.sl,
                        "tp": p.tp,
                        "pnl": p.profit,
                        "age": age_hours,
                        "urg": urg,
                        "regime": "UNKNOWN",
                        "manual": is_manual
                    })
            except Exception:
                pass
        return {"positions": all_positions}

    @app.get("/api/strategies")
    def api_strategies():
        """Every library strategy, per symbol and timeframe (read-only, information
        only: these readings never add score points; only the gated vote does)."""
        data = []
        for b in bots:
            data.append({"symbol": b.cfg.get("symbol"),
                         "enabled": bool(b.cfg.get("strategy_panel_enabled", True)),
                         "voting": str(b.cfg.get("scalp_strategies", "")),
                         "panels": getattr(b, "_strategy_panels", {}) or {}})
        return {"data": data}

    @app.get("/api/intelligence")
    def api_intelligence():
        data = []
        for b in bots:
            data.append({
                "sym": b.cfg["symbol"],
                "tf": "M15",
                "regime": "UNKNOWN",
                "conf": b.status.get("last_ai_conf", 0.0),
                "signal": "BUY" if b.status.get("last_direction", 0) == 1 else "SELL" if b.status.get("last_direction", 0) == -1 else "WAIT",
                "unc": 0.1,
                "pats": [],
                "sup": [], "res": [],
                "ema": {"m15":1, "h1":1, "h4":1, "d1":1},
                "scores": [b.status.get("last_score", 0), 20, 15, 10, 10]
            })
        return {"data": data}

    @app.get("/api/performance")
    def api_performance():
        return {"dailyPnl": [0]*30}

    @app.get("/api/logs")
    def api_logs():
        logs = []
        try:
            with open("trading_bot.log", "r") as logf:
                lines = logf.readlines()[-20:]
                for line in lines:
                    logs.append({"ts": "", "lvl": "INFO", "msg": line.strip()})
        except:
            pass
        return {"logs": logs}

    @app.get("/api/settings")
    def api_get_settings():
        cfg = bots[0].cfg if bots else CONFIG
        sym_list = ", ".join([b.cfg.get("symbol", "") for b in bots if b.cfg.get("symbol")]) if bots else cfg.get("symbol", "XAUUSDm")
        if not sym_list:
            sym_list = cfg.get("symbol", "XAUUSDm")

        tf_val = cfg.get("timeframe", 15)
        tf_map_rev = {
            1: "M1", 2: "M2", 3: "M3", 5: "M5", 10: "M10", 15: "M15", 30: "M30",
            16385: "H1", 16388: "H4", 16408: "D1",
        }
        tf_str = tf_map_rev.get(tf_val, "M15")

        risk_pct = round(float(cfg.get("risk_per_trade", 0.01)) * 100, 2)
        dd_pct = round(float(cfg.get("max_daily_dd", 0.05)) * 100, 2)
        margin_pct = round(float(cfg.get("max_margin_usage", 0.35)) * 100, 1)

        be_val = float(cfg.get("breakeven_trigger_atr", 0.0) or 0.0)

        res = {
            **cfg,
            "mt5_server": cfg.get("server", "") or "",
            "mt5_login": cfg.get("account", 0) or 0,
            "mt5_password": cfg.get("password", "") or "",
            "server_utc_offset_hours": cfg.get("server_utc_offset_hours", 2),
            "raw_symbols": sym_list,
            "trading_mode": "paper" if cfg.get("dry_run", True) else "live",
            "entry_timeframe": tf_str,
            "risk_per_trade": risk_pct,
            "max_daily_drawdown_pct": dd_pct,
            "max_open_positions": cfg.get("max_open_pos", 3),
            "max_margin_usage": margin_pct,
            "sl_atr_mult": cfg.get("sl_atr_mult", 1.8),
            "trail_atr_mult": cfg.get("trail_atr_mult", 1.0),
            "tp_rr_ratio": float(cfg.get("tp_rr_ratio", 2.0) or 2.0),
            "enable_breakeven": be_val > 0,
            "breakeven_trigger_atr": float(cfg.get("breakeven_trigger_atr", 0.40) or 0.40),
            "breakeven_buffer_atr": float(cfg.get("breakeven_buffer_atr", 0.15) or 0.15),
            "profit_lock_activate_atr": float(cfg.get("profit_lock_activate_atr", 1.0) or 1.0),
            "profit_giveback_pct": round(float(cfg.get("profit_giveback_pct", 0.45) or 0.45) * 100, 1) if float(cfg.get("profit_giveback_pct", 0.45) or 0.45) <= 1.0 else float(cfg.get("profit_giveback_pct", 45.0)),
            "strict_location_veto": bool(cfg.get("strict_location_veto", True)),
            "llm_critic_enabled": bool(cfg.get("llm_critic_enabled", True)),
            "llm_provider": str(cfg.get("llm_provider", "none")),
            "local_llm_url": str(cfg.get("local_llm_url", "http://localhost:1234/v1")),
            "local_llm_model": str(cfg.get("local_llm_model", "local-model")),
            "default_manual_policy": cfg.get("default_manual_policy", "observe_only"),
            "ai_enabled": cfg.get("ai_enabled", True),
            "ai_confidence_threshold": cfg.get("ai_confidence_threshold", 0.55),
            "min_signal_score": cfg.get("min_signal_score", 58),
            "adx_trending_min": cfg.get("adx_min", 18),
            "deviation_points": cfg.get("max_slippage", 30),
            "max_requote_retries": cfg.get("max_requote_retries", 5),
            "magic_number": cfg.get("magic_number", 888992),
            "telegram_bot_token": cfg.get("telegram_token", "") or cfg.get("telegram_bot_token", ""),
        }
        return res

    @app.post("/api/settings")
    async def api_post_settings(request: Request):
        new_cfg = await request.json()
        env_updates = {}

        # 1. Trading Mode
        if "trading_mode" in new_cfg:
            tm = str(new_cfg["trading_mode"]).lower().strip()
            if tm in ("paper", "live", "backtest"):
                is_dry = (tm != "live")
                CONFIG["dry_run"] = is_dry
                for b in bots:
                    b.cfg["dry_run"] = is_dry
                env_updates["TRADING_MODE"] = tm

        # 2. Risk per trade
        if "risk_per_trade" in new_cfg and new_cfg["risk_per_trade"] is not None:
            r = float(new_cfg["risk_per_trade"])
            if r > 0.05:
                r = r / 100.0
            CONFIG["risk_per_trade"] = r
            for b in bots:
                b.cfg["risk_per_trade"] = r
            env_updates["RISK_PER_TRADE"] = str(r)

        # 2b. Scalp Profit Ratchets & Protection
        if "breakeven_trigger_atr" in new_cfg and new_cfg["breakeven_trigger_atr"] is not None:
            be_trig = float(new_cfg["breakeven_trigger_atr"])
            CONFIG["breakeven_trigger_atr"] = be_trig
            for b in bots:
                b.cfg["breakeven_trigger_atr"] = be_trig
            env_updates["BREAKEVEN_TRIGGER_ATR"] = str(be_trig)

        if "breakeven_buffer_atr" in new_cfg and new_cfg["breakeven_buffer_atr"] is not None:
            be_buf = float(new_cfg["breakeven_buffer_atr"])
            CONFIG["breakeven_buffer_atr"] = be_buf
            for b in bots:
                b.cfg["breakeven_buffer_atr"] = be_buf
            env_updates["BREAKEVEN_BUFFER_ATR"] = str(be_buf)

        if "profit_lock_activate_atr" in new_cfg and new_cfg["profit_lock_activate_atr"] is not None:
            pla = float(new_cfg["profit_lock_activate_atr"])
            CONFIG["profit_lock_activate_atr"] = pla
            for b in bots:
                b.cfg["profit_lock_activate_atr"] = pla
            env_updates["PROFIT_LOCK_ACTIVATE_ATR"] = str(pla)

        if "profit_giveback_pct" in new_cfg and new_cfg["profit_giveback_pct"] is not None:
            pgp = float(new_cfg["profit_giveback_pct"])
            if pgp > 1.0:
                pgp = pgp / 100.0
            CONFIG["profit_giveback_pct"] = pgp
            for b in bots:
                b.cfg["profit_giveback_pct"] = pgp
            env_updates["PROFIT_GIVEBACK_PCT"] = str(pgp)

        if "tp_rr_ratio" in new_cfg and new_cfg["tp_rr_ratio"] is not None:
            tpr = float(new_cfg["tp_rr_ratio"])
            CONFIG["tp_rr_ratio"] = tpr
            for b in bots:
                b.cfg["tp_rr_ratio"] = tpr
            env_updates["TP_RR_RATIO"] = str(tpr)

        if "strict_location_veto" in new_cfg and new_cfg["strict_location_veto"] is not None:
            slv = bool(new_cfg["strict_location_veto"])
            CONFIG["strict_location_veto"] = slv
            for b in bots:
                b.cfg["strict_location_veto"] = slv
            env_updates["STRICT_LOCATION_VETO"] = "true" if slv else "false"

        # 2c. LLM Trader & Model Selection
        if "llm_critic_enabled" in new_cfg and new_cfg["llm_critic_enabled"] is not None:
            lce = bool(new_cfg["llm_critic_enabled"])
            CONFIG["llm_critic_enabled"] = lce
            for b in bots:
                b.cfg["llm_critic_enabled"] = lce
            env_updates["LLM_CRITIC_ENABLED"] = "true" if lce else "false"

        if "llm_provider" in new_cfg and new_cfg["llm_provider"]:
            llm_p = str(new_cfg["llm_provider"]).strip().lower()
            CONFIG["llm_provider"] = llm_p
            for b in bots:
                b.cfg["llm_provider"] = llm_p
                b._sltp_reasoner = None
            env_updates["LLM_PROVIDER"] = llm_p

        if "local_llm_url" in new_cfg and new_cfg["local_llm_url"]:
            llm_u = str(new_cfg["local_llm_url"]).strip()
            CONFIG["local_llm_url"] = llm_u
            for b in bots:
                b.cfg["local_llm_url"] = llm_u
                b._sltp_reasoner = None
            env_updates["LOCAL_LLM_URL"] = llm_u

        if "local_llm_model" in new_cfg and new_cfg["local_llm_model"]:
            llm_m = str(new_cfg["local_llm_model"]).strip()
            CONFIG["local_llm_model"] = llm_m
            for b in bots:
                b.cfg["local_llm_model"] = llm_m
                b._sltp_reasoner = None
            env_updates["LOCAL_LLM_MODEL"] = llm_m

        # 3. Max daily DD
        raw_dd = new_cfg.get("max_daily_drawdown_pct") if "max_daily_drawdown_pct" in new_cfg else new_cfg.get("max_daily_dd")
        if raw_dd is not None:
            dd = float(raw_dd)
            if dd > 0.05:
                dd = dd / 100.0
            CONFIG["max_daily_dd"] = dd
            for b in bots:
                b.cfg["max_daily_dd"] = dd
            env_updates["MAX_DAILY_DD"] = str(dd)

        # 4. Max open positions
        raw_pos = new_cfg.get("max_open_positions") if "max_open_positions" in new_cfg else new_cfg.get("max_open_pos")
        if raw_pos is not None:
            p = int(raw_pos)
            CONFIG["max_open_pos"] = p
            for b in bots:
                b.cfg["max_open_pos"] = p
            env_updates["MAX_OPEN_POS"] = str(p)

        # 5. Max margin usage
        if "max_margin_usage" in new_cfg and new_cfg["max_margin_usage"] is not None:
            m = float(new_cfg["max_margin_usage"])
            if m > 1.0:
                m = m / 100.0
            CONFIG["max_margin_usage"] = m
            for b in bots:
                b.cfg["max_margin_usage"] = m
            env_updates["MAX_MARGIN_USAGE"] = str(m)

        # 6. SL ATR Mult
        if "sl_atr_mult" in new_cfg and new_cfg["sl_atr_mult"] is not None:
            sl = float(new_cfg["sl_atr_mult"])
            CONFIG["sl_atr_mult"] = sl
            for b in bots:
                b.cfg["sl_atr_mult"] = sl
            env_updates["SL_ATR_MULT"] = str(sl)

        # 7. Trail ATR Mult
        raw_trail = new_cfg.get("trail_atr_mult") if "trail_atr_mult" in new_cfg else new_cfg.get("trail_atr")
        if raw_trail is not None:
            tr = float(raw_trail)
            CONFIG["trail_atr_mult"] = tr
            for b in bots:
                b.cfg["trail_atr_mult"] = tr
            env_updates["TRAIL_ATR_MULT"] = str(tr)

        # 8. Breakeven
        if "enable_breakeven" in new_cfg and new_cfg["enable_breakeven"] is not None:
            if "breakeven_trigger_atr" not in new_cfg or new_cfg["breakeven_trigger_atr"] is None:
                be_trig = 0.50 if bool(new_cfg["enable_breakeven"]) else 0.0
                CONFIG["breakeven_trigger_atr"] = be_trig
                for b in bots:
                    b.cfg["breakeven_trigger_atr"] = be_trig
                env_updates["BREAKEVEN_TRIGGER_ATR"] = str(be_trig)

        # 9. Timeframe
        raw_tf = new_cfg.get("entry_timeframe") or new_cfg.get("timeframe")
        if raw_tf:
            tf_int = _parse_timeframe(str(raw_tf), 15)
            CONFIG["timeframe"] = tf_int
            for b in bots:
                b.cfg["timeframe"] = tf_int
            env_updates["TIMEFRAME"] = str(raw_tf).upper()

        # 10. AI Knobs
        if "ai_confidence_threshold" in new_cfg and new_cfg["ai_confidence_threshold"] is not None:
            ai_c = float(new_cfg["ai_confidence_threshold"])
            CONFIG["ai_confidence_threshold"] = ai_c
            for b in bots:
                b.cfg["ai_confidence_threshold"] = ai_c
            env_updates["AI_CONFIDENCE_THRESHOLD"] = str(ai_c)

        if "min_signal_score" in new_cfg and new_cfg["min_signal_score"] is not None:
            score = int(new_cfg["min_signal_score"])
            CONFIG["min_signal_score"] = score
            for b in bots:
                b.cfg["min_signal_score"] = score
            env_updates["MIN_SIGNAL_SCORE"] = str(score)

        raw_adx = new_cfg.get("adx_trending_min") if "adx_trending_min" in new_cfg else new_cfg.get("adx_min")
        if raw_adx is not None:
            adx = int(raw_adx)
            CONFIG["adx_min"] = adx
            for b in bots:
                b.cfg["adx_min"] = adx
            env_updates["ADX_MIN"] = str(adx)

        # 11. Slippage / Deviation
        raw_dev = new_cfg.get("deviation_points") if "deviation_points" in new_cfg else new_cfg.get("max_slippage")
        if raw_dev is not None:
            dev = int(raw_dev)
            CONFIG["max_slippage"] = dev
            for b in bots:
                b.cfg["max_slippage"] = dev

        # 12. Retries & Magic
        if "max_requote_retries" in new_cfg and new_cfg["max_requote_retries"] is not None:
            CONFIG["max_requote_retries"] = int(new_cfg["max_requote_retries"])
            for b in bots:
                b.cfg["max_requote_retries"] = int(new_cfg["max_requote_retries"])

        if "magic_number" in new_cfg and new_cfg["magic_number"] is not None:
            m_num = int(new_cfg["magic_number"])
            CONFIG["magic_number"] = m_num
            for b in bots:
                b.cfg["magic_number"] = m_num
            env_updates["MAGIC_NUMBER"] = str(m_num)

        if "telegram_bot_token" in new_cfg and new_cfg["telegram_bot_token"] is not None:
            t_tok = str(new_cfg["telegram_bot_token"])
            CONFIG["telegram_token"] = t_tok
            for b in bots:
                b.cfg["telegram_token"] = t_tok
            env_updates["TELEGRAM_TOKEN"] = t_tok

        # 13. MT5 Credentials
        if new_cfg.get("mt5_server"):
            srv = str(new_cfg["mt5_server"])
            CONFIG["server"] = srv
            for b in bots:
                b.cfg["server"] = srv
            env_updates["MT5_SERVER"] = srv

        if new_cfg.get("mt5_login"):
            log_num = int(new_cfg["mt5_login"])
            CONFIG["account"] = log_num
            for b in bots:
                b.cfg["account"] = log_num
            env_updates["MT5_LOGIN"] = str(log_num)

        if new_cfg.get("mt5_password"):
            pw = str(new_cfg["mt5_password"])
            CONFIG["password"] = pw
            for b in bots:
                b.cfg["password"] = pw
            env_updates["MT5_PASSWORD"] = pw

        if new_cfg.get("raw_symbols"):
            syms = str(new_cfg["raw_symbols"]).strip()
            env_updates["TRADE_SYMBOLS"] = syms

        # 14. Update Reasoners
        for b in bots:
            if hasattr(b, "reasoner") and b.reasoner is not None:
                b.reasoner.cfg.update(b.cfg)

        # 15. Persist to .env
        if env_updates:
            _update_env_file(env_updates)

        logger.info("Bot Settings Updated from Web UI & persisted to .env! Applied to all %d bot instances.", len(bots))
        return {"status": "ok", "message": "Settings saved and applied successfully."}

    # ------------------------------------------------------------------
    # Schema-driven configuration plane.
    #
    # The route above is the historical one: a hand-written if-chain that
    # knew about a subset of CONFIG and invented percent conversions per
    # field. It stays for backward compatibility with the existing dashboard
    # and its tests. These routes replace it going forward:
    #
    #   GET  /api/config/schema  -> every declared parameter + live value
    #   POST /api/config         -> validated, applied, persisted, audited
    #   GET  /api/config/audit   -> recent changes
    #
    # They MUST be registered before /api/config/{section}, otherwise
    # "schema" is captured as a section name.
    # ------------------------------------------------------------------
    def _live_cfg() -> dict:
        return bots[0].cfg if bots else CONFIG

    def _apply_config_values(values: dict, source: str) -> dict:
        """Apply validated values everywhere and record the change.

        Three stores have to move together: module CONFIG (the default for
        new bots), each bot's own cfg dict (tests and the GUI use copies),
        and each bot's reasoner cfg. Updating only one of them is how a
        dashboard edit ends up looking applied while having no effect.
        """
        cfg = _live_cfg()
        changes: dict = {}
        env_updates: dict = {}

        for key, value in values.items():
            old = CONFIG.get(key, cfg.get(key))
            if old != value:
                changes[key] = (old, value)

            CONFIG[key] = value
            for b in bots:
                b.cfg[key] = value
                try:
                    if hasattr(b, "reasoner") and b.reasoner is not None:
                        b.reasoner.cfg[key] = value
                except Exception:  # pragma: no cover - defensive
                    pass

            spec = _PARAM_SPECS.get(key)
            if spec is not None and spec.env:
                if key == "dry_run":
                    env_updates["TRADING_MODE"] = "paper" if value else "live"
                else:
                    env_updates[spec.env] = str(value)

        if "dry_run" in values and not values["dry_run"]:
            print("=" * 70)
            print("  TRADING_MODE switched to LIVE from the dashboard.")
            print("  Real orders will be sent on the next signal.")
            print("=" * 70)

        if env_updates:
            _update_env_file(env_updates)

        if changes and _audit_record is not None:
            try:
                _audit_record(_get_sqlite_db_path(), source, changes)
            except Exception:  # pragma: no cover - audit must never block
                pass

        return changes

    def _current_values(cfg: dict) -> dict:
        return {k: cfg.get(k, spec.default) for k, spec in _PARAM_SPECS.items()}

    @app.get("/api/config/schema")
    def api_config_schema():
        if _config_schema_payload is None:
            return {"available": False, "groups": [], "count": 0,
                    "detail": "config plane unavailable"}
        cfg = _live_cfg()
        payload = _config_schema_payload(_current_values(cfg))
        payload["available"] = True
        payload["symbol"] = cfg.get("symbol")
        payload["dry_run"] = bool(cfg.get("dry_run", True))
        return payload

    @app.get("/api/config")
    def api_config_read():
        if not _CONFIG_PLANE_AVAILABLE:
            return {"available": False, "values": {}}
        return {"available": True, "values": _current_values(_live_cfg())}

    @app.post("/api/config")
    async def api_config_write(request: Request):
        if _validate_config_payload is None:
            raise HTTPException(status_code=503, detail="config plane unavailable")
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="payload must be JSON")

        values, errors = _validate_config_payload(body)
        if errors:
            # Reject the whole payload. A half-applied risk change is worse
            # than a rejected one.
            raise HTTPException(status_code=400, detail={"errors": errors})
        if not values:
            return {"status": "noop", "applied": [], "changed": {}}

        dangerous = [
            k for k in values
            if _PARAM_SPECS.get(k) is not None and _PARAM_SPECS[k].dangerous
        ]
        if dangerous and not bool(body.get("confirm", False)):
            raise HTTPException(
                status_code=409,
                detail={
                    "errors": [
                        f"{k} changes the live blast radius; resend with confirm=true"
                        for k in dangerous
                    ],
                    "requires_confirmation": dangerous,
                },
            )

        changes = _apply_config_values(values, source="dashboard")
        restart = [
            k for k in values
            if _PARAM_SPECS.get(k) is not None and _PARAM_SPECS[k].requires_restart
        ]
        logger.info(
            "Config updated from dashboard: %d value(s) applied, %d changed%s",
            len(values), len(changes),
            f", restart required for {restart}" if restart else "",
        )
        return {
            "status": "ok",
            "applied": sorted(values),
            "changed": {k: {"old": o, "new": n} for k, (o, n) in changes.items()},
            "requires_restart": restart,
        }

    @app.get("/api/config/audit")
    def api_config_audit(limit: int = 100):
        if _audit_recent is None:
            return {"changes": []}
        return {"changes": _audit_recent(_get_sqlite_db_path(), limit)}

    @app.post("/api/config/reset-halt")
    def api_config_reset_halt():
        """Clear a total-drawdown halt. Explicit, manual, and audited."""
        cleared = []
        for b in bots:
            if hasattr(b, "reset_risk_halt"):
                b.reset_risk_halt("dashboard reset")
                cleared.append(b.cfg.get("symbol"))
        if _audit_record is not None:
            try:
                _audit_record(_get_sqlite_db_path(), "dashboard",
                              {"risk_halt": ("halted", "reset")} if cleared else {})
            except Exception:  # pragma: no cover
                pass
        return {"status": "ok", "cleared": cleared}

    @app.get("/api/config/{section}")
    def api_get_config_section(section: str):
        cfg = bots[0].cfg if bots else CONFIG
        if section == "risk":
            return {
                "max_daily_loss": round(float(cfg.get("max_daily_dd", 0.05)) * 100, 2),
                "max_dd": round(float(cfg.get("max_daily_dd", 0.05)) * 100, 2),
                "risk_per_trade": round(float(cfg.get("risk_per_trade", 0.01)) * 100, 2),
                "max_pos": cfg.get("max_open_pos", 3),
                "manual_policy": cfg.get("default_manual_policy", "observe_only"),
                "trail_atr": cfg.get("trail_atr_mult", 1.0),
                "enable_be": float(cfg.get("breakeven_trigger_atr", 0.0) or 0.0) > 0,
            }
        elif section == "strategy":
            return {
                "trend_enabled": cfg.get("trend_strategy_enabled", True),
                "trend_fast_ma": cfg.get("fast_ema", 10),
                "trend_slow_ma": cfg.get("slow_ema", 50),
                "trend_atr": cfg.get("sl_atr_mult", 1.8),
                "trend_min_score": cfg.get("min_signal_score", 58),
                "mr_enabled": cfg.get("mr_strategy_enabled", False),
                "mr_rsi": cfg.get("rsi_period", 14),
            }
        return cfg

    @app.post("/api/config/{section}")
    async def api_post_config_section(section: str, request: Request):
        payload = await request.json()
        env_updates = {}
        if section == "risk":
            if "risk_per_trade" in payload and payload["risk_per_trade"] is not None:
                r = float(payload["risk_per_trade"])
                if r > 0.05:
                    r = r / 100.0
                CONFIG["risk_per_trade"] = r
                env_updates["RISK_PER_TRADE"] = str(r)
                for b in bots:
                    b.cfg["risk_per_trade"] = r
            if "max_daily_loss" in payload or "max_dd" in payload:
                raw_dd = payload.get("max_daily_loss") if "max_daily_loss" in payload else payload.get("max_dd")
                if raw_dd is not None:
                    dd = float(raw_dd)
                    if dd > 0.05:
                        dd = dd / 100.0
                    CONFIG["max_daily_dd"] = dd
                    env_updates["MAX_DAILY_DD"] = str(dd)
                    for b in bots:
                        b.cfg["max_daily_dd"] = dd
            if "max_pos" in payload and payload["max_pos"] is not None:
                p = int(payload["max_pos"])
                CONFIG["max_open_pos"] = p
                env_updates["MAX_OPEN_POS"] = str(p)
                for b in bots:
                    b.cfg["max_open_pos"] = p
            if "trail_atr" in payload and payload["trail_atr"] is not None:
                tr = float(payload["trail_atr"])
                CONFIG["trail_atr_mult"] = tr
                env_updates["TRAIL_ATR_MULT"] = str(tr)
                for b in bots:
                    b.cfg["trail_atr_mult"] = tr
            if "enable_be" in payload and payload["enable_be"] is not None:
                be_val = 0.50 if bool(payload["enable_be"]) else 0.0
                CONFIG["breakeven_trigger_atr"] = be_val
                env_updates["BREAKEVEN_TRIGGER_ATR"] = str(be_val)
                for b in bots:
                    b.cfg["breakeven_trigger_atr"] = be_val
            if "manual_policy" in payload:
                CONFIG["default_manual_policy"] = str(payload["manual_policy"])
                for b in bots:
                    b.cfg["default_manual_policy"] = str(payload["manual_policy"])
        elif section == "strategy":
            # This route used to write ANY key with ANY value into the live config
            # (dry_run, require_demo_account, every drawdown cap, magic_number...),
            # with no validation, no confirmation and no audit. The dashboard's
            # Strategy form only ever sends these seven display keys; everything
            # else must go through POST /api/config, which validates against
            # core/config/schema.py. A rejected payload applies nothing.
            if not isinstance(payload, dict):
                raise HTTPException(status_code=422, detail="payload must be a JSON object")
            rejected = sorted(k for k in payload if k not in _STRATEGY_FORM_KEYS)
            if rejected:
                raise HTTPException(status_code=422, detail={
                    "errors": [f"{k}: not a Strategy form field; use POST /api/config" for k in rejected]})
            for k, v in payload.items():
                CONFIG[k] = v
                for b in bots:
                    b.cfg[k] = v
        for b in bots:
            if hasattr(b, "reasoner") and b.reasoner is not None:
                b.reasoner.cfg.update(b.cfg)
        if env_updates:
            _update_env_file(env_updates)
        logger.info("Section '%s' configuration updated from Web UI & saved to .env", section)
        return {"status": "success", "section": section}
        
    @app.post("/api/control")
    async def api_control(request: Request):
        data = await request.json()
        action = data.get("action")
        if action == "pause":
            for b in bots:
                b.paused = True
            logger.info("Trading PAUSED via Web UI.")
        elif action == "resume":
            for b in bots:
                b.paused = False
            logger.info("Trading RESUMED via Web UI.")
        elif action == "emergency_stop":
            logger.warning("EMERGENCY STOP Triggered via Web UI!")
            for b in bots:
                b._close_all("EMERGENCY_STOP")
                b.paused = True
        elif action == "close_profitable":
            logger.info("SECURE PROFITS Triggered via Web UI!")
            for b in bots:
                b._close_profitable("USER_SECURE_PROFITS")
        return {"status": "ok"}

    @app.post("/api/emergency-stop")
    def api_emergency_stop():
        logger.warning("EMERGENCY STOP Triggered via /api/emergency-stop!")
        for b in bots:
            b._close_all("EMERGENCY_STOP")
            b.paused = True
        return {"status": "emergency_stop_activated", "message": "All trading stopped and positions closing."}

    @app.post("/api/resume")
    def api_resume():
        logger.info("Trading RESUMED via /api/resume.")
        for b in bots:
            b.paused = False
        return {"status": "trading_resumed", "message": "Trading resumed."}

    @app.post("/api/llm/test")
    async def api_test_llm(request: Request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        cfg = bots[0].cfg if bots else CONFIG
        provider_name = body.get("provider") or cfg.get("llm_provider", "none")
        base_url = body.get("url") or cfg.get("local_llm_url", "http://localhost:1234/v1")
        model = body.get("model") or cfg.get("local_llm_model", "local-model")
        api_key = cfg.get("local_llm_api_key", "")

        start = time.time()
        try:
            p = _get_llm_provider(
                provider_name=provider_name,
                base_url=base_url,
                model=model,
                api_key=api_key,
                timeout=4.0
            )
            if p is None:
                return {
                    "ok": False,
                    "provider": provider_name,
                    "error": "No LLM is configured. Choose 'local_endpoint' or "
                             "'openai_compatible' and set the URL/model; there is "
                             "no built-in engine to test.",
                }
            test_prompt = "Reply with JSON: {\"status\": \"ok\", \"analyst\": \"ready\"}"
            sys_prompt = "You are an AI Quant Critic. Respond in valid JSON."
            resp = p.generate(test_prompt, sys_prompt, json_mode=True)
            latency_ms = round((time.time() - start) * 1000, 1)
            return {
                "ok": True,
                "provider": provider_name,
                "url": base_url,
                "latency_ms": latency_ms,
                "response": resp[:200]
            }
        except Exception as exc:
            return {
                "ok": False,
                "provider": provider_name,
                "url": base_url,
                "error": str(exc)
            }
        
    @app.get("/api/history")
    def api_history():
        import sqlite3
        try:
            db_path = _get_sqlite_db_path()
            if not os.path.exists(db_path):
                return {"history": []}
            conn = sqlite3.connect(db_path, timeout=5.0)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM trades ORDER BY id DESC LIMIT 50")
            rows = cursor.fetchall()
            conn.close()
            return {"history": [dict(ix) for ix in rows]}
        except Exception:
            return {"history": []}

    return app


def _find_available_dashboard_port() -> int:
    explicit = os.getenv("DASHBOARD_PORT")
    if explicit:
        return int(explicit)
    import socket
    for p in list(range(8000, 8015)) + [8080, 8081, 8082]:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", p))
                return p
        except OSError:
            continue
    return 8000


if __name__ == "__main__":
    default_symbols = "XAUUSDm,EURUSDm,GBPUSDm" if _IS_AGGRESSIVE else CONFIG.get("symbol", "XAUUSDm")
    symbols_str = os.getenv("TRADE_SYMBOLS", default_symbols)
    symbols = [s.strip() for s in symbols_str.split(",") if s.strip()]
    if not symbols:
        symbols = ["XAUUSDm"]

    bots = []
    for sym in symbols:
        sym_cfg = CONFIG.copy()
        sym_cfg["symbol"] = sym
        b = StandaloneAIBot(sym_cfg)
        b.paused = False
        bots.append(b)

    app = create_app(bots)
    dashboard_port = _find_available_dashboard_port()

    def run_dashboard():
        import logging
        import uvicorn
        logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
        try:
            uvicorn.run(app, host="127.0.0.1", port=dashboard_port, log_level="warning")
        except Exception as e:
            logger.error("Failed to start Dashboard on port %d: %s", dashboard_port, e)

    # Start dashboard in background
    import threading
    t = threading.Thread(target=run_dashboard, daemon=True)
    t.start()
    
    import time
    print("\n" + "="*60)
    print(f"🚀 DASHBOARD RUNNING AT: http://127.0.0.1:{dashboard_port}")
    print("="*60 + "\n")
    time.sleep(1)
    
    # Manager loop
    logger.info("=== Bot Manager STARTED | %d symbols ===", len(bots))
    import MetaTrader5 as mt5
    for b in bots:
        if not b.connect():
            logger.error("Failed to connect %s", b.cfg["symbol"])
        else:
            b.running = True
            if hasattr(b, 'notifier') and hasattr(b.notifier, 'send'):
                b.notifier.send(f"🤖 AI Bot started | {b.cfg['symbol']}")

    # Helper processes: the NN trainer and the diagnostics collector run as
    # separate processes, so heavy training cannot slow this loop. They never
    # send orders, and a failure in them never stops the bot.
    helpers = None
    if _build_helpers is not None:
        try:
            helpers = _build_helpers(
                os.path.dirname(os.path.abspath(__file__)),
                [b.cfg["symbol"] for b in bots if getattr(b, "running", False)],
                # Train on the bars the bot trades: the profile's timeframe when
                # TIMEFRAME is unset (the trainer alone would default to M5).
                {**os.environ, "TIMEFRAME": str(_primary_tf_str).strip().upper()})
            helpers.start()
            for line in helpers.describe():
                logger.info(line)
        except Exception as exc:
            logger.warning("helper processes unavailable: %r", exc)
            helpers = None

    try:
        while True:
            for b in bots:
                if getattr(b, "running", False):
                    try:
                        b.step()
                    except Exception as exc:
                        logger.exception("Error in bot step (%s): %s", b.cfg["symbol"], exc)
            if helpers is not None:
                helpers.tick()
            time.sleep(CONFIG.get("sleep_interval", 1.0))
    except KeyboardInterrupt:
        logger.info("Manager stopping…")
    finally:
        if helpers is not None:
            helpers.stop()
        mt5.shutdown()
