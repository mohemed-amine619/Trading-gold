# Trading Platform — Technical Documentation & Architecture Reference

| | |
|---|---|
| **Scope** | The whole repository: live bot, modular `core/` engine, APIs, dashboard, bridge, data, operations, tests |
| **Verified against** | commit `6e3b00e` on 2026-12-03, by reading the code (not the older docs) |
| **Test baseline** | `.venv/bin/python -m pytest tests/ -q` → **2501 passed, 1 skipped, 0 failed** (200 s) |
| **Target platform** | Native Windows 11 + MetaTrader 5 terminal. Linux is used for development and tests only |
| **Supersedes** | `docs/ARCHITECTURE.md` (aspirational), `docs/TRADING_ENGINE.md` (2026-10-08), the data-flow parts of `docs/WINDOWS_ARCHITECTURE.md` |

> **How to read the line references.** `file.py:123` points at commit `6e3b00e`.
> `run.py` changes often — if a reference has drifted, search for the function
> name instead. Where this document disagrees with `AGENTS.md`, `README.md` or
> another file under `docs/`, this document reflects the code; §15 lists every
> known drift.

---

## Contents

1. [System overview](#1-system-overview)
2. [Architecture](#2-architecture)
3. [The live bot (`run.py`)](#3-the-live-bot-runpy)
4. [HTTP surfaces: dashboard, API, bridge](#4-http-surfaces-dashboard-api-bridge)
5. [Core library reference (`core/`)](#5-core-library-reference-core)
6. [Configuration](#6-configuration)
7. [Data and persistence](#7-data-and-persistence)
8. [Security model](#8-security-model)
9. [Safety invariants](#9-safety-invariants)
10. [Operations](#10-operations)
11. [Testing](#11-testing)
12. [Research and tooling scripts](#12-research-and-tooling-scripts)
13. [Known defects and technical debt](#13-known-defects-and-technical-debt)
14. [Extending the system](#14-extending-the-system)
15. [Documentation drift](#15-documentation-drift)
16. [Glossary](#16-glossary)

---

## 1. System overview

### 1.1 What it is

A Python 3.12 algorithmic trading bot for MetaTrader 5 (MT5). It trades CFDs
(gold `XAUUSDm` by default, plus forex pairs) on bar closes. On each bar it:
scores both directions from technical indicators, a scikit-learn ensemble, an
optional GRU neural network, a k-NN "analog" engine and a library of 143
statistically-gated rule strategies; vetoes the trade through market-location,
multi-timeframe, news, drawdown and LLM-critic gates; sizes it from the stop
distance and a risk budget; sends it to MT5; and then manages the open position
every second (break-even, progressive lock, structure trail, ATR trail, partial
closes, time and trend exits).

A web dashboard served from the same process shows status and exposes a
validated configuration plane and an emergency stop.

### 1.2 Two systems in one repository

This is the single most important fact about the codebase.

| | **Live monolith** | **Modular engine** |
|---|---|---|
| Entry point | `run.py` (6,939 lines) | `core/trading/orchestrator.py` (`TradingOrchestrator`) |
| Runs in production? | **Yes** — `start.ps1 -Bot`, `start_bot.bat` | **No** — constructed only by `tests/unit/test_orchestrator.py` |
| MT5 access | `import MetaTrader5` directly at `run.py:103` | Through the `MT5Adapter` ABC (`core/mt5/adapter.py`) |
| Risk gate | Inline in `run.py` + small pure helpers from `core/risk/` | `core/risk/engine.py::RiskEngine.approve()` |
| Execution | Inline `_send_order` / `_close_position` / `_modify_sl` | `core/execution/engine.py::ExecutionEngine` |
| Position mgmt | Inline `_manage_positions` (`run.py:5348`) | `core/position/manager.py::PositionManager` |
| Config | `run.py` `CONFIG` dict (192 keys) | `core/settings.py::Settings` (pydantic) |
| Tests | Imported under a stubbed `MetaTrader5` module | 2,500-test suite, mock adapter |

`run.py` is **not** self-contained any more: it imports 25 `core` modules at
module level and 3 lazily (§2.3). It does **not** import `core.settings`,
`core.trading`, `core.risk.engine`, `core.execution`, `core.mt5`,
`core.instruments` or `core.position.manager/trailing`. So the two systems share
the *pure* building blocks (market location, strategy library, labels, sizing
maths, the never-loosen rule) while the *stateful* engines on the modular side
gate nothing live.

### 1.3 Repository map

```
Trading-gold/
├── run.py                  6,939  LIVE BOT: config, signals, gates, orders, management, dashboard app
├── dashboard.html          2,051  Single-page operator UI served by run.py at "/"
├── config.py                 157  Legacy config module; imported by run.py but unused
├── start_bot.bat              56  Legacy Windows launcher (buggy, see §13)
├── requirements.txt               "-r requirements-windows.txt"
├── requirements-windows.txt       The only real dependency list (pinned; MetaTrader5 unpinned)
├── .env.example              142  Environment template (see §6.5 — not a "safe" template)
├── alembic/ + alembic.ini         Two migrations (18 core tables + 5 account tables)
├── api/                      237  Second FastAPI app (modular kill switch, health, config blobs)
├── bridge/                 1,030  Optional HTTP bridge exposing MT5Adapter (server only, no client)
├── core/                 ~22,600  Modular engine + shared pure helpers
│   ├── accounts/             449  Users, licences, installations (not wired to any UI)
│   ├── ai/                 5,217  LLM provider, dynamic SL/TP, labels, NN (GRU/dual), orphaned deep stack
│   ├── backtesting/          635  Minimal backtester, walk-forward gate, management replay
│   ├── config/               854  178-parameter schema + audit trail (the dashboard write contract)
│   ├── database/             871  SQLAlchemy 2 models (23 tables) + sync/async engines
│   ├── diagnostics/          904  Trade stats, log parsing, redaction, reports
│   ├── events/               263  EventLog (unused)
│   ├── execution/            760  ExecutionEngine, order states, idempotency ledger
│   ├── instruments/          742  InstrumentSpec / InstrumentRegistry (no-defaults sizing)
│   ├── market/             2,494  Indicators, regime, swings → structure → levels → liquidity → location
│   ├── mt5/                1,163  MT5Adapter ABC, RealMT5Adapter (lazy import), MockMT5Adapter
│   ├── position/             707  Never-loosen guard, scratch rule, trailing maths, PositionManager
│   ├── prediction/           376  Standalone direction prediction (analysis only)
│   ├── risk/               2,326  RiskEngine + persisted state, baselines, daily target, news, sizing, progression
│   ├── runtime/              460  Helper-process supervisor (NN trainer, diagnostics)
│   ├── strategy/           4,565  Signal contract, ensemble, scalp proof gate, 131-strategy library, panel, analog
│   ├── trading/              434  TradingOrchestrator (not an entry point)
│   ├── settings.py           541  pydantic Settings (.env) for the modular side
│   └── logging_setup.py      177  UTC + redacting log setup (used by api/ only)
├── scripts/                1,640  Research / training / diagnostics CLIs
│   └── windows/                   PowerShell install / start / stop / backup tooling
├── tests/                 21,021  2,502 tests (tests/unit + 2 root files; tests/integration is empty)
├── data/                          Runtime state (gitignored except data/history/*.csv)
└── docs/                          Topic docs (several are aspirational — see §15)
```

Stray, non-code root files (`ANSWERED`, `ANSWER.txt`, `DEPLOYED`, `FINAL_STATUS`,
`FINAL.txt`, `FIX_COMPLETE`, `FIX_SUMMARY.md`, `USER_CONCERN_ADDRESS.md`) are
session notes from commit `7e3a12e` about the risk-state restore fix. `Claude
outputs/` holds env snapshots. None of them are read by code.

### 1.4 Technology stack

| Concern | Choice (pinned in `requirements-windows.txt`) |
|---|---|
| Language | Python 3.12 |
| Broker | `MetaTrader5` Python package (Windows-only, unpinned) talking to a logged-in MT5 terminal |
| Data | pandas 3.0.6, numpy 2.2.6, pandas-ta 0.4.71b0, scipy 1.18.1 |
| ML | scikit-learn 1.9.1 (in-process ensemble), torch 2.15.0 CPU (optional NN) |
| Web | FastAPI 0.143.0, uvicorn 0.54.0 |
| Config | pydantic 2.14, pydantic-settings 2.15, python-dotenv |
| Storage | SQLite only — SQLAlchemy 2.1.4 + aiosqlite + Alembic 1.20 for the modular side, raw `sqlite3` for `run.py` |
| HTTP clients | requests (Telegram, LLM, news feed), httpx |
| Tests | pytest 9.1.1, pytest-asyncio |
| Ops | PowerShell 5+/7 scripts in `scripts/windows/` |

PostgreSQL and Docker are **not** supported any more: `Settings` rejects
non-SQLite URLs (`core/settings.py:112-120`) and no Docker files are tracked.

### 1.5 Deployment shape

```mermaid
flowchart LR
  subgraph WIN["Windows 11 host"]
    TERM["MetaTrader 5 terminal<br/>(logged in)"]
    subgraph BOT["python run.py (one process)"]
      LOOP["Main thread<br/>manager loop, ~1 s/tick"]
      UVI["Daemon thread<br/>uvicorn: dashboard app<br/>127.0.0.1:DASHBOARD_PORT"]
      THR["Daemon threads<br/>AI retrain, strategy panel,<br/>Telegram sends, news fetch"]
    end
    NN["Subprocess per symbol<br/>scripts/train_nn_loop.py"]
    DIAG["Periodic subprocess<br/>scripts/collect_diagnostics.py"]
    API["Optional: uvicorn api.main:app<br/>127.0.0.1:APP_PORT"]
    BR["Optional: bridge/run.py<br/>127.0.0.1:8100"]
    DB[("data/trading.db<br/>SQLite")]
    FS[("data/state, data/models,<br/>data/cache, logs")]
  end
  BROKER(("Broker server"))
  TG(("Telegram"))
  LLM(("Optional LLM endpoint"))
  FF(("Forex Factory feed<br/>(off by default)"))

  TERM <--> BROKER
  LOOP -- "MetaTrader5 pkg" --> TERM
  UVI -- "MetaTrader5 pkg<br/>(positions, e-stop)" --> TERM
  LOOP --> DB & FS
  NN --> TERM
  NN --> FS
  DIAG --> TERM
  DIAG --> FS
  LOOP --> TG
  LOOP --> LLM
  THR --> FF
  API --> DB
  BR --> TERM
```

---

## 2. Architecture

### 2.1 Layering and dependency rules

```
                ┌───────────────────────────────────────────┐
                │ run.py  (imports MetaTrader5 at line 103) │  ← Windows-only
                └───────────────┬───────────────────────────┘
                                │ defensive try/except imports
┌───────────────────────────────▼──────────────────────────────────────────┐
│ core/  — MUST stay importable on Linux with MetaTrader5 absent            │
│   pure helpers:  market/*  strategy/*  ai/labels,validation,nn_*          │
│                  risk/{state,baseline,sizing,daily_*,news_*,progression}  │
│                  position/{sl_guard,scratch,trailing}                     │
│   stateful:      risk/engine  execution/*  position/manager  trading/*    │
│   broker seam:   mt5/adapter.py  (RealMT5Adapter imports MT5 lazily)      │
└──────────────────────────────────────────────────────────────────────────┘
        ▲                                   ▲
   api/ (FastAPI, no MT5)            bridge/ (the only other MT5 importer)
```

Rules enforced by convention and by tests (`tests/unit/test_windows_compat.py`):

| Layer | May import | Must not import |
|---|---|---|
| `core/market`, `core/strategy`, `core/risk`, `core/instruments` | stdlib, numpy, pandas | `MetaTrader5`, any broker SDK |
| `core/mt5/adapter.py` | `core.mt5.types`; MT5 only inside `RealMT5Adapter._import_mt5()` | top-level `MetaTrader5` |
| `api/` | `core/*` | `MetaTrader5`, `run` |
| `bridge/` | `MetaTrader5` (via `RealMT5Adapter`), `core.mt5` | domain logic |
| `run.py` | everything | — |

### 2.2 Live bot: component view

```mermaid
flowchart TB
  subgraph RUN["run.py — StandaloneAIBot (one instance per symbol)"]
    DATA["_get_data / _prepare<br/>MT5 bars + indicators"]
    SIG["_get_signal<br/>score both directions"]
    GATES["Signal vetoes<br/>ADX · session · score · gold rules ·<br/>MTF · location · LLM critic"]
    EGATE["_entry_gate<br/>halt · news · disk · cooldown ·<br/>daily target · DD ladder"]
    ORDER["_send_order<br/>stop · target · size · margin · spread"]
    MGMT["_manage_positions<br/>(every tick)"]
    GUARD["_daily_dd_ok · _hard_drawdown_reason<br/>_apply_daily_target"]
    PERS["_persist_risk_state · _record_trade_result"]
  end
  subgraph CORE["core/ modules used by run.py"]
    LOC["market.location<br/>analyse_location"]
    AIX["ai.labels · ai.validation ·<br/>ai.nn_predictor · ai.dynamic_sltp · ai.provider"]
    STR["strategy.scalp (+library) ·<br/>strategy.analog · panel · features"]
    RSK["risk.state · baseline · sizing · streak ·<br/>nn_sizing · daily_state · daily_target ·<br/>cooldown · news_* · disk_guard · progression"]
    POS["position.sl_guard · scratch"]
    CFG["config.schema · config.audit"]
    RT["runtime.helpers<br/>build_supervisor"]
  end
  DATA --> SIG --> GATES --> EGATE --> ORDER
  SIG --- LOC & AIX & STR
  ORDER --- LOC & AIX & RSK
  EGATE --- RSK
  MGMT --- POS & AIX
  GUARD --- RSK
  PERS --- RSK
```

### 2.3 Which `core/` modules the live bot imports

All module-level imports are wrapped in `try/except Exception`; on failure the
bot falls back to legacy behaviour and prints a warning (logging is not
configured yet at import time).

| `run.py` lines | Module → names | Fallback |
|---|---|---|
| 117-128 | `market.location` → `analyse_location` | `_LOCATION_AVAILABLE=False` (no location gate/stop/target) |
| 135-175 | `ai.validation.purged_split`, `ai.labels.first_barrier_labels`, `risk.streak`, `risk.daily_target`, `risk.sizing.size_within_budget`, `risk.nn_sizing`, `risk.daily_state`, `risk.baseline` | **All-or-nothing**: any failure sets all to `None`, `_PHASE1_AVAILABLE=False` |
| 178-186 | `risk.progression` | `None` (progression/grid inert) |
| 190-194 | `strategy.analog` | `None` |
| 199-206 | `strategy.scalp` (`ScalpConfig`, `ScalpEngine`, `scalp_support`) | `None` |
| 211-214 | `ai.nn_predictor.ModelPredictor` | `None` |
| 230-252 | `risk.cooldown`, `risk.news_blackout`, `risk.news_calendar`, `risk.disk_guard` | `None` each |
| 264-276 | `ai.dynamic_sltp.DynamicSLTPReasoner`, `ai.provider` | `_DYNAMIC_SLTP_AVAILABLE=False` |
| 287-310 | `config.schema`, `config.audit` | `_CONFIG_PLANE_AVAILABLE=False` |
| 314-321 | `position.sl_guard` (`is_tighter`, `step_ok`), `position.scratch` | **Only `_should_scratch` gets a fallback** — see §13 |
| 350-353 | `runtime.helpers.build_supervisor` | `None` |
| 355-385 | `risk.state` (load/save/inspect/quarantine) | `_RISK_STATE_AVAILABLE=False` |
| lazy 1717, 3972, 4014 | `strategy.features`, `strategy.panel`, `strategy.base` | inline |

### 2.4 Modular engine: the orchestrator pipeline (not live)

`TradingOrchestrator.evaluate(symbol)` (`core/trading/orchestrator.py:165`)
wires the whole modular stack. Every stage can refuse; the result is a
`TradingDecision` with `action ∈ {EXECUTED, REJECTED, NO_SIGNAL}`.

```mermaid
flowchart LR
  A["MarketEngine.get_data<br/>closed bars + indicators"] --> B["analyse_location<br/>UNDEFINED ⇒ REJECTED"]
  B --> C["StrategyEnsemble.evaluate_all<br/>score < 55 ⇒ NO_SIGNAL"]
  C --> D["location.entry_gate<br/>veto ⇒ REJECTED"]
  D --> E["structural_stop<br/>None ⇒ REJECTED"]
  E --> F["target: nearest resting pool −0.10 ATR<br/>else 2R fallback"]
  F --> G["RiskEngine.approve"]
  G --> H{"execute?"}
  H -- "False (default)" --> I["REJECTED:<br/>approved_but_execution_disabled"]
  H -- True --> J["ExecutionEngine.execute_proposal"]
```

It is tested end-to-end against `MockMT5Adapter`, but nothing outside tests
constructs it. Its `RiskEngine` is fed no equity history in this path, so the
daily/weekly/drawdown/streak checks always pass (§5.5.1).

### 2.5 Threads and processes (live)

| Unit | Started at | Does | MT5 calls? |
|---|---|---|---|
| Main thread | `run.py:6923` | Manager loop: `step()` per bot, `helpers.tick()`, sleep 1 s | yes |
| uvicorn daemon thread | `run.py:6873-6885` | Dashboard app; sync routes run in FastAPI's threadpool | **yes** — `/api/positions`, `/api/emergency-stop`, `/api/control` |
| AI retrain thread | `run.py:2193` | Retrains `AIEnsemble` on a data snapshot every `AI_RETRAIN_BARS` | no |
| Strategy panel thread | `run.py:3964` | Builds per-timeframe panel once per bar, writes JSON | no |
| Notifier threads | `run.py:1099` | One daemon thread per Telegram message | no |
| News fetch thread | `core/risk/news_calendar.py:196` | Refreshes the feed (only if `NEWS_AUTO_FETCH=true`) | no |
| NN trainer subprocess | `core/runtime/helpers.py:165` | `scripts/train_nn_loop.py` per symbol (M5/M15/H1 only; `NN_TRAINER_ENABLED=auto` ⇒ only if torch installed) | yes (rates) |
| Diagnostics subprocess | `core/runtime/helpers.py:201` | `scripts/collect_diagnostics.py` every 360 min + once at shutdown | yes (deals, read-only) |

The code's own comment (`run.py:2844-2846`) says only the main thread should
call MT5, yet three dashboard routes do. The MT5 Python API's thread safety has
not been verified (§13).

---

## 3. The live bot (`run.py`)

### 3.1 Startup sequence

`if __name__ == "__main__":` (`run.py:6855-6939`):

1. **Module import** (before `main`): load `.env` (`ENV_FILE` override supported,
   `run.py:74-79`); force UTF-8 console; resolve `TRADING_MODE`
   (`run.py:406`), `TRADING_PROFILE` (`run.py:420`) and timeframes; build
   `CONFIG` (`run.py:563-947`); configure logging to stdout +
   `trading_bot.log` (rotating, `LOG_MAX_MB`=20 × `LOG_BACKUPS`=5,
   `run.py:954-981`).
2. **Symbols** — `TRADE_SYMBOLS` (comma list). Default is
   `XAUUSDm,EURUSDm,GBPUSDm` when the profile is aggressive (the default!),
   otherwise `TRADE_SYMBOL` (`run.py:6856-6860`).
3. **Bots** — one `StandaloneAIBot(CONFIG.copy())` per symbol (shallow copy);
   each loads its last 20 P&Ls from SQLite.
4. **Dashboard** — `app = create_app(bots)`; port = `DASHBOARD_PORT` or the
   first free port in 8000-8014, 8080-8082 (`run.py:6840-6852`); uvicorn on a
   daemon thread bound to **127.0.0.1**.
5. **Connect** each bot (`connect()`, `run.py:3189-3298`):
   `mt5.initialize(timeout=60000)` → reuse the terminal's session or
   `mt5.login(MT5_LOGIN, MT5_PASSWORD, MT5_SERVER)` (never with a `None`
   password) → demo-account guard → **restore persisted risk state first**,
   then fall back `daily_start` to equity → deposit-baseline rebase → withdrawal
   peak rebase. A bot that fails to connect stays stopped and is **never
   retried**.
6. **Helpers** — `build_supervisor` starts the NN trainer and diagnostics jobs
   for connected symbols (`run.py:6907-6921`).
7. **Manager loop** — `while True: for b in bots: b.step()` → `helpers.tick()` →
   `sleep(1.0)`.
8. **Shutdown** — Ctrl-C → `helpers.stop()` (final diagnostics run, ≤120 s) →
   `mt5.shutdown()`. Positions are left open; risk state is already persisted
   on every change.

`StandaloneAIBot.run()` (`run.py:5925`) is an older single-bot loop with
backoff and start/stop notifications; `__main__` does not use it.

### 3.2 The tick: `step()` (`run.py:5799-5923`)

```mermaid
flowchart TB
  S([tick ~1 s]) --> P{paused?}
  P -- yes --> X([return — no management either])
  P -- no --> C["_ensure_connected<br/>(blocking 5→120 s backoff)"]
  C --> D["_get_data: n_candles primary +<br/>300 H1 + 300 H4 bars"]
  D --> G{"demo guard ok?"}
  G -- no --> X
  G -- yes --> DD{"_daily_dd_ok<br/>(hard DD guard)"}
  DD -- false --> X2([skip whole tick])
  DD -- true --> T["_apply_daily_target<br/>(close-all / ratchet)"]
  T --> M["_manage_positions (every tick)"]
  M --> NB{"new closed bar?"}
  NB -- no --> E([end])
  NB -- yes --> SG["_get_signal → (dir, score, conf, reason)"]
  SG --> FB{"first bar since start?"}
  FB -- yes --> E
  FB -- no --> OPP["_close_opposite_positions"]
  OPP --> GR["grid/DCA add (if GRID_MODE on)"]
  GR --> SL{"slots + trades/day ok?"}
  SL -- no --> E
  SL -- yes --> EG["_entry_gate → (allowed, size_mult)"]
  EG --> NNR["NN confirmation (if NN_ENTRY_REQUIRED)"]
  NNR --> CD["direction re-entry cooldown"]
  CD --> SZ["size_mult × streak × progression × NN boost"]
  SZ --> SO["_send_order"]
```

Day boundaries use the **host's local date** (`date.today()`) in
`_daily_dd_ok`, `_trades_today_ok` and the daily-target tracker; the week is the
ISO week (`%G-W%V`). The broker clock is UTC on the account this was developed
against, so the two can disagree (§13).

### 3.3 Market data and indicators

- `_fetch(symbol, tf, n)` (`run.py:1151`) — `copy_rates_from_pos(n+1)`, drops
  the forming bar; index is a naive broker-clock datetime.
- `_prepare(df, cfg)` (`run.py:1162`) adds EMA 9/21/50/200, RSI 14, ATR 14,
  MACD 12/26/9 (+previous hist), Stochastic 14/3, ADX 14 with DI±, Bollinger
  20/2 (%B, width), pin bars (wick ≥45 % of range), engulfing bars, volume
  SMA/ratio, 20-bar high/low.
- Indicators are recomputed only when the last bar's timestamp changes
  (`_prepared_m15` / `_prepared_h1`, `run.py:3838-3857`).
- The trend timeframes are called `h1_tf` / `h4_tf` regardless of value:
  M1→(M5, M15), M5→(M15, H1), M15→(H1, H4), else (H1, H4) (`run.py:499-561`).

### 3.4 Scoring: `_score_direction` (`run.py:2500-2649`)

Both directions are scored 0-100; the best one is the candidate. Components
present on a given bar are summed and **normalised by the sum of their nominal
weights**, so an absent component does not drag the score down.

| Component | Nominal weight | Points |
|---|---|---|
| AI ensemble | 45 | `conf × 45` if it agrees, 0 if it opposes, 13.5 if neutral/abstained |
| Trend | `trend_weight` 30 | H1 ⅓ + H4 ⅔ of `_trend_score` (EMA50 vs EMA200, ribbon, RSI); boosted when ADX ≥ `adx_strong` |
| Momentum | `momentum_weight` 15 | RSI 0.35 + MACD hist 0.35 + Stochastic 0.30 (+ ribbon/pattern bonus) |
| Entry quality | 10 | **always 0.5** — its inputs only exist on the AI feature frame (§13) |
| Fibonacci | `fib_weight` 10 (on by default) | closeness of the range retracement to 0.618 |
| Analog | `analog_weight` 12 | only when the k-NN engine is proven; `weight × strength` if it agrees, 30 % if neutral |
| Scalp library | `scalp_weight` 15, clamped 5-40 | `weight × scalp_support` of proven, live votes |
| Neural net | `nn_weight` 15 | only when the NN is non-neutral; `weight × conf` if it agrees |

The strategy **panel** and the strategy **feature block** never add points;
`tests/unit/test_strategy_analysis_wiring.py` asserts `_score_direction` has no
panel argument.

### 3.5 Signal vetoes: `_get_signal` (`run.py:4067-4334`)

In order, once per new closed bar:

1. Fewer than 50 bars → no trade.
2. AI: lazily build `AIEnsemble`, load the persisted model once, `update()`
   (may retrain), `predict()`. An abstaining model counts as "AI off".
3. Location (`_location_for`, cached per bar), analog, NN, scalp, panel.
4. Score both directions with `_score_direction`; keep the best.
5. ADX < `adx_min` → no trade.
6. Session filter (off by default; London 07-16, NY 12-21 UTC).
7. Score < `min_signal_score` → no trade.
8. **Gold only** (symbol contains `XAU` or `GOLD`): H4 macro veto when the
   opposing trend score > 0.65; `gold_min_signal_score`; `gold_min_ai_conf`
   when AI is on; spread/ATR > `max_spread_atr_ratio`.
   **Non-gold:** AI confidence < `ai_confidence_threshold`.
9. H1 multi-timeframe veto when the opposing trend score > 0.65.
10. Location `entry_gate(direction)` veto (§5.1.5). Then run.py's own strict
    vetoes: buy below range / sell above range; strong S/R (strength ≥ 0.50)
    within 0.35 ATR; a fresh opposing CHoCH with score < 62. A missing location
    or an `UNDEFINED` range does **not** veto here (unlike the orchestrator).
11. LLM critic (`evaluate_trade_candidate`): vetoes only if a provider answers
    with the opposite direction. **It fails open** — with the default
    `LLM_PROVIDER=none` it approves everything. Its confidence never sizes.

### 3.6 Entry gate: `_entry_gate` (`run.py:3697-3770`)

Soft gate for **new entries only** (management keeps running). Returns
`(allowed, size_mult, reason)`; checks in order:

1. Persisted halt (weekly/total drawdown) → block.
2. Unreadable risk-state file → block until `POST /api/config/reset-halt`.
3. News blackout (built-in calendar + optional feed + `NEWS_BLACKOUT`).
4. Low free disk on the data directory (< `MIN_FREE_DISK_MB`=500).
5. Loss-streak cooldown (`max_consecutive_losses` losses ⇒ `loss_streak_cooldown_minutes`).
6. Daily-target tracker not `ACTIVE`.
7. Percentage profit lock / money profit target reached.
8. Daily drawdown ladder, `used = daily DD / max_daily_dd`: ≥1.0 block;
   ≥ `halt_at_dd` (0.80) block; ≥ `reduce_size_at_dd` (0.50) half size.

Then, in `step()`: `max_pos_per_symbol` and `max_open_pos` slots (bot magic
only), `max_trades_per_day`, optional NN confirmation, and the per-direction
re-entry cooldown (`REENTRY_COOLDOWN_BARS`, default 0 = off).

### 3.7 Order construction: `_send_order` (`run.py:4485-4724`)

1. **Volatility shrink** — if ATR is above its 50-bar median, size ×
   `max(0.5, median/ATR)`.
2. **Spread guard** (`_spread_ok`) — `max_spread_points` cap plus a spread/ATR
   cap (0.40 on M1-M3, else 0.25/0.20; per-symbol override key
   `max_spread_atr_ratio_<SYMBOL>`).
3. **Stop source**, first that applies: shared grid stop → dynamic SL/TP
   reasoner plan → `location.structural_stop` clamped to
   `[location_stop_min_atr 0.75, location_stop_max_atr]` ATR → `sl_atr_mult × ATR`.
4. **Target** — `stop distance × tp_rr_ratio`, or the nearest resting liquidity
   pool minus 0.1 ATR **if that still gives R ≥ `tp_rr_ratio`**.
5. Clamp to the broker stops level; round to digits.
6. **Size** — `_size_lot` (`run.py:2706`): budget = equity × `risk_per_trade` ×
   ADX risk scale (0.5 → `max_risk_scale`) × confidence tier (×1.5 at high
   confidence with edge ≥ 0.10, ×0.5 at low) × size multipliers →
   `core.risk.sizing.size_within_budget`. Returns `None` (skip) when broker data
   is unusable. With the default `MAX_RISK_OVERSHOOT=0` a size below the minimum
   lot is **forced up to the minimum lot** (§13).
7. **Margin** — refuse if `order_calc_margin` is `None`, if margin + used >
   equity × `max_margin_usage`, or if margin > free margin.
8. **Send** — `ORDER_TYPE_BUY/SELL` DEAL with `magic_number`, comment
   `AI BUY/SELL`, filling IOC→FOK→RETURN by symbol flags.
   - **Paper (`dry_run`)**: log and count the trade; **no paper position is
     simulated**.
   - **Live**: up to 3 attempts with requote re-pricing (0.3 s), filling-mode
     fallback, NO_MONEY diagnostics.

### 3.8 Position management: `_manage_positions` (`run.py:5348-5766`)

Runs **every tick** for every position on the symbol (all magic numbers),
after pruning per-ticket state. Values are balanced / aggressive defaults;
"fb" marks an inline fallback for a key that is not in `CONFIG`.

| # | Step | Rule |
|---|---|---|
| 1 | Track | live price (bid for buys, ask for sells), peak/worst excursion |
| 2 | Scratch exit | bot positions; off unless `SCRATCH_AFTER_MIN` > 0; close if peak < 0.3 ATR within the time budget |
| 3 | Manual protection | `AI_PROTECT_MANUAL_TRADES` (on): add SL 2.0 ATR / TP at RR to manual positions that lack them |
| 4 | Manual mode | FULL if `manage_manual_trades_full`; else **SMART (default)**; else OBSERVE (skip the rest) |
| 5 | SMART manual intel | per bar: HOLD / MOVE_TO_BE / TIGHTEN_SL / EARLY_EXIT (downgraded to BE + 0.15 ATR) |
| 6 | AI early exit | opposite signal ≥ 45 and P&L ≤ 0.2 % equity; or rejection pin bar after ≥ 1.25 ATR (fb) |
| 7 | Time decay | losing and older than `cut_losing_after_hours` (fb **12 h**) → close |
| 8 | Reasoner ratchet | `DynamicSLTPReasoner.evaluate_position_sltp` (6 stages, one-way) |
| 9 | Structure trail | 5-bar low/high ∓ 0.1 ATR, ≥ `min_sl_separation_atr` 0.55 ATR from price |
| 10 | Trend flip | H1 EMA50/200 cross against the position on the last two H1 bars → close |
| 11 | Age timeout | ≥ 24 h (fb) → close if profitable; skips steps 12-16 either way |
| 12 | Profit giveback | peak ≥ `profit_lock_activate_atr` and current ≤ peak × (1 − 0.45) → close |
| 13 | Break-even + lock | at `breakeven_trigger_atr` (0.4/0.3): entry ± 0.15 ATR, then lock `profit_lock_ratio` of further gain, kept ≥ 0.55 ATR (gold) / 0.40 ATR from price |
| 14 | Early protect | between the BE trigger and `trail_activate_atr`: stop = entry + 0.4 × move |
| 15 | ATR trail | from `trail_activate_atr`; distance 1.5 → 1.0 → 0.6 ATR (balanced) as profit grows |
| 16 | Partial closes | 50 % at `partial_close_trigger_atr` (1.2/0.9), 25 % at 3.0 ATR, 15 % at 4.5 ATR |

Every stop change ends in `_modify_sl` / `_modify_sltp`, which re-read the
**live** broker stop and refuse anything that loosens or removes it
(`core/position/sl_guard.is_tighter`), and require a minimum improvement of
`max(1.5 points, min_sl_step_atr × ATR)` except for the first move to break-even
(`_sl_modify_allowed`, `step_ok`).

### 3.9 Capital preservation

| Guard | Where | Default (balanced / money_printer) | Effect |
|---|---|---|---|
| Daily drawdown | `_daily_dd_ok` `run.py:3773` | `MAX_DAILY_DD` 0.03 / 0.05 | Close all once, then **skip the whole tick** (incl. management) for the rest of the day |
| Weekly drawdown | `_hard_drawdown_reason` `run.py:3547` | 0.08 / 0.10 | Halt (latched, persisted), cleared at week rollover |
| Total drawdown (peak-to-trough) | same | 0.20 / 0.25 | Halt "(reset required)" |
| All caps = 0 | `_dd_caps_disabled` | — | Disables the three guards and drops a persisted halt |
| DD ladder | `_entry_gate` | 50 % → half size, 80 % → block | New entries only |
| Daily money target | `DailyTargetTracker` | `DAILY_PROFIT_TARGET_MONEY` **70** (on) | ACTIVE → LOCKING → DAILY_TARGET_REACHED; `close` (default) or `ratchet` (keep 80 %) |
| Loss streak | `_record_trade_result` | 4 losses → 60 min | Entry cooldown |
| Trades per day | `_trades_today_ok` | 15 / 60 | Entry block |
| Deposit rebase | `core/risk/baseline.py` | at startup, flat account only | Daily baseline rises by the deposit |
| Withdrawal rebase | same | at connect only | Peak drops by the withdrawn cash, never below equity |

Persisted risk state: `data/state/risk_<symbol>.json` (12 fields, atomic
write). An unreadable file is quarantined as `*.corrupt-<time>` with a
`*.unreadable` marker that blocks entries across restarts until reset (§7.3).

### 3.10 The in-process AI ensemble (`AIEnsemble`, `run.py:1678-2269`)

| Aspect | Implementation |
|---|---|
| Features | `build_features` — 61 columns (`FEATURE_COLS`, `run.py:1255`) |
| Model | StandardScaler → soft `VotingClassifier`(RandomForest 150, GradientBoosting 100, ExtraTrees 150, HistGradientBoosting 150; weights 1/1/1/1.2; `n_jobs=1`) |
| Labels | `AI_LABEL_MODE=close`: best close in next 5 bars ≥ +0.4 ATR (1) vs worst ≤ −0.4 ATR (0); `barrier`: `first_barrier_labels` with `AI_LABEL_HORIZON` |
| Split | Time split via `purged_split` with a purge gap = label horizon; validation fraction 0.20 |
| Promotion gate | OOS accuracy ≥ 0.52, AUC ≥ 0.50, lift over majority baseline ≥ `AI_MIN_OOS_EDGE` (0.0), and no worse than incumbent − 0.01 |
| Calibration | Platt scaling on logit(p), clamped [0.02, 0.98] |
| Retraining | First fit synchronous; then every `AI_RETRAIN_BARS` (50) bars on a daemon thread |
| Persistence | `data/models/<symbol>_<tf>.joblib`, atomic; rejected on version/symbol/label/feature mismatch |
| Predict | Untrained → (0, 0.5). Edge unmeasured or below `AI_MIN_OOS_EDGE` → **abstain** (`-1.0` disables this gate). Else long if p ≥ threshold, short if p ≤ 1 − threshold |

### 3.11 The NN challenger (live side)

The bot only **predicts**; training runs in a separate process.

- Model file `data/models/nn_<SYMBOL>_<TF>.pt`, hot-reloaded when replaced
  (`core/ai/nn_predictor.ModelPredictor`).
- No torch, no file, or a model that fails the honest OOS gate → neutral, and
  the NN component is simply absent from the score.
- Votes add `nn_weight × conf` (15) when agreeing; `NN_SIZE_BOOST_MAX` (0.5)
  can scale up a full-size entry; `NN_ENTRY_REQUIRED` (off) makes agreement
  mandatory.
- Training: `scripts/train_nn_loop.py` (`ContinuousTrainer`) — champion /
  candidate / confirmation with alpha-spending (§5.4.3).

### 3.12 Trading mode, profiles, credentials

**Mode.** `TRADING_MODE` ∈ `paper` (default) | `live` | `backtest`; anything
else falls back to paper with a warning. `CONFIG["dry_run"] = TRADING_MODE !=
"live"` (`run.py:941`). `live` prints a banner. Paper mode still connects to
MT5 and reads the real account; only order/modify/close calls are suppressed
(`run.py:4662, 4741, 4923, 5005, 5052`). `REQUIRE_DEMO_ACCOUNT=true` refuses
non-demo accounts at connect and every tick.

**Profiles.** `TRADING_PROFILE` selects defaults through `_profile_cfg()`
(`run.py:447-473`); an explicitly set env var always wins.

| | `balanced` (any unrecognised value) | `money_printer` (**default**), `aggressive`, `high_performance` | `scalper`, `ultra_scalper` |
|---|---|---|---|
| Timeframe | M15 | **M1** | M1 |
| Symbols (if `TRADE_SYMBOLS` unset) | `TRADE_SYMBOL` | XAUUSDm, EURUSDm, GBPUSDm | same |
| `risk_per_trade` | 0.01 | 0.02 | 0.02 |
| `min_signal_score` | 50 | 40 | 40 |
| `ai_confidence_threshold` | 0.55 | 0.50 | 0.50 |
| `max_open_pos` | 3 | 5 | 5 |
| `max_daily_dd` / weekly / total | 0.03 / 0.08 / 0.20 | 0.05 / 0.10 / 0.25 | same |
| `max_margin_usage` | 0.30 | 0.60 | 0.60 |
| `sl_atr_mult` / `tp_rr_ratio` | 2.5 / 2.5 | 1.8 / 1.5 | 1.5 / 2.0 |
| `max_trades_per_day` | 15 | 60 | 60 |
| `max_risk_scale` | 1.2 | 2.0 | 2.0 |

**Credentials.** `MT5_LOGIN` (int, `None` when unset), `MT5_PASSWORD`,
`MT5_SERVER` are read from the environment with **no literal fallbacks**
(`run.py:476-489, 570-571`). If the terminal is already logged in to the target
account the bot reuses that session. Telegram: `TELEGRAM_BOT_TOKEN` /
`TELEGRAM_TOKEN` / `TELEGRAM_CHAT_ID`; send errors are never logged with the URL
because it contains the token.

---

## 4. HTTP surfaces: dashboard, API, bridge

There are **three** FastAPI applications. Only the first one controls the live
bot.

| App | Defined in | Started by | Bind | Purpose |
|---|---|---|---|---|
| Dashboard app | `run.py:5966` `create_app(bots)` | `run.py` itself (daemon thread) | `127.0.0.1:DASHBOARD_PORT` (else first free 8000-8014) | Operator UI + live bot control |
| Modular API | `api/main.py:61` | `start.ps1` (`uvicorn api.main:app`) | `127.0.0.1:APP_PORT` (8000) | Health/readiness, modular kill switch, config blobs |
| MT5 bridge | `bridge/app.py:64` | `start.ps1 -Bridge` / `bridge/run.py` | `127.0.0.1:8100` | `MT5Adapter` over HTTP (optional split deployment) |

### 4.1 Dashboard app (`run.py`)

**Write authentication** — middleware `_dashboard_write_auth`
(`run.py:5986-6015`) applies to every `POST/PUT/PATCH/DELETE` under `/api/`:

- `DASHBOARD_TOKEN` **unset** → **fail closed**: every write returns 503,
  except `POST /api/emergency-stop`, which stays reachable because it only
  reduces risk.
- Token set → the request must carry `X-Dashboard-Token`; compared with
  `hmac.compare_digest`; mismatch → 401.
- All `GET`s are open. There is no CORS middleware on this app.

| Method | Path | Line | Behaviour | Writes |
|---|---|---|---|---|
| GET | `/` | 6018 | Serves `dashboard.html` from the working directory | — |
| GET | `/api/status` | 6029 | `{status:{balance,equity,sessionPnl,winRate,…}, markets:[{sym,signal,score,conf,pos,dayState,dayNet,dayTarget,locBias,locPosition,locRangeLow,locRangeHigh,locStructure,locSupport,locResistance,…}], mode}`; `mode` = `PAPER` if `dry_run`, `PAUSED` if any bot paused, else `LIVE` | — |
| GET | `/api/positions` | 6087 | `{positions:[{id,sym,type,vol,open,cur,sl,tp,pnl,manual,…}]}` (calls MT5) | — |
| GET | `/api/strategies` | 6118 | `{data:[{symbol,enabled,voting,panels}]}` | — |
| GET | `/api/intelligence` | 6130 | Mostly placeholder data | — |
| GET | `/api/performance` | 6148 | Placeholder `{dailyPnl:[0]*30}` | — |
| GET | `/api/logs` | 6152 | Last 20 lines of `trading_bot.log` | — |
| GET | `/api/settings` | 6164 | Whole `cfg` + UI fields — **includes `mt5_password` and the Telegram token in plaintext** (§8) | — |
| POST | `/api/settings` | 6222 | Legacy if-chain: no bounds, no audit, persists to `.env`; `trading_mode:"live"` flips `dry_run` without confirmation | yes |
| GET | `/api/config/schema` | 6549 | 178-parameter schema with live values | — |
| GET | `/api/config` | 6561 | `{available, values}` | — |
| POST | `/api/config` | 6567 | **Validated** batch: 400 with all errors (nothing applied); 409 for `dangerous` keys without `confirm:true`; applies to `CONFIG`, every bot, `.env` and `config_audit`; returns `{applied, changed, requires_restart}` | yes |
| GET | `/api/config/audit` | 6617 | Recent `config_audit` rows (`?limit=`) | — |
| POST | `/api/config/reset-halt` | 6623 | `reset_risk_halt()` on every bot + audit row | yes |
| GET | `/api/config/{section}` | 6639 | `risk` / `strategy` dicts; **any other section returns the whole cfg incl. password** | — |
| POST | `/api/config/{section}` | 6664 | Legacy `risk` / `strategy` forms (`strategy` accepts only 7 keys, else 422) | yes |
| POST | `/api/control` | 6734 | `action` = `pause` / `resume` / `emergency_stop` (close all + pause) / `close_profitable` | yes |
| POST | `/api/emergency-stop` | 6757 | `_close_all("EMERGENCY_STOP")` + pause on every bot; works without a token | yes |
| POST | `/api/resume` | 6765 | Unpause | yes |
| POST | `/api/llm/test` | 6772 | One test prompt to an LLM endpoint taken from the body or config | outbound |
| GET | `/api/history` | 6820 | Last 50 rows of `trades`; `[]` on any error | — |

The `/api/config/schema|audit|reset-halt` routes are registered before
`/api/config/{section}` on purpose (`run.py:6490`). FastAPI's `/docs` and
`/openapi.json` are also served.

**Emergency stop semantics.** `_close_all` closes **every position on the
symbol, manual ones included** (no magic filter, `run.py:4917`), then pauses.
A paused bot also stops managing positions (`step()` returns immediately), and
the pause is in memory only — a restart resumes trading.

### 4.2 `dashboard.html`

Single page ("Aegis Quantum | Trading Terminal", Tailwind + Phosphor icons from
CDNs). Tabs: Live Dashboard, Live Positions, Market Intel, Trade Signals, Trade
History, Performance, System Logs, Strategies (live strategy-library panel),
Risk & Position, Backtesting (stub), System Settings.

- **Polling:** `/api/status` and `/api/positions` every 1 s, `/api/logs` every
  2 s, `/api/history` and `/api/performance` every 30 s.
- **Master Parameters** panel is rendered from `GET /api/config/schema`, so new
  schema parameters appear without HTML changes; *Apply All* posts the whole
  batch to `POST /api/config`; it also shows the audit trail and a *Reset DD
  Halt* button.
- **Token:** the `api()` helper sends `X-Dashboard-Token` from
  `localStorage.dashboardToken` and prompts once on 401. The legacy forms
  (`POST /api/settings`, `POST /api/config/{section}`, `POST /api/llm/test`)
  use bare `fetch` without the header, so they **always fail** under the write
  middleware.
- The manual order ticket is a simulated alert; there is no order endpoint.
- No JS test suite exists. After editing, check `<div>`/`<script>` balance and
  run `node --check` on the extracted inline script.

### 4.3 Modular API (`api/main.py`)

`FastAPI(title="Trading Platform API", version="2.0")`. CORS
`allow_origins=["*"]` with `allow_credentials=True`; no authentication.

| Route | Behaviour |
|---|---|
| `GET /api/health` | Liveness `{"status":"ok"}` |
| `GET /api/ready` | `SELECT 1` → 200 `ready` / 503 `not_ready`, plus `trading_mode` |
| `GET /api/status` | From the modular `RiskEngine` (`is_connected` hard-coded false) |
| `POST /api/emergency-stop`, `POST /api/resume`, `POST /api/control` | Toggle the modular `RiskEngine` kill switch — **does not stop `run.py`** |
| `POST /api/settings` | Stub, saves nothing |
| `GET/POST /api/config/…` (`api/config_router.py`) | JSON blobs in `system_config` + ORM `ConfigAudit`; does **not** use `core/config/schema.py` |

Lifespan: `configure_logging()` (UTC, redacting, `logs/api.log`) and
`init_async_db(create_tables=False)` — Alembic owns the schema. DB failures are
logged and swallowed so `/api/ready` can report them.

### 4.4 MT5 bridge (`bridge/`)

Exposes the `MT5Adapter` contract over HTTP for a split deployment. It is the
**server only**: no client in `core/` calls it.

- **Auth** (`bridge/auth.py`): `Authorization: Bearer <token>` or
  `X-Bridge-Token`, constant-time compare; no `MT5_BRIDGE_TOKEN` configured →
  protected routes return 503; `bridge/run.py` refuses to start without it.
- **Read-only by default.** Writes need `MT5_BRIDGE_ALLOW_WRITES=1` (else 403)
  **and** `MT5_BRIDGE_EXPECTED_LOGIN` matching the terminal account (503 unset,
  409 mismatch). Order requests need an `idempotency_key`; repeats within
  900 s get 409.
- Falls back to `MockMT5Adapter` when MetaTrader5 is missing and reports
  `ready=false`.

| Route (prefix `/api/v1` unless noted) | Auth | Notes |
|---|---|---|
| `GET /api/health` | — | service/version |
| `GET /ready` | — | not ready if mock, no token, disconnected or account mismatch |
| `GET /terminal/status`, `/account` | token | |
| `GET /symbols` | token | `RealMT5Adapter` has no `get_symbols`, so real terminals return `[]` |
| `GET /symbol/{s}`, `/price/{s}`, `/rates/{s}` | token | rates: `timeframe`, `count` ≤ 5000, `drop_forming` |
| `GET /positions`, `/deals` | token | `/deals` always `[]` (no adapter implements it) |
| `POST /order/validate` | token | volume and stops-level checks, never submits |
| `POST /order` | token + writes + account | idempotent market order |
| `POST /position/modify`, `/position/close` | token + writes + account | **501 Not Implemented** |

---

## 5. Core library reference (`core/`)

Each subsection lists what the module does, its public surface, and **who
actually uses it** — the last column matters because much of `core/` is only
reached by the orchestrator or by tests.

### 5.1 `core/market/` — data, regime, and market location

#### 5.1.1 `engine.py`, `pipeline.py`, `series.py`

| Symbol | Purpose | Used by |
|---|---|---|
| `MarketEngine(adapter, symbols)` | Per-symbol/timeframe candle cache (60 s TTL, lock released during broker calls), closed bars only, optional indicator pipeline | orchestrator |
| `add_indicators(df)` | pandas-ta EMA50/200, RSI14, ATR14, MACD, Stoch, ADX/DI, volume ratio, 20-bar extremes; zero/50 fallbacks if MACD/ADX/Stoch fail | `MarketEngine`, `prediction/direction.py` |
| `valid_tick_size(v)` | Positive finite real or `None` (rejects bools, NaN, `MagicMock`) | location chain |
| `resolve_atr(df, 14)` | `atr` column, else mean of last 14 true ranges; `None` = unknown ⇒ callers abstain | location chain |

#### 5.1.2 `intelligence.py` — regime classifier

`MarketIntelligenceEngine.classify_regime(df) → RegimeResult` with a 10-value
`MarketRegime`: true range > 3 ATR → `HIGH_VOLATILITY`; ADX > 25 → strong trend
or correction by SMA order and RSI; ADX ≤ 25 → `RANGING`; a correction within
1 ATR of the slow SMA → `POTENTIAL_REVERSAL`. Used only by `PositionManager`
(not live). Note `core/strategy/base.py` has a **different** `MarketRegime`
enum with its own `detect_regime`.

#### 5.1.3 The location chain

```mermaid
flowchart LR
  OHLC["OHLC + ATR"] --> SW["swings.find_swings<br/>fractal pivots (left=right=2)"]
  SW --> ST["structure.analyse_structure<br/>HH/HL · LH/LL · BOS · CHoCH"]
  SW --> LV["levels.build_levels<br/>scored S/R zones"]
  SW --> LQ["liquidity.scan_liquidity<br/>stop pools · sweeps"]
  ST & LV & LQ --> LOC["location.analyse_location<br/>MarketLocation"]
  LOC --> G["entry_gate(dir) — veto"]
  LOC --> S["structural_stop(entry, dir)"]
  LOC --> T["target_above/below — resting pools"]
```

All modules are pure pandas/numpy. **Every tolerance is an ATR multiple**;
prices snap to the broker grid only when a tick size is supplied.

| Module | Key rules |
|---|---|
| `swings.py` | Pivot over `[i-left, i+right]`; ties go to the earliest bar; flat windows rejected; the trailing `right` bars are returned `confirmed=False` ("may repaint") and excluded from structural decisions. `alternating()` collapses same-kind runs. |
| `structure.py` | Bias from the last two highs/lows: HH+HL bullish, LH+LL bearish, else ranging; confidence = share of determinate comparisons that agree. Breaks need a **close** beyond the swing (wicks don't count); against the running bias = CHoCH, else BOS. `active_swing(state, dir)` = latest confirmed swing low (long) / high (short) = the invalidation anchor. |
| `levels.py` | Greedy 1-D clustering at `max(0.30 ATR, tick)`; no ATR ⇒ empty map. Strength = 0.35 touches + 0.25 recency + 0.30 freshness + 0.10 tightness. A close beyond the far edge by > 0.10 ATR breaks a zone, flips its polarity, caps strength at 0.55. |
| `liquidity.py` | Pool = ≥ 2 confirmed swings within 0.20 ATR. Sweep = wick beyond the pool that closes back ≥ 0.15 ATR; then `MITIGATED` if price moved away ≥ 0.75 ATR, else `SWEPT`. Buy-side above, sell-side below. |

#### 5.1.4 `MarketLocation`

`analyse_location(df, swing_left=2, swing_right=2, atr=None, tick_size=None,
premium_threshold=0.80, discount_threshold=0.20)` never raises. Fields:
`price, atr, bias, range_position, range_high, range_low, structure, levels,
liquidity, fib_levels, swings, confidence, reasons`.

- **Active range** = most recent confirmed swing high and low; rejected
  (`UNDEFINED`) if the span is under **1.5 ATR**.
- **Range position** is clamped to `[0, 1]`; a price outside the range is a
  breakout/breakdown (`above_range` / `below_range`), not an extreme.
- **Bias bands**: PREMIUM ≥ 0.80, UPPER_MID ≥ 0.60, MID ≥ 0.40, LOWER_MID >
  0.20, DISCOUNT ≤ 0.20. Fibonacci levels 0 / .236 / .382 / .5 / .618 / .705 /
  .786 / 1.

#### 5.1.5 `entry_gate(direction)` — a veto, never a scorer

| Context | Long | Short |
|---|---|---|
| `UNDEFINED` bias or direction 0 | **block** | **block** |
| With the structure trend | allowed (caution if extended beyond the range) | allowed |
| Ranging / undefined structure (strict) | blocked in PREMIUM, UPPER_MID | blocked in DISCOUNT, LOWER_MID |
| Against the trend | only in DISCOUNT; blocked into a breakdown | only in PREMIUM; blocked into a breakout |

Cautions never block: nearby resting pool (≥ 2 members within 0.75 ATR), price
outside range, strong level (≥ 0.5) within 0.5 ATR on the far side, last CHoCH
against the trade. The rule is deliberately **regime-aware**: a confirmed
uptrend sits at the top of its own range by construction, so a strict rule
everywhere would block almost every trend trade.

#### 5.1.6 `structural_stop(entry, direction, min_atr_mult=0.75, max_atr_mult=3.0, tick_size=None)`

- Anchor = `active_swing`; if on the protective side of entry the stop goes
  **exactly at the swing price** (no buffer).
- No usable swing → a **0.75 ATR volatility stop** marked `structural=False`.
- Distance clamped to `[0.75, 3.0]` ATR (re-asserted after tick snapping).
- Returns `None` only for direction 0, missing ATR, or a degenerate distance.

There is no target function in `location.py`; consumers use `target_above()` /
`target_below()` (nearest **resting** pool) — `run.py` requires R ≥
`tp_rr_ratio`, the orchestrator does not.

### 5.2 `core/strategy/` — signals, proof gate, library

#### 5.2.1 Contracts and the classic ensemble

| File | Content |
|---|---|
| `base.py` | `Signal(direction ±1/0, score 0-100, reason, invalidation)`; `BaseStrategy.evaluate(df, regime) → Signal`; `detect_regime(df)` (ADX > 25 trending, < 20 ranging/high-vol) |
| `strategies.py` | `TrendFollowingStrategy`, `MomentumStrategy`, `MeanReversionStrategy`, `FibonacciStrategy` |
| `ensemble.py` | `StrategyEnsemble.evaluate_all(df)`: per side, weighted mean over **only** the strategies voting that side; direction to the larger side above a regime floor. `get_default_ensemble()` weights 1.0/1.0/0.7/1.3. The floor is effectively always 48 (§13). |

Used by the orchestrator, `prediction/direction.py` and `backtesting/walkforward.py`
— **not** by `run.py`'s scoring.

#### 5.2.2 Scalp engine and the proof gate (`scalp.py`) — used live

A *generator* is `fn(df, atr: ndarray, cfg) → int8[n]` (+1 long, −1 short, 0).

- **Registry**: 12 classic generators (`orb`, `vwap_fade`, `squeeze`, `rsi2`,
  `burst`, `ema_pullback`, `sweep`, `breakout`, `pinbar`, `macd_cross`,
  `stoch_cross`, `inside_break`) + **131 library generators** = **143**.
  `library/__init__.py` raises on any duplicate name.
- **Outcome** of a call at bar *t*: `first_barrier_labels` with ±1 ATR barriers
  over `horizon` (12) bars → +1 / −1 / 0 (timeout).
- **Proof** over the last `check_bars` (900): independent calls are thinned to
  ≥ `horizon` bars apart; need ≥ `min_calls` (15); `edge = (wins − losses) /
  calls`; **proven ⇔ edge ≥ max(min_edge 0.10, min_z / √n)**. Optional
  walk-forward folds must all pass.
- **Multiple-testing control**: with `SCALP_AUTO_Z=true` (live default) the bar
  is `max(min_z, Φ⁻¹(1 − 0.025/n))` — z ≥ 3.575 for all 143 strategies.
- **Votes**: a proven strategy that fired within the last `valid_bars` (2) bars
  votes with strength `0.6 + 0.4·clip(edge)`. `scalp_support` returns `None`
  when nobody votes (component absent from the score).
- `SCALP_REQUIRE_PROOF=false` lets every live signal vote at 0.6 (logged as a
  warning).
- `run.py` writes `data/scalp_report_<symbol>.json` on every evaluation.

#### 5.2.3 Strategy library (`library/`)

| File | Generators | Examples |
|---|---|---|
| `price_action.py` | 14 | `sr_bounce`, `supply_demand`, `fakeout`, `retest`, `trendline`, `channel`, `engulfing` |
| `smc.py` | 19 | `bos`, `choch`, `order_block`, `breaker`, `fvg`, `ifvg`, `ote`, `po3`, `judas`, `silver_bullet`, `unicorn` |
| `sessions.py` | 20 | `london_killzone`, `ny_open`, `asian_range`, `ict_2022`, `pdh_pdl`, `pwh_pwl`, `gap` (NY clock, day starts 18:00 NY) |
| `indicators.py` | 29 | `rsi`, `ma_cross`, `ichimoku`, `psar`, `supertrend`, `donchian`, `divergence`, `regime_switch` |
| `patterns.py` | 7 | `head_shoulders`, `double_top_bottom`, `triangle`, `cup_handle`, `flag`, `harmonic`, `elliott_w3` |
| `volume.py` | 11 | `volume_profile`, `poc`, `vah_val`, `delta`, `cvd_divergence`, `absorption` (tick-volume **proxies**) |
| `events.py` | 6 | `news_breakout`, `news_reversal`, `nfp`, `cpi`, `fomc`, `rate_decision` |
| `oscillators.py` | 25 | `macd_signal`, `cci_reversal`, `stoch_rsi`, `hma_trend`, `kama_trend`, `squeeze_fire`, `zscore_rev` |

Shared primitives: `_common.py` (signal helpers, NY clock with US DST, session
ranges published only after the session closes, pivots visible k bars late,
zig-zag, structure, zones, volume profile) and `_indicators.py` (causal maths
only — ATR, KAMA, HMA, Aroon, CMF, MFI, …).

`CATALOGUE` has **176** entries: 155 `signal` (→ 143 distinct generators),
5 `sizing` (grid, martingale, anti_martingale, dca, kelly — in
`core/risk/progression.py`), 2 `existing` (nn, ai), 14 `unavailable` (DOM, tape
reading, order-book imbalance, arbitrage, sentiment, …). `resolve()` expands
`all`, `classic`, 11 categories and 155 aliases.

**Causality rules**, enforced for every name in `LIBRARY_STRATEGIES` by
`tests/unit/test_strategy_library.py`: no centred windows, no `shift(-n)`;
truncation replay (`sig(df[:t+1])[-1] == sig(df)[t]`); garbage-after
(replacing bars after *t* leaves signals up to *t* unchanged); one int8 per bar;
fires at least once on market-shaped data.

#### 5.2.4 Panel, features, analog

| Module | Role | Live? |
|---|---|---|
| `panel.py` | Per-timeframe reading of every strategy (signal, bars since, calls, edge, z, proven, breadth by category); forces `auto_z=True`. **Observability only.** | yes — background thread, `data/strategy_panel_<symbol>.json` |
| `features.py` | 14-column compact strategy block (`strat_long_n`, `strat_short_n`, `strat_breadth`, 11 `cat_*_net`) as model inputs | only if `AI_STRATEGY_FEATURES` / `NN_STRATEGY_FEATURES` |
| `analog.py` | "History repeats" k-NN: 24-bar ATR-normalised shape, k=15, vote at ≥ 60 % agreement, votes only if its replayed edge ≥ `max(0.10, 2.0·√(horizon/calls))` | yes (`analog_weight` 12) |

### 5.3 `core/prediction/direction.py`

`predict_direction(df, symbol, timeframe, model_path, min_oos_edge,
include_strategies)` → `DirectionPrediction`: indicators → location →
classic ensemble → location veto → optional NN consensus → strategy panel.
`predict_multi_timeframe` lets the highest timeframe dominate. Analysis only
(`scripts/predict_direction.py`); not used by the bot. Raises `NameError` on
pre-enriched frames (§13).

### 5.4 `core/ai/`

#### 5.4.1 Usage map

| Module | Live bot | Notes |
|---|---|---|
| `provider.py` | yes | LLM providers (below) |
| `dynamic_sltp.py` | yes | entry SL/TP plan, open-position ratchet, pre-trade critic |
| `labels.py`, `validation.py` | yes | barrier labels, purged split |
| `nn_predictor.py` (+ lazy `nn_model`, `nn_features`, `deep_layout`, `deep_nn`, `location_features`) | yes (inference) | |
| `nn_trainer.py` | via subprocess | `ContinuousTrainer` |
| `decision.py` (`AIEngine`) | **no** | tests only; contains a test-only special case |
| `deep_model.py`, `deep_predictor.py`, `deep_features.py`, `loc_features.py` | **no** | orphaned second deep stack: no consumer, no test |

#### 5.4.2 LLM layer and `DynamicSLTPReasoner`

- `get_llm_provider(name, …)`: `none|off|disabled|embedded|builtin|internal|""`
  → `None`; `local_endpoint|local|lmstudio|vllm` → OpenAI-compatible local
  server (`http://localhost:1234/v1`); `openai|openai_compatible|deepseek|groq|cloud`
  → OpenAI-compatible cloud; `mock|test` → always BUY/85. Transport is a plain
  `requests.post` to `/chat/completions`, JSON mode, temperature 0.1. Any
  failure raises `LLMUnavailable`.
- **Pre-trade critic** (`evaluate_trade_candidate`): approves iff the LLM's
  direction equals the trade's; **fails open** on any exception (approve with
  `confidence = ai_conf·100`). Its confidence is never used for sizing
  (`tests/unit/test_critic_does_not_size.py`).
- **Entry plan** (`calculate_entry_sltp`): ATR stop → structural stop if the
  location is valid; target = `min_rr` × risk or a liquidity pool − 0.15 ATR;
  `SLTPSafetyGuard.validate_entry_sltp` last, falling back to a plain ATR plan.
  The LLM answer is appended to the reasoning text only — it never moves SL/TP.
- **Position ratchet** (`evaluate_position_sltp`): fast break-even → progressive
  lock → 5-bar swing trail → opposite pin bar → giveback defence → minimum
  separation; every candidate passes `validate_new_sl` (never loosen, correct
  side, ≥ stops level, ≤ 4 ATR).

#### 5.4.3 NN challenger

| Part | Implementation |
|---|---|
| Features (`nn_features.py`) | 16 stationary causal features: returns 1/3/5, ATR %, vol regime, EMA21/50 distance in ATR, RSI, MACD hist, 20-bar range position, body/wicks, volume ratio, hour sin/cos. Scaler fitted on train rows only, clipped ±5σ |
| Labels | NOISE 0 / LONG 1 / SHORT 2 from `first_barrier_labels` (barrier 1.5 ATR, horizon 24) |
| Models | `gru` (GRU 32 → linear 3); `dual` (BiLSTM×2 + attention temporal branch + 18-feature structural MLP branch); `gru_strat` (+ compact strategy block) |
| Calibration | Ensemble `softmax(a·log p + b)` fitted on validation rows only |
| Honest trade count | One position at a time; R = +1 / −1 / 0 (timeout), **before spread and commission**; `edge` and `edge_lcb = mean − 1.645·se` are `None` below 30 trades; naive always-long/short baselines; `excess_lcb` = timing skill |
| Predictor gate (`oos_refusal`) | measured `edge ≥ NN_MIN_OOS_EDGE`; strict artifacts also need `edge_lcb > 0`, edge > baseline, `excess_lcb > 0`; missing value ⇒ refuse |
| Trainer cycle | re-check champion on fresh bars (retire to `.retired` if it fails) → confirm a frozen `.candidate` with alpha-spending `z(k)` (k=1 → 1.88, k=10 → 3.43) → otherwise screen a new challenger on a purged holdout |
| Artifacts (`data/models/`) | `nn_<SYM>_<TF>.pt`, `.candidate`, `.retired`, `.prev`, `.history.jsonl`; loaded with `torch.load(weights_only=True)` |

### 5.5 `core/risk/`

#### 5.5.1 `engine.py` — `RiskEngine` (modular only)

`approve(proposal, open_positions_count, adx, used_margin) → RiskDecisionResult`
never raises and stops at the first failure: emergency stop → SL present → SL
on the correct side → R:R ≥ `min_rr_ratio` (1.5) → open positions → trades per
day → daily loss → weekly loss → drawdown from peak → loss-streak cooldown →
spread (if configured) → sizing (refuses missing symbol metadata or size ≤ 0)
→ margin (`used + estimate < equity × max_margin_usage`).

`calculate_lot_size`: `floor((equity × risk × scale) / ((sl/tick_size) ×
tick_value) / step) × step`, capped at `volume_max`; **returns 0 rather than
rounding up to the minimum lot**. `update_config()` is whitelisted, bounded and
atomic, and cannot disarm the kill switch.

Caveats: state (kill switch, peak, daily/weekly starts, streak) is in memory
and lost on restart; on the orchestrator path nothing calls
`update_equity` / `record_trade_result`, so the stateful checks never trip;
`risk_engine_from_settings()` uses `core/settings.py` values (risk 0.0025,
daily 0.01, weekly 0.03, DD 0.05, 3 positions, margin 0.30).

#### 5.5.2 Helpers used by the live bot

| Module | API | Behaviour |
|---|---|---|
| `state.py` | `RiskState`, `load_state`, `save_state`, `inspect_state`, `quarantine`, `unreadable_reason`, `clear_unreadable`, `state_path` | 12-field JSON, atomic `mkstemp` + fsync + `os.replace`; damaged file quarantined with a persistent `*.unreadable` marker |
| `baseline.py` | `deposit_baseline_adjustment`, `withdrawal_peak_reduction` | Deposit raises the daily baseline only on a flat account with no trades; withdrawal lowers the peak by broker-reported balance deals, never below equity |
| `daily_state.py` | `DailyTargetTracker`, `DayState`, `LockAction` | ACTIVE → LOCKING → DAILY_TARGET_REACHED, latched per day; `restore()` exists but run.py does not call it |
| `daily_target.py` | `profit_lock_reached`, `money_target_reached` | ≤ 0 never trips |
| `sizing.py` | `size_within_budget(..., max_overshoot=0)` | `None` on unusable data; below min lot ⇒ **forced to min lot** unless `max_overshoot > 0` and risk > budget × overshoot |
| `streak.py` | `streak_multiplier` | × 0.5 after 2 losses (off: `STREAK_SIZING=false`) |
| `nn_sizing.py` | `nn_size_factor`, `apply_nn_boost`, `nn_entry_ok` | up to × (1 + 0.5) when the NN agrees; never boosts a reduced size |
| `cooldown.py` | `DirectionCooldown` | blocks one direction for N closed bars after a loss (default 0 = off) |
| `disk_guard.py` | `low_disk_reason` | unknown free space does not block |
| `news_blackout.py` | `parse_events`, `active_event` | user list `YYYY-MM-DD HH:MM` UTC |
| `news_calendar.py` | `shared_calendar` | built-in 12 US releases (**last entry 2026-12-23**) + optional Forex Factory feed (cached `data/cache/news_calendar.json`) + user list; NFP/CPI/FOMC/Powell are MAJOR (30/60 min), others 15/15 |
| `progression.py` | `progression_multiplier`, `grid_add`, `total_risk_if_stopped` | see below |
| `daily_pnl.py` | realised P&L from DB/deals | **unused, untested** |

#### 5.5.3 Progression, grid and DCA (opt-in, OFF by default)

Added at the owner's request (2026-11-24). `SIZING_PROGRESSION=off`,
`GRID_MODE=off`; both are `dangerous` schema keys (writes need `confirm:true`).

- Martingale `factor ** min(loss_run, max_steps)`; anti-martingale (sizes up
  after wins); fractional Kelly (1.0 below 30 trades, floored at 0.25).
  Final multiplier clipped to `[0, max(1, max_mult)]`.
- `grid_add` refuses when nothing is open, the first leg has no stop, price is
  at/through the shared stop, ATR ≤ 0, `n_open > max_levels`, or the next level
  is not reached. **Every add reuses the first position's stop and target.**
- The `GRID_MAX_TOTAL_RISK` refusal (all legs stopped out together) lives in
  `run.py:3082-3088` and is pinned by
  `test_library_wiring.py::TestGridAdd::test_refused_when_total_risk_exceeds_the_cap`.

### 5.6 `core/position/`

| Module | Live? | Content |
|---|---|---|
| `sl_guard.py` | **yes** | `is_tighter(is_buy, cur, new)` — a new stop ≤ 0 is refused, current 0 accepts anything, else must be strictly tighter; `step_ok(…, min_step, breakeven_sl)` — the live never-widen rule |
| `scratch.py` | yes | `should_scratch` — elapsed > budget and peak < `min_peak_atr × ATR` |
| `trailing.py` | no | Pure trailing maths (fixed / ATR / profit-locking), `validate_sl_modification` (never loosen, protective side, stops/freeze level), Decimal `ROUND_HALF_UP` |
| `decision.py` | no | `PNLDecisionEngine` R-multiple actions (BE 1R, trail 1.5R, partial 2R, lock on > 50 % giveback) |
| `manager.py` | no | `PositionManager` + `ManualPolicy` (`OBSERVE_ONLY` default / `PROTECT_ONLY` / `FULL_MANAGEMENT`); `reconcile()` propagates broker errors instead of wiping state |

### 5.7 `core/execution/` (modular only)

- **States** (`states.py`): `FILLED`, `PARTIALLY_FILLED`, `REJECTED`,
  `CANCELLED`, `EXPIRED`, `UNKNOWN`, `NOT_SENT`. `SAFE_TO_RESUBMIT` = {NOT_SENT,
  REJECTED, EXPIRED}; `UNKNOWN` (timeout/connection/unrecognised retcode)
  **requires reconciliation, never a retry**. Requotes map to `NOT_SENT`.
- **Idempotency** (`idempotency.py`): in-process `IdempotencyLedger`;
  `make_idempotency_key(prefix, *parts)` is deterministic.
- **Engine** (`engine.py`): `submit()` (ledgered; NOT_SENT retried with the same
  key, UNKNOWN stops), `execute_proposal()` (legacy path without a key — what
  the orchestrator uses), `close_position`, `modify_position` (fails closed if
  positions cannot be read), `reconcile_unresolved_keys()` (matches open
  positions by ticket or comment; never resubmits).

### 5.8 `core/mt5/`

- `types.py` — `RetCode` (TIMEOUT 10012 and CONNECTION 10035 = unknown
  outcome), `AccountInfo`, `SymbolInfo` (**every contract field
  `Optional[...] = None`**: `None` = absent, `0` = real data), `Tick`,
  `MT5Position`, `OrderRequest` (magic 888999), `OrderResult`.
- `adapter.py` — `MT5Adapter` ABC (`connect`, `get_account_info`,
  `get_symbol_info`, `get_tick`, `get_candles(drop_forming=True)`,
  `get_positions`, `send_order`, `calc_margin`, …).
  `RealMT5Adapter._import_mt5()` imports lazily and raises `RuntimeError` off
  Windows; `get_positions` raises `MT5CallError` on a `None` broker answer
  instead of reporting an empty account. `MockMT5Adapter(login, balance=10000,
  seed=42, symbol="XAUUSDm", base_price=None)` — deterministic ticks, seeded
  candles, **per-asset specs** (metal 100/0.01, forex 100k/1e-5, crypto 1,
  index, energy); unknown symbols return `None`.
- `connection.py` — `ConnectionManager` with watchdog and 5→120 s backoff;
  **unused**.

### 5.9 `core/instruments/` — broker metadata without guesses

- `InstrumentSpec` (frozen): 9 `CRITICAL_FIELDS` (digits, point, contract_size,
  tick_size, tick_value, volume_min/max/step, stops_level) that default to
  `None`; `is_stale(max_age)`; `risk_per_lot()` returns `None` = cannot size.
- `InstrumentRegistry.require(symbol, max_age=1h)` raises `ResolutionError` for
  unknown symbol, missing critical fields (all named), stale metadata, or a
  non-tradable status. `size_position()` refuses rather than exceeding the
  budget.
- `canonical_symbol` strips broker suffixes; `infer_asset_class` answers
  `UNKNOWN` when unsure.
- Not wired into `run.py`.

### 5.10 Supporting modules

| Module | Content | Used by |
|---|---|---|
| `core/runtime/helpers.py` | `HelperSupervisor`, `ManagedProcess` (restart backoff 30 → 600 s, give up after 5 fast failures or exit code 3), `PeriodicJob` (no overlap, 300 s timeout), `start_parent_watch` | `run.py` main loop |
| `core/events/log.py` | `EventLog.emit` → logging + bounded queue + optional `SystemEvent` row | **nobody** |
| `core/logging_setup.py` | `UTCFormatter`, `RedactingFilter` (passwords, tokens, keys, URL credentials), rotating file 10 MB × 5 | `api/main.py` only |
| `core/diagnostics/` | `trades.pair_deals/trade_stats` (net = profit + commission + swap + fee; by exit reason, hour, direction, origin), `logstats` (regex over `run.py` logs), `confidence`, `excursion`, `compare` (Welch A/B by magic), `redact`, `report` | `scripts/collect_diagnostics.py` |
| `core/accounts/` | scrypt password hashing, SHA-256 secret hashing, users / licences / installations / sessions / settings revisions, admin CLI (`python -m core.accounts.cli`) | tests and CLI only |

### 5.11 `core/backtesting/`

| Module | What it measures | Known limits |
|---|---|---|
| `engine.py` `BacktestEngine` | One position at a time; entry at next bar open when score > 50; stop 2 ATR, target 2R; stop checked before target | Entry bar's own ATR (mild look-ahead); fixed size 100 and regime; no spread; commission not in per-trade P&L; 10.0 ATR fallback (gold-shaped) |
| `walkforward.py` | Non-overlapping windows; `GateRule(min_trades=10, min_profit_factor=1.2)` must pass in every window | Inherits all engine limits; used only by tests |
| `management_replay.py` | Replays **real logged entries** under alternative BE/trail parameters, pessimistic fills, paired-difference test, calibration against actual P&L | Rolling-mean ATR (not Wilder); no structure trail, reasoner, partials or AI exits |

None of these has been validated as a predictor of live performance.

### 5.12 `core/trading/orchestrator.py`

See §2.4. `TradingOrchestrator(adapter, risk_engine, execution_engine,
ensemble, execute=False, timeframe=M15, candles=500, min_score=55.0,
use_atr_fallback_target=True, rr_fallback=2.0)`; `evaluate(symbol) →
TradingDecision`. Paper by construction (`execute=False`).

---

## 6. Configuration

### 6.1 Three configuration planes

| Plane | File | Read by | Source of values |
|---|---|---|---|
| **Live config** | `run.py` `CONFIG` (192 keys, `run.py:563-947`) | the live bot | env vars (via `.env`) → `_profile_cfg` profile defaults → literals |
| **Write contract** | `core/config/schema.py` (178 `ParamSpec`s) | `run.py` `/api/config*`, `core/accounts` | validates dashboard writes; persists to `.env` |
| **Modular settings** | `core/settings.py` `Settings` (pydantic) | `api/`, `alembic/env.py`, `bridge/`, `RiskEngine` factory | env vars → `.env` → field defaults |

Precedence for the live bot: **process environment > `.env` (loaded at import
with `load_dotenv`) > profile default > literal**. Dashboard writes go to the
in-memory `CONFIG` *and* to `.env`, so they survive a restart; parameters
flagged `requires_restart` only take effect after one.

**The duplication trap.** `CONFIG` and `Settings` define many of the same knobs
with different defaults, and editing one does not affect the other:

| Key | `run.py` balanced | `run.py` money_printer (default) | `core/settings.py` |
|---|---|---|---|
| `min_signal_score` | 50 | 40 | 55 |
| `max_open_pos` | 3 | 5 | 3 |
| `max_daily_dd` | 0.03 | 0.05 | 0.01 (`MAX_DAILY_LOSS_PCT`) |
| `max_margin_usage` | 0.30 | 0.60 | 0.30 |
| `risk_per_trade` | 0.01 | 0.02 | 0.0025 |
| `cut_losing_after_hours` | fb 12 h (not in CONFIG) | same | 3.0 |

Several management keys are read with inline fallbacks but are **not** in
`CONFIG` or the schema, so they cannot be set from the dashboard:
`max_loss_per_trade_pct` (fb disabled), `cut_losing_after_hours` (12 h),
`max_position_age_hours` (24 h), `partial_close_fraction` (0.5),
`close_on_opposite_signal` (true), `opposite_signal_min_score` (65),
`enable_trend_flip_close` (true), `rejection_exit_min_atr` (1.25),
`server_utc_offset_hours` (0).

### 6.2 The config plane (`core/config/schema.py`)

`ParamSpec(key, label, group, kind, default, min, max, step, choices, env,
requires_restart, safe_live, dangerous, percent, help)`.

| Group | Params | | Kind | Count |
|---|---|---|---|---|
| Instrument | 8 | | float | 88 |
| Risk | 46 | | bool | 45 |
| Stops & Targets | 10 | | int | 29 |
| Trade Management | 21 | | str | 7 |
| Signals | 11 | | enum | 6 |
| Strategies | 37 | | timeframe | 3 |
| AI | 26 | | | |
| Execution | 19 | | **total** | **178** |

- **`dangerous`** (need `confirm:true`, else 409): `dry_run`,
  `sizing_progression`, `progression_factor`, `progression_max_steps`,
  `progression_max_mult`, `grid_mode`, `grid_max_levels`, `dca_scale`.
- **`requires_restart`**: `symbol`, `timeframe`, `h1_tf`, `h4_tf`, `n_candles`,
  `magic_number`, `require_demo_account`, `news_feed_url`, `news_currencies`,
  `ai_strategy_features`, `nn_strategy_features`.
- **Validation** (`coerce_value`, `validate_payload`): bools are never numbers,
  NaN/inf rejected, ints must be integral, bounds enforced, unknown keys are
  errors; cross-field rules (`risk_per_trade < max_daily_dd`, `min_risk_scale ≤
  max_risk_scale`, `location_stop_min_atr ≤ location_stop_max_atr`,
  `fib_zone_low < fib_zone_high`, `ai_size_low_conf < ai_size_high_conf`) when
  both keys are in the batch. **A batch with any error applies nothing.**
- `dry_run` is persisted to `.env` as `TRADING_MODE`.

### 6.3 Key environment variables

| Variable | Default | Meaning |
|---|---|---|
| `TRADING_MODE` | `paper` | `live` sends real orders; anything unrecognised ⇒ paper |
| `TRADING_PROFILE` | `money_printer` | Profile defaults (§3.12); unrecognised ⇒ balanced |
| `TRADE_SYMBOL` / `TRADE_SYMBOLS` | `XAUUSDm` / profile-dependent | Primary symbol / list of symbols to run |
| `TIMEFRAME` | M15 (balanced) / M1 (aggressive) | Primary timeframe |
| `MT5_LOGIN`, `MT5_PASSWORD`, `MT5_SERVER` | unset | Broker login (no fallbacks) |
| `REQUIRE_DEMO_ACCOUNT` | false | Refuse non-demo accounts |
| `DASHBOARD_TOKEN` | unset | Required for every dashboard write except the e-stop |
| `DASHBOARD_PORT` | first free 8000-8014 | Dashboard port |
| `DATABASE_URL` | `sqlite:///./data/trading.db` | SQLite only |
| `RISK_STATE_DIR` | `data/state` | Persisted risk-state directory |
| `RISK_PER_TRADE`, `MAX_DAILY_DD`, `MAX_WEEKLY_DD`, `MAX_TOTAL_DD` | profile | `0` disables a drawdown cap |
| `MAX_POS_PER_SYMBOL`, `MAX_OPEN_POS` | 1, profile | Position caps |
| `MAX_RISK_OVERSHOOT` | 0 | `> 0` refuses a min-lot trade whose risk exceeds budget × value |
| `MIN_SL_STEP_ATR` | 0.05 | Minimum stop improvement per modify (`0` = every move) |
| `MAGIC_NUMBER` | 888999 | Isolates bot positions from manual ones |
| `AI_MIN_OOS_EDGE` | 0.0 | AI abstains below this OOS lift; `-1.0` disables the gate |
| `SCALP_STRATEGIES`, `SCALP_AUTO_Z`, `SCALP_REQUIRE_PROOF` | `all`, true, true | Strategy library selection and proof gate |
| `NN_ENABLED`, `NN_MIN_OOS_EDGE`, `NN_TRAINER_ENABLED` | true, 0.05, auto | NN challenger |
| `LLM_PROVIDER`, `LLM_CRITIC_ENABLED`, `LOCAL_LLM_URL` | none, true, `http://localhost:1234/v1` | LLM critic |
| `DAILY_PROFIT_TARGET_MONEY`, `DAILY_LOCK_ACTION` | 70, close | Daily money target |
| `SIZING_PROGRESSION`, `GRID_MODE`, `GRID_MAX_TOTAL_RISK` | off, off, 0.03 | Opt-in progression/grid |
| `NEWS_BUILTIN`, `NEWS_AUTO_FETCH`, `NEWS_BLACKOUT` | true, false, "" | News blackout sources |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | unset | Notifications |
| `LOG_MAX_MB`, `LOG_BACKUPS` | 20, 5 | `trading_bot.log` rotation |
| `ENV_FILE` | `.env` | Alternative env file |

`docs/CONFIGURATION.md` lists more variables; the authoritative list for the
live bot is `CONFIG` in `run.py`, and for dashboard-writable keys
`core/config/schema.py`.

### 6.4 Adding a configuration key

1. Add it to `run.py` `CONFIG` (with an env var and, if profile-dependent,
   `_profile_cfg`).
2. Add a `ParamSpec` to `core/config/schema.py` (bounds, group, `env`,
   `requires_restart` / `dangerous` as appropriate) — otherwise
   `POST /api/config` rejects it as unknown.
3. Add it to `core/settings.py` only if the modular engine should see it.
4. Add a test (`tests/unit/test_config_schema.py` pattern).

### 6.5 `.env.example` — read before copying

The tracked template is **not** conservative. It sets
`TRADING_PROFILE=money_printer`, `RISK_PER_TRADE=0.05` (5 % per trade),
`MAX_DAILY_DD=0`, `MAX_WEEKLY_DD=0`, `MAX_TOTAL_DD=0` (all drawdown stops
disabled, marked "disabled on request"), `MAX_POS_PER_SYMBOL=3` and
`MAX_MARGIN_USAGE=0.60`. It keeps `TRADING_MODE=paper`.

It also has two functional problems: blank `MT5_LOGIN=` and `DATABASE_URL=`
make `core.settings.Settings()` raise a `ValidationError` (so `api/main.py`
and Alembic fail on a verbatim copy), and `APP_PORT=8001` equals
`DASHBOARD_PORT=8001`, so the modular API and the bot dashboard collide.

---

## 7. Data and persistence

### 7.1 File map

All paths are relative to the working directory unless marked `<repo>`
(resolved from `__file__`). `data/`, `logs/`, `*.db*` are gitignored except
`data/history/*.csv`.

| Path | Writer | Content |
|---|---|---|
| `data/trading.db` | `run.py` (raw sqlite3), `core/config/audit.py`, Alembic/ORM | `trades`, `config_audit`, modular ORM tables |
| `data/journal.csv` | `_record_trade_result` | `timestamp,symbol,pnl,balance,exit_reason,location_bias` |
| `data/state/risk_<symbol>.json` | `_persist_risk_state` | Persisted risk state (§7.3) |
| `data/state/*.corrupt-<time>`, `*.unreadable` | `quarantine()` | Damaged state + entry-blocking marker |
| `data/models/<symbol>_<tf>.joblib` | `AIEnsemble` | sklearn ensemble (atomic write) |
| `<repo>/data/models/nn_<SYM>_<TF>.pt` (+ `.candidate`, `.retired`, `.prev`, `.history.jsonl`) | NN trainer subprocess | NN champion and lifecycle |
| `data/strategy_panel_<symbol>.json` | panel thread | Per-bar strategy readings |
| `data/scalp_report_<symbol>.json` | `_get_scalp` | Proof-gate report per evaluation |
| `<repo>/data/cache/news_calendar.json` | news calendar | Cached feed |
| `trading_bot.log` (+ rotations) | `run.py` logging | Main log (20 MB × 5) |
| `<repo>/logs/nn_trainer_<sym>.log`, `logs/diagnostics.log`, `logs/api.log` | helpers / api | Helper logs |
| `diagnostics/diagnostics_<ts>.zip`, `latest_summary.md` | `collect_diagnostics.py` | Redacted diagnostics bundles (keeps 10) |
| `.env` | `_update_env_file` (dashboard writes) | **May contain `MT5_PASSWORD` and `TELEGRAM_TOKEN` in plaintext**; rewritten in place, not atomically |
| `run/*.pid` | `start.ps1` | Process IDs |
| `data/history/XAUUSDm_M15.csv` | `scripts/export_bars.py` | Tracked research data (≈23.6k M15 bars) |

### 7.2 SQLite

One database file, `data/trading.db` (resolved by `_get_sqlite_db_path()`,
`run.py:984`; any non-sqlite `DATABASE_URL` falls back to it).

**`trades`** — created lazily by `run.py` on the first recorded close:

```sql
CREATE TABLE IF NOT EXISTS trades (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  timestamp TEXT,      -- host local time, ISO
  symbol TEXT,
  pnl REAL,
  balance REAL,
  exit_reason TEXT     -- added by ALTER TABLE
);
```

Rows are written **only** when the bot closes a position itself
(`_close_position`); broker-side stop-loss / take-profit closes are logged as
`TRADE END` but not recorded (§13). `/api/history` returns `[]` until the table
exists.

**`config_audit`** — two incompatible definitions share the name (§13):

| Created by | Columns |
|---|---|
| `core/config/audit.py` (raw sqlite, used by `run.py`) | `id, ts, source, key, old_value, new_value` |
| Alembic `aedbfe3f600c` / ORM `ConfigAudit` | `id, key, old_value, new_value NOT NULL, changed_at NOT NULL, changed_by` |

**ORM schema** (`core/database/models.py`, 23 tables) — accounts,
balance_snapshots, symbols, strategies, strategy_signals, ensemble_signals,
ai_decisions, risk_reviews, orders, positions, close_orders, daily_metrics,
risk_events, system_events, manual_actions, model_predictions, system_config,
config_audit, users, licences, installations, dashboard_sessions,
settings_revisions. Most are **not written by the live bot**.

**Engine** (`core/database/engine.py`): pragmas on connect — WAL on POSIX,
DELETE journal on Windows, `foreign_keys=ON`, `busy_timeout=5000`. Sync
sessions (`get_sync_db`) and async (`get_async_db`, aiosqlite) commit on
success and roll back on error.

**Migrations** (linear): `aedbfe3f600c` initial schema (18 tables, 2026-10-10)
→ `c3d9e1f0a7b2` accounts and licensing (5 tables, 2026-10-29). Run with
`scripts/windows/migrate-database.ps1` or `alembic upgrade head`.

### 7.3 Persisted risk state

`data/state/risk_<symbol>.json`, JSON (`indent=2, sort_keys=True`), written
atomically on every change:

| Field | Meaning |
|---|---|
| `daily_date`, `daily_start_equity` | Daily drawdown baseline |
| `trade_date`, `trades_today` | Trades-per-day counter |
| `dd_positions_closed` | Daily close-all already done |
| `consecutive_losses`, `cooldown_until` | Loss-streak breaker |
| `peak_equity` | Peak for total drawdown |
| `week_key`, `week_start_equity` | Weekly drawdown baseline (ISO week) |
| `halted_reason` | Latched halt |
| `last_balance_deal_ts` | Withdrawal detection marker |

On restart the same-day fields win over live equity; peak = max(saved,
equity). A damaged file blocks new entries until
`POST /api/config/reset-halt` (which clears halt, unreadable flag, cooldown and
streak, and resets the peak).

---

## 8. Security model

**Threat model in one line:** a single operator on one Windows machine; every
HTTP surface binds to `127.0.0.1`; loopback binding is the main control.

| Area | Status |
|---|---|
| Broker credentials | Env only, no literal fallbacks (`run.py:570-571`). The password **remains in git history** (commits `fda97e0`, `3113e04`, `8bbfe0e`) and must be rotated at the broker |
| Dashboard reads | **Unauthenticated.** `GET /api/settings` and `GET /api/config/{unknown}` return `mt5_password` and the Telegram token in plaintext to any local process or browser tab that can reach the port |
| Dashboard writes | Fail-closed token gate (`DASHBOARD_TOKEN`, `hmac.compare_digest`); e-stop always reachable |
| `.env` | Rewritten by dashboard writes, may hold credentials in plaintext; not atomic |
| `/api/llm/test` | Sends the configured LLM API key as a Bearer token to a URL taken from the request body |
| Modular API | No auth; CORS `*` with credentials |
| Bridge | Token required (fails closed), read-only by default, account pinning, idempotency |
| Logs | `run.py` uses plain logging (no redaction filter); `api/` uses `RedactingFilter`; Telegram errors deliberately omit the URL |
| Diagnostics | `core/diagnostics/redact.py` scrubs secrets; the collector refuses to write a bundle if a secret survives |
| Accounts | scrypt (N=2¹⁴, r=8, p=1) passwords, SHA-256 hashed licence keys/sessions, constant-time compare, dummy-hash timing defence |
| Supply chain | CDN-loaded Tailwind/Phosphor in the dashboard; `MetaTrader5` unpinned |

Do not widen any bind address to fix reachability; put a proper authenticated
proxy in front instead.

---

## 9. Safety invariants

These are deliberate design rules. Each is guarded by code and, where noted,
by a test. Changing one is a design decision, not a refactor.

| # | Invariant | Enforced at | Guarded by |
|---|---|---|---|
| 1 | Paper by default; unrecognised `TRADING_MODE` ⇒ paper; live needs `TRADING_MODE=live` | `run.py:406-415, 941` | `test_safety_paper_default.py` |
| 2 | A stop is never loosened or removed by the bot | `sl_guard.is_tighter` in `_modify_sl` / `_modify_sltp` (live broker stop re-read); `SLTPSafetyGuard.validate_new_sl`; `trailing.validate_sl_modification` | `test_sl_guard.py`, `test_stop_loosening.py`, `tests/test_trailing.py::test_never_loosen_sl` |
| 3 | Minimum stop step (no broker spam) | `_sl_modify_allowed`, `step_ok`, `MIN_SL_STEP_ATR` | `test_stop_loosening.py`, `test_progressive_breakeven_run.py` |
| 4 | One position per symbol by default (`.env.example` overrides it to 3) | `_entry_slots_ok`, `MAX_POS_PER_SYMBOL=1` | `test_run_py_wiring.py`, `test_trade_end_log.py` |
| 5 | Bot positions are isolated by magic number | `MAGIC_NUMBER` (888999) in counts and grid legs | — |
| 6 | Progression / grid OFF by default; hard caps: steps, absolute multiplier cap, every add reuses the first stop, total-risk refusal | `core/risk/progression.py`, `run.py:3033-3095` | `test_progression.py`, `test_library_wiring.py::TestGridAdd` |
| 7 | Missing broker metadata is never replaced by a default (modular side) | `SymbolInfo` optional fields, `InstrumentRegistry.require` | `test_instruments.py` |
| 8 | Unknown order outcome ⇒ reconcile, never retry (modular side) | `ExecutionState.UNKNOWN` | `test_execution_safety.py` |
| 9 | Location can only remove trades, never add them; `UNDEFINED` range blocks (in `entry_gate`) | `core/market/location.py` | `test_market_location.py` |
| 10 | Panel and strategy features never add score points | `_score_direction` signature | `test_strategy_analysis_wiring.py` |
| 11 | Every library generator is causal | look-ahead tests over all of `LIBRARY_STRATEGIES` | `test_strategy_library.py` |
| 12 | A model votes only with a measured out-of-sample edge | `AIEnsemble.predict`, `nn_predictor.oos_refusal`, trainer confirmation | `test_nn_honest_gate.py`, `test_nn_promotion.py`, `test_ai_model_rigor.py` |
| 13 | LLM critic confidence never sizes a trade | `run.py:4325-4327` | `test_critic_does_not_size.py` |
| 14 | Unreadable risk state blocks entries until an operator reset | `core/risk/state.py` quarantine | `test_safety_parity.py` |
| 15 | Tests never touch live files | `tests/conftest.py` autouse fixtures | `test_test_isolation.py` |
| 16 | No credential literal in source | `run.py:565-571`, `core/settings.py:54` | — |
| 17 | Dashboard writes fail closed without a token | `run.py:5986-6015` | `test_dashboard_settings_api.py` |

---

## 10. Operations

### 10.1 Install (Windows 11)

```powershell
git clone <repo> Trading-gold; cd Trading-gold
.\scripts\windows\doctor.ps1          # PASS/WARN/FAIL per prerequisite
.\scripts\windows\install.ps1         # venv (3.12) → deps → .env from template → DB → migrate
# edit .env: MT5_LOGIN / MT5_PASSWORD / MT5_SERVER, DASHBOARD_TOKEN,
#            fix DATABASE_URL and the APP_PORT / DASHBOARD_PORT collision (§6.5),
#            and review TRADING_PROFILE and the risk values before anything else
```

### 10.2 Run, stop, observe

| Task | Command |
|---|---|
| Start the modular API only | `.\scripts\windows\start.ps1` (waits on `/api/ready`) |
| Start the live bot (needs a running, logged-in `terminal64`) | `.\scripts\windows\start.ps1 -Bot` |
| Start the bridge | `.\scripts\windows\start.ps1 -Bridge` |
| Stop | `.\scripts\windows\stop.ps1 [-Target api|bot|bridge|all] [-WhatIf]` |
| Status | `.\scripts\windows\status.ps1` |
| Bot directly | `.venv\Scripts\python.exe run.py` |
| Dashboard | `http://127.0.0.1:<DASHBOARD_PORT>/` (printed in the startup banner) |
| Emergency stop | Dashboard button or `POST /api/emergency-stop` (no token needed) — closes **all** positions on each symbol and pauses |
| Clear a drawdown halt / unreadable state | `POST /api/config/reset-halt` with the token |
| Collect diagnostics | `.venv\Scripts\python.exe scripts\collect_diagnostics.py` (also automatic every 6 h) |

`start_bot.bat` is a legacy launcher with a hard-coded path and a broken restart
label; prefer `start.ps1 -Bot`.

### 10.3 Data care

| Task | Command |
|---|---|
| Backup (SQLite online backup API) | `.\scripts\windows\backup.ps1 [-KeepDays 14]` |
| Restore (takes a safety backup, asks first) | `.\scripts\windows\restore.ps1 -File <backup>` |
| Migrate | `.\scripts\windows\migrate-database.ps1 [-ShowCurrent|-Stamp|-Revision|-DowngradeTo]` |
| Update (backup → pull → deps → migrate → restart) | `.\scripts\windows\update.ps1 -Pull` |
| Uninstall (keeps data unless `-RemoveDatabase`) | `.\scripts\windows\uninstall.ps1` |

Treat `data/trading.db` (+ `-wal`/`-shm`), `data/state/` and `.env` as
sensitive. Keep exactly one SQLite file; do not recreate a root `trading.db`.

### 10.4 Linux development

```bash
.venv/bin/python -m pytest tests/ -q                          # full suite
.venv/bin/python -m pytest tests/unit/test_risk_engine.py -q  # one file
.venv/bin/python -m pytest tests/unit -k approve -q           # by name
```

`run.py` cannot run on Linux (MetaTrader5 has no Linux wheel). The
`.claude/skills/run-trading-gold/` skill serves the real dashboard app on
Linux with a stubbed MT5 module in forced paper mode (`serve_dashboard.py`,
port 8765) and drives it with Playwright (`drive.py shot|estop|writes`).

---

## 11. Testing

| Fact | Value |
|---|---|
| Collected | 2,502 (`tests/unit/` 97 files, `tests/test_trailing.py`, `tests/test_position_manager.py`; `tests/integration/` empty) |
| Last full run | 2501 passed, 1 skipped, 17 deprecation warnings, 200 s (2026-12-03) |
| Config | No `pytest.ini` / `pyproject.toml` / linter / formatter / CI |

**Isolation fixtures** (`tests/conftest.py`, all autouse):

- `isolated_settings` — `PYTHON_DOTENV_DISABLED=1` and a non-existent env file,
  so no test reads the real `.env`.
- `isolated_runtime_paths` — `DATABASE_URL` and `RISK_STATE_DIR` point at
  `tmp_path`.
- `live_files_untouched` (session) — snapshots `data/**` and `.env` and fails
  the run if any changed.

**Testing `run.py`.** Tests import it after inserting a stub module at
`sys.modules["MetaTrader5"]` (e.g. `tests/unit/test_dashboard_settings_api.py`);
nine test files use this pattern, and the dashboard app is exercised through the
module-level `create_app(bots)`.

**Testing `core/`.** Use `MockMT5Adapter` (deterministic, seeded). Pass
`symbol=` and `base_price=` explicitly for non-gold tests, or P&L assertions
will be meaningless.

Rules: never run bare `pytest` without a path; never let a test touch a live
account or live files; never report a test as passing without running it.

---

## 12. Research and tooling scripts

| Script | Purpose | Notes |
|---|---|---|
| `collect_diagnostics.py` | Read-only MT5 deals + log tail + trades + risk state + model history → redacted zip and `latest_summary.md` | Spawned by the bot every 6 h; `--days --magic --compare a,b` |
| `export_bars.py` | MT5 bars → CSV (forming bar dropped, broker time) | Windows only |
| `train_nn.py` | One-shot GRU training + honest OOS report | `--window 32 --horizon 24 --barrier-mult 1.5` |
| `train_deep_nn.py` | Same pipeline with `arch="dual"` | Docstring example writes to the live model path — use `--out` |
| `train_nn_loop.py` | `ContinuousTrainer` daemon over MT5 data | Launched by the bot; exit 3 = torch missing |
| `replay_management.py` | Replay logged entries under alternative BE/trail parameters | Offline |
| `evaluate_labels.py` | Predictability of close vs barrier labels | **Imports `run.py`** ⇒ Windows only |
| `evaluate_analog.py` | Proof → forward-edge test of the analog engine | |
| `evaluate_scalp.py` | Proof → forward-edge test of every scalp strategy, optional Bonferroni | |
| `evaluate_strategy_features.py` | Does the strategy feature block add predictive value? Run before enabling `AI_/NN_STRATEGY_FEATURES` | |
| `predict_direction.py` | Standalone directional bias, single or multi-timeframe | Analysis only |

---

## 13. Known defects and technical debt

Found while preparing this document (2026-12-03); none has been fixed in this
change. Ordered by impact on the live bot first.

### 13.1 Live bot (`run.py`)

| # | Defect | Evidence | Impact |
|---|---|---|---|
| L1 | **Broker-side SL/TP closes are not recorded.** Only `_close_position` calls `_record_trade_result`; `_detect_trade_ends` only logs and feeds the direction cooldown | `run.py:4746-4831`, `5324-5346` | `trades`, `journal.csv`, `/api/history`, win rate, the **consecutive-loss breaker** and daily-target realised P&L all miss stop-outs |
| L2 | Plaintext credentials served on unauthenticated GETs | `run.py:6183-6218`, `/api/config/{section}` fallback | Any local process or tab can read the MT5 password |
| L3 | Min-lot overshoot: `MAX_RISK_OVERSHOOT=0` forces `volume_min` even when its risk exceeds the budget | `core/risk/sizing.py:89-101`, `run.py:877` | Small accounts risk several times `risk_per_trade` per trade |
| L4 | `_close_all` has no magic filter | `run.py:4917`, `_open_positions` `4367` | Drawdown guards and the e-stop close manual trades too |
| L5 | Pause, and a `False` daily-DD guard, skip `_manage_positions` entirely | `run.py:5800, 5827` | Open positions get no trailing/BE while paused or after a failed close-all |
| L6 | `sl_guard` import has no fallback for `_is_tighter` / `_step_ok` | `run.py:312-321` | A failed import becomes a `NameError` at the first stop change |
| L7 | Legacy `POST /api/settings` bypasses the schema: no bounds, no audit, flips live without confirm, rewrites magic number and credentials | `run.py:6222-6476` | Reachable by any client holding the token |
| L8 | Day boundaries use the host's local date while the broker clock is UTC | `run.py:3781, 4397` | Daily DD / trades-per-day / target reset at the wrong moment |
| L9 | MT5 called from uvicorn threads | `/api/positions`, `/api/emergency-stop`, `/api/control` | Concurrency with the main loop is unverified |
| L10 | Built-in news calendar ends 2026-12-23 and auto-fetch is off | `core/risk/news_calendar.py:74-87` | No news blackout after that date unless the feed or `NEWS_BLACKOUT` is configured |
| L11 | Connect failure is never retried; reconnect backoff sleeps in the main loop | `run.py:6926`, `3300-3316` | One bad symbol stalls or drops out silently |
| L12 | Paper `_close_position` records a P&L without closing anything | `run.py:4741-4747` | Possible repeated phantom trades in paper mode (unverified at runtime) |
| L13 | `_entry_quality_score` is a constant 0.5; scalp auto-weighting never changes the weight | `run.py:2400-2424`, `2546-2604` | Dead score components |
| L14 | `journal.csv` reads `status["locBias"]`, status key is `loc_bias` | `run.py:3145-3153`, `4349` | `location_bias` column always empty |
| L15 | Legacy dashboard forms send no token; several legacy fields have no effect (`max_slippage`, `max_requote_retries`, strategy form keys, `enable_breakeven=false`) | `dashboard.html:1649, 1721, 1765` | Buttons that silently fail |
| L16 | `DailyTargetTracker.restore()` never called; withdrawal rebase only at connect; `reset_risk_halt` keeps `dd_positions_closed` | `run.py:2779, 3287, 3511` | State edge cases across restarts/resets |
| L17 | `dynamic_sltp`: gold overrides by symbol name and 0.01 tick fallbacks; Fib-extension keys never match; R:R can drop below `min_rr` after clamping | `core/ai/dynamic_sltp.py:392-472, 306-319` | Breaks the multi-asset rule; misleading plans |
| L18 | `/api/llm/test` sends the configured API key to a body-supplied URL | `run.py:6779-6790` | Key exfiltration by any token holder |
| L19 | Docstrings/banners disagree with code (feature count, scalper thresholds, "self-contained") | `run.py:1-65, 428-445` | Misleading |

### 13.2 Configuration, data and operations

| # | Defect | Evidence |
|---|---|---|
| C1 | Two incompatible `config_audit` schemas; after `migrate-database.ps1` every dashboard audit write fails silently | `core/config/audit.py:26-35` vs `alembic/versions/aedbfe3f600c_initial_schema.py:36-44` |
| C2 | `.env.example` fails `Settings()` validation (blank `MT5_LOGIN`, `DATABASE_URL`) and collides `APP_PORT`/`DASHBOARD_PORT` | `.env.example:10, 14, 16, 37` |
| C3 | `NN_MIN_OOS_EDGE` default differs: 0.05 (`run.py`, predictor) vs 0.0 (schema, `.env.example`, trainer `--floor`); `nn_strategy_features` default false in `run.py`, true in the schema | `run.py:769, 808`, `core/config/schema.py:403, 445` |
| C4 | `start_bot.bat`: hard-coded user path, `goto START` without a label, blocking `start /wait` | `start_bot.bat:3, 31, 53` |
| C5 | `api/main.py` `__main__` binds `0.0.0.1` | `api/main.py:166` |
| C6 | Settings fields nothing reads (`dashboard_secret_key/username/password`, `dashboard_host/port`, `AlertChannel`) | `core/settings.py` |

### 13.3 Modular engine and library

| # | Defect | Evidence |
|---|---|---|
| M1 | `_order_result_from_report` references non-existent `ExecutionState.PARTIAL_FILL` / `RetCode.DONE_PARTIAL` → `AttributeError` on rejected/cancelled/expired keyed orders | `core/execution/engine.py:47-48` |
| M2 | `ExecutionEngine.modify_position` lets `new_sl=0` through, removing a stop | `core/execution/engine.py:203` |
| M3 | Orchestrator never feeds `RiskEngine` equity/trade history; margin check reads a field `MT5Position` lacks | `core/trading/orchestrator.py:263`, `core/risk/engine.py:308-310` |
| M4 | `StrategyEnsemble` regime floor always 48 (string keys vs Enum lookup) | `core/strategy/ensemble.py:18-24, 86` |
| M5 | `predict_direction` raises `NameError: adx` on pre-enriched frames | `core/prediction/direction.py:237` |
| M6 | `PROTECT_ONLY` can close positions | `core/position/manager.py:200-206` |
| M7 | `structure._detect_breaks` updates bias in swing order, not break-time order; `_common.structure` codes the first break as CHoCH while `core/market/structure.py` codes it BOS | `structure.py:286-343`, `_common.py:372-377` |
| M8 | Unreachable code after `return` referencing an undefined `df` | `levels.py:437-449`, `liquidity.py:328-340`, `location.py:647-659` |
| M9 | `MockMT5Adapter` opens a new position for a closing DEAL (closes cannot be simulated) | `core/mt5/adapter.py:672-710` |
| M10 | Dead or orphaned code: `core/ai/decision.py`, the second deep stack (`deep_model`, `deep_predictor`, `deep_features`, `loc_features`), `core/risk/daily_pnl.py`, `core/events/log.py`, `core/mt5/connection.py`, `config.py` | §5 usage tables |
| M11 | Backtester limitations (entry-bar ATR, no spread, fixed size) | §5.11 |

---

## 14. Extending the system

### 14.1 Add a strategy to the library

1. Write a causal generator `fn(df, atr, cfg) -> np.ndarray[int8]` in the right
   `core/strategy/library/*.py` file, using `_common.py` / `_indicators.py`
   primitives (no `shift(-n)`, no centred windows; publish swings/sessions only
   once confirmed).
2. Register it in that module's `GENERATORS` dict (duplicate names raise at
   import).
3. Add a `CATALOGUE` entry (kind `signal`) and aliases if needed.
4. Run `tests/unit/test_strategy_library.py` — it picks up every name in
   `LIBRARY_STRATEGIES` automatically (truncation replay + garbage-after).
5. Measure with `scripts/evaluate_scalp.py` before relying on it. More
   strategies raise the Bonferroni bar for all of them.

### 14.2 Add a live gate or exit

Put pure logic in `core/` (no MT5 import, ATR-relative tolerances, `None` for
unknown, never a substituted default), unit-test it there, then call it from
`run.py` through a defensive import with an explicit fallback, and add a
`run.py` wiring test under the stubbed-MT5 pattern.

### 14.3 Add an instrument

Never hard-code gold assumptions. Derive tick size/value, volume steps and
stops level from the broker (`symbol_info`); express every distance in ATR.
Do not claim an instrument is supported until a test demonstrates it.

### 14.4 Wire the modular engine

`TradingOrchestrator` is ready to drive orders but deliberately not an entry
point. Before wiring it: fix M1-M3, feed `RiskEngine` equity and trade results,
persist its state, and decide which of the two position managers owns open
positions — running both against the same account would conflict.

---

## 15. Documentation drift

| Source | Claim | Reality (commit `6e3b00e`) |
|---|---|---|
| `AGENTS.md` | 152 tracked files; `run.py` ~4,680 lines; 1,719 tests | 305 files; 6,939 lines; 2,502 tests |
| `AGENTS.md` | `run.py` imports only market location and the config plane | 25 module-level + 3 lazy `core` imports (§2.3) |
| `AGENTS.md` | Default profile table is "balanced" | Default `TRADING_PROFILE` is `money_printer` (`run.py:420`) |
| `AGENTS.md` | Dashboard app nested in `__main__`, not importable; "never add a test that imports run.py" | Module-level `create_app(bots)`; nine test files import `run` under an MT5 stub |
| `AGENTS.md` | `DASHBOARD_TOKEN` unset ⇒ unchanged | Fails closed (503) except the e-stop |
| `AGENTS.md` | CORS `*` in both apps | Only in `api/main.py` |
| `AGENTS.md` | Schema has 93 parameters | 178 |
| `AGENTS.md` | `TRADE_SYMBOLS` silently ignored by `Settings`; `as_legacy_config` never maps `max_spread_points` | Both fixed (`AliasChoices`, `settings.py:96, 511`) |
| `AGENTS.md` | `structural_stop` places the stop beyond the swing and returns `None` when no stop is defensible | At the swing price; falls back to a 0.75 ATR stop |
| `AGENTS.md` | Never-loosen guard is `trailing.py` | Live guard is `core/position/sl_guard.py` |
| `AGENTS.md` | Manual positions default observe-only | Live default is SMART management (`run.py:915-920`) |
| `AGENTS.md` | Telegram dead | Works from `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID` |
| `AGENTS.md` | No bridge code exists; Docker compose; `requirements-core.txt`/`-mt5.txt`; `gui.py`, `fix_mt5.bat`; `manager_orig.py` present | Bridge server exists (no client); none of the others exist |
| `AGENTS.md` | Line refs `:94`, `:206`, `:566`, `:3994`, `:4664` | `:103`, `:406`, `:941`, `:6081`, `:6757` |
| `README.md` | PostgreSQL 16; Docker files remain; kill switch is `RiskEngine.trigger_emergency_stop()` | SQLite only; no Docker files; the live kill switch is `run.py` `/api/emergency-stop` |
| `docs/ARCHITECTURE.md`, `docs/ROADMAP.md` | Target architecture | Aspirational, not current state |
| `docs/AI_ENGINE.md` | `ai_engine/` package, 3-class soft voting, Anthropic/Ollama providers, LLM-down blocks trades | Does not exist; providers are OpenAI-compatible HTTP; the critic fails open |
| `docs/BACKTESTING.md` | Spread, swap, Sharpe, walk-forward efficiency in `engine/backtest_engine.py` | Not implemented; see §5.11 |
| `docs/RISK_ENGINE.md` | `RiskDecision`, `config/risk_config.yaml`, session/news/exposure checks | `RiskDecisionResult`; no `config/` dir; those checks live only in `run.py` |
| `docs/TRADING_SAFETY.md` | Rejections persisted; `cancelled` safe to resubmit; protect_only never closes; no martingale/grid | None persisted; `CANCELLED` not resubmittable; protect_only can close; opt-in progression/grid exist |
| `docs/STRATEGY_LIBRARY.md` | 13-column compact feature block | 14 columns |
| `docs/PROJECT_STATUS.md` | 1,644 / 1,719 tests | 2,502 |

---

## 16. Glossary

| Term | Meaning here |
|---|---|
| **ATR** | Average True Range (14). Every distance, tolerance and stop is expressed as an ATR multiple |
| **BOS / CHoCH** | Break of structure (continuation) / change of character (first break against the prevailing bias) |
| **Premium / discount** | Upper / lower part of the active swing range (≥ 0.80 / ≤ 0.20) |
| **Liquidity pool** | ≥ 2 confirmed swings at the same price (resting stops); **swept** when wicked through and closed back |
| **Structural stop** | Stop at the swing that invalidates the trade idea |
| **Proof gate** | Rule that a strategy votes only after a significant replayed edge (`edge ≥ max(min_edge, z/√n)`) |
| **Bonferroni / auto-z** | Raising the z threshold with the number of strategies tested |
| **First-barrier label** | +1 / −1 if price touches +k ATR / −k ATR first within the horizon, else timeout |
| **OOS edge / lift** | Out-of-sample advantage over a naive baseline; required before a model may vote |
| **Champion / candidate** | NN currently voting / NN that passed screening and awaits confirmation |
| **Magic number** | MT5 order tag (`888999`) that marks the bot's positions |
| **Dry run / paper** | `TRADING_MODE != live`: decisions run, broker writes are suppressed |
| **Scratch exit** | Closing a trade that never reached a minimum favourable excursion within a time budget |
| **Halt** | Latched, persisted block on new entries after a weekly/total drawdown breach |
| **Profile** | `TRADING_PROFILE` bundle of defaults (balanced, money_printer, scalper, …) |
