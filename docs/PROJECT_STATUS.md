# PROJECT STATUS

> **Target platform: native Windows 11.** No Docker, WSL, Linux host or VM is
> required. Last updated: 2026-10-28.

## 0. ACCOUNTS & LICENSING (server side, self-hosted model)

Built: users, licence keys, machine activation with seat limits, dashboard
sessions, and an append-only settings history. Trading logic is not changed.

| Piece | Where | Status |
|---|---|---|
| Tables: users, licences, installations, dashboard_sessions, settings_revisions | `core/database/models.py`, migration `c3d9e1f0a7b2` | Implemented; `alembic check` shows no drift |
| Password hashing (scrypt) and secret hashing (SHA-256) | `core/accounts/security.py` | Implemented and tested |
| Service: users, sessions, licences, activation, settings | `core/accounts/service.py` | Implemented and tested |
| Admin CLI: create owner/customer, issue licence, list users | `core/accounts/cli.py` | Implemented and tested |
| Account tests | `tests/unit/test_accounts.py` | 43 tests |

**Not yet built, in order:**

1. HTTP API and dashboard login screens (no web UI calls these services yet).
2. Licence check at bot start-up. Deliberately not wired into `run.py`: a
   licence-server outage must never stop a live bot mid-trade. It needs an
   offline grace period first.
3. Trade-history and status sync from installations to the server.
4. Billing. Out of scope until the self-hosted model is sold.

**Not a hosted service.** Broker credentials never reach this server. Each
customer runs the bot on their own machine with their own MT5 login.

## 0. TEST BASELINE

**1644 passing, 3 failing** — `.venv/bin/python -m pytest tests/ -q` (2026-11-19).
The 3 failures are pre-existing and unrelated to the deposit-baseline work:
two `test_run_py_wiring.py::TestGetSignalVeto` cases (the MTF veto "H1 opposes
SELL" blocks the test signal), and `test_env_example_documents_trading_mode`
because the tracked `.env.example` still defaults `TRADING_MODE=live`. Neither
is caused by the local `.env` (tests stub `load_dotenv`).

| Area | Tests | Status |
|---|---|---|
| AI model validation, calibration & edge-gated sizing | 39 | Implemented and tested |
| Trading safety (paper default & credential hygiene) | 23 | Implemented and tested |
| Safety tripwires & fail-closed regressions | 54 | Implemented and tested |
| Execution safety & idempotency | 34 | Implemented and tested |
| Daily profit lock (gain protection) | 15 | Implemented and tested |
| Position sizing within risk budget (opt-in refusal) | 41 | Implemented and tested |
| Daily profit lock, money target + gate wiring | 15 | Implemented and tested |
| NN challenger: features, labels, scaler, splits | 26 | Implemented and tested |
| NN challenger: model, calibration, walk-forward, predictor, trainer CLI | 32 | Implemented and tested (not wired into run.py) |
| NN continuous trainer: seed ensemble, champion/challenger gate, hot reload, loop script | 47 | Implemented and tested (not wired into run.py) |
| NN honest gate: ensemble calibration, non-overlapping trades, naive baselines, validation threshold, promotion/vote safety end to end, `--floor` wiring | 55 | Implemented and tested |
| Diagnostics collector: secret scrubbing, deal pairing, trade/log statistics, findings, zip bundle | 65 | Implemented and tested (MT5 history read is untested against a real terminal) |
| Helper processes from run.py (NN trainer, diagnostics): supervision, backoff, parent watch | 46 | Implemented and tested |
| Stop guard: never loosen (live broker stop), step floors, tighten-after knob | 46 | Implemented and tested (replay of the live-log bug) |
| AI confidence vs results: entry tagging, ticket join, buckets | 32 | Implemented and tested |
| "History repeats" strategy: analog engine, self-proof gate, scoring, evaluation script | 43 | Implemented and tested (edge on real gold data is NOT established) |
| Scalping strategies (7): causal signals, proof gate with multiple-testing correction, scoring, evaluation script | 88 | Implemented and tested (edge on real gold data is NOT established) |
| Neural-network vote: scoring, predictor wiring, real-model path | 17 | Implemented and tested (needs a trained model with a measured edge to ever vote) |
| Bridge contract and auth | 31 | Implemented, tested against a mock |
| Instrument registry | 55 | Implemented and tested |
| Windows compatibility & SQLite persistence | 22 | Implemented and tested |
| Risk, position, strategy, scalping & market | 78 | Implemented and tested |
| **Market structure & location** | **70** | Implemented and tested |
| **Trading orchestrator (candles → orders)** | **19** | Implemented and tested |
| **Dynamic AI SL/TP Reasoning & LLM Trader Council** | **19** | **Implemented and tested** |
| **Config plane, risk ladder & Fibonacci scoring** | **80** | **Implemented and tested** |
| **Live-log hardening (AI edge gate, entry cap, stop-step)** | **25** | **Implemented and tested** |
| Manual trades isolation & order execution | 7 | Implemented and tested |
| **Phase-1 intelligence: purged split, barrier labels, streak brake** | **45** | **Implemented and tested. Barrier labels and streak brake are opt-in** |
| **Dual-stream NN, location features, daily-target state machine, NN sizing, config sync** | **44** | **Implemented and tested** |
| **Deposit-aware daily baseline (cash vs profit)** | **19** | **Implemented and tested (`run.py::connect` + pure helper)** |
| Other unit tests | 56 | Implemented and tested |

**Deposit-aware daily baseline (2026-11-19):** on connect, if the account is
flat and no trade was made today, an equity/balance rise above the restored
`daily_start` is treated as an external deposit and the baseline is rebased
(logged, notified and persisted). With any trade or open position the baseline
is never moved — profit and cash inflow cannot be told apart from that data,
so the guard fails closed. This fixes the live case where a deposit was read
as profit and latched the daily profit target, blocking entries for the day
(`core/risk/baseline.py`, `run.py::connect`).

**Phase 1 changes (behavior):**

- **Purged validation split** (`core/ai/validation.py`). The last `h` training rows are dropped, where `h` is the label horizon, so no training label looks into the validation window. On by default. This changes the measured out-of-sample numbers slightly, and it is a correctness fix.
- **First-barrier labels** (`core/ai/labels.py`, `AI_LABEL_MODE=barrier`). Label 1 if price touches +`sl_atr_mult`×ATR before −`sl_atr_mult`×ATR within `AI_LABEL_HORIZON` bars, using wicks. Ambiguous candles and timeouts are dropped. Opt-in, default `close` (legacy). A saved model trained on other labels is discarded at load, so a challenger is never judged against a champion built on different labels.
- **Losing-streak size brake** (`core/risk/streak.py`, `STREAK_SIZING=true`). After two consecutive losses the next entries are sized at half. It only reduces size. The recent P&L is reloaded from the `trades` table on restart. Off by default.
- **Trade exit reason.** The `trades` table gains an `exit_reason` column (additive migration).

**Not yet measured.** None of the opt-in changes has been run against live or historical XAUUSDm data. Enable them only after an offline comparison.

**No automated test submits a real order.** All broker interaction uses
`MockMT5Adapter` or an in-memory scripted fake.

---

## 0.0000001 NEW — THE SEARCH FLOOR THAT STILL BLOCKED EVERY PROMOTION

**Symptom (live, 2026-11-19, all four symbols).** Months after the honest gate
below was built, the trainer *still* promoted nothing. Every symbol logged:

```
NN not voting: no model file at ...\nn_<SYMBOL>_M5.pt
  (trainer's last verdict: kept - challenger edge unmeasured
   (too few holdout trades: 0 non-overlapping at threshold 0.72, need 30))
```

Zero trades, on XAUUSDm, EURUSDm, BTCUSDm and ETHUSDm alike.

**Root cause.** `TrainConfig.threshold` is the **minimum** of the validation
threshold search (`threshold_grid` → `[max(threshold, 0.40), 0.90]`). It
shipped as **0.72**, but the gate was never validated at 0.72: the
walk-forward table in §0.000001 was produced with **`--threshold 0.55`**, and
the search *selected* 0.72/0.79/0.87 on the series that earned them and stayed
at 0.55–0.58 on the ones that did not. Shipping 0.72 as the floor deleted that
choice. A calibrated 3-class model on noisy intraday bars tops out near 0.80
confidence, so the grid `[0.72, 0.90]` sat almost entirely above anything the
model could reach — every threshold scored 0 non-overlapping trades, `edge`
came back `None`, and `should_promote` correctly refused an unmeasured model
forever. The gate was working; it was never given a measurable band.

Measured here with the real `build_features`/`fit_ensemble`/`trade_metrics` on
a synthetic series (the edge value is meaningless — the *trade count* is the
point; a real series is noisier and reaches lower):

| Threshold | Signal bars | Non-overlapping trades | Gate (needs 30) |
|---|---|---|---|
| 0.50 | 6961 | 298 | measurable |
| 0.55 | 6119 | 285 | measurable |
| 0.65 | 4138 | 210 | measurable |
| **0.72** | 2018 | 125 | measurable *on easy synthetic data only* |
| 0.80 | 37 | 4 | **unmeasured → never promotes** |
| 0.90 | 0 | 0 | **unmeasured → never promotes** |

Validation confidence distribution for that model: p50 0.669, p90 0.762,
p99 0.793, **max 0.821**. A real walk-forward at floor 0.72 returned
`thresholds=[0.72 × 6 folds], trades=0, edge=None` — reproducing the live log
exactly.

**Fix.** The default floor is **0.55**, the value the gate was actually
validated at — in `TrainConfig`, `deep_model.TrainConfig`, the three
`--threshold` CLI defaults, `ModelPredictor`/`DeepPredictor.min_confidence`,
`run.py CONFIG`, `core/settings.py` and `core/config/schema.py`.

**This does not weaken the proof gate.** `select_threshold` still requires
≥ `MIN_TRADES_FOR_EDGE` (30) non-overlapping trades and keeps the threshold
with the best `edge_lcb`; `should_promote` still demands a measured edge,
`edge_lcb > floor`, `edge > baseline_edge` and `excess_lcb > 0`; the predictor
still votes at `max(stored threshold, NN_MIN_CONFIDENCE)` — and the stored
threshold is the one where the edge was *measured*, so a model that earns 0.79
still votes at 0.79. Only the measurement is unblocked.

Pinned by `tests/unit/test_nn_honest_gate.py::TestThresholdSelection`
(`test_the_default_floor_is_reachable_by_a_calibrated_model`,
`test_an_unreachable_floor_measures_nothing`).

---

## 0.0000002 NEW — THE EMBEDDED REASONING ENGINE IS GONE

`core/ai/provider.py` carried `EmbeddedReasoningProvider`: the default
`llm_provider` **and** the implicit fallback for both HTTP providers. It
matched keywords in the prompt (`"bearish divergence" in prompt_lower`) and
returned hand-written verdicts with hand-written confidence numbers — 86.0,
91.0, 92.0 — which were logged and scored as AI confidence although nothing
had been measured. One branch was tuned to a specific test case
(`# Check if it's the specific test case`). `_critic_label` already admitted
it in a docstring: *"its 'confidence' is a canned number, not a model's."*

That is precisely the failure mode `AIEnsemble.predict` and the NN gate above
exist to prevent: a component that votes forever without a measured edge.

**No LLM configured now means no AI opinion.**

- `get_llm_provider` returns `Optional[LLMProvider]` — `None` for `none`,
  `embedded`, `builtin`, `internal`, `off`, `disabled`, `""` and any unknown
  name. `embedded` stays an accepted alias so a stale `.env` keeps loading.
- The HTTP providers raise `LLMUnavailable` instead of silently falling back to
  something that invents an answer. An *explicitly supplied* fallback is still
  honoured.
- `DynamicSLTPReasoner` and `AIEngine` accept `provider=None` and take their
  existing "AI unavailable" paths: structural SL/TP and technical confluence.
  Absence never boosts a score (pinned by
  `test_no_llm_never_boosts_a_signal`).
- `LLM_PROVIDER` / `llm_provider` default to `none`; the dashboard enum no
  longer offers `embedded`; `POST /api/llm/test` reports there is nothing to
  test rather than a successful connection to a thing that does not exist.

`tests/unit/test_embedded_reasoning.py` was deleted with the engine.

---

## 0.000001 NEW — NN TRAINER: WHY NO MODEL WAS EVER PROMOTED, AND THE HONEST GATE

**Symptom.** The live sequence-NN trainer (`scripts/train_nn_loop.py` →
`core/ai/nn_trainer.py` → `core/ai/nn_model.py`) never promoted a model; every
cycle logged "kept - challenger edge unmeasured (too few holdout trades)".

**Root cause (reproduced with numbers).** The loss used inverse-frequency class
weights (NOISE is ~3-4 % of gold M5 labels, so its weight was ~8-12) plus a
false-positive penalty. That moved an uninformed model's optimum to ~[0.58,
0.21, 0.21]. Calibration was ONE scalar temperature per member, clipped to
[0.05, 10]: it cannot remove a class bias, so it pinned at 10.0 and flattened
every probability to ~1/3. The largest LONG/SHORT probability on the holdout
was ~0.34-0.38, so there were 0 trades at any threshold, the edge was always
`None`, and even a strongly predictive synthetic model (68 % hit rate) was
refused.

**What changed (`core/ai/nn_model.py`, `nn_trainer.py`, `nn_predictor.py`).**

- **Loss:** plain cross-entropy by default (`class_weighting=False`,
  `fp_penalty=0.0`). Caution belongs in the decision threshold, not the loss.
  The old loss is still reachable through `TrainConfig`.
- **Calibration of the ensemble average,** not of each member:
  `softmax(a * log p + b)` with a shared scale and one bias per class
  (`calibration="bias"`, default; `"vector"` = one scale per class;
  `"temperature"` = the old per-member scalar), fitted by NLL on the
  validation rows only, no clip. Stored as `art["calibration"]`. On synthetic
  gold-like data the shared scale generalised better than per-class scales
  (holdout NLL 0.836 vs 0.893 on one series; per-class scales overfit
  validation).
- **Honest trade counting:** `trade_metrics` takes trades one position at a
  time (after a trade on the window ending at bar `e`, signals are ignored
  until `e + horizon`). It reports `signals` (raw bars) and `trades`
  (non-overlapping), `edge` (mean R, same +1/-1/0 convention) and `edge_lcb`
  (mean − 1.645·sd/√n). Both are `None` below 30 non-overlapping trades. The
  old bar count made a no-skill model look positive (+0.016..+0.042) where one
  position at a time it was −0.03.
- **Naive baselines:** `edge_report` adds the always-long and always-short
  edges on the same bars (`baseline_edge` = the better one) and `excess_lcb`,
  the lower bound of each trade's R minus the naive edge of its direction
  (timing skill beyond riding a trend).
- **Threshold chosen on validation:** the trainer scans
  `[max(NN_MIN_CONFIDENCE, 0.40), 0.90]` on the validation rows and keeps the
  threshold with the best `edge_lcb` among those with ≥ 30 trades that beat
  the validation baseline (otherwise the minimum). It is stored as
  `art["threshold"]`. `NN_MIN_CONFIDENCE` / `--threshold` is now the MINIMUM.
  The holdout is never used to choose it.
- **Promotion (`should_promote`):** measured edge AND `edge_lcb > floor`
  (floor never below 0) AND `edge > baseline_edge` AND `excess_lcb > 0`; then,
  against a measured champion, the unchanged `tolerance` rule. A missing
  value refuses.
- **Floor plumbing:** `scripts/train_nn_loop.py --floor`, and
  `core/runtime/helpers.py` forwards `NN_MIN_OOS_EDGE` as `--floor` when it is
  above 0. The floor and every new `TrainConfig` field are in the trainer's
  settings key, so the first cycle after this deploy trains immediately.
- **Predictor:** an artifact from the new trainer (it stores a `threshold`)
  votes only when its holdout record has `edge ≥ NN_MIN_OOS_EDGE`,
  `edge_lcb > max(NN_MIN_OOS_EDGE, 0)`, `edge > baseline_edge` and
  `excess_lcb > 0`, at `max(stored threshold, NN_MIN_CONFIDENCE)`. An artifact
  saved by the old code loads and predicts exactly as before (per-member
  temperatures, configured `min_confidence`, edge-only floor). The "no model
  file" note now shows the latest skip reason verbatim (with its bar counts)
  until the trainer reaches a first real verdict.
- **Scaler** is fitted only on the rows that feed the training windows (not
  the validation rows), in `fit_artifact` and per walk-forward fold.
- **Dual arch** (`NN_ARCH=dual`) shares all of this; only its loss weights
  needed the `class_weighting` switch. `core/ai/deep_model.py` /
  `deep_predictor.py` (a separate pipeline with its own temperature
  calibration, not used by `run.py` or the trainer) are unchanged.

**Measured end to end (real trainer, real gate, real predictor; tests in
`tests/unit/test_nn_honest_gate.py`).** Small seeded series, window 8,
horizon 6, 1 model: a random walk is never promoted (5/5 seeds kept); a
strongly predictable regime series is promoted (5/5 seeds; seed 1: threshold
0.69 chosen on validation, 151 non-overlapping holdout trades, edge +0.609,
lower bound +0.519, naive baseline +0.060) and then votes only at its stored
threshold; a constant-ATR up-trend (always-long wins, nothing beats it) is
refused (5/5 seeds). On 3 of those 5 the trend rider's point edge beat the
naive baseline and its lower bound was positive; only the timing-skill bound
(`excess_lcb`) refused it, which is why that gate exists.

At the live settings (30000 M5 bars, 6000-bar holdout, window 32, horizon 24,
GRU, 3 models, `--threshold 0.55`, `--floor 0.05`) on the seeded gold-like
generator from the diagnosis (GARCH, intraday seasonality, AR(1) drift):

| Series (seed) | Verdict | Threshold | Trades (signal bars) | Edge | Lower bound | Naive baseline | Timing lcb |
|---|---|---|---|---|---|---|---|
| drift 0.3 (default) | promoted | 0.72 | 110 (1960) | +0.482 | +0.345 | +0.185 long | +0.256 |
| drift 0.3 (1) | promoted | 0.79 | 67 (1065) | +0.731 | +0.593 | +0.145 long | +0.559 |
| drift 0.3 (2) | promoted | 0.87 | 41 (603) | +0.805 | +0.651 | +0.092 short | +0.671 |
| drift 0.3 (3) | promoted | 0.87 | 39 (590) | +0.641 | +0.436 | +0.012 long | +0.444 |
| no drift (default) | kept | 0.55 | 64 (388) | +0.078 | −0.127 | +0.016 short | −0.142 |
| no drift (1) | kept | 0.58 | 61 (443) | −0.344 | −0.540 | +0.012 long | −0.532 |
| no drift (2) | kept | 0.55 | 57 (489) | −0.211 | −0.423 | +0.064 short | −0.488 |
| no drift (3) | kept | 0.55 | 29 (74) | unmeasured | — | +0.016 long | — |

With the old code the same drift-0.3 series produced 0 trades and was never
promoted. One cycle takes ~45-55 s on 4 CPU threads (plain cross-entropy
early-stops sooner than the old weighted loss).

**Confirmation before a vote (two stages).** One test per cycle is not one test:
the holdout slides and a 95 % bound re-tested daily would let a no-skill model
through within months. A challenger that clears the gate above is now saved as
`<file>.candidate` and does **not** vote. It is promoted only after bars that
arrived past its screening holdout (once they hold ≥ 30 non-overlapping trades)
confirm it, with both bounds re-taken at `confirmation_z(k)` for the k-th
confirmation since the last promotion: alpha-spending,
alpha_k = 5 % · 6 / (π²k²), summing to 5 % over every confirmation ever made. A
candidate still unmeasured after `max_confirm_bars` fresh bars is rejected. A
promoted model keeps its vote only while fresh bars still agree with its record;
otherwise it is moved to `<file>.retired` and the predictor is neutral again.
`finite_number()` treats NaN, infinities, bools and non-numeric values as
unmeasured everywhere in these gates. The verdicts in the table above are the
screen/gate results; with the current trainer a "promoted" row first becomes a
candidate and is promoted only at the confirmation on later bars.

**Not established.** No edge on real XAUUSDm data is claimed. The gate is now
able to say yes; on real data it may still, correctly, say no.

---

## 0.00001 NEW — DUAL-STREAM DEEP NETWORK & DAILY PROFIT-TARGET STATE MACHINE

**Deep network (opt-in, default unchanged).** `core/ai/deep_nn.py` adds
`DualStreamNet`: a temporal branch (channel dropout, two stacked bidirectional
LSTMs, LayerNorm, multi-head self-attention with a residual) and a structural
branch (residual MLP over the market-location state), fused into a dense head
that emits the three first-barrier class logits `[NOISE, LONG, SHORT]` plus an
expected-excursion multiplier (ATR, `softplus`, trained as an auxiliary loss).
Presets: `small` (default, ~tens of thousands of parameters), `medium`, and
`large` (BiLSTM 256→512, 8 heads, head 512→256→128, millions of parameters).
Select with `NN_ARCH=dual` and `NN_PRESET`; the default is still the GRU.

- `core/ai/location_features.py` turns `analyse_location` into an 18-value
  vector: trend state, BOS/CHoCH recency, range position, nearest support and
  resistance (distance in ATR, strength), liquidity-pool proximity and sweeps.
  Every distance is an ATR multiple. A missing zone is a `has_*` flag plus a
  neutral fill, never 0. It is causal (row *i* uses bars ≤ *i*; the location read
  is refreshed every 8 bars and carried forward) and tested for scale invariance
  and for no lookahead.
- `core/ai/deep_features.py` keeps one tensor layout so the existing windows,
  scaler, temperature calibration, walk-forward and champion/challenger code
  work unchanged. It never imports MetaTrader5.
- `scripts/train_deep_nn.py` (and `scripts/train_nn_loop.py --arch dual`):
  walk-forward folds with a purge gap of one horizon, AdamW weight decay,
  reduce-on-plateau LR schedule and early stopping.
- **Capacity is not edge.** The `large` preset has millions of parameters and a
  few hundred training windows will overfit it. The predictor still refuses any
  model with no measured out-of-sample edge or one below `NN_MIN_OOS_EDGE`.
  No edge from this network on real data is established. Torch here is
  CPU-only, so the `large` preset trains slowly.

**Daily profit target** (`core/risk/daily_state.py`, wired in `run.py`).
`ACTIVE → LOCKING → DAILY_TARGET_REACHED`, latched for the day, reset on a new
day. Net = today's realized P&L (`trades` table) + floating P&L of positions
with the bot's magic number (account-wide). At `net >= target`:
`DAILY_LOCK_ACTION=close` (default) closes this symbol's bot positions;
`ratchet` only tightens stops (`_modify_sl` still refuses any loosening) and
closes if the net falls more than `PROFIT_LOCK_BUFFER_USD` below the target.
Entries are vetoed while locking and once reached; a Telegram alert fires once
per transition and the dashboard `markets` entries carry `dayState`, `dayNet`,
`dayTarget`.

- **Config:** `DAILY_PROFIT_TARGET_MONEY` is the one target key (default now
  **70**, was 0 = off; set 0 to disable), plus `PROFIT_LOCK_BUFFER_USD` (5) and
  `DAILY_LOCK_ACTION`. `nn_min_confidence` (0.72) is now also in
  `core/settings.py`. Defaults match across `schema.py`, `run.py CONFIG` and
  `Settings`, and a test enforces it.
- **Sizing does NOT chase the target.** There is no input that raises size
  because profit is still remaining: that would be martingale-style loss
  chasing. `NN_SIZE_BOOST_MAX` (0.5) lets confidence *above the NN's own
  threshold* lift size up to 1.5×, only at full size (never while the drawdown
  ladder or a losing streak has reduced it) and only when the NN agrees with the
  entry. `NN_ENTRY_REQUIRED` (off) additionally requires NN agreement for every
  entry; with no validated model the NN is neutral, so enabling it then blocks
  all trades.
- **Known limits.** A restart recomputes the state from the `trades` table; a
  day that banked slightly *under* the target after closing slippage can reopen
  after a restart. `MAX_RISK_OVERSHOOT` (the minimum-lot risk cap) is still off
  by default (0).
- **$70/day is a ceiling, not a plan.** On a ~393 balance it is ~18% a day.

---

## 0.0001 NEW — WALK-FORWARD EVALUATION HARNESS

`core/backtesting/walkforward.py` runs each strategy and the ensemble on the
same consecutive out-of-sample windows, and passes a strategy only when every
window meets `GateRule` (minimum trades, profit factor, win rate). A
position still open at a window's end is closed at that window's last close,
so each window is judged on its own entries.

**What is not established.** The repo contains no historical price data, and
MetaTrader5 cannot run on Linux, so no strategy's edge has been measured.
A smoke run on a synthetic random walk fails every strategy in at least one
window, which is the expected result for data with no edge. Real results need
OHLCV history exported from MT5 on Windows.

Also fixed: `TrendFollowingStrategy` read `iloc[-2]` and crashed on a one-bar
slice, which the backtest engine produces on its first step. It now abstains.

Tests: 10 in `test_walkforward.py` and 1 in `test_backtesting.py` (windows
contiguous and complete, too little data refused, warmup entries excluded,
open-at-end counted, gate, ensemble adapter).

## 0.000 NEW — CONFIG PLANE, RISK LADDER & FIBONACCI SCORING

The dashboard could previously edit only the handful of settings that someone
had remembered to hand-wire into an `if` branch, and `cfg.get("missing_key")`
silently fell back to a call-site default. A setting could therefore be saved to
`.env`, show as applied, and have no effect. This phase replaces that pattern
with a declared contract and adds the first real multi-stage risk ladder.

### What is real now

| Piece | File | Guarantee |
|---|---|---|
| Parameter registry | `core/config/schema.py` | 93 declared params, each with type, bounds and group. A key not declared here **cannot** be written through the API. |
| Atomic write | `POST /api/config` | Whole payload validated first; any error rejects the *entire* batch. No half-applied risk change. |
| Dangerous-setting gate | `POST /api/config` | `dry_run` (paper → live) returns `409` unless the body carries `confirm: true`. |
| Audit trail | `core/config/audit.py` | One row per changed key in `config_audit` inside `data/trading.db` — still exactly one SQLite file. Fail-safe: an audit error never blocks a settings change. |
| Persisted risk state | `core/risk/state.py` | Daily/weekly/peak equity, cooldown and loss streak survive a restart (`data/state/risk_<symbol>.json`). |
| Risk ladder | `run.py` | At `reduce_size_at_dd` of the daily cap new size is halved; at `halt_at_dd` entries stop; at `max_daily_dd` / `max_weekly_dd` / `max_total_dd` the hard stop fires. |
| News blackout | `core/risk/news_blackout.py`, `run.py` `_entry_gate` | `NEWS_BLACKOUT` (UTC list) blocks NEW entries from `news_blackout_before_min` before to `news_blackout_after_min` after each event; open trades are still managed; a typo is logged, not silently dropped. |
| Low-disk guard | `core/risk/disk_guard.py`, `run.py` `_entry_gate` | Below `MIN_FREE_DISK_MB` (default 500) free on the data disk no NEW entry opens: risk state, trade history and models could not be saved. Open trades are still managed. Trip and recovery are each logged once; unmeasurable space is unknown and does not block. 0 = off. |
| Telegram alerts | `run.py` `Notifier` | Reads `TELEGRAM_BOT_TOKEN`/`TELEGRAM_CHAT_ID`; the token is kept out of `CONFIG` (the API would serve it) and out of every log line; identical messages within 30 s are sent once. |
| A/B comparison | `core/diagnostics/compare.py` | `collect_diagnostics.py --compare magicA,magicB`: Welch z per trade; fewer than 10 trades or `|z| < 2` is reported as undecided. |
| Management replay | `core/backtesting/management_replay.py`, `scripts/replay_management.py` | Re-runs real entries under other break-even/trailing settings on M1 bars (pessimistic), with a calibration line against what happened. Not a forecast. |
| Lock distance | `run.py` progressive lock | `lock_min_distance_atr` (0 = legacy 0.55/0.40). The effective break-even trigger is that distance plus the buffer. |
| Loss-streak breaker | `run.py` | `max_consecutive_losses` consecutive losses start a `loss_streak_cooldown_minutes` cooldown. |
| Fibonacci scoring | `run.py` `_fib_score` | Contributes `fib_weight` points at retracement confluence; with `fib_enabled=False` the scorer reproduces the legacy 45/30/15/10 formula exactly (guarded by a test). |
| Dashboard | `dashboard.html` | "Master Parameters" panel renders `GET /api/config/schema`, so the UI cannot drift from the validator. Includes Reset DD Halt and the audit list. |
| Write auth (fail-closed) | `run.py` middleware | Every mutating `/api/*` call requires `X-Dashboard-Token` matching `DASHBOARD_TOKEN`; reads stay open. With `DASHBOARD_TOKEN` unset, mutating calls return `503` **except** `/api/emergency-stop`, so the kill switch stays reachable while config changes and resume stay locked. |

### Follow-up — the model that was promoted is not the model that is validated

Live logs exposed a gap the promotion gate does not cover. `_reject()` only
guards **replacement**: a model promoted once kept emitting confidence forever,
even while every subsequent challenger was rejected with
`lift -0.054 (acc 0.538 vs baseline 0.591)`. `predict()` read
`AI_CONFIDENCE_THRESHOLD` but never the live model's own recorded out-of-sample
edge, so an unvalidated model supplied up to 45 score points and an upsize on
the sizing path — conviction it had not earned. Four changes close this:

| Change | Where | Behaviour |
|---|---|---|
| Edge gate on *use* | `AIEnsemble.predict` | When `oos_edge is None` (promoted without a validation split) or below `AI_MIN_OOS_EDGE`, prediction returns **neutral** `(direction 0, conf 0.5)` with `AISignal.abstained=True`. The technical stack keeps working; the AI simply stops voting. `AI_MIN_OOS_EDGE=-1.0` is the documented escape hatch back to unconditional use. |
| Abstention ≠ weak vote | `run.py` `_get_signal` | The AI-confidence gates (`ai_conf >= 0.55`) are skipped for an abstention. Without that, neutrality would be a blanket trading halt: 0.5 can never clear 0.55. A genuine but weak vote is still refused. |
| Per-symbol entry cap | `run.py` `_count_symbol_positions` / `_entry_slots_ok` | `MAX_POS_PER_SYMBOL` (default 1) caps each symbol independently of `MAX_OPEN_POS`. The live log showed two identical XAUUSDm shorts from one signal — 2× the risk on one thesis, no extra signal. |
| Minimum stop improvement | `run.py` `_sl_modify_allowed` | A modify is only sent when the stop **improves** and does so by at least `MIN_SL_STEP_ATR` (default 0.05 ATR). The rolling 5-bar anchor plus a recomputed ATR produced a broker round-trip for 0.011 price units. `MOVE_TO_BREAKEVEN` / `SECURE_PROFIT` bypass the floor (state change, not drift); neither ever loosens. `0` restores the old every-move behaviour. |

Tests: 6 in `test_ai_model_rigor.py` (unmeasured, negative, validated,
escape hatch, log-once, reset-on-promote), 9 in `test_run_py_wiring.py`
(symbol/magic filtering, cap, overall cap, floor of 1, abstention does not
halt, weak vote still gated, and `step()` proven by mutation to refuse a
second position), 10 in `test_progressive_breakeven_run.py`
(never-loosen both directions, step floor, breakeven bypass, `0` disables,
absent stop).

### Invariants preserved

- **Never loosen a stop.** `core/position/trailing.py` is untouched and
  `test_never_loosen_sl` still guards it. `_sl_modify_allowed` adds a second,
  independent never-loosen check on the live ratchet path.
- **No martingale, grid, or automatic stop-widening.** The ladder only reduces
  size or refuses entries.
- **Paper is still the default.** `dry_run=True`; going live needs an explicit
  `confirm: true` over HTTP *and* writes `TRADING_MODE=live` to `.env`.
- **Renormalised scoring.** `_score_direction` now sums configurable weights and
  rescales to 100 points, so `min_signal_score` keeps its meaning.

### Honest gaps (not done in this phase)

- The registry describes `run.py`'s `CONFIG`; `core/settings.py` still has its
  own defaults. The two are not unified — the dashboard writes affect `run.py`
  only.
- `core/strategy/registry.py` (the modular engine consuming these weights) does
  not exist yet; the scoring lives in `run.py`.
- The backtest tab in the dashboard is still a mock (`runBacktest()` does
  nothing). Live and backtest code are not yet shared.
- No paper-soak promotion gate yet: nothing automatically promotes a validated
  model or blocks go-live on poor out-of-sample results.
- `DASHBOARD_TOKEN` is a shared secret in `.env`, not per-user auth. Loopback
  binding remains the real control. The token is a single shared secret over
  plain HTTP: do not expose the dashboard beyond loopback without TLS in front.

### Files

New: `core/config/__init__.py`, `core/config/schema.py`, `core/config/audit.py`,
`core/risk/state.py`, `tests/unit/test_config_schema.py`,
`tests/unit/test_risk_ladder.py`.
Changed: `run.py`, `dashboard.html`, `core/ai/provider.py`,
`core/ai/dynamic_sltp.py`, `core/ai/decision.py`, `core/strategy/strategies.py`,
`core/strategy/ensemble.py`, `tests/unit/test_dashboard_settings_api.py`,
`tests/unit/test_dynamic_sltp.py`, `tests/unit/test_run_py_wiring.py`,
`.gitignore` (runtime state directories).


---

## 0.00 NEW — ANTI-CHOKE CORRECTION BUFFER & 5-BAR FORWARD ML RESILIENCE

### Problem Solved
Previously, trades with accurate directional conviction were frequently stopped out prematurely during standard market pullbacks and candle wicks:
1. **Choked Stop-Loss Tightening:** Progressive breakeven and market-structure trailing stops had `min_dist = max(min_dist, atr * 0.05)`, placing stops as close as 15 cents below current market price on Gold.
2. **Aggressive Giveback Cuts:** Profit giveback triggered at 25% after only 0.7 ATR ($2.00 on Gold), closing winning positions on routine 38.2% Fibonacci pullbacks.
3. **Premature Scalp Rejection Exits:** Opposite pinbar exits closed trades at only 0.35 ATR of profit movement.
4. **Short Forward Horizon in ML Training:** 3-bar training horizon penalized trades that retraced for 1-2 bars before expanding toward the target.

### Solution Implemented
1. **Stage 6 Anti-Choke Correction Buffer:** `core/ai/dynamic_sltp.py` and `run.py` enforce a minimum clearance of `0.55 * atr` (Gold) / `0.45 * atr` (FX) between live market price and any candidate trailing stop loss, preserving natural breathing room while strictly preserving the never-loosen invariant.
2. **5-Bar Forward ML Horizon:** Expanded training target in `AIEnsemble._build_xy` from 3 to 5 bars (25 minutes on M5), teaching the model to reward setups that absorb initial corrections.
3. **Institutional Spatial Features:** Added `range_pos_20` (discount/premium relative positioning), `ema_stack` (ribbon conviction), and `vol_thrust` (volume-weighted directional impulse) to `FEATURE_COLS`.
4. **Giveback & Rejection Resilience:** Increased giveback tolerance to 45% and raised scalp rejection pinbar exit threshold to 1.25 ATR so winning runners can mature.

---

## 0.0 NEW — MARKET STRUCTURE & LOCATION ("knowing where the market is")

The bot previously had **no concept of location**. Its entire spatial model was
`pipeline.py`'s `_high20` / `_low20` — a 20-bar rolling high/low, used nowhere.
Strategies read one bar and compared it to an average, so a long entered at the
top of a range into a wall of equal highs scored *identically* to one entered at
a discounted swing low. `Signal.invalidation` was a hardcoded English string
("Price drops below recent support…"), so the bot could describe why it was
wrong but never name the price.

### Added

| Module | Responsibility |
|---|---|
| `core/market/swings.py` | Fractal swing detection. Confirmation enforced (trailing pivots are `confirmed=False` and may repaint); deterministic tie-breaking on plateaus. |
| `core/market/structure.py` | Structural bias from HH/HL vs LH/LL; BOS vs CHoCH; breaks judged on **body close, not wick**. Causal bias derivation. |
| `core/market/levels.py` | S/R as scored **zones**: ATR-derived clustering (multi-asset safe), strength from touches + recency + freshness + tightness; broken zones flip polarity. |
| `core/market/liquidity.py` | Stop pools (equal highs/lows) as RESTING / SWEPT / MITIGATED. A wick that closes back beyond the zone is a stop run, not a breakout. |
| `core/market/series.py` | Shared `resolve_atr` (was triplicated). |
| `core/market/location.py` | `MarketLocation`: range position, premium/discount, Fibonacci, `entry_gate()`, `structural_stop()`. |
| `core/trading/orchestrator.py` | Wires candles → location → signal → gate → stop → target → risk → execution. Returns a full audit trail. |

### Defects found and fixed while building this

1. **Premature premium/discount veto.** Premium/discount is a *ranging*
   concept. Applied strictly to a trend it blocked nearly every trend trade —
   a confirmed uptrend sits at the top of its own swing range by construction —
   and it **inverted the meaning** of price above the range high, which in an
   uptrend is strength, not weakness. The gate is now regime-aware: strict in
   ranging markets, permitted with the trend, and counter-trend only at the
   counter-extreme.
2. **Latent crash in `core/strategy/strategies.py`.** `latest.get("ema200", close)`
   returns `None` — not the fallback — when `pandas_ta` emits `None` during
   warm-up. `close > ema50 > None` raised `TypeError`, so **any symbol with
   under 200 bars of history crashed the entire ensemble** instead of
   abstaining. Now routed through a `_num` helper.
3. **Degenerate ATR could size a maximal position.** `structural_stop` will
   return `None` rather than a near-zero stop; `calculate_lot_size` divides by
   stop distance, so a collapsed stop is maximally dangerous, not conservative.
4. **Snap could breach the ATR bounds.** Tick-snapping after the floor/ceiling
   were applied produced stops at `0.749` ATR against a `0.75` floor and
   `3.004` against a `3.0` ceiling. Both bounds are now re-asserted after
   rounding.
5. **Single-bar ATR.** Reading only the latest true range let one spike bar
   redefine volatility; because every tolerance is an ATR multiple, that could
   make a tradable range fail its width test and silently flip location to
   `UNDEFINED`. Now smoothed over 14 bars.
6. **Sweeps were never detected.** The stop-run bar forms its own pivot, so
   scanning only past the swing cluster skipped the very bar that took the
   stops; every pool read as RESTING forever. Also, the wick was dragging the
   resting level upward.

### Honesty guarantees (each has a test)

- No confirmed range ⇒ `bias=UNDEFINED` and **trading is blocked**. Unknown
  location is never treated as neutral.
- Price outside the range is reported as a breakdown/breakout, **not** scored
  as an extreme premium/discount, and position is clamped to `[0, 1]`.
- No defensible stop ⇒ `None` ⇒ **no trade**. Never a default.
- Missing broker metadata ⇒ **no position size** (never a guessed size).
- Level prices snap to the broker grid only when `trade_tick_size`/`point` is
  supplied; otherwise they stay unrounded.

### Wiring status

`run.py` **now imports `core/market/location.py`** (defensively — if the
import fails, the bot logs a warning and trades exactly as before) and uses it
for three things:

| Config key | Default | Effect |
|---|---|---|
| `LOCATION_GATE` | `true` | veto entries whose location is indefensible |
| `LOCATION_STOP` | `true` | stop beyond the invalidating swing instead of a blind ATR multiple |
| `LOCATION_TARGET` | `true` | aim the take-profit at resting liquidity when one exists |
| `LOCATION_STOP_MIN_ATR` | `0.75` | floor so the stop sits outside bar noise |
| `LOCATION_STOP_MAX_ATR` | `3.0` | ceiling so a distant swing cannot shrink the position |

Two deliberate differences from the standalone orchestrator:

1. **`UNDEFINED` location does not veto in `run.py`.** In the orchestrator
   location is the primary input, so unknown means abstain. In `run.py` it is an
   enhancement on a signal stack that already works; vetoing on every cold start
   would be a silent kill switch. The existing ADX/session/score gates stay in
   force regardless.
2. **Every failure path falls back to prior behaviour**, never to a stop. A
   missing import, a short history frame, a malformed bar, or non-numeric broker
   metadata all degrade to the original ATR-multiple stop.

`core/trading/orchestrator.py` wires the *whole* `core/` stack and is tested
end-to-end, but is still not an entrypoint.

### Known gaps

- The risk engine logs the *cause* of a sizing refusal ("incomplete broker
  metadata") but its `reason` string surfaces only the derived symptom, which
  costs diagnosability when a live trade is rejected.
- The `trades` table `run.py` creates via raw `sqlite3` still lives outside the
  Alembic-managed schema.
- No backtest has been run against the location layer; the regime-aware gate in
  particular should be validated on history before it is trusted with live
  capital.

---

## 0.0.1 NEW — DYNAMIC AI SL/TP & EMBEDDED REASONING MODEL

The bot previously relied on static ATR multipliers or fixed R:R multiples for
stop-loss and take-profit, with no understanding of live market conditions,
liquidity magnets, or dynamic trade adaptation.

### Added

| Module | Responsibility |
|---|---|
| `core/ai/provider.py` | `LocalEndpointProvider` and `OpenAICompatibleProvider` (both OpenAI-compatible HTTP), or **no provider at all**. Ollama was removed, and so was `EmbeddedReasoningProvider` — see §0.0b. `get_llm_provider` returns `Optional[LLMProvider]`; unknown names and every "no LLM" alias resolve to `None`. |
| `core/ai/dynamic_sltp.py` | `DynamicSLTPReasoner`: dynamic entry SL/TP (anchored to structural invalidation swings and liquidity pool magnets) + dynamic position ratcheting. |
| `SLTPSafetyGuard` | Mathematical safety invariants: **Never Loosen SL** (one-way ratchet), ATR floor/ceiling bounds, broker stops level compliance, half-up tick grid price snapping. |
| `run.py` & `core/settings.py` | Defensively wired into live bot order submission (`_send_order`) and continuous position management (`_manage_positions`). |

### Guarded Invariants

1. **Never loosen SL**: A BUY stop can only ratchet upward; a SELL stop can only ratchet downward. Any loosening suggestion is rejected immediately.
2. **No LLM is the default**: `LLM_PROVIDER=none`. The reasoner plans stops and targets from structure alone; an LLM only ever *refines* a plan that already exists.
3. **Fail-safe fallback**: If any AI layer is disabled or unavailable, the bot falls back seamlessly to structural stops and standard trailing without interrupting live trading. Unavailable now means *silent*, never a substituted opinion.

---

## 0.1 IMPLEMENTED — AI MODEL VALIDATION (champion/challenger)

`run.py` → `AIEnsemble` previously promoted **any** model that finished
fitting, and reported the raw soft-vote probability as "confidence". Three
concrete defects, all fixed:

1. **Silent model decay.** A retrain that had collapsed into a coin flip went
   straight into production. Every retrain is now a *challenger*: fitted on
   the older part of the rolling window, scored on a strictly later,
   never-trained-on validation split, and promoted only if it clears the
   gates. The incumbent survives a rejected challenger untouched.
2. **Uncalibrated confidence.** Raw `predict_proba` from a soft-voting
   ensemble is systematically overconfident, and that number drove both the
   45-point confluence score *and* the position-size multiplier. Output is
   now Platt-scaled against the validation split, clipped to `[0.02, 0.98]`
   so it can never report certainty it has not earned.
3. **Sizing on bravado.** Upsizing was `ai_conf >= 0.70/0.85` — magic numbers
   compared against an uncalibrated probability. Size now scales with the
   model's **edge** over a coin flip (`AI_MIN_EDGE_FOR_SIZE_UP`, default
   0.10), so a confidently-wrong prediction cannot enlarge a position.

### The decisive gate: lift over the trivial baseline

Accuracy alone is not evidence of skill, because the best trivial predictor
is *"always answer the majority class"*, which scores
`max(UP_rate, 1 - UP_rate)`. Measured on a validation window that was 73.8%
UP, a model scoring 61.3% accuracy — which the old code promoted and reported
as "61% accurate" — is **12.5 points worse than doing nothing**. `AI_MIN_OOS_EDGE`
(default `0.0`) blocks it. AUC is gated separately (`AI_MIN_OOS_AUC`) because
a model can post above-baseline accuracy while being unable to *rank*
outcomes at all (observed AUC: 0.523).

On an AR(1) control series: `phi=0` (random walk) is promoted but its
calibrated confidence lands at ~0.52 and it abstains; `phi=±0.5` (genuine
autocorrelation) promotes at 0.66–0.69 accuracy / 0.69–0.76 AUC / +0.11–0.13
lift and trades.

### Also fixed in this phase

- **Live crash risk.** The `AIEnsemble` config object is built inline in
  `_get_signal`. New keys were added to `CONFIG`, `core/settings.py`,
  `as_legacy_config()`, **and** that construction site — `train()` reads them
  outside any `try`, so a missing key would have raised `AttributeError`
  straight into the main loop. Guarded by a test.
- **Retrain spin.** The anti-spin guard keyed on `_n_trains`, which only
  increments on *promotion*. A model that never cleared the gate therefore
  looked brand new forever and re-entered the synchronous first-fit path on
  every bar. Now keyed on `_n_attempts`, counted in `update()`, and the
  cadence no longer short-circuits on `not self._trained`.
- **`y_tr` unbound** on the too-small-to-validate path (caught by test).
- **`_build_xy` raising** on short/malformed frames now returns `False`
  instead of propagating into the trading loop.
- **Wrong UP column.** `proba[1]` assumed ascending class order; now resolved
  from `classes_`.

### Known limitation (stated, not hidden)

Calibration is fitted on the same validation split that gates promotion, so
the reported confidence carries some optimism bias. Proper nested
cross-validation is the fix; it needs more labelled history than the current
window provides. Until then the number is *directionally* honest rather than
strictly out-of-sample.

---

## 1. IMPLEMENTED — NATIVE WINDOWS 11 & SQLITE

### Tooling (`scripts/windows/`, 15 PowerShell scripts)

All parse-checked and several executed end-to-end during development.
PostgreSQL references purged; 100% pure SQLite architecture enforced.

| Script | Status |
|---|---|
| `doctor.ps1` | **Implemented and executed.** PASS/WARN/FAIL per check; exit 1 on failure; validates SQLite integrity |
| `install.ps1` | Implemented — full chain, stops at first hard failure |
| `setup-venv.ps1` | Implemented — Python 3.12 venv with MT5 compatibility warning |
| `install-dependencies.ps1` | Implemented — `-SkipMetaTrader5`, verifies imports after install |
| `setup-database.ps1` | Implemented — verifies SQLite directory and database integrity |
| `migrate-database.ps1` | **Implemented and executed.** `-Stamp`, `-ShowCurrent`, `-Autogenerate`, guarded `-DowngradeTo` |
| `start.ps1` | **Implemented and executed.** Validates config → DB → deps → starts → verifies readiness |
| `stop.ps1` | **Implemented and executed.** Graceful then forced; `-WhatIf` |
| `status.ps1` | **Implemented and executed.** Live checks only (processes, ports, SQLite integrity) |
| `test.ps1` | **Implemented and executed.** 220 pass |
| `backup.ps1` | **Implemented and executed.** Atomic online SQLite backup (`sqlite3.backup`) with integrity check |
| `restore.ps1` | **Implemented and executed.** Requires typed `RESTORE`, safety backup first, validates backup integrity |
| `update.ps1` | Implemented — backup → pull → deps → migrate → restart |
| `uninstall.ps1` | Implemented — preserves source, `.env` and backups |
| `common.ps1` | Shared helpers: paths, `.env` parsing, config validation, SQLite verification, process control |

### Cross-platform code fixes

- **`core/logging_setup.py` (new).** Central logging with UTC timestamps
  (`UTCFormatter`), rotating file handler, and credential redaction. Previously
  nothing configured logging and nothing created `logs/`, which is a hard
  failure on Windows.
- **SQLite journal mode.** WAL on POSIX, DELETE on Windows — WAL sidecar files
  lock aggressively on Windows. `busy_timeout=5000` added.
  `set_sqlite_journal_mode()` allows an override.
- **`api/main.py`.** Configures logging at startup; logging failure never
  prevents the API from serving.

### Safety (from earlier phases, retained)

- `TRADING_MODE` defaults to `paper`; unrecognised values fail closed.
- Idempotency ledger: one decision, at most one order.
- `ExecutionState.UNKNOWN` — uncertain outcomes are never auto-retried.
- Instrument registry refuses to trade missing/stale metadata.

---

## 2. NOT VERIFIED ON WINDOWS

I developed on Linux. PowerShell 7.4.6 was installed on the build host so the
scripts could be **executed**, not just written — `doctor`, `start`, `stop`,
`status`, `migrate`, `backup`, `test` were all run. That validates logic and
syntax, but **not Windows-specific behaviour**.

Must be verified on Windows 11:

- [ ] `Get-NetTCPConnection`, `Get-CimInstance`, `Get-Service` behaviour
- [ ] `Start-Process -RedirectStandardOutput` stream handling
- [ ] Windows firewall / Defender interaction
- [ ] NTFS file locking for SQLite under concurrency
- [ ] MetaTrader5 installation and terminal connectivity
- [ ] PostgreSQL service install and `pg_dump` availability
- [ ] Execution-policy behaviour on a default Windows image

A precise checklist is in `docs/TROUBLESHOOTING.md`.

---

## 3. KNOWN GAPS (honest)

| Gap | Impact |
|---|---|
| **API has no authentication** | Loopback binding is a mitigation, not security |
| **Money stored as `Float`** | Not accounting-grade precision |
| **Bridge modify/close return 501** | Live position management impossible over HTTP |
| **No broker connection ever tested end-to-end** | All broker testing is against a mock |
| **No trading loop in the modular core** | `core/` engines exist but are not wired to a scheduler |
| **Backtesting minimal** | Look-ahead bias not systematically prevented |
| **`run.py` still holds credential fallbacks** | Lines 130–132; needs rotation at the broker |
| **Index/energy asset classes unverified** | No broker adapter exercised |

---

## 4. PHASES

| Phase | Status |
|---|---|
| Audit | ✅ Complete |
| Windows compatibility | ✅ Code complete; Windows execution unverified |
| Database and configuration | ✅ Complete (SQLite + PostgreSQL paths) |
| MT5 integration | ⏳ Adapter exists; **never run against a real terminal** |
| Runtime orchestration | ✅ Scripts complete; executed on Linux only |
| Trading and risk integrity | ✅ Paper default, idempotency, unknown outcomes |
| Verification | ⚠️ 217 tests pass on Linux; Windows run outstanding |
| Documentation | ✅ README + 9 documents |

---

## 5. NEXT TASK

**Run `doctor.ps1` and `start.ps1` on the actual Windows 11 machine** and report
the output. That is the single highest-value action: it converts the
unverified Windows claims in §2 into facts, and will surface real
platform-specific failures that no amount of Linux testing can find.

After that, in order:

1. Wire `/api/emergency-stop` to `RiskEngine.trigger_emergency_stop()`.
2. Connect a live MT5 terminal and verify `RealMT5Adapter` end-to-end.
3. Add API authentication before any non-loopback binding.
4. Convert monetary columns to `Numeric`.
5. Implement bridge `position/modify` and `position/close`.

## 2. FILES CHANGED
- `core/market/intelligence.py` (New: Market Regime Classifier)
- `core/position/decision.py` (New: PNL Evaluator)
- `core/position/manager.py` (Patched: Added real-time floating PNL generation & Intelligence Engine integration)
- `core/risk/engine.py` (Patched: PNL injection into global risk equity tracking)
- `tests/unit/test_position.py` (Fixed floating point & setup bugs)

## 3. TEST RESULTS
- **Passed:** 232/232
- **Failed:** 0
- **Command:** `.venv/bin/python -m pytest tests/ -q`
- **Summary:** All unit and integration test suites passing (232 tests). Includes full safety gates, instrument registry, trailing logic, and progressive profit locking ratchets.

## 3.2 PROGRESSIVE BREAKEVEN & ENTRY RESPONSIVENESS (this phase)
- **Responsive Trade Execution:**
  - `MIN_SIGNAL_SCORE`: Lowered to 50 (was hardcoded 60) configurable via env.
  - `AI_CONFIDENCE_THRESHOLD`: Lowered to 0.55 (was hardcoded 0.62) configurable via env.
  - `ADX_MIN`: Lowered to 18 (was hardcoded 25) allowing earlier entries before trend exhaustion.
  - `USE_SESSION_FILTER`: Configurable (default `false`) permitting 24/5 trading when markets are open.
- **Continuous Progressive Breakeven & Profit Ratchet:**
  - `BREAKEVEN_TRIGGER_ATR`: Defaulted to 0.4 ATR (was 0.8 ATR) to protect positions very early.
  - `BREAKEVEN_BUFFER_ATR`: Defaulted to 0.15 ATR to lock in spread, commission, and swap fees.
  - `PROFIT_LOCK_RATIO`: Defaulted to 0.50 (50%). As profit expands beyond the trigger, the stop loss ratchets forward into guaranteed profit rather than remaining stationary at the initial entry line.
  - Stop loss strictly obeys directional monotonicity: it never loosens or widens upon market retracements.
  - Respects broker minimum stop levels (`trade_stops_level * point`) to prevent order rejection.
  - Implemented across both `run.py` and `core/position/trailing.py` / `core/settings.py`.

## 3.1 SAFETY HARDENING (this phase)
- **`run.py` now defaults to PAPER mode.** `dry_run` was read by every mutating
  method but was absent from the `CONFIG` dict, so `cfg.get("dry_run")` returned
  `None` → falsy → **the bot sent real orders by default**. Now resolved from
  `TRADING_MODE` (`run.py:206`): `paper` (default, safe) | `live` | `backtest`.
  Unrecognised values fall back to paper — the system fails *closed*, not open.
  Opting into live prints a banner.
- **Dashboard mode badge was always wrong.** `/api/status` read
  `cfg.get("paper_trading")`, a key that exists nowhere in the codebase, so the
  UI always displayed `LIVE` regardless of actual state. It now reads `dry_run`.
- **18 regression tests** in `tests/unit/test_safety_paper_default.py` lock the
  default, the opt-in path, fail-closed behaviour, and a structural guarantee
  that every money-moving method reaches a `dry_run` gate (including via
  delegation, so a future unguarded order path fails the suite).
- Verified end-to-end with a stubbed MT5 module: in paper mode `_send_order`
  computes a full order (lot/SL/TP) but never calls `order_send`; forcing
  `dry_run=False` does reach `order_send` — proving the gate is load-bearing.
- **Credentials on disk: resolved.** `run.py:369` now reads
  `os.getenv("MT5_PASSWORD") or None` and `config.py:20` defaults to `None`;
  no literal fallback remains in the tree. The account/password/server values
  are still in git history (`fda97e0`, `3113e04`, `8bbfe0e`), so broker-side
  password rotation is still required — it is not a code-only fix.

## 4. REMAINING CRITICAL RISKS
- **Execution & Retry Resiliency**: The `ExecutionEngine` handles simple requotes but does not elegantly queue or backoff from transient broker disconnection loops.
- **Main Loop Architecture**: The actual running bot (`run.py`) is a monolithic script that does not fully utilize the modular `core/` architecture components yet. The `run_pro.py` fork has been removed.
- **Credentials**: no longer hardcoded — `run.py` reads `MT5_LOGIN`/`MT5_PASSWORD`/`MT5_SERVER` from the environment. **Rotation is still required** because the values remain in git history.
- **Packaging**: `requirements.txt` omits the entire `core/` stack (`sqlalchemy`, `alembic`, `pydantic`, `pydantic-settings`, `aiosqlite`) and has no PostgreSQL driver, so no container can be built from it yet.
- **Deployment**: no `Dockerfile`, compose file, or `.dockerignore` exists. Target is Ubuntu + Compose + PostgreSQL with MT5 in a Windows 11 VM behind an authenticated bridge.
- **Instrument registry**: `Symbol` model exists but is never populated; no asset-class field. Multi-asset support is not yet real.

## 4.1 UBUNTU CORE DEPLOYMENT (this phase)
**Status: implemented and verified end-to-end on this host.**

- **Dependency split**: `requirements-core.txt` (Linux-safe, pins the full
  `core/` stack plus `asyncpg`/`psycopg`) and `requirements-mt5.txt`
  (Windows-only, contains `MetaTrader5`). The old `requirements.txt` omitted
  the entire modular stack and had no PostgreSQL driver, so no container could
  have been built from it.
- **Docker**: `Dockerfile` (python:3.12-slim, non-root `appuser`, healthcheck)
  and `.dockerignore` (excludes `.env`, venvs, local DBs, logs, docs).
- **Compose**: `compose.yaml` runs `app` + `postgres:16-alpine`, waits on the
  DB healthcheck before starting the app, runs `alembic upgrade head` via
  `docker/entrypoint.sh`, and publishes **only** `127.0.0.1`.
- **Migrations**: `alembic/` was missing `script.py.mako`, so autogenerate
  failed outright. Added it plus the first real migration
  (`aedbfe3f600c`, 19 tables). Verified `upgrade → downgrade → upgrade` on
  both PostgreSQL 16 and SQLite.
- **Readiness**: added `GET /api/ready` (503 when the DB is unreachable).
  Startup no longer crashes when PostgreSQL is down, so liveness and readiness
  are distinguishable.
- **Bridge config**: `MT5_BRIDGE_URL/TOKEN/TIMEOUT_SECONDS/TLS_VERIFY` added
  to `Settings` with safe accessors (design only — no bridge code yet).

**Verified on this host** (Ubuntu 24.04.5, Docker 29.8.2, Compose v5.5.1):
image builds; both services reach `(healthy)`; `/api/health`, `/api/ready`
and `/api/status` respond over real HTTP; migrations apply; a row written to
PostgreSQL **survives `docker compose down` + `up`** (named volume); ports are
bound to loopback only and the app is unreachable from the host's LAN IP; the
container runs as uid 1000; no `.env` in the image; SIGTERM produces a clean
uvicorn shutdown; `MetaTrader5` is absent from the image and all `core/`+`api/`
modules import without it.

**Dependency bug found and fixed during verification:** `greenlet` is required
by SQLAlchemy's asyncio layer and was present in the local venv but not
declared in any requirements file — the image crash-looped with a confusing
`ImportError`. It is now pinned explicitly.

**Known limitations in this stack (not overselling it):**
- No authentication on the API; loopback binding is a stopgap only.
- `/api/status` returns hardcoded values; `/api/emergency-stop` still stops
  nothing; `/api/resume` is a stub.
- No trading loop runs inside the container yet — `core/` engines are not
  wired to a scheduler.
- PostgreSQL stores money as `Float`; decimal-safe accounting is not done.
- The Windows bridge does not exist. No broker connectivity has been verified.

## 3.1.1 MULTI-ASSET INSTRUMENT ENGINE
**Status: implemented and tested (135 tests).**

New `core/instruments/` provides a broker-neutral instrument model and
registry, and fixes a **financial-safety defect** found this cycle.

**Defect fixed — position sizing was inert.** `MockMT5Adapter.get_symbol_info`
returned gold-shaped constants (`contract_size=100000`, `tick_size=0.00001`,
`volume_min=0.01`) for *every* symbol. Because sizing floors to the broker
minimum, every instrument resolved to 0.01 lots regardless of risk budget or
stop distance. Verified before the fix: equity $10k at 1% risk returned
**0.01 lots for a $0.50 stop and for a $50 stop alike** — position sizing
could not express any risk difference. `calculate_lot_size` had **no direct
test coverage**.

After the fix (same $100 risk budget):

| Instrument | Stop distance | Size |
|---|---|---|
| XAUUSDm | $2.00 | 0.500 lots |
| EURUSD | $0.0020 | 0.500 lots |
| BTCUSD | $50.00 | 0.020 lots |
| US30.cash | $5.00 | 2.000 lots |

Changes:
- `core/instruments/model.py` — `InstrumentSpec`, `AssetClass`,
  `InstrumentType`, `TradingStatus`, `OrderTypeSupport`, `InstrumentRegistry`,
  canonical-symbol normalisation. Critical fields default to `None`, never to
  plausible constants.
- `core/instruments/adapter.py` — maps broker `SymbolInfo` to the neutral
  model without inventing values.
- `core/mt5/types.py` — `SymbolInfo` contract fields changed from
  `= 100000.0` style defaults to `Optional[...] = None`, so missing broker
  metadata is representable.
- `core/mt5/adapter.py` — mock now returns per-asset specs (gold 100oz/0.01,
  forex 100000/1e-5, crypto 1.0, index, energy).

Fail-safe behaviour verified: an instrument missing a critical field is
registered but refused for trading with an explicit reason rather than sized
on invented data.

**Test honesty note:** three pre-existing tests asserted the *buggy* values
(`digits == 5` for gold, `margin == 2000000`, breakeven `2000.00002`). These
encoded the defect, so they were corrected to the real values rather than
weakened. Three of my own new test premises were also wrong on first run and
were corrected against verified behaviour.

## 4.2 STRATEGY PROOF BYPASS (opt-in, 2026-12-03)

`SCALP_REQUIRE_PROOF=false` (dashboard: "Strategies: require historical
proof") makes every library strategy vote directly on its newest live signal
with neutral strength 0.6 and **no** historical edge check. The proof report
records `reason: "proof gate disabled (require_proof=false)"`, and a WARNING
is logged at engine build time. Default is `true`: unproven signals still add
no score points, as before.

This exists because the full library runs 143 strategies at once; Bonferroni
auto-Z raises the bar to ~3.57 sigma, so `proven: none` was the normal state.
It is a deliberate bypass of the only statistical filter on those signals:
expect far more entries, mostly from untested rules. Use paper mode first.
The bypass votes carry `edge=0`, so the auto-weight edge bonus stays at zero;
the component still uses the configured `scalp_weight` (15 pts by default).

Wiring: `ScalpConfig.require_proof` (`core/strategy/scalp.py`), `_SCALP_KEYS`
and `CONFIG` (`run.py`), `core/config/schema.py`. Pinned by
`tests/unit/test_scalp_integration.py::TestProofBypass`.

## 4.3 SHARED INDICATORS + EXTENDED STRATEGIES (2026-12-03)

`core/strategy/library/_indicators.py` holds ~35 causal indicator primitives
(true range/ATR, choppiness, efficiency ratio, stochastic %K/%D, stochastic RSI,
Williams %R, CCI, Ultimate Oscillator, ROC, momentum, MACD, Aroon, KAMA, HMA,
VWMA, TRIX, trailing regression, Donchian/Keltner, %B/bandwidth, TTM squeeze,
z-score, OBV/ADL/CMF/Chaikin, MFI, force index, Elder Ray). They are maths only;
no strategy logic and no scoring.

`core/strategy/library/oscillators.py` adds 25 signal generators on top of them
under the new `extended` catalogue group. This takes the library from 106 to
**131 generators** and, with the 12 classic rules, **143 strategies** in `all`.
The catalogue stays at the brief's 151 entries plus 25 `extended` entries; the
catalogue test asserts the brief counts separately so the original list is not
rewritten.

Every primitive is tested for causality (truncated replay and dirty-future
replay), bounds and known values in `tests/unit/test_indicator_functions.py`.
The `zscore_rev`, `percent_b`, `elder_ray` and `macd_signal` rules were adjusted
during implementation so no new generator is a byte-identical copy of an
existing one.

## 5. NEXT TASKS (prioritized)
1. **Build the Windows MT5 bridge** per `docs/MT5_WINDOWS_BRIDGE.md`, starting read-only (endpoints 1–11), defaulting to no order submission. **Blocked on VM console access.**
2. **Execution safety (P6):** idempotency keys, explicit execution states incl. *unknown*, and reconciliation on timeout instead of blind retry.
3. **Wire the real kill switch**: `api/main.py` `/api/emergency-stop` currently stops nothing; connect it to `core/risk/engine.py:218` and persist the state.
4. **Decimal-safe monetary columns** and a migration for existing data.
5. **Authentication** on the API before exposing it beyond loopback.
6. **Rotate the exposed broker password** at Exness, then remove the credential fallbacks. Requires user action — it is already in git history.
