# Fix Summary: Bot Resume from Last State

## Problem
The bot always began from zero on restart because `self.daily_start = current_equity` was set in `connect()` (line 3182) *before* `_restore_risk_state()` could restore the previous day's state (line 3187). This meant the daily drawdown budget was effectively reset on every restart, defeating the purpose of the persisted risk state in `data/state/risk_<symbol>.json`.

## Root Cause
In `run.py::StandaloneAIBot.connect()`:
- Line 3182: `self.daily_start = current_equity` — always resets to current equity
- Line 3187: `self._restore_risk_state(self.daily_start)` — tries to restore, but too late

## Fix
Reordered the `connect()` method to call `_restore_risk_state()` **first**, then fall back to `current_equity` only if no same-day state exists:

```python
# Before (broken):
self.daily_start = current_equity          # always resets
self._restore_risk_state(self.daily_start) # too late

# After (fixed):
self._restore_risk_state(current_equity)   # restore FIRST
if self.daily_start <= 0:                  # fallback only if needed
    self.daily_start = current_equity
```

## Behavior by Scenario
- **First ever run**: No state file → `daily_start = current_equity` (fresh start)
- **Restart same day**: State file from today → `daily_start` restored from file → bot resumes where it left off
- **Restart new day**: State file from yesterday → new day detected → `daily_start = current_equity` (fresh daily budget)

## Tests
- All 86 risk-related tests pass
- Specifically: `test_loss_streak_cooldown_survives_a_restart` validates cooldown persistence across restarts
- `test_env_example_documents_trading_mode` failure is pre-existing (unrelated .env.example issue)