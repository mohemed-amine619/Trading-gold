"""
tests/unit/test_daily_dd_off.py — MAX_DAILY_DD=0 means "no daily stop".

Seen live: with MAX_DAILY_DD=0 the bot logged "Daily DD limit hit (0.0%) - no new trades
today" at startup, because 0.0 >= 0.0. With equity_protect_close_all it would also have
closed every position. The weekly/total caps and the soft ladder already treated 0 as off.

All three caps at 0 is the global "drawdown feature off" switch: no cap fires, nothing
is flattened, and a halt persisted by an earlier run is dropped instead of blocking
entries forever (seen live: halt=weekly DD 6.1% >= 6.0% survived a restart even after
MAX_WEEKLY_DD was set to 0).
"""

from __future__ import annotations

from datetime import date

from tests.unit.test_dashboard_settings_api import run_and_stub  # noqa: F401
from tests.unit.test_risk_ladder import make_bot


def bot_with(run_module, tmp_path, **cfg):
    bot = make_bot(run_module, str(tmp_path / "r.json"), **cfg)
    bot.daily_start = 400.0
    return bot


def test_a_zero_cap_never_halts_even_at_zero_drawdown(run_and_stub, tmp_path):
    run_module, _ = run_and_stub
    bot = bot_with(run_module, tmp_path, max_daily_dd=0.0, max_weekly_dd=0.0, max_total_dd=0.0)
    assert bot._daily_dd_ok(400.0) is True


def test_a_zero_cap_does_not_close_positions_or_halt_on_a_big_loss(run_and_stub, tmp_path, monkeypatch):
    run_module, _ = run_and_stub
    bot = bot_with(run_module, tmp_path, max_daily_dd=0.0, max_weekly_dd=0.0, max_total_dd=0.0,
                   equity_protect_close_all=True)
    closed = []
    monkeypatch.setattr(bot, "_close_all", lambda reason: closed.append(reason))
    assert bot._daily_dd_ok(300.0) is True              # -25% on the day
    assert closed == [] and bot._entry_gate(300.0)[0] is True


def test_a_zero_cap_ignores_a_restored_halt_across_a_restart(run_and_stub, tmp_path):
    """The exact live bug: a weekly halt survived a restart after the cap went to 0."""
    run_module, _ = run_and_stub
    path = str(tmp_path / "risk.json")

    first = make_bot(run_module, path, max_daily_dd=0.0, max_weekly_dd=0.0, max_total_dd=0.0)
    first._halt_reason = "weekly DD 6.1% >= 6.0%"
    first._persist_risk_state()

    second = make_bot(run_module, path, max_daily_dd=0.0, max_weekly_dd=0.0,
                      max_total_dd=0.0)
    second._restore_risk_state(1400.0)
    assert second._halt_reason is None
    assert second._entry_gate(1400.0)[0] is True


def test_a_restored_halt_is_kept_while_a_cap_is_enabled(run_and_stub, tmp_path):
    run_module, _ = run_and_stub
    path = str(tmp_path / "risk.json")

    first = make_bot(run_module, path, max_weekly_dd=0.10)
    first._halt_reason = "weekly DD 6.1% >= 6.0%"
    first._persist_risk_state()

    second = make_bot(run_module, path, max_weekly_dd=0.10)
    second._restore_risk_state(1400.0)
    assert second._halt_reason
    assert second._entry_gate(1400.0)[0] is False


def test_disabling_the_weekly_cap_clears_only_a_stale_weekly_halt(run_and_stub, tmp_path):
    run_module, _ = run_and_stub
    bot = make_bot(run_module, str(tmp_path / "r.json"), max_daily_dd=0.0,
                   max_weekly_dd=0.0, max_total_dd=0.30)
    bot._week_key = date.today().strftime("%G-W%V")
    bot._halt_reason = "weekly DD 6.1% >= 6.0%"
    assert bot._hard_drawdown_reason(900.0) is None
    assert bot._halt_reason is None


def test_disabling_the_total_cap_clears_only_a_stale_total_halt(run_and_stub, tmp_path):
    run_module, _ = run_and_stub
    bot = make_bot(run_module, str(tmp_path / "r.json"), max_daily_dd=0.0,
                   max_weekly_dd=0.10, max_total_dd=0.0)
    bot._week_key = date.today().strftime("%G-W%V")
    bot._halt_reason = "total DD 12.0% >= 10.0% (reset required)"
    assert bot._hard_drawdown_reason(900.0) is None
    assert bot._halt_reason is None


def test_a_missing_or_malformed_cap_is_never_read_as_disabled(run_and_stub, tmp_path):
    """Fail safe: only an explicit 0 turns a ceiling off. A gap in the config
    must keep the drawdown ceiling active, not silently disable it."""
    run_module, _ = run_and_stub
    bot = make_bot(run_module, str(tmp_path / "r.json"))
    for key in ("max_daily_dd", "max_weekly_dd", "max_total_dd"):
        del bot.cfg[key]
    assert bot._dd_caps_disabled() is False

    bot.cfg["max_daily_dd"] = "not-a-number"
    assert bot._dd_caps_disabled() is False


def test_a_real_cap_still_fires(run_and_stub, tmp_path):
    run_module, _ = run_and_stub
    bot = bot_with(run_module, tmp_path, max_daily_dd=0.03)
    assert bot._daily_dd_ok(399.0) is True
    assert bot._daily_dd_ok(387.0) is False             # -3.25%

