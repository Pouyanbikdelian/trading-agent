r"""`/cycle` auto-resets the baseline only when the desk is flat.

2026-12-10, live: the pinned set changed (CEG/GEV/GLD/SHA out, GOOG in), the
identity gate turned every `/cycle` into a non-executable review, and a full
PM run was spent producing a card that said "reset /baseline". The managed
book held zero positions, so there was no loss a reset could erase.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

import trading.bot.telegram as telegram_module
from trading.core.types import AccountSnapshot, AssetClass, Instrument, Position
from trading.risk.halt_file import read_halt_state, write_halt_state
from trading.risk.limits import HaltState

DESK_EQUITY = 44_419.0
PINNED = ("AVAV", "GOOG", "NVDA", "QNT")


def _now() -> datetime:
    return datetime.now(tz=timezone.utc) - timedelta(seconds=30)


def _setup(monkeypatch, tmp_path: Path, *, positions=None, identity="stale-identity"):
    write_halt_state(
        tmp_path,
        HaltState(
            equity_high_watermark=45_600.0,
            daily_equity_open=45_500.0,
            daily_baseline_currency="CHF",
            baseline_scope="managed",
            baseline_book_identity=identity,
        ),
    )
    monkeypatch.setattr(
        telegram_module,
        "settings",
        SimpleNamespace(state_dir=tmp_path, trading_env="live", is_live_armed=lambda: True),
    )
    snap = AccountSnapshot(ts=_now(), cash=86_000.0, equity=86_276.0, base_currency="CHF")
    desk = snap.model_copy(
        update={
            "equity": DESK_EQUITY,
            "cash": DESK_EQUITY,
            "scope": "managed",
            "excluded_symbols": PINNED,
            "excluded_quantities": {s: 1.0 for s in PINNED},
            "positions": positions or {},
        }
    )
    monkeypatch.setattr(telegram_module, "_latest_account_snapshot", lambda: snap)
    import trading.runner.holds as holds_module
    import trading.runner.managed_account as managed_module

    monkeypatch.setattr(holds_module, "load_holds", lambda *a, **kw: set(PINNED))
    monkeypatch.setattr(
        managed_module,
        "managed_view",
        lambda *a, **kw: SimpleNamespace(changed=True, excluded=set(PINNED), account=desk),
    )
    return desk


def test_flat_desk_with_changed_pins_is_auto_reset(monkeypatch, tmp_path) -> None:
    desk = _setup(monkeypatch, tmp_path)
    note = telegram_module._auto_rebaseline_for_cycle()
    assert note and "auto-reset" in note
    state = read_halt_state(tmp_path)
    assert state.daily_equity_open == pytest.approx(DESK_EQUITY)
    assert state.baseline_book_identity == desk.risk_book_identity
    audit = (tmp_path / "baseline_resets.jsonl").read_text()
    assert '"actor": "auto_cycle"' in audit


def test_desk_with_positions_is_never_auto_reset(monkeypatch, tmp_path) -> None:
    inst = Instrument(symbol="MRNA", asset_class=AssetClass.EQUITY)
    _setup(
        monkeypatch,
        tmp_path,
        positions={inst.key: Position(instrument=inst, quantity=6, avg_price=200.0)},
    )
    note = telegram_module._auto_rebaseline_for_cycle()
    assert note and "NOT auto-reset" in note
    state = read_halt_state(tmp_path)
    assert state.daily_equity_open == pytest.approx(45_500.0)
    assert state.baseline_book_identity == "stale-identity"


def test_matching_identity_is_left_alone(monkeypatch, tmp_path) -> None:
    desk = _setup(monkeypatch, tmp_path)
    write_halt_state(
        tmp_path,
        read_halt_state(tmp_path).replace(baseline_book_identity=desk.risk_book_identity),
    )
    assert telegram_module._auto_rebaseline_for_cycle() is None
    assert read_halt_state(tmp_path).daily_equity_open == pytest.approx(45_500.0)


def test_cycle_reply_carries_the_note_and_still_writes_the_trigger(monkeypatch, tmp_path) -> None:
    _setup(monkeypatch, tmp_path)
    out = telegram_module._cmd_cycle_now()
    assert "auto-reset" in out
    assert (tmp_path / "trigger_now.flag").exists()
