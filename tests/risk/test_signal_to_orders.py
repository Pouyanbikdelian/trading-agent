"""Tests for the pre-trade path: Signal target weights -> Orders.

Each test pins one scaling rule with a hand-set weight + price + equity
combination so we can assert specific quantities and decisions.
"""

from __future__ import annotations

import pytest

from tests.risk.conftest import instruments_dict, signal_from
from trading.core.types import AccountSnapshot, AssetClass, Instrument, Order, Position, Side


def test_per_position_cap_scales_only_offenders(mgr, aapl, msft, account_100k, t0) -> None:
    sig = signal_from(t0, {"equity:AAPL": 0.25, "equity:MSFT": 0.05})
    prices = {"equity:AAPL": 100.0, "equity:MSFT": 100.0}
    orders, decisions = mgr.signal_to_orders(
        sig,
        account=account_100k,
        last_prices=prices,
        instruments=instruments_dict(aapl, msft),
    )
    by_sym = {o.instrument.symbol: o for o in orders}
    # AAPL capped from 25% -> 10%: $10k / $100 = 100 shares.
    assert by_sym["AAPL"].quantity == pytest.approx(100.0)
    # MSFT under cap stays at 5%: $5k / $100 = 50 shares.
    assert by_sym["MSFT"].quantity == pytest.approx(50.0)
    # Exactly one scale decision for AAPL.
    scale_decisions = [d for d in decisions if d.action == "scale"]
    assert len(scale_decisions) == 1
    assert scale_decisions[0].scale_factor == pytest.approx(0.10 / 0.25)


def test_gross_exposure_scales_everything(mgr, aapl, msft, account_100k, t0) -> None:
    # Each position at 10% (cap), but six of them = 60% gross... well, our
    # gross cap default is 1.0. Use 12 positions at 10% each = 120% gross,
    # but we only have 2 fixtures. Use a smaller gross cap instead.
    mgr.limits = mgr.limits.model_copy(update={"max_gross_exposure": 0.10})
    sig = signal_from(t0, {"equity:AAPL": 0.10, "equity:MSFT": 0.05})
    orders, decisions = mgr.signal_to_orders(
        sig,
        account=account_100k,
        last_prices={"equity:AAPL": 100.0, "equity:MSFT": 100.0},
        instruments=instruments_dict(aapl, msft),
    )
    # Gross before scaling: 0.15; after: 0.10. scale = 0.10 / 0.15.
    # AAPL fractional target = 66.666… shares; truncated to 66 because IBKR
    # rejects fractional EQUITY orders via API.
    by_sym = {o.instrument.symbol: o for o in orders}
    assert by_sym["AAPL"].quantity == 66.0
    assert any("gross" in d.reason for d in decisions if d.action == "scale")


def test_net_exposure_scales_everything(mgr, aapl, msft, account_100k, t0) -> None:
    mgr.limits = mgr.limits.model_copy(
        update={
            "max_position_pct": 1.0,
            "max_gross_exposure": 10.0,
            "max_net_exposure": 0.20,
        }
    )
    sig = signal_from(t0, {"equity:AAPL": 0.30, "equity:MSFT": 0.30})  # net 0.60
    orders, decisions = mgr.signal_to_orders(
        sig,
        account=account_100k,
        last_prices={"equity:AAPL": 100.0, "equity:MSFT": 100.0},
        instruments=instruments_dict(aapl, msft),
    )
    # After scaling by 0.20/0.60, each position is 0.10 weight.
    by_sym = {o.instrument.symbol: o for o in orders}
    assert by_sym["AAPL"].quantity == pytest.approx(100.0)
    assert by_sym["MSFT"].quantity == pytest.approx(100.0)
    assert any("net" in d.reason for d in decisions if d.action == "scale")


def test_sector_cap_scales_only_that_sector(mgr, aapl, msft, xom, account_100k, t0) -> None:
    mgr.limits = mgr.limits.model_copy(update={"max_position_pct": 1.0})
    sig = signal_from(t0, {"equity:AAPL": 0.20, "equity:MSFT": 0.20, "equity:XOM": 0.10})
    sector_map = {"equity:AAPL": "tech", "equity:MSFT": "tech", "equity:XOM": "energy"}
    orders, decisions = mgr.signal_to_orders(
        sig,
        account=account_100k,
        last_prices={"equity:AAPL": 100.0, "equity:MSFT": 100.0, "equity:XOM": 100.0},
        instruments=instruments_dict(aapl, msft, xom),
        sector_map=sector_map,
    )
    by_sym = {o.instrument.symbol: o for o in orders}
    # Tech sector exposure = 0.40, capped at 0.30 → scale = 0.75.
    # AAPL/MSFT each become 0.15. Energy untouched at 0.10.
    assert by_sym["AAPL"].quantity == pytest.approx(150.0)
    assert by_sym["MSFT"].quantity == pytest.approx(150.0)
    assert by_sym["XOM"].quantity == pytest.approx(100.0)
    sector_decisions = [d for d in decisions if d.action == "scale" and "sector" in d.reason]
    assert len(sector_decisions) == 1


def test_unclassified_targets_share_the_existing_sector_cap(
    mgr, aapl, msft, xom, account_100k, t0
) -> None:
    mgr.limits = mgr.limits.model_copy(update={"max_position_pct": 1.0})
    sig = signal_from(t0, {"equity:AAPL": 0.20, "equity:MSFT": 0.20, "equity:XOM": 0.10})
    orders, decisions = mgr.signal_to_orders(
        sig,
        account=account_100k,
        last_prices={"equity:AAPL": 100.0, "equity:MSFT": 100.0, "equity:XOM": 100.0},
        instruments=instruments_dict(aapl, msft, xom),
        sector_map={"equity:XOM": "energy"},
    )
    by_sym = {order.instrument.symbol: order for order in orders}
    assert by_sym["AAPL"].quantity == pytest.approx(150.0)
    assert by_sym["MSFT"].quantity == pytest.approx(150.0)
    assert by_sym["XOM"].quantity == pytest.approx(100.0)
    assert any(d.reason == "sector cap on Unknown" for d in decisions)


def test_delta_against_existing_position(mgr, aapl, account_100k, t0) -> None:
    # Already long 50 shares; target weight asks for 100 shares.
    pos = Position(instrument=aapl, quantity=50.0, avg_price=100.0)
    account = account_100k.model_copy(update={"positions": {"equity:AAPL": pos}})
    sig = signal_from(t0, {"equity:AAPL": 0.10})  # 100 shares at $100 = $10k
    orders, _ = mgr.signal_to_orders(
        sig,
        account=account,
        last_prices={"equity:AAPL": 100.0},
        instruments={"equity:AAPL": aapl},
    )
    assert len(orders) == 1
    assert orders[0].side == Side.BUY
    assert orders[0].quantity == pytest.approx(50.0)


def test_delta_flips_long_to_short(mgr, aapl, account_100k, t0) -> None:
    """Shorting requires explicit opt-in since 2026-07-15 (allow_short)."""
    mgr.limits = mgr.limits.model_copy(update={"allow_short": True})
    pos = Position(instrument=aapl, quantity=100.0, avg_price=100.0)
    account = account_100k.model_copy(update={"positions": {"equity:AAPL": pos}})
    sig = signal_from(t0, {"equity:AAPL": -0.05})  # -50 shares
    orders, _ = mgr.signal_to_orders(
        sig,
        account=account,
        last_prices={"equity:AAPL": 100.0},
        instruments={"equity:AAPL": aapl},
    )
    # Must sell 150 shares: close 100 long + open 50 short.
    assert orders[0].side == Side.SELL
    assert orders[0].quantity == pytest.approx(150.0)


def test_long_only_clamps_negative_weight_and_oversized_sell(mgr, aapl, account_100k, t0) -> None:
    """The long-only invariant (default): a negative target becomes a
    flatten, never a short — regardless of what upstream produced."""
    pos = Position(instrument=aapl, quantity=100.0, avg_price=100.0)
    account = account_100k.model_copy(update={"positions": {"equity:AAPL": pos}})
    sig = signal_from(t0, {"equity:AAPL": -0.05})  # would be -50 shares
    orders, decisions = mgr.signal_to_orders(
        sig,
        account=account,
        last_prices={"equity:AAPL": 100.0},
        instruments={"equity:AAPL": aapl},
    )
    # Clamped to weight 0 → sell exactly the 100 held, no short leg.
    assert len(orders) == 1
    assert orders[0].side == Side.SELL
    assert orders[0].quantity == pytest.approx(100.0)
    assert any("long-only" in d.reason for d in decisions)


def test_long_only_never_sells_past_working_close(mgr, aapl, account_100k, t0) -> None:
    """The 2026-07-15 incident shape, invariant half: full guard close
    working + cycle wants ZERO weight (name dropped from basket). The
    naive delta would sell the whole position AGAIN → short. Long-only
    must emit nothing."""
    from trading.core.types import Order, OrderType, TimeInForce

    pos = Position(instrument=aapl, quantity=100.0, avg_price=100.0)
    account = account_100k.model_copy(update={"positions": {"equity:AAPL": pos}})
    pending = [
        Order(
            client_order_id="guard-close",
            instrument=aapl,
            side=Side.SELL,
            quantity=100.0,
            order_type=OrderType.MARKET,
            tif=TimeInForce.DAY,
            created_at=t0,
        )
    ]
    sig = signal_from(t0, {"equity:AAPL": 0.0})
    orders, _ = mgr.signal_to_orders(
        sig,
        account=account,
        last_prices={"equity:AAPL": 100.0},
        instruments={"equity:AAPL": aapl},
        pending_orders=pending,
    )
    assert orders == []  # effective position is 0 — nothing to sell


def test_no_trade_when_already_at_target(mgr, aapl, account_100k, t0) -> None:
    pos = Position(instrument=aapl, quantity=100.0, avg_price=100.0)
    account = account_100k.model_copy(update={"positions": {"equity:AAPL": pos}})
    sig = signal_from(t0, {"equity:AAPL": 0.10})
    orders, _ = mgr.signal_to_orders(
        sig,
        account=account,
        last_prices={"equity:AAPL": 100.0},
        instruments={"equity:AAPL": aapl},
    )
    assert orders == []


def test_missing_instrument_rejected(mgr, aapl, account_100k, t0) -> None:
    sig = signal_from(t0, {"equity:UNKNOWN": 0.05})
    orders, decisions = mgr.signal_to_orders(
        sig,
        account=account_100k,
        last_prices={"equity:UNKNOWN": 100.0},
        instruments={"equity:AAPL": aapl},
    )
    assert orders == []
    assert any(d.action == "reject" for d in decisions)


def test_missing_or_zero_price_rejected(mgr, aapl, account_100k, t0) -> None:
    sig = signal_from(t0, {"equity:AAPL": 0.05})
    orders, decisions = mgr.signal_to_orders(
        sig,
        account=account_100k,
        last_prices={"equity:AAPL": 0.0},
        instruments={"equity:AAPL": aapl},
    )
    assert orders == []
    assert any(d.action == "reject" for d in decisions)


def test_non_positive_equity_rejected(mgr, aapl, t0) -> None:
    account = AccountSnapshot(ts=t0, cash=0.0, equity=0.0)
    sig = signal_from(t0, {"equity:AAPL": 0.05})
    orders, decisions = mgr.signal_to_orders(
        sig,
        account=account,
        last_prices={"equity:AAPL": 100.0},
        instruments={"equity:AAPL": aapl},
    )
    assert orders == []
    assert any(d.action == "reject" for d in decisions)


def test_halted_manager_produces_no_orders(mgr, aapl, account_100k, t0) -> None:
    mgr.halt("manual test halt")
    sig = signal_from(t0, {"equity:AAPL": 0.05})
    orders, decisions = mgr.signal_to_orders(
        sig,
        account=account_100k,
        last_prices={"equity:AAPL": 100.0},
        instruments={"equity:AAPL": aapl},
    )
    assert orders == []
    assert decisions[0].action == "halt"


# ---------------------------------------------------------------------------
# No-margin enforcement (max_margin_borrowing_pct = 0.0)
#
# These tests prove that a basket which would push any currency cash
# negative is rejected wholesale — the live deployment requires this so
# IBKR doesn't auto-loan USD against a CHF base.
# ---------------------------------------------------------------------------


def test_no_margin_rejects_basket_that_would_overdraw_cash(mgr, aapl, msft, t0) -> None:
    """Strict mode (FIT_ORDERS_TO_CASH=false): all or nothing.

    This was the only behaviour until 2026-08-22. It is still available,
    and still tested, because an operator who would rather size the FX
    themselves should be able to say so — but it is no longer the
    default. See ``test_an_overdrawing_basket_is_trimmed_by_default``
    directly below for what happens now.
    """
    # Start with $50k cash, all in USD. Raise per-position cap so the
    # basket can actually push USD negative; w/o raising it, the per-
    # position scaler trims each name to 10% of equity and the basket
    # fits in cash.
    mgr.limits = mgr.limits.model_copy(
        update={
            "max_position_pct": 0.50,
            "max_gross_exposure": 1.00,
            "max_margin_borrowing_pct": 0.0,
            "fit_orders_to_cash": False,
        }
    )
    snap = AccountSnapshot(
        ts=t0,
        cash=50_000.0,
        equity=100_000.0,  # rest is in CHF cash, not represented here
        base_currency="USD",
        cash_by_currency={"USD": 50_000.0, "CHF": 50_000.0},
    )
    # 0.40 + 0.40 = 0.80 gross of equity = $80k in USD orders; only
    # $50k USD cash available → $30k overdraw.
    sig = signal_from(t0, {"equity:AAPL": 0.40, "equity:MSFT": 0.40})
    prices = {"equity:AAPL": 100.0, "equity:MSFT": 100.0}
    orders, decisions = mgr.signal_to_orders(
        sig, account=snap, last_prices=prices, instruments=instruments_dict(aapl, msft)
    )
    assert orders == [], "basket must be rejected wholesale when it would overdraw"
    reject = [d for d in decisions if d.action == "reject"]
    assert reject, "expected a reject decision"
    assert "no-margin" in reject[0].reason.lower()
    assert "USD" in reject[0].reason


def test_an_overdrawing_basket_is_trimmed_by_default(mgr, aapl, msft, t0) -> None:
    """Same inputs, default settings: $80k of intent against $50k of USD
    becomes $50k of orders rather than none.

    The relative sizes have to survive — the two names were equal in the
    signal and must stay equal after the trim, or the fit has quietly
    rewritten the manager's opinion instead of scaling it.
    """
    mgr.limits = mgr.limits.model_copy(
        update={
            "max_position_pct": 0.50,
            "max_gross_exposure": 1.00,
            "max_margin_borrowing_pct": 0.0,
        }
    )
    snap = AccountSnapshot(
        ts=t0,
        cash=50_000.0,
        equity=100_000.0,
        base_currency="USD",
        cash_by_currency={"USD": 50_000.0, "CHF": 50_000.0},
    )
    sig = signal_from(t0, {"equity:AAPL": 0.40, "equity:MSFT": 0.40})
    prices = {"equity:AAPL": 100.0, "equity:MSFT": 100.0}

    orders, decisions = mgr.signal_to_orders(
        sig, account=snap, last_prices=prices, instruments=instruments_dict(aapl, msft)
    )

    assert len(orders) == 2
    spent = sum(o.quantity * prices[o.instrument.key] for o in orders)
    assert spent <= 50_000.0
    assert spent > 45_000.0, "should use most of the cash, not a token amount"
    assert orders[0].quantity == orders[1].quantity
    assert not [d for d in decisions if d.action == "reject"]
    assert [d for d in decisions if d.action == "scale" and "cash fit" in d.reason]


def test_no_margin_allows_basket_when_cash_sufficient(mgr, aapl, msft, t0) -> None:
    mgr.limits = mgr.limits.model_copy(update={"max_margin_borrowing_pct": 0.0})
    snap = AccountSnapshot(
        ts=t0,
        cash=100_000.0,
        equity=100_000.0,
        base_currency="USD",
        cash_by_currency={"USD": 100_000.0},
    )
    sig = signal_from(t0, {"equity:AAPL": 0.05, "equity:MSFT": 0.05})  # 10% gross
    orders, _ = mgr.signal_to_orders(
        sig,
        account=snap,
        last_prices={"equity:AAPL": 100.0, "equity:MSFT": 100.0},
        instruments=instruments_dict(aapl, msft),
    )
    assert len(orders) == 2, "well-funded basket should pass margin check"


def test_margin_budget_allows_partial_overdraw(mgr, aapl, t0) -> None:
    """With MAX_MARGIN_BORROWING_PCT=0.50, USD can go to -50k against
    100k equity. Basket that lands at -30k USD must be allowed."""
    mgr.limits = mgr.limits.model_copy(
        update={"max_margin_borrowing_pct": 0.50, "max_gross_exposure": 1.50}
    )
    snap = AccountSnapshot(
        ts=t0,
        cash=20_000.0,
        equity=100_000.0,
        base_currency="USD",
        cash_by_currency={"USD": 20_000.0},
    )
    # Buying ~50k of stock with only 20k cash → USD ends at -30k. With
    # the 50% budget that's allowed.
    sig = signal_from(t0, {"equity:AAPL": 0.10})
    orders, _ = mgr.signal_to_orders(
        sig,
        account=snap,
        last_prices={"equity:AAPL": 100.0},
        instruments={"equity:AAPL": aapl},
    )
    assert len(orders) == 1
    assert orders[0].quantity > 0


def test_cross_currency_overdraw_called_out_explicitly(mgr, t0) -> None:
    """A CHF-base account buying USD stocks with no USD cash must be
    rejected — reproduces today's prod scenario (CHF +840k, USD 0).
    The rejection message should name USD so the operator knows to FX."""
    mgr.limits = mgr.limits.model_copy(
        update={"max_position_pct": 1.0, "max_gross_exposure": 1.0, "max_margin_borrowing_pct": 0.0}
    )
    usd_stock = Instrument(symbol="AAPL", asset_class=AssetClass.EQUITY, currency="USD")
    snap = AccountSnapshot(
        ts=t0,
        cash=840_000.0,
        equity=840_000.0,
        base_currency="CHF",
        cash_by_currency={"CHF": 840_000.0},  # no USD at all
    )
    sig = signal_from(t0, {"equity:AAPL": 0.50})
    orders, decisions = mgr.signal_to_orders(
        sig,
        account=snap,
        last_prices={"equity:AAPL": 100.0},
        instruments={"equity:AAPL": usd_stock},
    )
    assert orders == []
    reject = next((d for d in decisions if d.action == "reject"), None)
    assert reject is not None
    assert "USD" in reject.reason, "rejection should name the deficit currency"


def test_fx_rates_size_in_base_currency(mgr, aapl, t0) -> None:
    """CHF-base account buying a USD stock: a 10% weight must deploy 10%
    of CHF equity. qty = w*equity / (price_usd * CHF_per_USD). Before the
    2026-07-14 fix the raw USD price was divided into CHF equity,
    undersizing by the USDCHF factor."""
    from trading.core.types import AccountSnapshot

    account = AccountSnapshot(
        ts=t0,
        cash=100_000.0,
        equity=100_000.0,
        base_currency="CHF",
        # USD cash on hand so the no-margin check can fund the buy.
        cash_by_currency={"CHF": 50_000.0, "USD": 50_000.0},
    )
    sig = signal_from(t0, {"equity:AAPL": 0.10})
    prices = {"equity:AAPL": 100.0}  # USD

    # With the rate: 10_000 CHF / (100 USD * 0.80 CHF/USD) = 125 shares.
    orders, _ = mgr.signal_to_orders(
        sig,
        account=account,
        last_prices=prices,
        instruments=instruments_dict(aapl),
        fx_rates={"USD": 0.80},
    )
    assert orders[0].quantity == pytest.approx(125.0)

    # Missing rate: falls back to 1.0 (old behavior) and records it.
    orders, decisions = mgr.signal_to_orders(
        sig,
        account=account,
        last_prices=prices,
        instruments=instruments_dict(aapl),
    )
    assert orders[0].quantity == pytest.approx(100.0)
    assert any("no FX rate for USD" in d.reason for d in decisions)


def test_fx_rates_ignored_for_base_currency_instruments(mgr, aapl, account_100k, t0) -> None:
    """USD instrument on a USD account: rates must not apply."""
    sig = signal_from(t0, {"equity:AAPL": 0.10})
    orders, _ = mgr.signal_to_orders(
        sig,
        account=account_100k,
        last_prices={"equity:AAPL": 100.0},
        instruments=instruments_dict(aapl),
        fx_rates={"USD": 0.80},  # irrelevant: USD IS the base
    )
    assert orders[0].quantity == pytest.approx(100.0)


def test_pending_orders_are_netted_into_sizing(mgr, aapl, account_100k, t0) -> None:
    """Replay of the 2026-07-15 incident: a full-position guard close was
    working at the broker while the cycle, blind to it, submitted its own
    partial sell — both filled and the book went short. With the pending
    close netted in, the cycle must BUY the difference back up to target,
    never sell on top."""
    from trading.core.types import AccountSnapshot, Order, OrderType, Position, TimeInForce

    # Held: 100 AAPL. Pending: guard close SELL 100 (full exit working).
    account = AccountSnapshot(
        ts=t0,
        cash=90_000.0,
        equity=100_000.0,
        positions={
            "equity:AAPL": Position(instrument=aapl, quantity=100.0, avg_price=100.0),
        },
    )
    pending = [
        Order(
            client_order_id="guard-close",
            instrument=aapl,
            side=Side.SELL,
            quantity=100.0,
            order_type=OrderType.MARKET,
            tif=TimeInForce.DAY,
            created_at=t0,
        )
    ]
    # Strategy still wants 10% AAPL (=100 shares @ $100).
    sig = signal_from(t0, {"equity:AAPL": 0.10})
    orders, decisions = mgr.signal_to_orders(
        sig,
        account=account,
        last_prices={"equity:AAPL": 100.0},
        instruments=instruments_dict(aapl),
        pending_orders=pending,
    )
    # Effective current = 100 - 100 = 0 → BUY 100 back, not SELL on top.
    assert len(orders) == 1
    assert orders[0].side == Side.BUY
    assert orders[0].quantity == pytest.approx(100.0)
    assert any("netting" in d.reason for d in decisions)


def test_no_pending_orders_keeps_old_behavior(mgr, aapl, account_100k, t0) -> None:
    sig = signal_from(t0, {"equity:AAPL": 0.10})
    orders, _ = mgr.signal_to_orders(
        sig,
        account=account_100k,
        last_prices={"equity:AAPL": 100.0},
        instruments=instruments_dict(aapl),
        pending_orders=[],
    )
    assert orders[0].quantity == pytest.approx(100.0)


def test_etf_equity_key_normalization_in_netting(mgr, account_100k, t0) -> None:
    """IBKR reports ETFs as plain stocks: a broker-side equity:SPY
    position/order must match a universe-side etf:SPY target (external
    review 2026-07-15 — the PM bridge trades ETF universes)."""
    from trading.core.types import Order, OrderType, TimeInForce

    spy_etf = Instrument(symbol="SPY", asset_class=AssetClass.ETF)
    spy_stk = Instrument(symbol="SPY", asset_class=AssetClass.EQUITY)
    # Broker sees an equity:SPY position of 50 + a working SELL 50 (close).
    account = account_100k.model_copy(
        update={
            "positions": {spy_stk.key: Position(instrument=spy_stk, quantity=50.0, avg_price=100.0)}
        }
    )
    pending = [
        Order(
            client_order_id="close-spy",
            instrument=spy_stk,
            side=Side.SELL,
            quantity=50.0,
            order_type=OrderType.MARKET,
            tif=TimeInForce.DAY,
            created_at=t0,
        )
    ]
    # Strategy targets etf:SPY at 5% (=50 shares @ $100).
    sig = signal_from(t0, {spy_etf.key: 0.05})
    orders, _ = mgr.signal_to_orders(
        sig,
        account=account,
        last_prices={spy_etf.key: 100.0},
        instruments={spy_etf.key: spy_etf},
        pending_orders=pending,
    )
    # Effective = 50 (equity) - 50 (pending sell) = 0 → BUY 50 back.
    assert len(orders) == 1
    assert orders[0].side == Side.BUY
    assert orders[0].quantity == pytest.approx(50.0)


def test_unfilled_buy_does_not_expand_sellable_base(mgr, aapl, account_100k, t0) -> None:
    """A resting (unfilled) BUY is not ours to sell: with 100 settled +
    BUY 50 working and a target of 0, the sell must be 100 — selling 150
    would go short if the buy never fills (external review 2026-07-15)."""
    from trading.core.types import Order, OrderType, TimeInForce

    pos = Position(instrument=aapl, quantity=100.0, avg_price=100.0)
    account = account_100k.model_copy(update={"positions": {"equity:AAPL": pos}})
    pending = [
        Order(
            client_order_id="resting-buy",
            instrument=aapl,
            side=Side.BUY,
            quantity=50.0,
            order_type=OrderType.MARKET,
            tif=TimeInForce.DAY,
            created_at=t0,
        )
    ]
    sig = signal_from(t0, {"equity:AAPL": 0.0})
    orders, _ = mgr.signal_to_orders(
        sig,
        account=account,
        last_prices={"equity:AAPL": 100.0},
        instruments={"equity:AAPL": aapl},
        pending_orders=pending,
    )
    assert len(orders) == 1
    assert orders[0].side == Side.SELL
    assert orders[0].quantity == pytest.approx(100.0)  # never 150


class TestTheFundForWaitingMoney:
    """One broad index fund may be bigger than a stock, once the owner says so."""

    FUND = Instrument(symbol="QQQ", asset_class=AssetClass.ETF)

    def orders(self, mgr, aapl, account, t0, **limits) -> tuple[dict[str, float], list[str]]:
        mgr.limits = mgr.limits.model_copy(update=limits)
        out, decisions = mgr.signal_to_orders(
            signal_from(t0, {"etf:QQQ": 0.70, "equity:AAPL": 0.25}),
            account=account,
            last_prices={"etf:QQQ": 100.0, "equity:AAPL": 100.0},
            instruments=instruments_dict(aapl, self.FUND),
            sector_map={"etf:QQQ": "Unknown", "equity:AAPL": "Technology"},
        )
        return {o.instrument.symbol: o.quantity for o in out}, [d.reason for d in decisions]

    def test_its_own_cap_applies_and_no_sector_cap(self, mgr, aapl, account_100k, t0) -> None:
        sizes, _ = self.orders(mgr, aapl, account_100k, t0, fund_symbol="QQQ", max_fund_pct=0.60)
        assert sizes["QQQ"] == pytest.approx(600.0)
        assert sizes["AAPL"] == pytest.approx(100.0)  # a stock keeps the usual 10%

    def test_the_companies_come_first_when_cash_is_short(self, mgr, aapl, account_100k, t0) -> None:
        """Half the cash, and the company still gets its full size."""
        account = account_100k.model_copy(update={"cash": 50_000.0})
        sizes, reasons = self.orders(mgr, aapl, account, t0, fund_symbol="QQQ", max_fund_pct=0.7)
        assert sizes == {"AAPL": 100.0, "QQQ": 395.0}  # 1% of the cash stays back
        assert any("QQQ gets what the companies leave" in r for r in reasons)

    def test_the_fund_is_sold_to_pay_for_a_company(self, mgr, aapl, t0) -> None:
        held = Position(instrument=self.FUND, quantity=700, avg_price=100.0)
        account = AccountSnapshot(
            ts=t0, cash=1_000.0, equity=100_000.0, positions={"etf:QQQ": held}
        )
        mgr.limits = mgr.limits.model_copy(update={"fund_symbol": "QQQ", "max_fund_pct": 0.7})
        orders, decisions = mgr.signal_to_orders(
            signal_from(t0, {"equity:AAPL": 0.10, "etf:QQQ": 0.70}),
            account=account,
            last_prices={"etf:QQQ": 100.0, "equity:AAPL": 100.0},
            instruments=instruments_dict(aapl, self.FUND),
        )
        # The sale goes out first, and it covers the purchase with the safety margin.
        assert [(o.instrument.symbol, o.side, o.quantity) for o in orders] == [
            ("QQQ", Side.SELL, 92.0),
            ("AAPL", Side.BUY, 100.0),
        ]
        assert any("92 QQQ sold to pay for the companies" in d.reason for d in decisions)

    def test_by_default_it_is_capped_like_any_stock(self, mgr, aapl, account_100k, t0) -> None:
        sizes, reasons = self.orders(mgr, aapl, account_100k, t0, fund_symbol="QQQ")
        assert sizes["QQQ"] == pytest.approx(100.0)
        assert any("per-position cap on etf:QQQ" in r for r in reasons)

    def test_total_exposure_still_binds(self, mgr, aapl, account_100k, t0) -> None:
        sizes, _ = self.orders(
            mgr,
            aapl,
            account_100k,
            t0,
            fund_symbol="QQQ",
            max_fund_pct=0.90,
            max_gross_exposure=0.40,
        )
        assert sizes == {"AAPL": 100.0, "QQQ": 300.0}  # the fund gives way, not the company

    def test_the_settings_reach_the_limits(self) -> None:
        from trading.core.config import settings
        from trading.risk.limits import RiskLimits

        mine = settings.model_copy(update={"idle_fund": " qqq ", "max_fund_pct": 0.7})
        limits = RiskLimits.from_settings(mine)
        assert limits.cap_for("etf:QQQ") == 0.7
        assert limits.cap_for("equity:AAPL") == limits.max_position_pct


class TestPositionsHeldThroughAFall:
    """``protect``: the owner holds these until the rebound. Limits stop purchases, not them."""

    def orders(self, mgr, account, t0, aapl, msft, protect, **limits) -> tuple[dict, list[str]]:
        mgr.limits = mgr.limits.model_copy(update=limits)
        held = float(account.positions["equity:AAPL"].quantity) * 100 / account.equity
        out, decisions = mgr.signal_to_orders(
            signal_from(t0, {"equity:AAPL": held, "equity:MSFT": 0.10}),
            account=account,
            last_prices={"equity:AAPL": 100.0, "equity:MSFT": 100.0},
            instruments=instruments_dict(aapl, msft),
            sector_map={"equity:AAPL": "Technology", "equity:MSFT": "Technology"},
            keep=frozenset({"equity:AAPL"}),
            protect=protect,
        )
        sizes = {o.instrument.symbol: o.quantity * (1 if o.side == Side.BUY else -1) for o in out}
        return sizes, [d.reason for d in decisions]

    @pytest.fixture
    def account(self, aapl, t0) -> AccountSnapshot:
        held = Position(instrument=aapl, quantity=160, avg_price=50.0)
        return AccountSnapshot(
            ts=t0, cash=84_000.0, equity=100_000.0, positions={"equity:AAPL": held}
        )

    def test_one_that_has_grown_above_the_limit_stays(self, mgr, aapl, msft, account, t0) -> None:
        sizes, _ = self.orders(mgr, account, t0, aapl, msft, frozenset())
        assert sizes["AAPL"] == -60.0  # the usual limit sells the winner
        sizes, reasons = self.orders(mgr, account, t0, aapl, msft, frozenset({"equity:AAPL"}))
        assert sizes == {"MSFT": 100.0}
        assert any("AAPL has grown to 16% of the account" in r for r in reasons)

    def test_it_still_counts_and_leaves_less_room(self, mgr, aapl, msft, account, t0) -> None:
        protect = frozenset({"equity:AAPL"})
        sizes, _ = self.orders(mgr, account, t0, aapl, msft, protect, max_sector_exposure=0.20)
        assert sizes == {"MSFT": 40.0}
        sizes, _ = self.orders(mgr, account, t0, aapl, msft, protect, max_gross_exposure=0.10)
        assert sizes == {}

    def test_a_kept_position_ignores_an_order_still_working(self, mgr, aapl, account, t0) -> None:
        """Left alone means left alone: a queued purchase of his is not sold again."""
        queued = Order(
            client_order_id="manual-1",
            instrument=aapl,
            side=Side.BUY,
            quantity=10,
            created_at=t0,
        )
        mgr.limits = mgr.limits.model_copy(update={"max_position_pct": 0.5})
        for keep, expected in ((frozenset(), 1), (frozenset({"equity:AAPL"}), 0)):
            orders, _ = mgr.signal_to_orders(
                signal_from(t0, {"equity:AAPL": 0.16}),
                account=account,
                last_prices={"equity:AAPL": 100.0},
                instruments=instruments_dict(aapl),
                pending_orders=[queued],
                keep=keep,
            )
            assert len(orders) == expected

    def test_the_fund_is_never_protected(self, mgr, aapl, t0) -> None:
        fund = Instrument(symbol="QQQ", asset_class=AssetClass.ETF)
        held = Position(instrument=fund, quantity=700, avg_price=100.0)
        account = AccountSnapshot(
            ts=t0, cash=30_000.0, equity=100_000.0, positions={"etf:QQQ": held}
        )
        limits = {"fund_symbol": "QQQ", "max_fund_pct": 0.9, "max_gross_exposure": 0.6}
        mgr.limits = mgr.limits.model_copy(update=limits)
        both = frozenset({"etf:QQQ"})
        orders, _ = mgr.signal_to_orders(
            signal_from(t0, {"etf:QQQ": 0.70, "equity:AAPL": 0.10}),
            account=account,
            last_prices={"etf:QQQ": 100.0, "equity:AAPL": 100.0},
            instruments=instruments_dict(aapl, fund),
            keep=both,
            protect=both,
        )
        assert [(o.instrument.symbol, o.quantity) for o in orders] == [("QQQ", 200), ("AAPL", 100)]

    def test_a_target_worked_out_from_the_shares_sells_none(self, mgr, aapl, t0) -> None:
        """41 shares came back as 40.9999999999, and the basket sold one."""
        for shares in range(1, 400):
            held = Position(instrument=aapl, quantity=shares, avg_price=123.45)
            account = AccountSnapshot(
                ts=t0, cash=1e6, equity=89_906.57, positions={"equity:AAPL": held}
            )
            mgr.limits = mgr.limits.model_copy(update={"max_position_pct": 1.0})
            orders, _ = mgr.signal_to_orders(
                signal_from(t0, {"equity:AAPL": shares * 123.45 / 89_906.57}),
                account=account,
                last_prices={"equity:AAPL": 123.45},
                instruments=instruments_dict(aapl),
            )
            assert orders == [], shares
