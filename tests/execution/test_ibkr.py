"""IbkrBroker tests using a hand-rolled fake ``ib`` object.

The point isn't to test ib-async — they have their own tests. We confirm
that our adapter:
  * Builds the right ``Contract`` and ``Order`` shapes for each enum.
  * Routes ``submit_order`` / ``cancel_order`` to the right ib-async calls.
  * Refuses to act when not connected.
  * Maps IBKR's ``Position`` / ``Fill`` objects back into our types.
"""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from trading.core.types import (
    AssetClass,
    Instrument,
    Order,
    OrderType,
    Side,
    TimeInForce,
)
from trading.execution import IbkrBroker, NotConnectedError, new_client_order_id


class _FakeIb:
    """Stub for the bits of the ib-async ``IB`` class our adapter touches."""

    def __init__(self) -> None:
        self._connected = False
        self.placed: list[tuple[object, object]] = []
        self.cancelled: list[object] = []
        self._open_trades: list[object] = []
        self._positions: list[object] = []
        self._portfolio: list[object] = []
        self._fills: list[object] = []
        self._account_summary: list[object] = []
        self._account_values: list[object] = []

    # connection
    def isConnected(self) -> bool:
        return self._connected

    async def connectAsync(self, host: str, port: int, clientId: int) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    # orders
    def placeOrder(self, contract: object, order: object) -> object:
        self.placed.append((contract, order))
        trade = SimpleNamespace(order=order, contract=contract)
        self._open_trades.append(trade)
        return trade

    def cancelOrder(self, order: object) -> None:
        self.cancelled.append(order)

    def openTrades(self) -> list[object]:
        return list(self._open_trades)

    # state
    def positions(self) -> list[object]:
        return list(self._positions)

    def portfolio(self) -> list[object]:
        return list(self._portfolio)

    def fills(self) -> list[object]:
        return list(self._fills)

    def accountSummary(self) -> list[object]:
        return list(self._account_summary)

    def accountValues(self) -> list[object]:
        return list(self._account_values)


@pytest.fixture
def aapl() -> Instrument:
    return Instrument(symbol="AAPL", asset_class=AssetClass.EQUITY)


@pytest.fixture
def fake_ib() -> _FakeIb:
    return _FakeIb()


@pytest.fixture
def broker(fake_ib: _FakeIb) -> IbkrBroker:
    b = IbkrBroker(ib=fake_ib)
    b.connect()
    return b


def test_disconnected_broker_auto_heals_on_call(fake_ib: _FakeIb, aapl: Instrument) -> None:
    """_ensure_connected now self-heals: if the broker is offline (e.g.
    a prior auto-reconnect failed) the next API call attempts one
    reconnect before raising. The previous contract — 'submit_order
    raises NotConnectedError until connect() is called' — was a
    fragility, not a feature: in prod it left the runner stuck after
    any transient gateway drop. Now: API calls implicitly reconnect."""
    b = IbkrBroker(ib=fake_ib)  # not connected initially
    order = Order(
        client_order_id=new_client_order_id(),
        instrument=aapl,
        side=Side.BUY,
        quantity=1,
        created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    # Submit must succeed — _ensure_connected auto-calls connect() under us.
    b.submit_order(order)
    assert len(fake_ib.placed) == 1


def test_unrecoverable_disconnect_raises(aapl: Instrument) -> None:
    """If even the auto-heal connect() raises, NotConnectedError wraps
    the cause so the caller has somewhere to surface the failure."""

    class _BrokenIb:
        def isConnected(self) -> bool:
            return False

        async def connectAsync(self, *_args: object, **_kwargs: object) -> None:
            raise RuntimeError("gateway dead")

    b = IbkrBroker(ib=_BrokenIb())
    order = Order(
        client_order_id=new_client_order_id(),
        instrument=aapl,
        side=Side.BUY,
        quantity=1,
        created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    with pytest.raises(NotConnectedError):
        b.submit_order(order)


def test_submit_market_order_calls_place_order(
    broker: IbkrBroker, fake_ib: _FakeIb, aapl: Instrument
) -> None:
    order = Order(
        client_order_id="cid-1",
        instrument=aapl,
        side=Side.BUY,
        quantity=10,
        order_type=OrderType.MARKET,
        tif=TimeInForce.DAY,
        created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    broker.submit_order(order)
    assert len(fake_ib.placed) == 1
    _, ib_order = fake_ib.placed[0]
    assert ib_order.action == "BUY"
    assert ib_order.orderType == "MKT"
    assert ib_order.totalQuantity == 10
    assert ib_order.tif == "DAY"
    assert ib_order.orderRef == "cid-1"


def test_limit_order_translation(broker: IbkrBroker, fake_ib: _FakeIb, aapl: Instrument) -> None:
    order = Order(
        client_order_id="cid-2",
        instrument=aapl,
        side=Side.SELL,
        quantity=5,
        order_type=OrderType.LIMIT,
        limit_price=150.0,
        tif=TimeInForce.GTC,
        created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    broker.submit_order(order)
    _, ib_order = fake_ib.placed[0]
    assert ib_order.orderType == "LMT"
    assert ib_order.lmtPrice == 150.0
    assert ib_order.tif == "GTC"


def test_contract_for_fx_uses_forex() -> None:
    """FX symbols come pre-joined ("EURUSD") and dispatch to ib_async.Forex."""
    fake = _FakeIb()
    b = IbkrBroker(ib=fake)
    b.connect()
    eurusd = Instrument(symbol="EURUSD", asset_class=AssetClass.FX)
    o = Order(
        client_order_id="fx-1",
        instrument=eurusd,
        side=Side.BUY,
        quantity=10_000,
        created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    b.submit_order(o)
    contract, _ = fake.placed[0]
    # ib_async.Forex has a ``pair()`` method or stores `symbol` as the base currency.
    # We just confirm a Contract-like object came through.
    assert hasattr(contract, "secType") or hasattr(contract, "symbol")


def test_cancel_finds_order_by_orderref(
    broker: IbkrBroker, fake_ib: _FakeIb, aapl: Instrument
) -> None:
    o = Order(
        client_order_id="cid-cancel",
        instrument=aapl,
        side=Side.BUY,
        quantity=1,
        created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    broker.submit_order(o)
    broker.cancel_order("cid-cancel")
    assert len(fake_ib.cancelled) == 1


def test_cancel_unknown_raises_rather_than_reporting_success(
    broker: IbkrBroker, fake_ib: _FakeIb
) -> None:
    """This used to be ``test_cancel_unknown_is_no_op`` — it warned and
    returned, while ``_h_cancel_order`` replied ``cancelled: True``
    regardless. The operator got a green tick for an order still working
    at the broker. Since ``get_open_orders`` shows ``broker-{orderId}``
    for anything without an orderRef, and cancel matched orderRef alone,
    the ids on screen were often ones cancel could never match.
    """
    from trading.execution.base import BrokerError

    with pytest.raises(BrokerError, match="nothing cancelled"):
        broker.cancel_order("never-placed")
    assert fake_ib.cancelled == []


def test_get_positions_maps_to_our_types(broker: IbkrBroker, fake_ib: _FakeIb) -> None:
    """Inject a fake IBKR position record and confirm we map it correctly."""
    contract = SimpleNamespace(
        symbol="AAPL", secType="STK", exchange="SMART", currency="USD", multiplier=None
    )
    fake_ib._positions = [SimpleNamespace(contract=contract, position=10, avgCost=150.0)]
    out = broker.get_positions()
    assert len(out) == 1
    p = out[0]
    assert p.instrument.symbol == "AAPL"
    assert p.instrument.asset_class == AssetClass.EQUITY
    assert p.quantity == 10.0
    assert p.avg_price == 150.0
    assert p.unrealized_pnl == 0.0  # positions() fallback carries no PnL


def test_get_positions_prefers_portfolio_with_pnl(broker: IbkrBroker, fake_ib: _FakeIb) -> None:
    """portfolio() rows carry unrealized/realized PnL — the snapshot must
    keep them (the $0-PnL dashboard bug, 2026-07-09)."""
    contract = SimpleNamespace(
        symbol="MU", secType="STK", exchange="SMART", currency="USD", multiplier=None
    )
    fake_ib._portfolio = [
        SimpleNamespace(
            contract=contract,
            position=109,
            averageCost=110.0,
            unrealizedPNL=421.5,
            realizedPNL=12.25,
        )
    ]
    out = broker.get_positions()
    assert len(out) == 1
    p = out[0]
    assert p.instrument.symbol == "MU"
    assert p.avg_price == 110.0
    assert p.unrealized_pnl == 421.5
    assert p.realized_pnl == 12.25


def test_get_account_reads_summary(broker: IbkrBroker, fake_ib: _FakeIb) -> None:
    fake_ib._account_summary = [
        SimpleNamespace(tag="TotalCashValue", value="50000"),
        SimpleNamespace(tag="NetLiquidation", value="125000"),
        SimpleNamespace(tag="GrossPositionValue", value="75000"),  # ignored
    ]
    snap = broker.get_account()
    assert snap.cash == 50_000
    assert snap.equity == 125_000


def test_get_account_folds_in_per_currency_cash(broker: IbkrBroker, fake_ib: _FakeIb) -> None:
    """Regression for prod 2026-06: the no-margin check reads
    ``account.cash_by_currency``; ``get_account`` never populated it, so
    on a CHF-base account the check fell back to ``{CHF: total}``, saw
    zero USD forever, and rejected every cycle. ``get_account`` must
    fold ``get_balances()`` (CashBalance rows) into the snapshot."""
    fake_ib._account_summary = [
        SimpleNamespace(tag="TotalCashValue", value="1023000", currency="CHF"),
        SimpleNamespace(tag="NetLiquidation", value="1024000", currency="CHF"),
    ]
    fake_ib._account_values = [
        SimpleNamespace(tag="CashBalance", value="815000", currency="CHF"),
        SimpleNamespace(tag="CashBalance", value="208000", currency="USD"),
        SimpleNamespace(tag="NetLiquidationByCurrency", value="999", currency="USD"),  # ignored
    ]
    snap = broker.get_account()
    assert snap.cash_by_currency == {"CHF": 815_000.0, "USD": 208_000.0}


def test_fx_rates_read_ledger_prefixed_tags(broker: IbkrBroker, fake_ib: _FakeIb) -> None:
    """Regression for 2026-12-18: IBKR started sending ``$LEDGER-ExchangeRate``
    instead of ``ExchangeRate``. Matching only the bare tag returned ``{}``,
    so the desk could not value its pinned USD holdings and refused every
    snapshot, /baseline and every cycle."""
    fake_ib._account_values = [
        SimpleNamespace(tag="$LEDGER-ExchangeRate", value="1.00", currency="BASE"),
        SimpleNamespace(tag="$LEDGER-ExchangeRate", value="1.00", currency="CHF"),
        SimpleNamespace(tag="$LEDGER-ExchangeRate", value="0.7950", currency="USD"),
        SimpleNamespace(tag="$LEDGER-CashBalance", value="1200", currency="USD"),
    ]
    assert broker.get_fx_rates() == {"CHF": 1.0, "USD": 0.795}


def test_balances_read_ledger_prefixed_tags(broker: IbkrBroker, fake_ib: _FakeIb) -> None:
    fake_ib._account_values = [
        SimpleNamespace(tag="$LEDGER-CashBalance", value="40000", currency="CHF", account="U1"),
        SimpleNamespace(tag="$LEDGER-CashBalance", value="1200", currency="USD", account="U1"),
    ]
    assert broker.get_balances() == {"CHF": 40_000.0, "USD": 1_200.0}


def test_bare_and_prefixed_ledger_rows_are_not_double_counted(
    broker: IbkrBroker, fake_ib: _FakeIb
) -> None:
    """If IBKR sends a ledger line both ways, cash must not double and the
    bare row wins."""
    fake_ib._account_values = [
        SimpleNamespace(tag="CashBalance", value="1200", currency="USD", account="U1"),
        SimpleNamespace(tag="$LEDGER-CashBalance", value="1200", currency="USD", account="U1"),
        SimpleNamespace(tag="ExchangeRate", value="0.80", currency="USD", account="U1"),
        SimpleNamespace(tag="$LEDGER-ExchangeRate", value="0.79", currency="USD", account="U1"),
    ]
    assert broker.get_balances() == {"USD": 1_200.0}
    assert broker.get_fx_rates() == {"USD": 0.80}


def test_missing_fx_rates_are_logged_once(broker: IbkrBroker, fake_ib: _FakeIb) -> None:
    from trading.core.logging import logger

    seen: list[str] = []
    sink = logger.add(lambda m: seen.append(str(m)), level="WARNING")
    try:
        fake_ib._account_values = [
            SimpleNamespace(tag="$LEDGER-Weird", value="1", currency="USD"),
            SimpleNamespace(tag="NetLiquidation", value="1", currency="CHF"),
        ]
        assert broker.get_fx_rates() == {}
        assert broker.get_fx_rates() == {}
    finally:
        logger.remove(sink)
    hits = [m for m in seen if "no ExchangeRate" in m]
    assert len(hits) == 1 and "USD" in hits[0]


def test_get_account_survives_missing_accountValues(broker: IbkrBroker, fake_ib: _FakeIb) -> None:
    """A wedged/old gateway where accountValues raises must not break
    get_account — empty dict keeps the conservative fallback."""
    fake_ib._account_summary = [
        SimpleNamespace(tag="TotalCashValue", value="100", currency="USD"),
        SimpleNamespace(tag="NetLiquidation", value="100", currency="USD"),
    ]

    def _boom() -> list[object]:
        raise RuntimeError("gateway wedge")

    fake_ib.accountValues = _boom  # type: ignore[method-assign]
    snap = broker.get_account()
    assert snap.cash_by_currency == {}


def test_get_account_uses_netliquidation_currency_as_base(
    broker: IbkrBroker, fake_ib: _FakeIb
) -> None:
    """Regression for prod 2026-05-22: bot/cycle messages printed a
    hardcoded ``$`` for a CHF-base account. The snapshot must surface
    the actual base currency (taken from NetLiquidation's row) so the
    display can use the right code."""
    fake_ib._account_summary = [
        SimpleNamespace(tag="TotalCashValue", value="100000", currency="CHF"),
        SimpleNamespace(tag="NetLiquidation", value="100000", currency="CHF"),
    ]
    snap = broker.get_account()
    assert snap.base_currency == "CHF"


def test_get_account_uses_multiple_rows_to_detect_base_currency(
    broker: IbkrBroker, fake_ib: _FakeIb
) -> None:
    """If one tag's currency attribute is missing during a gateway
    wedge, the others should carry the detection. Earlier code only
    looked at NetLiquidation — a single missing field would mis-label
    the account as USD."""
    fake_ib._account_summary = [
        SimpleNamespace(tag="TotalCashValue", value="100000", currency="CHF"),
        SimpleNamespace(tag="NetLiquidation", value="100000", currency=""),
        SimpleNamespace(tag="AvailableFunds", value="100000", currency="CHF"),
    ]
    snap = broker.get_account()
    assert snap.base_currency == "CHF"


def test_get_account_ignores_BASE_pseudo_currency(broker: IbkrBroker, fake_ib: _FakeIb) -> None:
    """IBKR's accountValues uses ``currency='BASE'`` as a pseudo-code
    on consolidated rows. That isn't a real ISO code; we must skip it
    so the detector lands on the actual base currency instead."""
    fake_ib._account_summary = [
        SimpleNamespace(tag="NetLiquidation", value="100000", currency="BASE"),
        SimpleNamespace(tag="TotalCashValue", value="100000", currency="CHF"),
    ]
    snap = broker.get_account()
    assert snap.base_currency == "CHF"


def test_get_account_falls_back_to_usd_when_no_currency_hints(
    broker: IbkrBroker, fake_ib: _FakeIb
) -> None:
    """If accountSummary is empty or carries no currency hints, default
    to USD so downstream code (display, no-margin) still has a value."""
    fake_ib._account_summary = []
    snap = broker.get_account()
    assert snap.base_currency == "USD"


def test_get_fills_filters_by_since(broker: IbkrBroker, fake_ib: _FakeIb) -> None:
    # ib-async's Execution carries orderRef directly (no .order on Fill).
    exec1 = SimpleNamespace(
        time=datetime(2024, 1, 1, tzinfo=timezone.utc),
        shares=5,
        price=100.0,
        exchange="SMART",
        orderId=1,
        orderRef="ref-1",
    )
    exec2 = SimpleNamespace(
        time=datetime(2024, 1, 3, tzinfo=timezone.utc),
        shares=5,
        price=101.0,
        exchange="SMART",
        orderId=2,
        orderRef="ref-2",
    )
    fill1 = SimpleNamespace(
        execution=exec1,
        commissionReport=SimpleNamespace(commission=0.1, currency="USD"),
    )
    fill2 = SimpleNamespace(
        execution=exec2,
        commissionReport=SimpleNamespace(commission=0.1, currency="CHF"),
    )
    fake_ib._fills = [fill1, fill2]
    out = broker.get_fills(since=datetime(2024, 1, 2, tzinfo=timezone.utc))
    assert len(out) == 1
    assert out[0].order_id == "ref-2"
    assert out[0].commission_currency == "CHF"


def test_disconnect_safe_to_call_twice(broker: IbkrBroker) -> None:
    broker.disconnect()
    broker.disconnect()  # second call must be a no-op


# ---------------------------------------------------------------------------
# Audit fix #3 — defense-in-depth: live-armed check inside submit_order
#
# CLI's startup gate is the first line; this is the last. A long-running
# trader process can theoretically have its in-process settings drift; we
# re-check on every order when connected to a LIVE port.
# ---------------------------------------------------------------------------


def test_submit_order_refuses_on_live_port_without_arming(
    monkeypatch, fake_ib: _FakeIb, aapl: Instrument
) -> None:
    """Live-port + not-armed must raise BEFORE placeOrder runs."""
    from trading.execution.base import BrokerError

    b = IbkrBroker(ib=fake_ib, port=4001)  # 4001 = live IB Gateway
    b.connect()

    # Force is_live_armed → False even on live port.
    fake_settings = SimpleNamespace(
        ibkr_host="x", ibkr_port=4001, ibkr_client_id=17, is_live_armed=lambda: False
    )
    monkeypatch.setattr("trading.execution.ibkr.settings", fake_settings)

    order = Order(
        client_order_id="cid",
        instrument=aapl,
        side=Side.BUY,
        quantity=1,
        order_type=OrderType.MARKET,
        tif=TimeInForce.DAY,
        created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    with pytest.raises(BrokerError, match="live trading not armed"):
        b.submit_order(order)
    assert fake_ib.placed == []  # placeOrder never reached


def test_submit_order_allows_on_paper_port_regardless_of_arming(
    monkeypatch, fake_ib: _FakeIb, aapl: Instrument
) -> None:
    """Paper port (4002 / 7497) must NOT consult is_live_armed."""
    b = IbkrBroker(ib=fake_ib, port=4002)
    b.connect()
    fake_settings = SimpleNamespace(
        ibkr_host="x", ibkr_port=4002, ibkr_client_id=17, is_live_armed=lambda: False
    )
    monkeypatch.setattr("trading.execution.ibkr.settings", fake_settings)
    order = Order(
        client_order_id="cid",
        instrument=aapl,
        side=Side.BUY,
        quantity=1,
        order_type=OrderType.MARKET,
        tif=TimeInForce.DAY,
        created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    b.submit_order(order)  # must not raise
    assert len(fake_ib.placed) == 1


# ---------------------------------------------------------------------------
# Audit fix #4 — convert_currency surfaces async broker rejections
#
# Previously the bot reported "✅ FX submitted" even when IBKR rejected
# the order immediately (e.g. below IdealPro minimum, currency leverage).
# Now convert_currency polls trade.log for ~5s and raises BrokerError if
# the rejection landed in time.
# ---------------------------------------------------------------------------


def _rejecting_trade_log() -> list[object]:
    return [
        SimpleNamespace(status="PendingSubmit", message="", errorCode=0),
        SimpleNamespace(
            status="ValidationError",
            message="Warning 399: Order size below 25k IdealPro minimum",
            errorCode=399,
        ),
        SimpleNamespace(
            status="Cancelled",
            message="Order rejected - reason:FX trade would expose account to currency leverage.",
            errorCode=201,
        ),
    ]


def test_convert_currency_raises_on_async_rejection(broker: IbkrBroker, fake_ib: _FakeIb) -> None:
    """The exact prod failure: 5000 USD→CHF rejected with currency-leverage."""
    from trading.execution.base import BrokerError

    # Make placeOrder return a Trade whose log already shows the rejection,
    # so the poll finds it on the very first iteration.
    def _place_with_rejection(_contract: object, _order: object) -> object:
        return SimpleNamespace(
            order=_order,
            contract=_contract,
            log=_rejecting_trade_log(),
            orderStatus=SimpleNamespace(status="Cancelled", whyHeld=""),
        )

    fake_ib.placeOrder = _place_with_rejection  # type: ignore[assignment]

    with pytest.raises(BrokerError, match="IBKR rejected FX"):
        broker.convert_currency(from_ccy="USD", to_ccy="CHF", from_amount=5000.0)


def test_convert_currency_returns_when_no_rejection(broker: IbkrBroker, fake_ib: _FakeIb) -> None:
    """Happy path: no rejection in the trade log → returns submission details."""

    def _place_clean(_contract: object, _order: object) -> object:
        return SimpleNamespace(
            order=_order,
            contract=_contract,
            log=[SimpleNamespace(status="PendingSubmit", message="", errorCode=0)],
            orderStatus=SimpleNamespace(status="Submitted", whyHeld=""),
        )

    fake_ib.placeOrder = _place_clean  # type: ignore[assignment]
    result = broker.convert_currency(from_ccy="CHF", to_ccy="USD", from_amount=30000.0)
    assert result["from_ccy"] == "CHF"
    assert result["to_ccy"] == "USD"
    assert result["from_amount"] == 30000.0


def test_contract_mapping_drops_routing_exchange_for_stocks() -> None:
    """SMART is a routing venue, not identity: an open-order contract
    routed SMART must map to the same key as the universe instrument
    (external review 2026-07-15 — pending-order netting depended on it)."""
    from trading.execution.ibkr import _ibkr_contract_to_instrument

    routed = SimpleNamespace(
        symbol="INTC", secType="STK", exchange="SMART", currency="USD", multiplier=None
    )
    ins = _ibkr_contract_to_instrument(routed)
    assert ins.key == "equity:INTC"  # not equity:SMART:INTC


# ---------------------------------------------------------------------------
# Account-kind gate (2026-09-23): the live gate was keyed on the port only.


def _order_for(instrument: Instrument) -> Order:
    return Order(
        client_order_id="acct-gate",
        instrument=instrument,
        side=Side.BUY,
        quantity=1,
        order_type=OrderType.MARKET,
        tif=TimeInForce.DAY,
        created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )


@pytest.mark.parametrize(
    ("env", "accounts", "port", "allowed"),
    [
        ("live", ["U1234567"], 4001, True),
        ("live", ["DU1234567"], 4001, False),  # live process on a paper account
        ("paper", ["DU1234567"], 4002, True),
        ("paper", ["U1234567"], 4002, False),  # paper process on a REAL account
        ("paper", [], 4002, False),  # unknown account -> refuse
        ("research", ["DU1234567"], 4002, True),  # research on paper is fine
        ("research", ["U1234567"], 4002, False),  # a real account needs arming, any env
        ("live-unarmed", ["U1234567"], 4003, False),  # remapped port, not armed
    ],
)
def test_account_kind_must_match_trading_env(
    monkeypatch, fake_ib: _FakeIb, aapl: Instrument, env, accounts, port, allowed
) -> None:
    fake_ib.managedAccounts = lambda: list(accounts)  # type: ignore[attr-defined]
    b = IbkrBroker(ib=fake_ib, port=port)
    b.connect()
    monkeypatch.setattr(
        "trading.execution.ibkr.settings",
        SimpleNamespace(
            ibkr_host="x",
            ibkr_port=port,
            ibkr_client_id=17,
            trading_env="live" if env == "live-unarmed" else env,
            is_live_armed=lambda: env == "live",
        ),
    )
    from trading.execution.base import BrokerError

    if allowed:
        b.submit_order(_order_for(aapl))
        assert len(fake_ib.placed) == 1
    else:
        with pytest.raises(BrokerError, match="refusing to submit"):
            b.submit_order(_order_for(aapl))
        assert fake_ib.placed == []


# ---------------------------------------------------------------------------
# 2026-11-10 — "never sent" is a different fact from "outcome unknown"
# ---------------------------------------------------------------------------


def test_a_dead_gateway_is_reported_as_never_sent(aapl: Instrument) -> None:
    """The connect fails before placeOrder exists to be called. The cycle
    must be able to see that, or it halts the desk and keeps a ledger row
    open for an order IBKR cannot possibly have."""
    from trading.execution.base import OrderNotSentError

    placed: list[object] = []

    class _BrokenIb:
        def isConnected(self) -> bool:
            return False

        async def connectAsync(self, *_args: object, **_kwargs: object) -> None:
            raise RuntimeError("gateway dead")

        def placeOrder(self, *args: object) -> None:
            placed.append(args)

    ib = _BrokenIb()
    order = Order(
        client_order_id=new_client_order_id(),
        instrument=aapl,
        side=Side.BUY,
        quantity=1,
        created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    with pytest.raises(OrderNotSentError) as caught:
        IbkrBroker(ib=ib).submit_order(order)
    assert isinstance(caught.value, NotConnectedError)  # existing handlers still match
    assert placed == []


def test_a_failure_inside_the_send_is_not_called_never_sent(aapl: Instrument) -> None:
    """Once placeOrder has been invoked the order may be working. That
    must stay distinguishable — it is the case the desk halts for."""
    from trading.execution.base import OrderNotSentError, submission_outcome_unknown

    fake_ib = _FakeIb()

    def _lost(contract: object, order: object) -> object:
        raise ConnectionError("socket closed mid-send")

    fake_ib.placeOrder = _lost  # type: ignore[assignment]
    b = IbkrBroker(ib=fake_ib)
    b.connect()
    order = Order(
        client_order_id=new_client_order_id(),
        instrument=aapl,
        side=Side.BUY,
        quantity=1,
        created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    with pytest.raises(Exception) as caught:
        b.submit_order(order)
    assert not isinstance(caught.value, OrderNotSentError)
    assert submission_outcome_unknown(caught.value)
