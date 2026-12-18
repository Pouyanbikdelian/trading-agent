"""IBKR broker via ``ib-async``.

Mirrors the data-layer pattern: async at the wire, sync facade. The runner
(Phase 8) is async-aware; tests inject a fake ``ib`` object so this module
imports cleanly even without a running IB Gateway.

What this DOESN'T do (yet)
--------------------------
* Live trading is gated by ``settings.is_live_armed()`` *outside* this
  module — Claude must never flip it. The adapter happily routes to a
  live gateway if pointed at one; that's the operator's choice.
* No order book / level-2 data, no IB algos, no bracket orders. Phase 8
  will add bracket orders for stop attachments.
* Commission reporting: we surface IBKR's own commission report when it
  arrives; pacing or rebates aren't reconciled.

Hard rule (from CLAUDE.md): live trading also requires
``ALLOW_LIVE_TRADING=true`` and ``TRADING_ENV=live``. The adapter does not
check these — the runner does, before instantiating us.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import uuid
from datetime import datetime, timezone
from typing import Any

from trading.core.config import settings
from trading.core.logging import logger
from trading.core.types import (
    AccountSnapshot,
    AssetClass,
    BrokerOrderReport,
    Fill,
    Instrument,
    Order,
    OrderType,
    Position,
    Side,
    TimeInForce,
)
from trading.execution.base import (
    Broker,
    BrokerError,
    NotConnectedError,
    OrderNotSentDisconnectedError,
    OrderNotSentError,
)

#: Since ~December 2026 IBKR delivers the per-currency ledger lines in
#: ``accountValues`` as ``$LEDGER-CashBalance``, ``$LEDGER-ExchangeRate``
#: and so on, instead of the bare ``CashBalance`` / ``ExchangeRate``.
#: Matching only the bare names silently emptied both ``get_balances`` and
#: ``get_fx_rates`` — the managed (desk) valuation then refused every
#: snapshot, which blinded the kill switches and blocked /baseline and
#: every cycle (2026-12-18). Accept both spellings.
_LEDGER_PREFIX = "$LEDGER-"


def _ledger_tag(row: Any) -> tuple[str | None, bool]:
    """``(tag without the ledger prefix, whether it carried one)``."""
    tag = getattr(row, "tag", None)
    if isinstance(tag, str) and tag.startswith(_LEDGER_PREFIX):
        return tag[len(_LEDGER_PREFIX) :], True
    return tag, False


class BrokerTimeoutError(BrokerError):
    """Raised when an IBKR API call exceeds its timeout budget.

    The cycle catches this and logs a clear "broker hung" error + Telegram
    alert, instead of waiting forever for the gateway to respond.
    """


#: Every exception a timed-out ``_await_async`` can surface. On Python
#: 3.11+ these are all the builtin ``TimeoutError``; on 3.10 (still inside
#: ``requires-python``) asyncio's and concurrent.futures' are distinct
#: classes, and a bare ``except TimeoutError`` let the strict preflight's
#: timeout escape unconverted.
_TIMEOUT_ERRORS: tuple[type[BaseException], ...] = (
    TimeoutError,
    asyncio.TimeoutError,
    concurrent.futures.TimeoutError,
)


# Map our enums to ib-async strings. Centralizing here means a vendor change
# only touches this file.
_OUR_TO_IBKR_ACTION: dict[Side, str] = {Side.BUY: "BUY", Side.SELL: "SELL"}
_OUR_TO_IBKR_ORDER_TYPE: dict[OrderType, str] = {
    OrderType.MARKET: "MKT",
    OrderType.LIMIT: "LMT",
    OrderType.STOP: "STP",
    OrderType.STOP_LIMIT: "STP LMT",
    OrderType.MOC: "MOC",
    OrderType.LOC: "LOC",
}


class IbkrBroker(Broker):
    """Synchronous Broker facade over an ib-async client.

    Construct, then ``connect()``. The first connect call lazily imports
    ``ib_async`` and creates a client — keeping import cost off the cold path
    for offline tooling. Pass an existing ``ib`` object to skip the lazy
    import (used by unit tests).
    """

    name = "ibkr"

    # IBKR's well-known port convention:
    #   4001 = live IB Gateway,   4002 = paper IB Gateway
    #   7496 = live TWS,          7497 = paper TWS
    # If the operator is connected to a LIVE port we re-check is_live_armed
    # on every submit_order. Paper ports skip the check (paper money is
    # the playground; the gate exists to protect real capital).
    _LIVE_PORTS: frozenset[int] = frozenset({4001, 7496})

    def __init__(
        self,
        ib: Any | None = None,
        host: str | None = None,
        port: int | None = None,
        client_id: int | None = None,
    ) -> None:
        self._ib = ib
        self._host = host or settings.ibkr_host
        self._port = port or settings.ibkr_port
        self._client_id = client_id or settings.ibkr_client_id
        self._connected = False
        # Background event loop owned by ib-async's transport. Populated
        # lazily in connect() — only when we instantiate a real IB(), not
        # when tests inject a stub. See _ensure_ib_loop_thread.
        self._ib_loop: asyncio.AbstractEventLoop | None = None
        self._ib_loop_thread: Any | None = None

    def _is_live_port(self) -> bool:
        return self._port in self._LIVE_PORTS

    def _assert_account_matches_env(self) -> None:
        """Refuse to trade an account of the wrong kind for TRADING_ENV.

        The live gate was keyed on the PORT (4001/7496). A socat relay, a
        remapped port or a gateway started in the other mode puts a paper
        process on a real account, or a live process on paper, with every
        check green. IBKR's own account id is unambiguous: paper accounts
        start with "D" (DU…, DF…), real ones do not. Checked on every
        submission, like the arming check; reads (the live mirror) are
        unaffected.

        Keyed on the account, not the environment label: a real account
        requires ``is_live_armed()`` whatever TRADING_ENV or the port says,
        so research or unarmed-live on a remapped port cannot trade it.
        """
        env = str(getattr(settings, "trading_env", "research"))
        accounts_fn = getattr(self._ib, "managedAccounts", None)
        try:
            accounts = [str(a).strip() for a in (accounts_fn() if callable(accounts_fn) else [])]
        except Exception as e:
            raise BrokerError(
                f"cannot read the IBKR account id ({type(e).__name__}); refusing to submit"
            ) from e
        accounts = [a for a in accounts if a]
        if not accounts:
            # A real gateway always reports its accounts. Only offline test
            # doubles lack them; outside live/paper and off the live ports
            # there is nothing to protect.
            if env in {"live", "paper"} or self._is_live_port():
                raise BrokerError("IBKR reported no account id; refusing to submit")
            return
        paper = [a for a in accounts if a.upper().startswith("D")]
        real = sorted(set(accounts) - set(paper))
        armed = getattr(settings, "is_live_armed", None)
        if real and not (callable(armed) and armed()):
            raise BrokerError(
                f"connected to REAL account(s) {real} but live trading is not armed "
                f"(TRADING_ENV={env}); refusing to submit"
            )
        if env == "live" and paper:
            raise BrokerError(
                f"TRADING_ENV=live but connected to paper account(s) {paper}; refusing to submit"
            )

    # --------------------------------------------------------- lifecycle

    def connect(self) -> None:
        if self._ib is None:
            from ib_async import IB  # lazy import

            # ib-async's transport is bound to whichever event loop awaits
            # connectAsync. Every subsequent read/write must happen on
            # that same loop — or the socket data goes nowhere and calls
            # like accountSummary hang forever (prod incident 2026-05-22).
            #
            # We solve this with a dedicated daemon thread that runs the
            # loop continuously, and dispatch all async work via
            # asyncio.run_coroutine_threadsafe. Sync callers from any
            # thread (APScheduler workers, ThreadPoolExecutor pool, etc.)
            # safely reach the transport that way.
            self._ensure_ib_loop_thread()
            self._ib = IB()
        if not self._ib.isConnected():
            # Hard 60s ceiling on the handshake — useful when the gateway
            # is still in its login dance.
            self._await_async(
                self._ib.connectAsync(self._host, self._port, clientId=self._client_id),
                timeout=60.0,
            )
        self._connected = True
        logger.bind(broker=self.name).info(
            f"connected ibkr@{self._host}:{self._port} client_id={self._client_id}"
        )

    def _ensure_ib_loop_thread(self) -> None:
        """Start the daemon thread that owns ib-async's event loop.

        Idempotent: only the first call creates the thread. Subsequent
        connects (re-handshakes after gateway bounce) reuse the same loop.
        """
        if self._ib_loop is not None:
            return
        import threading

        loop = asyncio.new_event_loop()
        ready = threading.Event()

        def _runner() -> None:
            asyncio.set_event_loop(loop)
            ready.set()
            loop.run_forever()

        thread = threading.Thread(target=_runner, daemon=True, name="ibkr-loop")
        thread.start()
        if not ready.wait(timeout=5.0):
            raise BrokerError("ibkr-loop thread did not start within 5s")
        self._ib_loop = loop
        self._ib_loop_thread = thread

    def _await_async(self, coro: Any, *, timeout: float) -> Any:
        """Await ``coro`` with a hard timeout, on the ib-loop thread if
        one exists.

        When the IB instance was constructed via ``connect()`` (production
        path), ``self._ib_loop`` is set and we dispatch via
        ``run_coroutine_threadsafe`` so the transport's owning loop runs
        the work. When ``ib`` is a test stub injected via the constructor,
        no loop thread exists — we run the coroutine on a transient loop
        on the current thread; stubs don't have a real transport so this
        is safe.
        """
        import concurrent.futures

        wrapped = asyncio.wait_for(coro, timeout=timeout)
        if self._ib_loop is not None:
            fut = asyncio.run_coroutine_threadsafe(wrapped, self._ib_loop)
            try:
                # Small buffer over the inner timeout so the cancellation
                # has a chance to propagate before we raise here.
                return fut.result(timeout=timeout + 5.0)
            except (asyncio.TimeoutError, concurrent.futures.TimeoutError):
                fut.cancel()
                raise
        # Test fallback: stubs run on whatever loop we hand them.
        return asyncio.new_event_loop().run_until_complete(wrapped)

    def disconnect(self) -> None:
        if self._ib is not None and self._ib.isConnected():
            self._ib.disconnect()
        self._connected = False

    def _ensure_connected(self) -> None:
        if self._ib is None or not self._connected or not self._ib.isConnected():
            # Self-heal: if a prior failed auto-reconnect (e.g. _bounded
            # timeout path) left us disconnected, try once more before
            # giving up. The next cycle's get_account / get_positions
            # would otherwise fail forever until manual /reconnect.
            try:
                self.connect()
            except Exception as e:
                raise NotConnectedError(
                    f"IbkrBroker is not connected and auto-reconnect failed: {e!r}"
                ) from e

    # ------------------------------------------------------------ helpers

    #: A health probe should fail quickly enough to be useful to a watchdog,
    #: but leave room for a briefly busy Gateway.  It is deliberately shorter
    #: than a normal account read: this check has no trading work to finish.
    DEFAULT_LIVENESS_TIMEOUT_S: float = 10.0

    def probe_liveness(self, *, timeout: float | None = None) -> datetime:
        """Force one read-only IBKR API round trip without trying to heal it.

        ``isConnected()`` only describes the local API socket.  It can remain
        true while Gateway's authenticated IBKR session has died, and account
        values are cached after startup.  ``reqCurrentTime`` requires a fresh
        TWS/Gateway response, so it distinguishes that state from a merely
        open TCP port.

        This method intentionally does *not* call :meth:`_ensure_connected`
        or :meth:`_bounded`: those helpers reconnect/retry (and can restart
        Gateway) on failure.  A periodic health probe must report a 2FA or
        login outage, not amplify it into a reconnect storm.  Recovery stays
        with the existing cycle and explicit reconnect paths.

        Returns the Gateway-supplied time normalized to UTC.  Raises
        ``NotConnectedError`` or the original request error when unhealthy.
        """
        if self._ib is None or not self._connected or not self._ib.isConnected():
            raise NotConnectedError(
                "IbkrBroker has no active API connection; liveness probe will not reconnect"
            )

        request_timeout = timeout if timeout is not None else self.DEFAULT_LIVENESS_TIMEOUT_S

        # ib-async's ``reqCurrentTimeAsync`` is a regular function returning
        # an Awaitable (rather than an ``async def``).  Calling it outside the
        # transport-owning loop binds its Future to the wrong loop, so wrap the
        # invocation itself in a coroutine before handing it to _await_async.
        # Test stubs injected without a dedicated loop use the sync fallback.
        request_async = getattr(self._ib, "reqCurrentTimeAsync", None)
        if self._ib_loop is not None and callable(request_async):

            async def _request_current_time() -> Any:
                return await request_async()

            gateway_time = self._await_async(_request_current_time(), timeout=request_timeout)
        else:
            request_sync = getattr(self._ib, "reqCurrentTime", None)
            if not callable(request_sync):
                raise BrokerError("IBKR client does not support reqCurrentTime liveness probes")
            # Non-retrying by design; see this method's docstring.
            gateway_time = self._call_with_timeout("reqCurrentTime", request_sync, request_timeout)

        if not isinstance(gateway_time, datetime):
            raise BrokerError(
                "IBKR reqCurrentTime returned an invalid response; authenticated session is not usable"
            )
        if gateway_time.tzinfo is None:
            return gateway_time.replace(tzinfo=timezone.utc)
        return gateway_time.astimezone(timezone.utc)

    def get_positions_strict(self, *, timeout: float | None = None) -> list[Position]:
        """Read a fresh position snapshot without any recovery side effects.

        This is deliberately narrower than :meth:`get_positions`.  Live
        startup needs to know that a real position request completed before
        it arms an execution scheduler, but it must not turn a failed 2FA or
        login into an automatic reconnect/restart storm.  Therefore this
        path never calls ``_ensure_connected`` or ``_bounded``; in
        particular, it cannot invoke ``_reconnect_session`` or
        ``_trigger_gateway_restart``.

        ``reqPositionsAsync`` is a one-shot request that completes at
        ``positionEnd``.  Unlike the adapter's normal ``portfolio()`` /
        ``positions()`` cache reads, it proves that the transport-owning
        event loop received a current positions response.  It is intended
        only for strict live bootstrap preflight; normal runner reads keep
        their existing self-healing behaviour.
        """
        if self._ib is None or not self._connected or not self._ib.isConnected():
            raise NotConnectedError(
                "IbkrBroker has no active API connection; strict position read will not reconnect"
            )
        if self._ib_loop is None:
            # A real ib-async transport must be owned by the dedicated loop.
            # Running a request on a transient loop would recreate the very
            # cross-loop false timeout this preflight is intended to avoid.
            raise NotConnectedError(
                "IbkrBroker has no transport loop; strict position read will not reconnect"
            )

        request_async = getattr(self._ib, "reqPositionsAsync", None)
        if not callable(request_async):
            raise BrokerError(
                "IBKR client does not support reqPositionsAsync strict position reads"
            )
        request_timeout = timeout if timeout is not None else self.DEFAULT_LIVENESS_TIMEOUT_S

        async def _request_positions() -> Any:
            # Call the non-coroutine ib-async method *inside* the transport
            # loop: it creates a Future associated with that loop.
            return await request_async()

        try:
            raw = self._await_async(_request_positions(), timeout=request_timeout)
        except _TIMEOUT_ERRORS as e:
            raise BrokerTimeoutError(
                "IBKR reqPositions strict preflight timed out after "
                f"{request_timeout:.0f}s — refusing to start without a fresh position read"
            ) from e

        out: list[Position] = []
        for position in raw or []:
            instrument = _ibkr_contract_to_instrument(position.contract)
            out.append(
                Position(
                    instrument=instrument,
                    quantity=float(position.position),
                    avg_price=float(position.avgCost) / max(instrument.multiplier, 1.0),
                )
            )
        return out

    # Hard per-call timeout for IBKR Gateway requests. Gateway can be
    # connected at the TCP layer while its broker session is dead, in which
    # case API calls hang forever — exactly what we lived through earlier.
    # 30 seconds is generous for healthy gateways, draconian for broken ones.
    DEFAULT_API_TIMEOUT_S: float = 30.0

    @staticmethod
    def _run(coro: Any) -> Any:
        """Run an awaitable from synchronous code. Reuses the running loop
        when called inside one (notebooks, the live runner)."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        return asyncio.run_coroutine_threadsafe(coro, loop).result()

    def _bounded(self, what: str, fn: Any, *, timeout: float | None = None) -> Any:
        """Run a synchronous ib-async call under a thread-based timeout.

        ib-async's sync API blocks on its internal event loop. If that loop
        is wedged (broker session dead, gateway not responsive), the call
        hangs indefinitely. We dispatch into a worker thread and reap with
        a hard timeout — on expiry, attempt ONE auto-reconnect + retry. If
        that also fails, raise ``BrokerTimeoutError`` so the cycle aborts
        cleanly instead of silently waiting hours.

        Self-heal rationale: IBKR Gateway routinely drops its server-side
        session (Error 1100 in the IBKR API). The gateway recovers in
        seconds, but our existing client connection thinks it's still
        live and every API call hangs until the local 30s timeout. A
        single reconnect-and-retry transparently rides through these
        transient session drops without operator intervention.

        IMPORTANT: do not use ThreadPoolExecutor as a context manager here.
        The default ``__exit__`` calls ``shutdown(wait=True)`` which blocks
        waiting for the still-running wedged task to complete — that defeats
        the entire timeout. We explicitly ``shutdown(wait=False)`` so the
        leaked thread can die in the background (the GC will eventually
        clean it up; the cost is one dead Python thread per IBKR wedge,
        which is acceptable until the operator restarts the gateway).
        """
        try:
            return self._call_with_timeout(what, fn, timeout)
        except BrokerTimeoutError as first_err:
            # Try one reconnect + retry before surrendering. Most "wedged
            # gateway" symptoms come from a dead session that recovers on a
            # fresh connection. We protect against reconnect storms by
            # only attempting once per call.
            logger.bind(broker=self.name).warning(
                f"{what} timed out; attempting one auto-reconnect + retry"
            )
            try:
                self._reconnect_session()
            except Exception as reconnect_err:
                logger.bind(broker=self.name).exception(
                    f"auto-reconnect failed during {what}: {reconnect_err!r}"
                )
                self._trigger_gateway_restart(reason=f"reconnect failed during {what}")
                raise first_err from None
            try:
                return self._call_with_timeout(what, fn, timeout)
            except BrokerTimeoutError:
                # Second timeout after fresh CLIENT-side connect — the
                # gateway's IBKR session is genuinely dead even though TCP
                # is alive. Only a container restart fixes this. Trigger
                # the restart, then re-raise so this cycle aborts cleanly;
                # the next cycle will land on a fresh gateway.
                logger.bind(broker=self.name).warning(
                    f"{what} still timing out after reconnect — triggering gateway restart"
                )
                self._trigger_gateway_restart(reason=f"{what} timed out twice")
                raise

    # Gateway-container name for the docker API call. Matches docker-compose.yml.
    _GATEWAY_CONTAINER_NAME: str = "ibkr-gateway"
    # Default location of the docker daemon socket inside the trader container.
    # docker-compose mounts /var/run/docker.sock here.
    _DOCKER_SOCKET_PATH: str = "/var/run/docker.sock"

    def _trigger_gateway_restart(self, *, reason: str) -> None:
        """Restart the gateway container by talking to the docker daemon
        directly via the unix socket (Python stdlib — no docker CLI needed).

        Requires the docker socket to be mounted into the trader container
        (see docker-compose.yml). Disable by setting env
        ``ENABLE_GATEWAY_AUTO_RESTART=false`` in .env.

        Why we do this from the trader: the gateway's TCP port can stay
        open while its IBKR API session is dead. Our compose-level TCP
        healthcheck doesn't see that — only the trader does, because only
        the trader makes real API calls. So the trader is the right
        owner of the "session is dead, restart the container" decision.

        Safe to call repeatedly: each call is rate-limited to one restart
        per ``_RESTART_COOLDOWN_S`` so a bad cycle can't trigger restart
        storms. On failure (socket missing, container not found) we log
        and continue — the cycle is already aborting.
        """
        import os
        import time

        if os.environ.get("ENABLE_GATEWAY_AUTO_RESTART", "true").lower() in {"false", "0", "no"}:
            logger.bind(broker=self.name).info(
                "gateway auto-restart disabled (ENABLE_GATEWAY_AUTO_RESTART=false)"
            )
            return

        now = time.monotonic()
        last = getattr(self, "_last_restart_ts", 0.0)
        if now - last < self._RESTART_COOLDOWN_S:
            elapsed = now - last
            logger.bind(broker=self.name).info(
                f"gateway restart suppressed (last one was {elapsed:.0f}s ago, "
                f"cooldown {self._RESTART_COOLDOWN_S:.0f}s)"
            )
            return

        if not os.path.exists(self._DOCKER_SOCKET_PATH):
            logger.bind(broker=self.name).warning(
                f"docker.sock not mounted at {self._DOCKER_SOCKET_PATH}; "
                "cannot self-restart gateway. Add the bind-mount to docker-compose.yml "
                "or run `docker compose restart ib-gateway` manually from the host."
            )
            return

        logger.bind(broker=self.name).warning(
            f"triggering docker restart of {self._GATEWAY_CONTAINER_NAME} — reason: {reason}"
        )
        try:
            self._docker_restart_via_socket(self._GATEWAY_CONTAINER_NAME)
        except Exception:
            logger.bind(broker=self.name).exception(
                f"docker restart of {self._GATEWAY_CONTAINER_NAME} failed"
            )
            return

        self._last_restart_ts = now
        logger.bind(broker=self.name).info(
            "gateway restart issued; container will be back in ~90s. "
            "Next cycle should land on a fresh session."
        )

    def _docker_restart_via_socket(self, container_name: str, timeout: float = 30.0) -> None:
        """POST /containers/<name>/restart against the docker unix socket.

        Stdlib-only (http.client + socket). Cleaner than shelling out to
        the docker CLI — no extra binary in the image. Raises on any
        non-2xx response or transport error; caller logs.
        """
        import http.client
        import socket as _socket

        class _UDSConnection(http.client.HTTPConnection):
            """HTTPConnection that talks over a unix domain socket instead of TCP."""

            def __init__(self, sock_path: str, timeout: float) -> None:
                super().__init__("localhost", timeout=timeout)
                self._sock_path = sock_path

            def connect(self) -> None:  # type: ignore[override]
                s = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
                s.settimeout(self.timeout)
                s.connect(self._sock_path)
                self.sock = s

        conn = _UDSConnection(self._DOCKER_SOCKET_PATH, timeout=timeout)
        try:
            # t=10 → docker SIGTERMs the container, waits up to 10s for graceful
            # exit, then SIGKILLs. Gateway responds to TERM cleanly so 10s is fine.
            conn.request("POST", f"/containers/{container_name}/restart?t=10")
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")[:300]
            if resp.status >= 300:
                raise RuntimeError(f"docker API returned {resp.status} {resp.reason}: {body}")
        finally:
            conn.close()

    # Rate-limit gateway restarts. Repeated triggers within this window are
    # suppressed — protects against restart storms when many things are
    # failing at once (e.g. multiple cycles queued during a gateway outage).
    _RESTART_COOLDOWN_S: float = 180.0

    def _call_with_timeout(self, what: str, fn: Any, timeout: float | None) -> Any:
        """Inner: one bounded call, no retry.

        Two paths:

        * **Async-aware path** — if ``fn`` is an ib-async sync wrapper
          like ``self._ib.accountSummary`` (which has a real coroutine
          sibling ``self._ib.accountSummaryAsync``), we MUST run the
          coroutine on the loop that owns the transport. Calling the
          sync wrapper from a worker thread creates a fresh per-thread
          event loop, sends the request on that loop, and waits forever
          for a response that arrives on a different loop — the 30s
          "timeout" we saw in prod was this, not a real broker hang.

        * **Direct path** — for cached reads (``positions``, ``fills``,
          ``openTrades``, ``accountValues``) and fire-and-forget sends
          (``placeOrder``, ``cancelOrder``), no awaiting happens
          internally. We run them on a ThreadPoolExecutor purely for
          the hard timeout escape hatch.
        """
        import concurrent.futures
        from concurrent.futures import ThreadPoolExecutor
        from concurrent.futures import TimeoutError as FutTimeout

        timeout = timeout if timeout is not None else self.DEFAULT_API_TIMEOUT_S

        async_fn = self._async_variant(fn)
        if async_fn is not None and self._ib_loop is not None:
            try:
                return self._await_async(async_fn(), timeout=timeout)
            except (asyncio.TimeoutError, concurrent.futures.TimeoutError) as e:
                raise BrokerTimeoutError(
                    f"IBKR {what} timed out after {timeout:.0f}s — gateway likely "
                    "has a dead broker session (try restarting ib-gateway container)"
                ) from e

        ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"ibkr-{what}")
        try:
            future = ex.submit(fn)
            try:
                return future.result(timeout=timeout)
            except FutTimeout as e:
                raise BrokerTimeoutError(
                    f"IBKR {what} timed out after {timeout:.0f}s — gateway likely "
                    "has a dead broker session (try restarting ib-gateway container)"
                ) from e
        finally:
            ex.shutdown(wait=False)

    def _async_variant(self, fn: Any) -> Any | None:
        """If ``fn`` is an ib-async sync method with an ``*Async``
        sibling, return that sibling. Otherwise return None.

        We use this so callers can keep passing the familiar sync
        bindings (``self._ib.accountSummary``) while the broker quietly
        routes them through the proper async-on-the-right-loop path.
        """
        name = getattr(fn, "__name__", None)
        bound_to = getattr(fn, "__self__", None)
        if not name or bound_to is None or name.endswith("Async"):
            return None
        if bound_to is not self._ib:
            return None
        async_method = getattr(self._ib, name + "Async", None)
        if async_method is None or not asyncio.iscoroutinefunction(async_method):
            return None
        return async_method

    def _reconnect_session(self) -> None:
        """Force a fresh handshake after a session drop.

        After a gateway bounce ib-async's ``isConnected()`` can briefly
        report True while the TCP teardown propagates. If we route
        through ``connect()`` it short-circuits on that stale True and
        no real ``connectAsync`` runs — the next API call then dies
        with ``ConnectionError: Not connected``. We instead disconnect
        explicitly and call ``connectAsync`` directly so the handshake
        runs unconditionally — and on the ib-loop thread so the new
        transport is bound to the same loop our other calls use.
        """
        import contextlib

        with contextlib.suppress(Exception):
            self.disconnect()
        self._connected = False

        if self._ib is None:
            # Cold start (no prior IB instance) — defer to the normal
            # connect() path which lazy-imports and instantiates IB.
            self.connect()
            return

        self._await_async(
            self._ib.connectAsync(self._host, self._port, clientId=self._client_id),
            timeout=60.0,
        )
        self._connected = True
        logger.bind(broker=self.name).info(
            f"reconnected ibkr@{self._host}:{self._port} client_id={self._client_id}"
        )

    def _contract(self, instrument: Instrument) -> Any:
        from ib_async import Crypto, Forex, Future, Stock  # lazy import

        if instrument.asset_class == AssetClass.FX:
            return Forex(instrument.symbol)
        if instrument.asset_class in (AssetClass.EQUITY, AssetClass.ETF):
            return Stock(
                symbol=instrument.symbol,
                exchange=instrument.exchange or "SMART",
                currency=instrument.currency,
            )
        if instrument.asset_class == AssetClass.CRYPTO:
            return Crypto(instrument.symbol, exchange=instrument.exchange or "PAXOS")
        if instrument.asset_class == AssetClass.FUTURE:
            return Future(
                symbol=instrument.symbol,
                exchange=instrument.exchange or "GLOBEX",
                currency=instrument.currency,
            )
        raise BrokerError(
            f"IbkrBroker does not yet support asset_class={instrument.asset_class.value}"
        )

    def _build_ib_order(self, order: Order) -> Any:
        from ib_async import Order as IbOrder  # lazy import

        ib_order = IbOrder()
        ib_order.action = _OUR_TO_IBKR_ACTION[order.side]
        ib_order.totalQuantity = order.quantity
        ib_order.orderType = _OUR_TO_IBKR_ORDER_TYPE[order.order_type]
        if order.limit_price is not None:
            ib_order.lmtPrice = order.limit_price
        if order.stop_price is not None:
            ib_order.auxPrice = order.stop_price
        ib_order.tif = order.tif.value
        # Stamp our client_order_id so we can correlate IBKR's permId back to it.
        ib_order.orderRef = order.client_order_id
        return ib_order

    # ------------------------------------------------------------- orders

    def _prepare_submission(self, order: Order) -> tuple[Any, Any]:
        """The pre-send half of ``submit_order``. Writes nothing to the broker."""
        self._ensure_connected()
        # Defense-in-depth: even though the CLI checks ``is_live_armed`` once
        # at runner start, a long-running process can have its environment
        # drift (operator edits .env, container is rebuilt with new vars).
        # We re-check on EVERY order so the live gate can't be bypassed by
        # an in-process flag flip. The CLI-side check still stands as the
        # first line of defense; this is the last.
        if self._is_live_port() and not settings.is_live_armed():
            raise BrokerError(
                "live trading not armed — refusing to submit order. Set "
                "TRADING_ENV=live and ALLOW_LIVE_TRADING=true in .env to enable."
            )
        self._assert_account_matches_env()
        return self._contract(order.instrument), self._build_ib_order(order)

    def submit_order(self, order: Order) -> Order:
        # Everything up to ``placeOrder`` is local or read-only: connecting,
        # the live gate, the account check, building the contract. A failure
        # here means the order never left this process, and the caller must
        # be able to tell that apart from a lost acknowledgement — see
        # ``OrderNotSentError``.
        try:
            contract, ib_order = self._prepare_submission(order)
        except OrderNotSentError:
            raise
        except Exception as e:
            kind = (
                OrderNotSentDisconnectedError
                if isinstance(e, NotConnectedError)
                else OrderNotSentError
            )
            raise kind(
                f"{order.side.value} {order.quantity:g} {order.instrument.symbol} was not sent "
                f"to IBKR: {type(e).__name__}: {e}"
            ) from e
        # placeOrder is fire-and-forget; the trade-status update arrives
        # async. Bound it — but NEVER auto-retry (external review,
        # 2026-07-15): a timeout does not mean the order failed to reach
        # IBKR, and _bounded's reconnect-and-retry would re-send it,
        # potentially duplicating a live order. Reads are safe to retry;
        # writes are not. On timeout the cycle preserves the open ledger
        # row for reconciliation and halts the batch: lack of an
        # acknowledgement is not evidence of a rejected order.
        trade = self._call_with_timeout(
            "placeOrder", lambda: self._ib.placeOrder(contract, ib_order), None
        )
        logger.bind(broker=self.name, symbol=order.instrument.symbol).info(
            f"submitted {order.side.value} {order.quantity} {order.instrument.symbol} "
            f"as {order.order_type.value}"
        )
        # Best-effort: check whether the gateway rejected the order
        # synchronously (most commonly: insufficient buying power, bad
        # contract, market closed in non-LRPO mode). If trade.log has any
        # 'Reject' entries within the first second, surface them. We
        # don't WAIT for the trade to settle — that's still async.
        try:
            import time

            time.sleep(0.5)
            rejected = self._extract_reject_reason(trade)
            if rejected:
                raise BrokerError(
                    f"IBKR rejected {order.side.value} {order.quantity} "
                    f"{order.instrument.symbol}: {rejected}"
                )
        except BrokerError:
            raise
        except Exception:
            # Don't let log parsing fail order submission.
            pass
        return order

    @staticmethod
    def _extract_reject_reason(trade: Any) -> str | None:
        """Pull out the first explicit reject/error reason from an
        ib-async Trade object. Returns None if there's no rejection."""
        log = getattr(trade, "log", None) or []
        for entry in log:
            status = (getattr(entry, "status", "") or "").lower()
            msg = getattr(entry, "message", None) or getattr(entry, "errorMessage", None)
            if not msg:
                continue
            if "reject" in status or "cancelled" in status:
                return str(msg)[:300]
        order_status = getattr(getattr(trade, "orderStatus", None), "status", "").lower()
        if order_status in ("apicancelled", "cancelled", "inactive", "rejected"):
            why = getattr(trade.orderStatus, "whyHeld", "") or ""
            return f"status={order_status} whyHeld={why}"[:300]
        return None

    def get_open_orders(self) -> list[Order]:
        """Working (unfilled) orders from IBKR's openTrades — the ground
        truth across every submission path (cycle, guard closes, manual
        commands). Quantity is the REMAINING size where IBKR reports it,
        so partially filled orders net correctly."""
        self._ensure_connected()
        open_trades = self._bounded("openTrades", self._ib.openTrades)
        return self._orders_from_open_trades(open_trades)

    def get_open_orders_for_reconciliation(self) -> list[Order]:
        """A retirement needs a fresh broker reply, not the openTrades cache."""
        trades = self._strict_request("working orders", "reqAllOpenOrdersAsync")
        return self._orders_from_open_trades(trades, strict=True)

    def _orders_from_open_trades(self, open_trades: Any, *, strict: bool = False) -> list[Order]:
        out: list[Order] = []
        for trade in open_trades:
            try:
                instrument = _ibkr_contract_to_instrument(trade.contract)
                remaining = float(
                    getattr(getattr(trade, "orderStatus", None), "remaining", 0.0)
                    or getattr(trade.order, "totalQuantity", 0.0)
                )
                if remaining <= 0:
                    continue
                out.append(
                    Order(
                        client_order_id=str(
                            getattr(trade.order, "orderRef", "")
                            or f"broker-{getattr(trade.order, 'orderId', '?')}"
                        ),
                        instrument=instrument,
                        side=Side.BUY if str(trade.order.action).upper() == "BUY" else Side.SELL,
                        quantity=remaining,
                        order_type=OrderType.MARKET,
                        tif=TimeInForce.DAY,
                        created_at=datetime.now(tz=timezone.utc),
                    )
                )
            except Exception:
                if strict:
                    raise BrokerError(
                        "could not interpret a broker working order; retirement blocked"
                    ) from None
                logger.bind(broker=self.name).exception("get_open_orders: skipping trade")
        return out

    def cancel_order(self, client_order_id: str) -> None:
        """Cancel a working order. Raises if nothing was cancelled.

        Two bugs used to live here, and they compounded.

        Matching was on ``orderRef`` alone. ``get_open_orders`` — what
        ``/orders`` shows the operator — falls back to ``broker-{orderId}``
        for any order without an orderRef, i.e. anything placed in TWS by
        hand or by an older build. So the operator was shown an id that
        ``cancel_order`` could not possibly match.

        And a miss was a silent no-op, logged at warning level, while
        ``_h_cancel_order`` returned ``{"cancelled": True}`` regardless.
        The operator got a green tick for an order that was still working.

        That closes a loop with the sell clamp added 2026-08-07, which
        tells the operator to "cancel the working order first" — advice
        that would have failed silently and left them stuck.
        """
        self._ensure_connected()
        open_trades = self._bounded("openTrades", self._ib.openTrades)
        seen: list[str] = []
        for trade in open_trades:
            order = trade.order
            ref = str(getattr(order, "orderRef", "") or "")
            oid = str(getattr(order, "orderId", "") or "")
            perm = str(getattr(order, "permId", "") or "")
            # Every id this order could plausibly be addressed by — the
            # synthesized form is the one /orders actually displays.
            aliases = {ref, oid, perm, f"broker-{oid}"} - {""}
            seen.extend(sorted(aliases))
            if client_order_id in aliases:
                self._bounded("cancelOrder", lambda t=trade: self._ib.cancelOrder(t.order))
                logger.bind(broker=self.name).info(f"cancelled {client_order_id!r}")
                return
        raise BrokerError(
            f"nothing cancelled — no working order matches {client_order_id!r}. "
            f"It has probably already filled or been cancelled. "
            f"Currently working: {sorted(set(seen)) or 'none'}"
        )

    # ------------------------------------------------------------- state

    def get_positions(self) -> list[Position]:
        self._ensure_connected()
        # portfolio() over positions(): both list holdings, but only
        # portfolio items carry unrealizedPNL/realizedPNL. positions()
        # left every snapshot with unrealized_pnl=0.0, which made the
        # dashboard's PnL cards and attribution read $0 forever
        # (bug found 2026-07-09). positions() remains the fallback for
        # the brief post-connect window before portfolio updates arrive.
        raw_pf = self._bounded("portfolio", self._ib.portfolio)
        out: list[Position] = []
        if raw_pf:
            for it in raw_pf:
                instrument = _ibkr_contract_to_instrument(it.contract)
                out.append(
                    Position(
                        instrument=instrument,
                        quantity=float(it.position),
                        avg_price=float(it.averageCost) / max(instrument.multiplier, 1.0),
                        realized_pnl=float(getattr(it, "realizedPNL", 0.0) or 0.0),
                        unrealized_pnl=float(getattr(it, "unrealizedPNL", 0.0) or 0.0),
                    )
                )
            return out
        raw = self._bounded("positions", self._ib.positions)
        for p in raw:
            instrument = _ibkr_contract_to_instrument(p.contract)
            out.append(
                Position(
                    instrument=instrument,
                    quantity=float(p.position),
                    avg_price=float(p.avgCost) / max(instrument.multiplier, 1.0),
                )
            )
        return out

    def get_account(self) -> AccountSnapshot:
        self._ensure_connected()
        ts = datetime.now(tz=timezone.utc)
        # Try the structured summary first; fall back to TWS-side accountValues.
        cash = 0.0
        equity = 0.0
        # Collect every plausible base-currency hint we see and pick at the
        # end. Different tags carry the currency differently: NetLiquidation
        # is normally per-account (base ccy), but during a gateway wedge it
        # can come through with currency=None. AvailableFunds and
        # TotalCashValue are also base-currency-only in IBKR's schema.
        # Voting across multiple tags is much more robust than relying on
        # one row whose currency attribute might be missing.
        currency_votes: dict[str, int] = {}
        summary = self._bounded("accountSummary", self._ib.accountSummary)
        for row in summary:
            tag = getattr(row, "tag", None)
            try:
                val = float(getattr(row, "value", 0.0))
            except (TypeError, ValueError):
                continue
            if tag == "TotalCashValue":
                cash = val
            elif tag == "NetLiquidation":
                equity = val
            # Base-currency candidates: only tags IBKR reports against the
            # account's base. CashBalance / AccruedCash come per-currency
            # and would skew the vote toward whichever currency happens to
            # appear first.
            if tag in ("NetLiquidation", "AvailableFunds", "TotalCashValue"):
                ccy = getattr(row, "currency", None)
                if ccy and ccy != "BASE":
                    currency_votes[str(ccy)] = currency_votes.get(str(ccy), 0) + 1
        base_currency = (
            max(currency_votes.items(), key=lambda kv: kv[1])[0] if currency_votes else "USD"
        )
        positions = {p.instrument.key: p for p in self.get_positions()}
        # Per-currency cash MUST ride along on the snapshot: the risk
        # manager's no-margin check reads account.cash_by_currency and,
        # when it's empty, falls back to {base_currency: cash}. On a
        # CHF-base account buying USD stocks that fallback sees zero USD
        # forever, so every cycle is rejected at full basket notional —
        # and FX conversions can't fix it because the check never sees
        # the USD side (June 2026 incident: 3+ weeks of refused cycles).
        # Best-effort: a failed accountValues read leaves the dict empty,
        # which keeps the old (conservative) fallback behaviour.
        cash_by_currency: dict[str, float] = {}
        try:
            cash_by_currency = self.get_balances()
        except Exception as e:
            logger.bind(broker=self.name).warning(
                f"get_balances failed in get_account ({type(e).__name__}: {e!r}); "
                "cash_by_currency left empty — no-margin check will use base-ccy fallback"
            )
        return AccountSnapshot(
            ts=ts,
            cash=cash,
            equity=equity,
            positions=positions,
            base_currency=base_currency,
            cash_by_currency=cash_by_currency,
        )

    # --------------------------------------------------------------- FX

    def get_balances(self) -> dict[str, float]:
        r"""Return per-currency cash balances from the account.

        Used by the Telegram ``/balances`` command and as a pre-flight
        check before placing FX-converted orders. We aggregate
        ``CashBalance`` rows from ``accountValues``; the same currency
        may appear multiple times across accounts so we sum.
        """
        self._ensure_connected()
        raw = self._bounded("accountValues", self._ib.accountValues)
        # One value per (account, currency). IBKR may send the same ledger
        # line both bare and ``$LEDGER-``-prefixed; summing both would
        # double the cash. The bare row wins when both are present.
        plain: dict[tuple[str, str], float] = {}
        ledger: dict[tuple[str, str], float] = {}
        for row in raw:
            name, prefixed = _ledger_tag(row)
            if name != "CashBalance":
                continue
            ccy = getattr(row, "currency", None) or "BASE"
            try:
                amount = float(getattr(row, "value", 0.0))
            except (TypeError, ValueError):
                continue
            key = (str(getattr(row, "account", "") or ""), str(ccy))
            (ledger if prefixed else plain)[key] = amount
        out: dict[str, float] = {}
        for (_account, ccy), amount in {**ledger, **plain}.items():
            out[ccy] = out.get(ccy, 0.0) + amount
        return out

    def get_fx_rates(self) -> dict[str, float]:
        r"""Base-currency units per 1 unit of each foreign currency, from
        the account's ``ExchangeRate`` rows (IBKR publishes one per
        currency it holds or marks, quoted INTO the base currency — on a
        CHF account the USD row is ~0.81). Free, no market-data lines.
        Used by the risk manager so a 10% target weight means 10% of
        base-currency equity even when the instrument trades in USD
        (sizing was off by the USDCHF factor before 2026-07-14)."""
        self._ensure_connected()
        raw = self._bounded("accountValues", self._ib.accountValues)
        plain: dict[str, float] = {}
        ledger: dict[str, float] = {}
        currencies: set[str] = set()
        for row in raw:
            ccy = getattr(row, "currency", None)
            if ccy and ccy != "BASE":
                currencies.add(str(ccy))
            name, prefixed = _ledger_tag(row)
            if name != "ExchangeRate":
                continue
            if not ccy or ccy == "BASE":
                continue
            try:
                rate = float(getattr(row, "value", 0.0))
            except (TypeError, ValueError):
                continue
            if rate > 0:
                (ledger if prefixed else plain)[str(ccy)] = rate
        out = {**ledger, **plain}
        # Say so ONCE when the account plainly holds foreign currencies
        # but no rate could be read: on 2026-12-18 a renamed tag left this
        # dict empty for days and the only symptom was a generic
        # "No FX rate for pinned holdings" downstream.
        foreign = sorted(c for c in currencies if c not in out)
        if raw and len(currencies) > 1 and foreign and not getattr(self, "_fx_shape_warned", False):
            self._fx_shape_warned = True
            sample = sorted({str(getattr(r, "tag", "")) for r in raw})[:12]
            logger.bind(broker=self.name).warning(
                f"get_fx_rates: no ExchangeRate for {foreign} in {len(raw)} accountValues rows; "
                f"tags seen include {sample}"
            )
        return out

    # NOTE: ``get_fx_rate(base, quote)`` used to live here — a yfinance
    # reference lookup whose docstring said it existed "for showing rates
    # to the operator before they confirm a conversion". Nothing called
    # it. The bot's ``/fx-rate`` reimplements the same yfinance query
    # inline, so this was a second copy of live code with no callers.
    # Removed 2026-08-07; ``/fx-rate`` is the surviving implementation.

    def convert_currency(self, *, from_ccy: str, to_ccy: str, from_amount: float) -> dict[str, Any]:
        r"""Spend ``from_amount`` of ``from_ccy`` at market to receive ``to_ccy``.

        Submits a market order on IDEALPRO. We use IBKR's ``cashQty`` so the
        operator can specify exactly how much of the source currency to
        spend, rather than computing a target quantity from a stale rate.

        Returns a dict with submission details; the actual fill comes
        back asynchronously and is captured by the next account snapshot.
        """
        from ib_async import Forex
        from ib_async import Order as IbOrder

        if from_ccy == to_ccy:
            raise BrokerError(f"from_ccy and to_ccy are identical ({from_ccy})")
        if from_amount <= 0:
            raise BrokerError(f"from_amount must be > 0, got {from_amount}")

        # IBKR Forex contract convention: USD comes before CHF/JPY/CAD;
        # EUR before USD/JPY/GBP/CHF; GBP before USD/JPY/CHF. We pick the
        # pair whose base/quote sides we recognise, then decide direction.
        pair_base, pair_quote = _fx_pair_for(from_ccy, to_ccy)
        contract = Forex(pair_base + pair_quote)

        ib_order = IbOrder()
        ib_order.orderType = "MKT"
        ib_order.tif = "DAY"
        if from_ccy == pair_quote:
            # Spending the quote side → buying the base.
            ib_order.action = "BUY"
            ib_order.cashQty = float(from_amount)
        else:
            # Spending the base side → selling it.
            ib_order.action = "SELL"
            ib_order.totalQuantity = float(from_amount)

        # _call_with_timeout, NOT _bounded. _bounded reconnects and RETRIES
        # on timeout, which is right for reads and wrong for every write:
        # a timeout does not mean the order failed to reach IBKR, so a
        # retry can convert twice. submit_order has said so since
        # 2026-07-15; this path was missed.
        #
        # A doubled conversion is worse than a doubled equity order,
        # because it does not merely overshoot a position — it can drive
        # the source currency negative, and with
        # MAX_MARGIN_BORROWING_PCT=0.0 a negative balance makes the risk
        # manager reject every subsequent basket. That is the shape of the
        # June 2026 incident: three weeks of refused cycles.
        self._assert_account_matches_env()
        trade = self._call_with_timeout(
            f"placeOrder-fx-{pair_base}{pair_quote}",
            lambda: self._ib.placeOrder(contract, ib_order),
            None,
        )
        logger.bind(broker=self.name).info(
            f"FX order: {ib_order.action} {pair_base}{pair_quote} "
            f"(spending {from_amount} {from_ccy} → {to_ccy})"
        )

        # Wait briefly for the broker to acknowledge — IBKR FX rejections
        # are common (below IdealPro minimum, currency leverage, etc.) and
        # arrive within a few seconds *after* placeOrder returns. Without
        # this poll we report "submitted" to Telegram even when the order
        # was immediately rejected, leaving the operator misled. We poll
        # for up to ~5s; if no terminal status by then we return as-before
        # (the trade is still in flight and the next cycle's get_fills
        # will surface it).
        rejected = self._poll_for_fx_rejection(trade, timeout_s=5.0)
        if rejected:
            raise BrokerError(
                f"IBKR rejected FX {ib_order.action} {pair_base}{pair_quote} "
                f"(spending {from_amount} {from_ccy} → {to_ccy}): {rejected}"
            )

        return {
            "pair": pair_base + pair_quote,
            "action": ib_order.action,
            "from_ccy": from_ccy,
            "to_ccy": to_ccy,
            "from_amount": float(from_amount),
        }

    def _poll_for_fx_rejection(self, trade: Any, *, timeout_s: float) -> str | None:
        """Poll a Trade object briefly for a terminal rejection.

        Reuses ``_extract_reject_reason``'s parsing, but loops so we catch
        async rejections that arrive after placeOrder returns. Returns the
        reject reason if found within ``timeout_s``, else None.
        """
        import time

        deadline = time.monotonic() + timeout_s
        last_reason: str | None = None
        while time.monotonic() < deadline:
            try:
                last_reason = self._extract_reject_reason(trade)
            except Exception:
                last_reason = None
            if last_reason:
                return last_reason
            time.sleep(0.25)
        return None

    # ------------------------------------------------ reconciliation reads
    #
    # ``get_fills`` reads ib-async's in-session ``fills()`` cache. The
    # gateway restarts nightly, so an order queued Friday after the close
    # and filled Monday at the open was invisible to every later reader
    # unless a cycle happened to reconcile inside that same session. These
    # two requests ask the gateway directly. Like the strict preflight they
    # never reconnect or restart anything: a bookkeeping job must not be
    # able to cause the outage it would then report.

    RECONCILE_TIMEOUT_S: float = 30.0

    def _strict_request(self, what: str, method: str, *args: Any) -> Any:
        if self._ib is None or not self._connected or not self._ib.isConnected():
            raise NotConnectedError(
                f"IbkrBroker has no active API connection; {what} will not reconnect"
            )
        if self._ib_loop is None:
            raise NotConnectedError(f"IbkrBroker has no transport loop; {what} will not reconnect")
        request_async = getattr(self._ib, method, None)
        if not callable(request_async):
            raise BrokerError(f"IBKR client does not support {method}")

        async def _run() -> Any:
            return await request_async(*args)

        try:
            return self._await_async(_run(), timeout=self.RECONCILE_TIMEOUT_S)
        except _TIMEOUT_ERRORS as e:
            raise BrokerTimeoutError(
                f"IBKR {what} timed out after {self.RECONCILE_TIMEOUT_S:.0f}s"
            ) from e

    def get_executions(self, *, since: datetime | None = None) -> list[Fill]:
        """Executions the gateway still holds, via ``reqExecutions``.

        An empty filter on purpose: IBKR's time-filter string format is
        timezone-ambiguous, and filtering client-side on aware datetimes
        cannot be misread.
        """
        raw = self._strict_request("execution history", "reqExecutionsAsync")
        return self._fills_from_ib(raw or [], since=since)

    def get_completed_orders(self) -> list[BrokerOrderReport]:
        """Orders the broker has finished with (filled, cancelled, expired)."""
        raw = self._strict_request("completed orders", "reqCompletedOrdersAsync", False)
        out: list[BrokerOrderReport] = []
        for trade in raw or []:
            order = getattr(trade, "order", None)
            ref = str(getattr(order, "orderRef", "") or "")
            if not ref:
                continue  # placed outside this system; nothing local to settle
            status_obj = getattr(trade, "orderStatus", None)
            status = str(getattr(status_obj, "status", "") or "") or str(
                getattr(getattr(trade, "orderState", None), "status", "") or ""
            )
            perm = getattr(order, "permId", None)
            # ib-async builds a completed order's OrderStatus from the status
            # string alone, so orderStatus.filled is 0 in production; the
            # executed size lives on the Order (filledQuantity).
            filled = 0.0
            for raw_qty in (
                getattr(status_obj, "filled", None),
                getattr(order, "filledQuantity", None),
            ):
                try:
                    q = float(raw_qty or 0.0)
                except (TypeError, ValueError):
                    continue
                if q < 1e300:  # ib-async uses UNSET_DOUBLE (1.7976931348623157e308)
                    filled = max(filled, q)
            out.append(
                BrokerOrderReport(
                    client_order_id=ref,
                    broker_order_id=str(perm) if perm else None,
                    status=status or "unknown",
                    filled_quantity=filled,
                )
            )
        return out

    def get_fills(self, *, since: datetime | None = None) -> list[Fill]:
        self._ensure_connected()
        raw = self._bounded("fills", self._ib.fills)
        return self._fills_from_ib(raw, since=since)

    @staticmethod
    def _fills_from_ib(raw: Any, *, since: datetime | None) -> list[Fill]:
        out: list[Fill] = []
        for f in raw:
            exec_ = f.execution
            report = getattr(f, "commissionReport", None)
            ts = getattr(exec_, "time", None)
            if ts is None:
                continue
            if since is not None and ts < since:
                continue
            # ib-async's Fill exposes contract/execution/commissionReport but
            # NOT a top-level .order — that was an earlier API. The orderRef
            # (our client_order_id) lives on the Execution itself; fall back
            # to the IBKR orderId if it's missing.
            out.append(
                Fill(
                    order_id=getattr(exec_, "orderRef", "") or str(getattr(exec_, "orderId", "")),
                    ts=ts,
                    quantity=float(exec_.shares),
                    price=float(exec_.price),
                    commission=float(getattr(report, "commission", 0.0) or 0.0),
                    commission_currency=(
                        str(getattr(report, "currency", "") or "").upper() or None
                    ),
                    venue=getattr(exec_, "exchange", None),
                    # IBKR's own id for this execution. Reconciliation
                    # re-reads a window of fills every cycle by design, so
                    # this is what stops the same execution being written
                    # to the ledger again on every pass.
                    exec_id=str(getattr(exec_, "execId", "") or "") or None,
                )
            )
        return out


def _fx_pair_for(a: str, b: str) -> tuple[str, str]:
    r"""Return the canonical ``(base, quote)`` IBKR Forex pair for two
    currencies, in either order.

    IBKR's convention: the more-conventional base currency comes first.
    USD is base in USDCHF / USDJPY / USDCAD; EUR is base in EURUSD;
    GBP is base in GBPUSD, etc. We don't try to cover every cross —
    just the handful that matter for a typical retail SP500 trader.
    """
    # Ordering: the currency that appears FIRST in this list is the base.
    priority = ["EUR", "GBP", "AUD", "NZD", "USD", "CAD", "CHF", "JPY"]
    a, b = a.upper(), b.upper()
    if a not in priority or b not in priority:
        raise BrokerError(f"unsupported FX pair: {a}/{b}")
    if priority.index(a) < priority.index(b):
        return a, b
    return b, a


def _ibkr_contract_to_instrument(contract: Any) -> Instrument:
    """Best-effort reverse mapping; the runner uses this to keep the broker's
    position view inside our type system.

    IDENTITY MATTERS (external review, 2026-07-15): ``Instrument.key``
    embeds the exchange when set. Position contracts usually carry no
    exchange, but OPEN-ORDER contracts are routed ``SMART`` — mapping
    that through produced keys like ``equity:SMART:INTC`` that never
    match the universe's ``equity:INTC``, silently defeating pending-
    order netting on real IBKR. For stocks the routing exchange carries
    no identity, so we DROP it; FX/futures keep theirs (it's part of
    the instrument there)."""
    sec_type = getattr(contract, "secType", "STK")
    asset_class_map = {
        "STK": AssetClass.EQUITY,  # NB: IBKR reports ETFs as STK too
        "ETF": AssetClass.ETF,
        "CASH": AssetClass.FX,
        "CRYPTO": AssetClass.CRYPTO,
        "FUT": AssetClass.FUTURE,
        "OPT": AssetClass.OPTION,
    }
    asset_class = asset_class_map.get(sec_type, AssetClass.EQUITY)
    exchange = getattr(contract, "exchange", None) or None
    if sec_type in ("STK", "ETF"):
        exchange = None  # routing venue, not identity — keep keys aligned
    return Instrument(
        symbol=contract.symbol if sec_type != "CASH" else f"{contract.symbol}{contract.currency}",
        asset_class=asset_class,
        exchange=exchange,
        currency=getattr(contract, "currency", "USD") or "USD",
        multiplier=float(getattr(contract, "multiplier", None) or 1.0),
    )


def new_client_order_id(prefix: str = "trd") -> str:
    """Convenience: short ID with millisecond timestamp and uuid suffix.

    IBKR truncates orderRef at 40 chars; this comes in well under that."""
    return f"{prefix}-{uuid.uuid4().hex[:12]}"
