"""Centralized, env-driven config.

We read defaults from ``.env`` (via pydantic-settings) and let YAML overrides
in ``config/*.yaml`` extend them for things that don't belong in env (universes,
strategy params).

Usage::

    from trading.core.config import settings
    print(settings.trading_env)
"""

from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]

TradingEnv = Literal["research", "paper", "live"]


class Settings(BaseSettings):
    """Process-wide settings. Frozen after instantiation."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        frozen=True,
    )

    # ---- Environment ----
    trading_env: TradingEnv = Field(default="research", alias="TRADING_ENV")

    # ---- IBKR ----
    ibkr_host: str = Field(default="127.0.0.1", alias="IBKR_HOST")
    ibkr_port: int = Field(default=7497, alias="IBKR_PORT")
    ibkr_client_id: int = Field(default=17, alias="IBKR_CLIENT_ID")

    # Live trading must be explicitly enabled in BOTH env flag and trading_env.
    allow_live_trading: bool = Field(default=False, alias="ALLOW_LIVE_TRADING")

    # ---- Data ----
    tiingo_api_key: str | None = Field(default=None, alias="TIINGO_API_KEY")
    polygon_api_key: str | None = Field(default=None, alias="POLYGON_API_KEY")

    # ---- Agents (LLM committee) ----
    anthropic_api_key: str | None = Field(default=None, alias="ANTHROPIC_API_KEY")
    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    agents_model: str | None = Field(default=None, alias="AGENTS_MODEL")
    # Keep the high-volume specialist tier independently configurable from
    # the decision tier.  The latter is deliberately more capable and gets
    # a larger output budget; an eight-person committee must not silently
    # inherit that cost on every routine observation.
    agents_model_frontier: str | None = Field(default=None, alias="AGENTS_MODEL_FRONTIER")
    # Ceilings, not budgets: output is billed as used. Opus 5.5 always
    # thinks and the ceiling covers thinking PLUS the answer; decision calls
    # already reached 6,200 tokens against the old 8,000 (2026-09-26).
    agents_max_tokens: int = Field(default=12_000, alias="AGENTS_MAX_TOKENS", ge=256, le=32_000)
    agents_frontier_max_tokens: int = Field(
        default=24_000, alias="AGENTS_FRONTIER_MAX_TOKENS", ge=256, le=64_000
    )
    agents_effort: Literal["low", "medium", "high"] = Field(default="medium", alias="AGENTS_EFFORT")
    agents_frontier_effort: Literal["low", "medium", "high"] = Field(
        default="high", alias="AGENTS_FRONTIER_EFFORT"
    )
    # 120 s since the specialists moved from Sonnet 5 to Opus 5.5, which is
    # the slower model; a timed-out voice is a silent seat at the committee.
    agents_timeout_s: float = Field(default=180.0, alias="AGENTS_TIMEOUT_S", ge=10.0, le=300.0)
    agents_frontier_timeout_s: float = Field(
        default=300.0, alias="AGENTS_FRONTIER_TIMEOUT_S", ge=10.0, le=300.0
    )
    # Hard dollar cap for the agent-PM sleeve IF/WHEN it is bridged into
    # the real order path (GO_LIVE.md §4). The $1M sim book deliberately
    # ignores this — it exists so the bridge, when built, sizes PM target
    # weights against min(PM_SLEEVE_CAPITAL_USD, allotted equity) and can
    # never grow the sleeve past what the operator explicitly allocated.
    pm_sleeve_capital_usd: float = Field(default=20_000.0, alias="PM_SLEEVE_CAPITAL_USD")

    # ---- Notifications ----
    telegram_bot_token: str | None = Field(default=None, alias="TELEGRAM_BOT_TOKEN")
    telegram_chat_id: str | None = Field(default=None, alias="TELEGRAM_CHAT_ID")
    # External dead-man's switch (e.g. a healthchecks.io check URL). The
    # runner pings it every few minutes; the external service alerts when the
    # pings stop. Every other alert originates inside the container, so a
    # dead VPS is otherwise silent. Unset = disabled.
    healthcheck_ping_url: str | None = Field(default=None, alias="HEALTHCHECK_PING_URL")

    # ---- Storage ----
    data_dir: Path = Field(default=PROJECT_ROOT / "data" / "parquet", alias="DATA_DIR")
    log_dir: Path = Field(default=PROJECT_ROOT / "logs", alias="LOG_DIR")
    state_dir: Path = Field(default=PROJECT_ROOT / "state", alias="STATE_DIR")

    # ---- Risk ----
    max_gross_exposure: float = Field(default=1.0, alias="MAX_GROSS_EXPOSURE")
    max_position_pct: float = Field(default=0.10, alias="MAX_POSITION_PCT")
    max_daily_loss_pct: float = Field(default=0.02, alias="MAX_DAILY_LOSS_PCT")
    max_drawdown_pct: float = Field(default=0.15, alias="MAX_DRAWDOWN_PCT")
    # Hard cap on margin borrowing. 0.0 = no margin allowed; orders that
    # would push any currency cash below 0 are rejected by the risk
    # manager. >0.0 allows up to that fraction of equity in margin debit.
    # Set to 0.0 explicitly for live trading from a CHF base account
    # buying USD-denominated stocks without an FX pre-trade.
    max_margin_borrowing_pct: float = Field(default=0.0, alias="MAX_MARGIN_BORROWING_PCT")
    # What to do when a basket costs more of some currency than the
    # account holds. False is the original all-or-nothing answer: reject
    # every order, including the sells, and tell the operator to go and
    # FX-convert by hand. True shrinks that currency's BUY orders
    # proportionally until they fit and lets the rest through — the same
    # thing a human would do with a basket that is 20% too big for the
    # wallet. The trim is always announced and, when approval is on, is
    # still shown on the card before anything is sent.
    fit_orders_to_cash: bool = Field(default=True, alias="FIT_ORDERS_TO_CASH")
    # No-trade band: skip an adjustment to an existing holding worth less
    # than this fraction of equity. 0.0 = off (every one-share drift
    # trades). Never applies to entries, exits or cap-driven sells — see
    # RiskLimits.min_rebalance_pct.
    min_rebalance_pct: float = Field(default=0.0, alias="MIN_REBALANCE_PCT", ge=0.0, le=0.05)
    # A stored daily-open baseline this far from actual equity is not a
    # loss — it is a baseline from another account, another currency, or
    # from before a deposit. The kill switch re-stamps and alerts instead
    # of halting. 0.5 = 50%, i.e. only the absurd. See risk/limits.py.
    baseline_sanity_divergence_pct: float = Field(
        default=0.5, alias="BASELINE_SANITY_DIVERGENCE_PCT", gt=0.0, le=10.0
    )
    # When true, every cycle pauses for operator approval via Telegram
    # before submitting orders. Default off in research/paper; flip on
    # alongside live trading.
    require_cycle_approval: bool = Field(default=False, alias="REQUIRE_CYCLE_APPROVAL")
    # Manual /buy, /sell, /close bypass the desk's risk limits on purpose
    # (they are the operator's own trades). They are still size-checked:
    # at or above CONFIRM_PCT of account equity the bot asks for an explicit
    # confirm; above MAX_PCT it refuses. An order it cannot size is treated
    # as large. /flatten and /resume always ask. /halt never does.
    manual_order_confirm_pct: float = Field(
        default=0.05, alias="MANUAL_ORDER_CONFIRM_PCT", ge=0.0, le=1.0
    )
    manual_order_max_pct: float = Field(default=0.50, alias="MANUAL_ORDER_MAX_PCT", gt=0.0, le=2.0)

    # A halt stops new exposure. It does not have to stop the desk from
    # reducing exposure. When true (the default), a `/cycle` run while the
    # risk manager is halted still builds the real basket, filters it down
    # to the orders that provably lower an existing position, and asks for
    # approval. Approval is mandatory on this path regardless of
    # REQUIRE_CYCLE_APPROVAL, and buys can never survive the filter. Set
    # false to go back to a hard information blackout while halted.
    allow_defensive_cycle_when_halted: bool = Field(
        default=True, alias="ALLOW_DEFENSIVE_CYCLE_WHEN_HALTED"
    )

    # ---- Agent PM execution bridge ----
    # Fraction of the account the Agent PM directs. The mechanical
    # strategy is scaled by (1 - this), so the two books sum to one
    # account rather than levering it. 0.0 keeps the PM advisory, which is
    # what it was from the day it was built — reaching the market must be
    # an explicit act, never a consequence of deploying.
    agent_pm_sleeve_pct: float = Field(default=0.0, alias="AGENT_PM_SLEEVE_PCT", ge=0.0, le=1.0)
    # Fraction of the account the MECHANICAL strategy directs. Independent
    # of the PM's sleeve on purpose: an earlier design derived this as
    # (1 - agent_pm_sleeve_pct), which conflated two different meanings.
    # The PM's weights are fractions of ITS OWN book, so its sleeve is
    # "how much of the account that book represents" — while the strategy's
    # share is a separate decision. Coupling them made "PM manages 10k of
    # 88k" (sleeve 0.11) silently imply "momentum manages the other 89%".
    #
    # 1.0 is today's behaviour: the strategy owns the account. 0.0 makes it
    # benchmark-only — signals, shadow ledger and dashboard all still
    # compute, but every weight is zero so it can never reach an order.
    strategy_sleeve_pct: float = Field(default=1.0, alias="STRATEGY_SLEEVE_PCT", ge=0.0, le=1.0)
    # How the desk picks stocks (agents/conviction.py).
    #   conviction  strong companies after a hard fall, picked by rebound power,
    #               watchlist first, held until they rebound; a new name needs a passed
    #               company check. The regime ETF sleeve is off in this style.
    #   classic     the momentum ladder + idea board + 8-voice committee.
    # Operator's call, 2027-01-01. Either way nothing trades without approval.
    desk_style: Literal["conviction", "classic"] = Field(default="conviction", alias="DESK_STYLE")
    # Most companies one PM run may put through the company check (two model
    # calls each; results are reused for 14 days). 0 switches the check off,
    # which also means no new name can be bought in conviction style.
    company_check_max: int = Field(default=10, alias="COMPANY_CHECK_MAX", ge=0, le=25)
    # Where waiting money goes in a normal market (agents/market_plan.py), e.g. QQQ.
    # Empty = it stays in cash.
    idle_fund: str = Field(default="", alias="IDLE_FUND")
    # How big that one fund may get, as a fraction of equity. A fund of 100
    # companies is not one stock, so MAX_POSITION_PCT is the wrong limit for it.
    # 0 = no exception: until the owner sets this the fund is capped like a stock.
    max_fund_pct: float = Field(default=0.0, alias="MAX_FUND_PCT", ge=0.0, le=1.0)
    # Comma-separated committee voices to run, overriding the style's roster
    # (agents/committee.py). Empty = the roster for DESK_STYLE.
    agents_active: str = Field(default="", alias="AGENTS_ACTIVE")
    # Fraction of the managed account the regime-switch ETF allocator directs
    # (strategies/regime_switch.py; portfolio/regime_sleeve.py). Independent
    # of the other two knobs, like they are of each other. 0.0 = off: deploying
    # the code changes nothing until the operator sets it.
    regime_sleeve_pct: float = Field(default=0.0, alias="REGIME_SLEEVE_PCT", ge=0.0, le=1.0)
    # The PM decision runs shortly before the cycle that may consume it.
    # Keep this operator-configurable rather than duplicating a timing
    # constant in the scheduler and dashboard.
    pm_pre_cycle_lead_minutes: int = Field(
        default=45, alias="PM_PRE_CYCLE_LEAD_MINUTES", ge=1, le=240
    )
    # Scheduled cycle cadence on top of CRON (runner/cadence.py). 2 = every
    # second matching Friday; the anchor is any date in a week that has a
    # cycle. Manual /cycle runs are unaffected and do not move the schedule.
    # 0 = no scheduled cycles, PM runs or debates; only when the operator asks.
    cycle_every_weeks: int = Field(default=1, alias="CYCLE_EVERY_WEEKS", ge=0, le=8)
    cycle_anchor_date: date | None = Field(default=None, alias="CYCLE_ANCHOR_DATE")
    # How stale a PM decision may be and still be executed. The PM is
    # normally scheduled shortly ahead of the cycle; anything approaching
    # this limit means the two have drifted apart and the decision no longer
    # describes the tape it would trade against.
    agent_pm_signal_max_age_h: float = Field(default=6.0, alias="AGENT_PM_SIGNAL_MAX_AGE_H", gt=0.0)
    # Whether an incomplete PM reasoning review withholds the PM's targets
    # outright (true) or rides on the approval card as a warning (false).
    # Only consulted when REQUIRE_CYCLE_APPROVAL is on: with no human basket
    # approval the review always blocks. Audit integrity always blocks.
    agent_pm_reasoning_review_blocks: bool = Field(
        default=False, alias="AGENT_PM_REASONING_REVIEW_BLOCKS"
    )
    # Shadow forecasts (trading/forecasts): a daily probability, per stock,
    # of beating SPY over 5 and 21 sessions, graded automatically. Research
    # only — nothing here reaches the PM, the risk manager or an order.
    # ENABLED runs the free mechanical baseline; LLM additionally asks a
    # model about the top TOP_N momentum names, which costs tokens.
    forecast_shadow_enabled: bool = Field(default=False, alias="FORECAST_SHADOW_ENABLED")
    forecast_shadow_llm: bool = Field(default=False, alias="FORECAST_SHADOW_LLM")
    forecast_shadow_model: str = Field(default="claude-sonnet-5-5", alias="FORECAST_SHADOW_MODEL")
    forecast_shadow_top_n: int = Field(default=50, alias="FORECAST_SHADOW_TOP_N", ge=0, le=100)
    # Route the LLM half through the Message Batches API: half price, answers
    # usually within the hour. false asks directly at full price.
    forecast_shadow_batch: bool = Field(default=True, alias="FORECAST_SHADOW_BATCH")
    # Show the latest forecasts, with their track record, to the PM as
    # evidence. This is the switch that lets them influence proposed trades.
    # They may break ties and prompt a closer look; they never set a size.
    forecast_pm_evidence: bool = Field(default=False, alias="FORECAST_PM_EVIDENCE")
    # How long the cycle waits for an /approve or /reject before
    # auto-rejecting and submitting nothing. Default 10 minutes.
    cycle_approval_timeout_s: int = Field(default=600, alias="CYCLE_APPROVAL_TIMEOUT_S")

    @field_validator("data_dir", "log_dir", "state_dir", mode="before")
    @classmethod
    def _resolve_path(cls, v: str | Path) -> Path:
        p = Path(v).expanduser()
        return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()

    def is_live_armed(self) -> bool:
        """True only when BOTH the env flag and the trading_env say live."""
        return self.trading_env == "live" and self.allow_live_trading

    def ensure_dirs(self) -> None:
        for p in (self.data_dir, self.log_dir, self.state_dir):
            p.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Lazily load settings once per process. Tests can ``cache_clear()`` it."""
    return Settings()  # type: ignore[call-arg]


# Convenience accessor — most callers want this.
settings = get_settings()
