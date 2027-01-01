# Roadmap

A staged plan. Each phase is reviewable independently and unlocks the next.

## Phase 0 — Project scaffolding ✅ complete
- [x] pyproject.toml with uv, ruff, mypy, pytest
- [x] .env.example, .gitignore, Makefile
- [x] src/trading/{__init__,cli}.py
- [x] core/{types,config,logging,clock}.py
- [x] config/{universes,risk}.yaml
- [x] tests/test_smoke.py
- [x] `uv sync` succeeds end-to-end
- [x] `uv run pytest` green
- [x] `uv run trading status` prints config

## Phase 1 — Data layer
- [x] `data.base.DataSource` Protocol — `get_bars(instrument, start, end, freq) -> DataFrame`
- [x] `data.cache.ParquetCache` — partition by `{asset_class}/{symbol}/{freq}.parquet`
- [x] `data.yfinance_source` — daily US equities
- [x] `data.ccxt_source` — daily/hourly crypto via Binance public API
- [x] `data.ibkr_source` — FX and intraday equities via ib-async (unit-tested only; live IB Gateway smoke test deferred)
- [x] CLI: `trading data fetch <universe> --from --to --freq`

## Phase 2 — Backtester
- [x] `backtest.engine.run_vectorized(prices_df, weights_df) -> BacktestResult`
- [x] `backtest.metrics`: Sharpe, Sortino, Calmar, max DD, turnover, hit rate, exposure
- [x] `backtest.walkforward.expanding(...)` — rolling OOS evaluation
- [x] Slippage + commission models plugged in
- [x] CLI: `trading backtest <strategy> <universe>`

## Phase 3 — Strategy library
- [x] `strategies.base.Strategy` interface + registry
- [x] Trend: Donchian breakout + EMA crossover
- [x] Cross-sectional momentum (12-1 month)
- [x] Mean-reversion: RSI(2), z-score on residuals
- [x] Pairs / stat-arb: cointegration test + z-score entry
- [x] Risk-parity with inverse-vol weighting

## Phase 4 — Regime layer
- [x] HMM regime model (Gaussian, 2-3 states) over market returns
- [x] Realized-vol regime classifier (low/mid/high)
- [x] Strategy hook: `Strategy.modulate(weights, regime) -> scaled_weights`

## Phase 5 — Selection & combination
- [x] Walk-forward strategy ranking by OOS Sharpe with deflated-Sharpe penalty
- [x] Equal-weight, inverse-vol, and minimum-variance combiners
- [x] Portfolio vol-targeting overlay

## Phase 6 — IBKR execution
- [x] `execution.base.Broker` Protocol
- [x] `execution.simulator` — fills market orders against historical bars + slippage (limit/stop deferred)
- [x] `execution.ibkr` — ib-async wrapper, contract resolution, reconciliation
- [x] Order lifecycle persistence in SQLite

## Phase 7 — Risk manager
- [x] Pre-trade: per-position, gross/net exposure, sector caps
- [x] Intraday: daily-loss kill switch, drawdown halt
- [x] Force-flatten command + persisted halt state

## Phase 8 — Live runner
- [x] APScheduler-based daily cycle: fetch → signal → risk → execute → reconcile
- [x] State persistence (positions, P&L, halts) in SQLite
- [x] Telegram alerts on errors and significant events
- [x] Heartbeat file (HTTP health endpoint deferred — not needed v1)

## Phase 9 — Deploy
- [x] Dockerfile + docker-compose with IB Gateway image
- [x] Hetzner / DigitalOcean deploy runbook
- [ ] Log shipping (optional — deferred)
- [x] Restore-from-state drill documented

## Phase 10 — Go-live (real money) — IN PROGRESS 2026-07
The full working checklist lives in **docs/GO_LIVE.md** — read that first.
Order of operations:
- [x] Dashboard: per-sleeve real PnL + FX-correct curves (GO_LIVE.md §1)
      — "Live" tab shipped + deployed 2026-07-09; PM capped at $20K via
      PM_SLEEVE_CAPITAL_USD (bridge-time); PM blocked from /hold symbols
- [x] Live-tab bug fixes (2026-07-09): capital injections no longer read
      as PnL/returns; snapshots now carry real unrealized/realized PnL
      (ibkr get_positions uses portfolio(), was positions() with 0.0)
- [x] Read-only LIVE-account mirror built (compose profile `mirror`:
      second gateway with READ_ONLY_API=yes + `trading mirror run` →
      state_live/ → dashboard sleeve). NOT yet enabled — needs RAM check
      (`free -m`, want >700MB) + IBKR_LIVE_USERNAME in VPS .env + 2FA
      approval on first boot.
- [x] Pre-live audit (GO_LIVE.md §2) — COMPLETE 2026-07-15 except the
      final tag. All 4 drills passed; SIX real defects found + fixed:
      dead daily-loss kill switch, month of silent no-trading
      (short-history symbol truncated the price matrix), CHF sizing off
      by the USDCHF factor, sector cap never bound (no fundamentals),
      ghost pins eating basket slots, and order-stacking → paper shorts
      (fixed via working-order netting + long-only invariant). See
      docs/incidents.md 2026-07-14/15.
- [ ] Tag `live-candidate-1` after one clean cycle on the deployed
      commit (book un-shorted, ~9 names, no clamp surprises)
- [ ] Live-day config: fresh state dir, sized-down limits
      (MAX_POSITION_PCT=0.05, MAX_GROSS_EXPOSURE=0.50), gates flipped by
      Yan only (GO_LIVE.md §3). NOTE stale `trader-live` compose service
      needs rework first (shares paper state dir + bridged networking).
- [x] Agent PM → Signal bridge — BUILT 2026-08-07 (PM-1…6, `57df269`);
      the Sept 19 audit found live running AGENT_PM_SLEEVE_PCT=1.0 /
      STRATEGY_SLEEVE_PCT=0.0, i.e. the PM's targets are the live targets.
      Whether it should stay that way is the wave-2 selection race.
- [x] DST: schedule anchored on New York time (2026-09-23, wave 1). VPS
      .env edited at deploy to `CRON=0 15 * * FRI`,
      `SCHEDULE_TZ=America/New_York` — the existing 0 19 UTC in New York
      time (the compose default 5 17 is after the close; not adopted).

## Cadence + models (2026-09-26, branch `claude/dashboard-v2`)

- [x] Scheduled cycle every second Friday (`CYCLE_EVERY_WEEKS=2`,
      `CYCLE_ANCHOR_DATE`), PM decision / broker check / watchdog /
      dashboard gated on the same weeks (runner/cadence.py).
- [x] Manual `/cycle` refreshes a stale PM decision first, so the PM
      simulation counts manual recycles.
- [x] All agents on Claude Opus 5.5 (specialists, decision nodes, copilot).
- [x] Information-limits audit and fixes (docs/deploy.md §18).
- [x] Mandates: newest-first within strength, 40 reach the agents (was 8,
      oldest-first), a note names any hidden; every instruction clause of a
      message is stored; 2,000-char text.
- [x] Telegram cleanup (docs/deploy.md §19).
- [x] Telegram, part 2 (docs/deploy.md §20): one daily market-risk note
      (weekdays 16:20 NY) instead of four advisors; cycle side notes folded
      into the approval card; one post-trade summary (fills + book).
- [x] Dashboard: edge panel counts different stocks and flags small
      samples; "ladder" row relabelled as the momentum ranking (it never
      measured the PM); new Agent PM vs SPY panel with a luck check.
- [x] Committee once per scheduled cycle, 2 h before it (was Mon + Fri
      weekly); watchdogs scale with the cadence (docs/deploy.md §21).
- [x] Dashboard: Macro / Rotation / Economy views restored; SPY and sector
      ETFs kept 3 years deep by the daily refresh.
- [ ] Deferred by Yan: gateway 2FA / reconnect fix; Flex query columns and
      token for automatic history refresh.
- [ ] After two cycles: rerun `scripts/llm_cost.py` for real Opus 5.5
      token use; check specialist latency against `AGENTS_TIMEOUT_S`.

## Cost control + fixes (2026-12-02)

- [x] Regime sleeve: GTAA-5 month-end detection broke on the tz-aware live
      cache (leg always 0%); min-variance stuck at equal weights (SLSQP ftol
      vs daily-scale covariance). The live sleeve deployed ~26% of its share.
- [x] Approval gate: every scheduled Claude-API job asks on Telegram first
      (runtime/llm_gate.py, `/runs`, `LLM_APPROVAL_REQUIRED`). No daily cap
      (Yan's call).
- [x] Event watch on the triage tier (Sonnet 5.5, low effort).
- [x] Copilot sees review-only cards, the regime sleeve + its rules, the PM's
      latest reasoning, baselines and holds; its calls are now in
      llm_usage.jsonl (tier `copilot`).
- [ ] Copilot read *tools* (fetch on demand) instead of a fixed evidence
      bundle — next step if answers are still thin.
- [ ] Donchian leg normalises inverse-vol over all 11 ETFs, so it is
      under-invested when few names break out; decide vs the zoo's version.

## Robustness wave 1 (2026-09-23, branch `claude/robustness-wave-1`)

- [x] Bot: `/halt` with an apostrophe crashed the poll loop (shlex) and was
      silently lost; edited messages re-executed; handler errors killed the
      bot. `/flatten` reused one client order id.
- [x] Cycle-outcome watchdog (missed / stuck / no trades) + optional
      external dead-man (`HEALTHCHECK_PING_URL`).
- [x] Daily read-only broker reconciliation (executions, completed orders,
      permIds, broker-side cancels) Mon–Fri 16:30 New York.
- [x] Market-hours jobs and the cycle on New York time.
- [x] Approved basket re-proved against the broker book before submission;
      `/flatten`, `/resume` and large manual orders need `/confirm TOKEN`;
      broker account kind (paper `D…` vs real) must match TRADING_ENV.
- [x] Dead `config/risk.yaml` removed; docs corrected.
- [ ] Deploy (owner-approved restart). VPS .env: CRON, SCHEDULE_TZ,
      optionally HEALTHCHECK_PING_URL, MANUAL_ORDER_CONFIRM_PCT/MAX_PCT.
- [ ] Waves 2–4: escalation ladder + committee on demand; PM-vs-momentum
      race and PM veto mode; honest backtest (point-in-time members, split
      handling, next-open fills, in-fold selection); ranker fixes +
      market-stretch cash dial; new signals. See docs/ROADMAP_WAVES.md.

## Phase 11 — Telegram bot v2 (backlog, added 2026-07-09 per Yan)

- [x] **"No trades in N cycles" watchdog** — DONE 2026-09-23
      (`runtime/cycle_watch.py`): missed scheduled cycle, 2 cycles that
      could not trade, 4 cycles with zero orders; once per incident.
- [ ] **Execution upgrade** — IBKR Adaptive algo or marketable-limit
      orders instead of raw market orders (protects against bad opens;
      TWAP/VWAP overkill at current size).
- [x] **Telegram update-offset persistence** (external review 2026-07-15,
      fixed 2026-07-16) — offset persisted atomically to
      state/telegram_offset.json BEFORE dispatch; crash-restart can no
      longer replay an executed command. Corrupt/missing file degrades
      to the old behavior.
- [x] **Order status never promoted for overnight fills** — fixed in
      `2bb21c0` (reconcile from the oldest open order); the daily
      read-only broker reconciliation (2026-09-23) closes the rest. (found via
      copilot 2026-07-16) — the cycle marks FILLED only for fills that
      arrive within the submitting cycle; after-hours orders that fill
      at the next open stay 'submitted' in orders.db forever (all of
      June 10 + July 14 rows). Fix: reconcile fills since the LAST
      cycle, not since this cycle's start; backfill existing rows.
      Copilot flags these as stale meanwhile.
- [x] **Single execution lock** — shipped in `f832a14`
      (`core/exec_lock.py`). Original note: (external review 2026-07-15) — cron
      cycle, trigger cycle, approval flow and manual commands lack one
      mutual-exclusion primitive. Mitigated by per-job locks, the 10s
      cooldown and the new submit-gate re-checks; a proper cross-path
      lock (file-lock around order submission) is the clean fix.
- [~] **Robustness overhaul** — PARTIALLY SHIPPED 2026-07-29 (see the
      "Telegram UX overhaul" block below). Done: structured error replies
      instead of silence (state-aware: every rejection reports current
      state + the valid next step), error isolation on the callback path,
      and tests for every command path touched. STILL OPEN: graceful
      reconnect/backoff on Telegram API flaps, per-command timeouts that
      can't wedge the poll loop, and /health reporting uptime, last-poll
      age and handler failure counts.

- [x] **Telegram UX overhaul — SHIPPED 2026-07-29** (commits 652d5a8,
      e989034; 856 tests). Five batches, driven by defects visible in a
      real 2026-07-29 chat transcript:
      1. *Alert readability*: three raw `[:N]` slices were cutting alerts
         mid-word — worst was the sentinel's `suggested_action` capped at
         200 chars, i.e. the most useful line in a risk alert. New
         `core/text.py::clip` cuts on word boundaries AND repairs Markdown
         delimiters severed by the cut (an orphaned `_` makes Telegram
         reject the whole message). PM holdings now carry shares + value +
         weight (a bare `GLD: 285.839` sat 90s from `GLD 10%`, same ticker,
         different unit, neither labelled); every equity figure names its
         book and currency (sim USD vs account CHF).
      2. *Forgiving commands*: `src/trading/bot/registry.py` — typo
         suggestions (`/postions` → `/positions`), usage examples, and
         unrecognised prose routed to the copilot. Matching requires a
         first-letter match + 0.7 similarity because at difflib's default
         `/whats` matched **/halt**; multi-word messages need 0.85.
      3. *Inline keyboards*: `src/trading/bot/keyboards.py` — buttons on
         approval, sentinel and mode preview. Every state-changing button
         carries the id of the thing it was minted for, so tapping a
         three-week-old approval prompt is refused instead of approving
         today's basket. Buttons are stripped BEFORE the action runs.
         **No order path gets a button** (no /buy /sell /close /flatten,
         and not /halt either — it force-flattens); pinned by a test.
      4. *Conversational copilot*: `copilot/thread.py` — rolling turn
         window with 45-min expiry and symbol carry-forward; answer length
         computed in code as a hard limit ("What is XLV?" drew four
         sentences of thesis before).
      5. *Operator voice*: objections + tone-graded mandates
         (`copilot/mandates.py`) journaled and fed to the committee/PM;
         reply-to-alert context; capability manifest so the copilot says
         "I can't access fundamentals" rather than improvising.
      Docs: `docs/COPILOT.md`. No new mypy errors (223 before and after).
- [x] **Copilot Phase 1 (read-only) — SHIPPED 2026-07-16.**
      `src/trading/copilot/` + `/ask` `/why SYM` `/thesis SYM`
      `/committee SYM` in the bot. Derives decisions+transcripts from
      the memory journal into state/copilot.db (FTS5), links orders/
      fills, answers THEN/NOW/CHANGED with mandatory citations, honest
      no-evidence path (no LLM call), Haiku default (Qwen/DeepSeek via
      env), rate-limited + audited, import-guard test bans any
      execution path. Docs: docs/COPILOT.md.
- [ ] **Copilot Phase 2 (acting assistant)** — propose/queue the
      existing safe commands (/cycle, /hold, /pm run...) with explicit
      confirmation; never the raw order path (rule #4). Design gates:
      tool whitelist, daily spend budget, human confirmation for
      anything gated. Build only after Phase 1 proves useful in daily
      use. NOTE 2026-07-29: partly anticipated — the inline keyboards
      already queue whitelisted actions behind a tap, and mandates let the
      operator steer the next run. What remains is the copilot itself
      *proposing* an action from a conversation.

- [ ] **Journal the ranked candidate ladder** (surfaced 2026-07-29 while
      answering "why JPM and not GS?"). `_compute_top_candidates` builds
      the ranked list with scores each cycle, writes it into
      `cycle_approval_pending.json`, and `cycle.py` deletes that file when
      the decision lands. So the one piece of evidence that answers "why X
      and not Y" for the MOMENTUM book — "JPM ranked 6th at +9.2%, GS 23rd
      at +4.1%, cutoff top-9" — exists for ~10 minutes and is discarded.
      Fix: journal the ladder (kind `candidates`) so the copilot can cite
      it. Small; high explainability value. Note this is a momentum-book
      gap only — committee/PM picks come with prose rationale already.
      DONE 2026-07-30, and scoped up: rather than a journal row, the
      ladder now writes to the new `shadow` table (both sides of the cut,
      with a regime fingerprint), graded at 5/21/63d against SPY. So it
      answers "why X and not Y" *and* the bigger question — did the names
      we picked beat the names we passed on? See `/edge` and
      `docs/LEARNING_ARCHITECTURE.md`.

## Phase 13 — continuous learning (added 2026-07-30)

Full argument in **docs/LEARNING_ARCHITECTURE.md**. Advisory only.
Items 1-2 are built; the rest are specced and independently abandonable.

- [x] **Shadow book / counterfactual ledger.** `shadow` table, ladder
      write point in `cycle.py`, nightly leg grading in `runner.py`,
      `/edge [5|21|63]` in Telegram. Remaining write points not yet
      wired: committee passes, risk/cap cuts, operator mandates.
- [x] **Learning Curator + lesson lifecycle** (built 2026-09-06).
      `candidate -> established -> challenged -> retired`, nothing ever
      deleted. Friday 19:00 New York evidence-gated pass in `agents/historian.py`
      ranking on measured outcomes only; exact-content candidate dedupe;
      operator lessons protected from machine archiving; archive of a
      challenged lesson is a recommendation a human must accept.
      Each pass persisted immutably to `curator_runs` / `curator_actions`.
      Restore path (`desk.propose_lesson_restore`) returns a lesson to
      `candidate`, never straight to `established`.
- [x] **September audit corrections implemented locally (2026-09-21).**
      Managed-book identity and fail-closed FX/hold valuation; newer baseline
      resets survive concurrent writes; valid bounded committee prompts with
      all voices and dissent; prospective non-overlapping lesson promotion;
      overdue review slots; explicit operator/empirical provenance; read-only
      running-image verification. Candidate image passed isolated VPS checks;
      deployment and live baseline repair await the owner-authorized restart.
      See [audit handoff](output/audits/2026-09-21-implementation-handoff.md).
- [ ] **Matched strategy/PM shadow comparison.** Same decision dates,
      universe, CHF FX, costs and risk controls; compare slow momentum, PM,
      and momentum plus advisory vetoes before changing live allocations.
      Prospective matched-cohort implementation is complete locally (2026-10-30):
      immutable inputs, exact mechanical targets, dated FX/cost/risk grading,
      cash/sizing attribution and an experimental Sentinel arm. Forward paper
      evidence and a continuous portfolio comparison remain outstanding.
      See [PM decision audit](docs/pm_decision_audit_2026-10-30.md).
- [ ] **Lesson application attribution.** Record considered/applied/overridden
      lesson IDs and resulting weight changes; prompt inclusion is not impact.
- [ ] **Positioning data and measured trade influence.** Free-source pipeline
      implemented 2026-11-06: COT collection/calculations, optional checked public
      Goldman imports, partial SPY/QQQ gamma estimates, immutable observations,
      freshness/coverage watchdog, pre-committee/PM refresh dependencies,
      mandatory source assessments and prospective COT/gamma sizing arms.
      No paid feed or executable positioning overlay activated. Backtest,
      walk-forward, ≥30-day paper evidence, a full release-exception calendar,
      continuous Goldman access and reliable options entitlements remain open.
      See [pipeline/runbook](docs/positioning_pipeline.md) and
      [source research](docs/positioning_sources_2026-11-05.md).
- [ ] **Regime fingerprint, promoted out of `cycle.py`.** A first cut
      lives in `Cycle._regime_fingerprint` (vol bucket, dispersion,
      breadth) purely so shadow rows are sliceable from day one. Move it
      to its own module and add the HMM state, VIX term structure and
      the macro dial, then stamp it on episodes and lessons too.
- [ ] **Calibration-weighted manager synthesis.** `mem.calibration()` is
      shown to the manager and does nothing mechanical. Weight takes by
      shrunk Brier (prior weight below ~20 graded predictions). Do this
      BEFORE adding any new committee voice — an unweighted committee
      turns extra voices into noise.
- [ ] **Reflections at 5d/21d** on every decision, three separate
      verdicts (thesis / timing / sizing), cheap model tier. Feeds the
      historian structured input instead of raw journal rows.
- [ ] **Conditioned lessons + analogue retrieval.** `lessons.conditions`
      column; retrieval by fingerprint distance from today rather than
      recency. Unlocks "the closest historical windows to today".
- [ ] **Pre-mortem voice** at decision time. Cheap, and only gradeable
      once reflections exist.
- [ ] **Cheap model tier** (`AGENTS_MODEL_CHEAP`) for map-stage fan-out
      only — universe screening, news triage, reflection drafts. Never a
      voting voice in the committee. Needs a daily token budget with a
      hard stop on day one.

- [ ] **Grade operator objections and mandates** (surfaced 2026-07-29).
      Both are journaled with symbols and timestamps, so the existing
      `predictions` / `grade_prediction` / `source_trust` machinery could
      score them at a 21-day horizon and answer the question that
      actually matters: do the operator's overrides add or destroy value?
      Without this there is no feedback loop on his own calls — the one
      participant in the system currently exempt from calibration.

## Phase 14 — Conviction desk on request (2027-01-01)

Yan's call: eight stocks at most, his own included. Two or three solid winners, strong
companies after a hard fall, and one of a kind with real, big demand, whatever the theme.
See what kind of market it is first, no scheduled cycles. Design, tests and failed ideas are
in [docs/CONVICTION_DESK.md](docs/CONVICTION_DESK.md).

- [x] Conviction board, company check (analyst, skeptic, verdict in code), PM
      charter and sell rules, three-voice roster, `DESK_STYLE=classic` to go back
- [x] Fair agent scorecard against SPY, recent calls and similar markets first
- [x] On request only (`CYCLE_EVERY_WEEKS=0`) with free alerts: risk ahead, all
      clear, panic, a great company that fell, event odds, holdings news
- [x] First version deployed on the VPS (commit 4a62c13)
- [x] Second version: the market decides (normal, nervous, panic), three kinds of stock,
      eight at most, waiting money in a fund, no reduced sizes, the agents can bring in a
      company, `/rule` keeps score
- [ ] Second version deployed and seen working
- [ ] Yan decides: the fund (`IDLE_FUND`, `MAX_FUND_PCT`) and `GUARD_CONVICTION=alert`
- [ ] Re-run `scripts/market_plan_study.py` once the price cache reaches past May 2026: what
      became of the purchases of summer and autumn 2026?
- [ ] Does the company check earn its two calls? `/edge 126`, first answer in
      July 2027
- [ ] Re-run `scripts/conviction_study.py` with prices and filed accounts for all
      companies that left the index (16 are in, with quality judged from memory)
- [ ] Insider buying (SEC Form 4) as evidence in the company check
- [ ] Dashboard: show the fair scorecard instead of the Brier table

## Phase 12 — HedgeAgents-inspired upgrades (backlog, added 2026-07-11)

Full specs in **docs/HEDGEAGENTS_BACKLOG.md**. Advisory-layer only, never
the order path. Do after go-live wave 1.

- [ ] **Extreme Market Review** — extend sentinel with a 3-day ±10%
      cumulative wire per held symbol; on held-position alarms run a
      structured loss-review (owner presents thesis-broken?/plan, risk
      officer + challenger critique, quant adds numbers) → journaled
      verdict + Telegram; outcome tagged 5 trading days later. (~1 session)
- [ ] **Three-tier memory: reflection + retrieval + distillation** — add
      per-decision Reflection rows with 5d/21d outcomes; embed + retrieve
      top-5 closed cases/lessons into committee & PM prompts; historian
      distills from sleeve-nominated closed reflections with source_ids.
      (~2 sessions)
- [ ] **Anomaly watch MVP ("Mathematician", demoted — added 2026-07-15
      per Yan)** — deterministic scanners, NO new committee voice yet.
      Honest framing: a risk sensor, not an alpha source (stat anomalies
      in liquid names on free daily data are picked clean; own research
      precedent: rotation-cluster study — "real but not naively
      tradeable"). Scanners (pure code, after close, into
      state/anomalies.json): (1) correlation clustering on CURRENT
      holdings — alert when the book has become one trade (would have
      flagged the 90%-semis book); (2) long-standing pair/spread breaks;
      (3) realized-vs-implied vol dislocation on SPY + held names. Every
      finding reports effect size, sample size, AND search breadth
      (multiple-testing honesty — a scanner that hides how many things
      it tested is a p-hacking machine). Findings feed committee context
      as data; existing voices react. Promotion rule: if journaled
      findings prove useful for ~2 months (graded via the calibration
      store), THEN consider a full Mathematician voice with graded
      predictions; if noise, delete 3 functions. (~1-2 sessions; after
      go-live wave 1 + PM bridge)
