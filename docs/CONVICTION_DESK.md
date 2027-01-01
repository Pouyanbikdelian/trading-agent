# The conviction desk

Built 2027-01-01. Yan's instructions: buy the best companies in their field when the
price is genuinely low, hold them for about a year, look at his watchlist first, run
only when he asks, and say when the market itself is a reason to run.

`DESK_STYLE=conviction` switches it on. `DESK_STYLE=classic` brings back the momentum
ranking and the eight-voice committee; nothing of the old desk was removed.

## How a decision is made

1. **Board** (`agents/conviction.py`, no model). Every watchlist name, plus S&P 500
   companies that pass the quality tests and have become cheap. First come companies worth
   $20bn or more, at least 35% below their 52-week high, after a sudden drop against SPY in
   the last 20 sessions.
2. **Debate** (`agents/committee.py`). Three voices that name companies: street, scout,
   creative. Held again only when the last one is older than 72 hours.
3. **Company check** (`agents/company_check.py`, two model calls per company, at most
   ten companies, reused for 14 days). An analyst makes the case from numbered evidence:
   accounts, price record, SEC filings, dated headlines. A skeptic attacks it. Then code
   decides. A company passes only if it is a leader or co-leader, its problem is temporary
   and has a source, the damage is repairable, nobody vetoes, and both are convinced. A
   deal counts as signed only if an SEC filing says so. A check that fails to run is a fail.
4. **PM** (`agents/conviction_pm.py`). May buy only what passed. Code enforces at most 8
   names and 10% each. Half of that for a name that is less than 35% below its high, worth
   less than $20bn, or losing money.
5. **Risk manager, then your approval.** Unchanged.

**Selling.** A holding goes only when its price is back at the old high, a year has
passed, or analyst and skeptic both say the business is broken. A lower price is not a
reason. The position guards are separate and still sell on a trailing stop unless
`GUARD_CONVICTION=alert` (see below).

**Your own shares.** Anything you bought yourself, or pinned with `/hold`, is checked and
reported ("advice only"). The desk never sets a target on it and never sells it. The order
ledger tells them apart: what the cycles bought, less what was sold since, is the desk's.
A position that mixes both counts as yours. If the account can't be read, nothing new is
bought. `/hold` stays the safest way: it also stops the position guards.

## What the tests say

`python scripts/conviction_study.py --prices spvix.csv`: S&P 500 members as they were on
each day, 2018 to May 2026, accounts as first filed, 0.2% costs. Bought at the next close,
sold at the old high or after a year.

| | n | Made money | Average | Against SPY (90% range) |
|---|---|---|---|---|
| **Best company, $20bn+, sudden drop, 35% below the high** | 114 | 81% | +37% | **+16 (+9 to +21)** |
| ... without 2020 | 82 | 73% | +29% | +15 (+7 to +22) |
| ... since 2022 | 72 | 76% | +33% | +18 (+10 to +24) |
| The same, only 25-35% below | 124 | 73% | +16% | 0 (-5 to +6) |
| The same, under $20bn, 25%+ below | 69 | 72% | +29% | +6 (-4 to +16) |
| The same, 35% below, no sudden drop | 293 | 73% | +24% | +5 (+1 to +8) |
| Weaker company, $20bn+, drop, 35% below, without 2020 | 110 | 64% | +17% | -1 (-8 to +6) |
| The best setup, sold by the guards' trailing stop | 111 | 57% | +19% | +5 (0 to +8) |

The lower, the better: +9 from 25% below the high, +13 from 30%, +16 from 35%, +20 from
40%, +22 from 45%.

Read this honestly:

- The 35% line and the size line were chosen after looking at seven features. The future
  will be less kind than this table. The pattern is smooth and holds without 2020 and since
  2022, which is why it is used at all.
- Three of four purchases came in three sell-offs: 2020, 2022 and 2025. In a calm market
  there is little to buy, and the lead was +5 (-4 to +13). Cash is a normal state.
- The price data leaves out companies that left the index. Sixteen of them were added from
  IBKR prices (`scripts/conviction_study_left_index.csv`), eight as a sample. Since 2022,
  at 25% below the high, the best companies then lead SPY by 9 points instead of 11. The
  weaker ones go from +4 to -6. So quality matters, and raw backtests hide it.
- One purchase in ten lost 17% or more, without 2020 29% or more. No screen can tell a
  passing problem from a permanent one; the company check has to, and it is scored.

## The two market alerts

`runtime/market_signal.py`, after every US close. Reproduce with
`python scripts/market_signal_study.py` (S&P 500 and VIX, 1990 to May 2026).

| Warning | Another 10% fall within 3 months | Any day |
|---|---|---|
| First close 1% below the 200-day average | 16% | 14% |
| 50-day under the 200-day average | 20% | 14% |
| VIX up 30% in a week | 16% | 14% |
| 5% below the high | 12% | 14% |
| Absorption ratio spike | 12% | 14% |
| High-yield bonds falling against Treasuries | 15% | 14% |
| Calm near the high, VIX under 13 | 0% | 14% |
| **Risk ahead**: below the 200-day average, and either that average is falling with the VIX over 25, or the VIX is below the market's actual swings | **41%** (27 cases) | 14% |

- The absorption-ratio and high-yield rows were run by hand; they need data the script does
  not load.
- Before 2008 risk ahead scored 23% against 12%, since then 57% against 16%.
- Out of the index while it is on: 9.3% a year, worst fall 20%. Holding: 8.8% and 57%. On
  the Nasdaq-100 since 2018 it cost return (16.7% a year against 20.7%).
- **Time to take on risk**, first kind: the alarm ends. Six months later the S&P was up 81%
  of the time, +8.1%; on any day 74%, +4.9%.
- Second kind, **panic**: the VIX closes at 40 or more. Nine cases. A year later +18.6%
  against +10.2%, after falling another 9% first.
- About 35 rules were tried. Three picked from 35 look better in the past than they will in
  the future.
- The desk's own setup did best while the alarm was ON (without 2020: 82% made money, +24
  points against SPY; alarm off: 62%, +3). So the PM keeps cash for a second round when it
  is on. It does not sell good companies or refuse to buy them.

**Looked at and left out.** Order books: what they say is gone within minutes. Dealer gamma:
it says how bumpy a day will be, not where it goes. Index put/call ratios: no informed
trading was found in index options, and the version that worked on single stocks needs
exchange data nobody publishes. An inverted VIX curve: if anything a sign to buy.

**Event odds** (`runtime/event_odds.py`). Polymarket questions on wars, tariffs and the Fed
with real money behind them. A message when the odds move 20 points in a day, or when an
attack, a war or the end of a ceasefire becomes likely (70%). This is a heads-up, not a
tested signal: past shocks cost the S&P about 1% on the first day.

## Are the agents any good?

`/memory` scores them from all stored calls (`memory/scorecard.py`): a stock call is right
when the stock beats SPY, "flat" is no call, a repeated call counts once, recent calls in a
market like today's count most, and an agent's influence stays between 0.5x and 1.5x. Calls
are judged over the agent's own horizon.

Of 44 calls graded in autumn 2026: creative 6 of 6, street 5 of 6, scout 0 of 6 on three
ideas. The other five mostly said "flat" or talked about SPY, so they are off. None of this
is proof, and the three that run are on probation. `AGENTS_ACTIVE` brings any voice back.

The company check is scored too. Every verdict goes to the shadow ledger, and `/edge 126`
and `/edge 252` show whether passed companies beat failed ones. That takes half a year.

## Commands

| | |
|---|---|
| `/cycle` | debate, checks, PM, basket for your approval |
| `/board` | what is cheap now, watchlist first |
| `/check SYM` | check one company (two model calls) |
| `/risk` | the alarm, event odds, and the levels that would change it |
| `/news`, `/news now` | your holdings; free |
| `/watchlist add SYM` | the agents look here first |

## Settings

See the "How stocks are picked" and "Free watchers" blocks in `.env.example`.

- `CYCLE_EVERY_WEEKS=0`: nothing on a schedule. A value in the VPS `.env` wins over every
  default, so it has to be changed there.
- `GUARD_CONVICTION=alert`: the trailing stop warns on conviction names instead of selling.
  Without it the guards give up two thirds of the lead (table above). The price: without
  2020 the worst tenth lost 30% instead of 11%.
- `SEC_USER_AGENT`: a name and email you choose. Empty means no filings.
- Needs `AGENT_PM_SLEEVE_PCT` above 0 and `STRATEGY_SLEEVE_PCT=0`. With a mechanical sleeve
  the momentum book would trade next to it.

## What can go quietly wrong

The ops watch (`runtime/ops_watch.py`) reports when one of the four free watchers has
stopped or can't reach its feed, so silence means calm. The price cache must hold SPY and the watchlist; the daily refresh now fetches both. Yahoo
sometimes has no accounts for a company: the board then names it instead of judging it.
