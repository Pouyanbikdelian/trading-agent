# The conviction desk

Built 2027-01-01, third version the same day. Yan's instructions, in his words: "around 8 max
at any time, not necessarily 8". "Two or three solid ones, a good buy even if the stock
temporarily goes down, likes of NVDA, likes of META." "Or one of a kind with momentum, like
QNT or cybers. In the future it can be anything, real big demand." Adapt to the market. Buy
after a long enough fall, just before the rebound. No stop-loss, no early profit-taking, no
half sizes. Waiting money in a Nasdaq 100 fund, or in cash when it can fall further. Run only
when he asks.

`DESK_STYLE=conviction` switches it on. `DESK_STYLE=classic` brings back the momentum
ranking and the eight-voice committee; nothing of the old desk was removed.

## Three kinds of stock

| | What it is | Bought | Sold | At most |
|---|---|---|---|---|
| **Solid winner** | a giant ($500bn or more) that passes 70% of the quality tests and earned at least 5% of its sales in each of the last four years | from 10% below its high, no signal needed | no target; looked at again after two years | 3 |
| **Rebound** | any other strong company, $20bn or more | 25% or more below its high, rebound power 1.5 or more, and either extreme selling within two weeks or a price that is rising again | back at the old high, or after a year | 3 (8 in a panic) |
| **Big demand** | sales a fifth higher than a year ago, or more | with the same rebound power, either *near its high*: within 10% of it, up 30% in six months, normal market only. Or, for a young company, *after a fall* of 25% and six months, once it is rising again | near its high: after a year, no target. After a fall: back at the old high, or after a year | 2 |

Never more than **eight stocks in the account, his own included**. Eight is a ceiling, not a
goal: two great ones and the rest in the fund is fine. His own stocks count towards the
limits of their kind too.

The four years keep out giants of one good year. Micron and AMD are as big, but Micron lost
money in 2023 and AMD barely earned any. They can still be bought as a rebound.

**Rebound power:** on days the S&P rises, how many times as much the stock rises (average of
the last year). **Extreme selling:** RSI at 35 or less. **Rising again:** above a rising
50-day average. A watchlist name may come in after a fall without the sales, as QNT does.

All of this is code (`agents/conviction.py`). No model can change it. Then the **company
check** has to pass (`agents/company_check.py`): an analyst makes the case from filings,
accounts and news, a skeptic attacks it, and code decides. A leader in its field, a passing
problem, repairable damage, both convinced, and demand that is not fading. Big demand has to
be *proven* with a figure: orders, backlog, sold-out capacity. Sales that came with a company
it bought don't count.

**Where the names come from:** his watchlist, the S&P 500 and the Nasdaq 100, and the agents.
When an agent argues for a company, the desk measures it for 30 days, wherever it is listed in
the US. That is how the next theme gets in without anybody having a list of it.

**Who goes first:** solid winners, then the highest rebound power, and stocks near their high
last. The PM picks among those that passed.

**Size:** 10% of the desk's money, 12.5% in a panic, 20% when the stock has lost half. Doubt
never makes it smaller. When the money or a sector is full, a purchase that would get less
than 60% of its size is left out. The owner scales down himself with `/approve 50` or
`/approve only SYM`, and the next cycle accepts what he did: a holding keeps the size it has
in the account and is never topped up.

**The desk's money** is `AGENT_PM_SLEEVE_PCT` of the account without pinned shares, at most
`PM_SLEEVE_CAPITAL_USD`. The card shows the amounts.

**Selling:** only as in the table, or when analyst and skeptic both say the business is
broken. A lower price is never a reason.

## What the market changes

| Market | How it is recognised | Stocks | The rest |
|---|---|---|---|
| 🟢 Normal | no risk alarm | all three kinds | Nasdaq 100 fund |
| 🟠 Nervous | risk alarm on | nothing near its high | cash |
| 🔥 Panic | S&P 500 20% below its one-year high and not back above its 200-day average | rebounds may take every free place, bigger purchases | cash |
| ⚪ Unknown | no reading in the last 7 days | nothing new | stays as it is |

The reading is taken after every US close (`runtime/market_signal.py`), the plan is in
`agents/market_plan.py`. `/risk` shows both.

## Limits that still apply

* `MAX_POSITION_PCT` per company, 30% of the account per sector, `MAX_GROSS_EXPOSURE` in
  total, no borrowing. When money is short the fund gives way first, the companies keep
  their size, and if needed part of the fund is sold to pay for them (`risk/cash_fit.py`).
* `GUARD_CONVICTION` decides what happens to a company that swings (see Settings).
* After a market alarm (`runtime/sentinel.py`) at most 70% is invested for 24 hours. That
  stops purchases and sells nothing.
* The daily loss and drawdown limits. With the fund on, a bad day for the Nasdaq reaches the
  daily limit more often. That stops new orders until `/resume`. It sells nothing.

**Your own shares.** Anything you bought yourself, or pinned with `/hold`, is checked and
reported ("advice only"). The desk never sets a target on it and never sells it. The order
ledger tells them apart. A position that mixes both counts as yours. If the account can't be
read, nothing new is bought.

## What was measured

`python scripts/market_plan_study.py --prices spvix.csv`. S&P 500 members of the day,
accounts as first filed, bought at the next close, held for a year, November 2018 to May
2025. The Nasdaq 100 is the comparison, because that is where the money would be otherwise.

| | Purchases | Made money | Average | 1 in 10 worse than | Nasdaq 100 |
|---|---|---|---|---|---|
| **Solid winner**, 10% or more below the high | 81 | 84% | **+34%** | -8% | +22% |
| the same, held for two years | 56 | 93% | **+81%** | +6% | +47% |
| nearer to the high | 113 | 76% | +31% | -12% | +20% |
| a giant that earned under 5% in one of four years | 14 | 57% | +19% | -20% | +22% |
| one size smaller, $200bn to $500bn | 243 | 65% | +13% | -25% | +20% |
| **Rebound**, normal market | 105 | 63% | **+31%** | -22% | +18% |
| rebound power under 1.5 | 354 | 56% | +7% | -30% | +20% |
| **Rebound**, nervous market | 89 | 80% | **+41%** | -16% | +27% |
| rebound power under 1.5 | 292 | 72% | +20% | -21% | +31% |
| **Rebound**, panic | 49 | 86% | **+53%** | -9% | +40% |
| rebound power under 1.5 | 244 | 85% | +33% | -6% | +47% |
| **Big demand**, near the high, normal market | 109 | 64% | **+24%** | -33% | +18% |
| rebound power under 1.5 | 298 | 57% | +8% | -33% | +15% |
| near the high, nervous or panic | 14 | 50% | +3% | -40% | +17% |
| the same, any rebound power | 73 | 58% | +12% | -21% | +27% |
| **Big demand**, rising again after a fall | 40 | 78% | **+53%** | -20% | +28% |

Step by step, after a fall: rebound power 0 to 1.0 made +12%, 1.0 to 1.3 +20%, 1.3 to 1.5
+27%, 1.5 to 1.7 +27%, 1.7 to 2.0 +36%, above 2.0 +70%.

**The whole account**, day by day from 2019 to May 2026, costs included:

| | Per year | Worst fall |
|---|---|---|
| **The plan** | **28.7%** | **-39%** |
| The same, without big demand | 27.5% | -42% |
| The same, without solid winners | 27.7% | -37% |
| The same, big demand near the high in any market | 29.0% | -45% |
| The same, rebounds in every free place | 27.5% | -44% |
| The same, any rebound power | 26.5% | -35% |
| The same, solid winners sold after a year | 28.2% | -41% |
| The same, giants of one good year too | 31.7% | -39% |
| The same, every purchase 20% | 28.1% | -56% |
| The same, never out of the fund | 29.4% | -42% |
| **The same, with the guards' trailing stop** | **20.1%** | **-30%** |
| Solid winners only | 22.5% | -33% |
| Nasdaq 100 all the time | 24.1% | -35% |
| S&P 500 all the time | 17.8% | -34% |

**Newer purchases**, followed to 31 December 2026 (IBKR prices):

- *Rebounds:* 20 from May 2025 to March 2026. 18 made money, +33% on average, Nasdaq +15%.
  Only partly new: the first look at rebound power used returns up to November 2025.
- *Big demand near the high:* 34 from June to December 2025, a year later 59% had made money,
  +75% on average, +39% without two purchases of Micron, Nasdaq +22%. The 14 from 2026 stood
  at +8%, Nasdaq +9%.
- *The eight stocks the plan held in May 2026* lost 15% until they were sold or the year
  ended, the fund 8%. What it would have bought after May is unknown.

**Young companies like QNT.** 31 well-known listings of 2018 to 2021, weekly prices. Bought
within six months of the high, when already down by half: 36% made money, 29% were cut in
half. After six months of falling, with rebound power of 1.5 and a rising price: 76% made
money, +61% on average. One in seven was still cut in half.

Read this honestly:

- Nothing here is almost certain. One solid winner in six was worth less after a year. Meta
  bought in December 2021 had lost 65% a year later, and Microsoft bought at the top of 1999
  needed until 2016. The test has 10 giants in one good era for giants.
- Half of the lead is one year. In 2023, after buying in the panic of 2022, the plan made
  +81% and the fund +55%. Without that year it was 2 points a year better, not 5.
- Other numbers, sizes and limits gave 26% to 32%, so the exact settings hardly matter.
- The four-year rule is there because Yan wants solid companies, not because it earned more.
  Single purchases did better with it. The whole account did worse, because of two trades: a
  Tesla it left out (January 2023, +280%) and a Palantir it then bought three months later.
- Rebound power came first among 27 measurements, and a best of 27 always looks better than
  it is. More than half of the rebound purchases were chip companies.
- Big demand near the high lives off a few big winners. Half of those purchases made less
  than 13%. Selling a winner early would ruin it.
- Panic means two sell-offs here, 2020 and 2022.
- Prices leave out companies that left the index or went bankrupt, which flatters every
  number.
- The account test had no sector limit and no cash buffer. The live desk has both, so it will
  swing less and earn less.

**What did not help:** support and resistance, trading volume, RSI alone, and for a proven
company the length of the fall. Support and resistance are shown for your own judgement.

**Ideas that were dropped:**

- *The first rule* (sudden drop, 35% below the high, any rebound power): +37% until May 2025,
  0% on the 33 purchases after that. See `scripts/conviction_study.py`.
- *Following the trend* (the eight strongest stocks, whatever their sales): best of all until
  May 2026. By December seven of its eight had lost 36% on average, the fund 8%.
- *Trading earnings:* great companies beat the S&P around their report 51% of the time.
- *A stop or a trend exit for stocks near their high:* none of twelve versions earned more than
  waiting for the year to end.

## Does it still work?

Every weekday evening `runtime/conviction_scan.py` writes each company that became ready into
the shadow ledger (`runtime/rule_record.py`), next to similar ones that the rules pass over:
slow movers after the same fall, slow movers near their high, and for the giants the next
size. `/rule` shows whether the picked ones do better, measured after three weeks, two months,
four and eight. From two months on a message says so once a month, unasked. Under 20 companies
on either side it says "too early".

The company check is scored the same way: `/edge 126` and `/edge 252` show whether passed
companies beat failed ones. First answer in July 2027. The agents are scored in `/memory`
from all stored calls against SPY. Three of eight run; none of the scores is proof yet.

## The market alerts

`runtime/market_signal.py`. Reproduce with `python scripts/market_signal_study.py` (S&P 500
and VIX, 1990 to May 2026).

| Warning | Another 10% fall within 3 months | Any day |
|---|---|---|
| First close 1% below the 200-day average | 16% | 14% |
| 50-day under the 200-day average | 20% | 14% |
| VIX up 30% in a week | 16% | 14% |
| 5% below the high | 12% | 14% |
| Calm near the high, VIX under 13 | 0% | 14% |
| **Risk ahead**: below the 200-day average, and either that average is falling with the VIX over 25, or the VIX is below the market's actual swings | **41%** (27 cases) | 14% |

- Before 2008 risk ahead scored 23% against 12%, since then 57% against 16%.
- Out of the Nasdaq 100 while it is on: about 3 points a year less since 2008, and a worst
  fall of 30% instead of 47%. It is an insurance, not a way to earn more.
- **All clear:** the alarm ends. Six months later the S&P was up 81% of the time, +8.1%; on
  any day 74%, +4.9%.
- **Beaten down:** the S&P is 20% below its high. Rebounds may now take every free place.
- **Panic:** the VIX closes at 40 or more. Nine cases. A year later +18.6% against +10.2%,
  after falling another 9% first.
- About 35 rules were tried. Three picked from 35 look better in the past than they will in
  the future.

**Looked at and left out.** Order books: what they say is gone within minutes. Dealer gamma:
it says how bumpy a day will be, not where it goes. Index put/call ratios: no informed
trading was found in index options. An inverted VIX curve: if anything a sign to buy.

**Event odds** (`runtime/event_odds.py`). Polymarket questions on wars, tariffs and the Fed
with real money behind them. A message when the odds move 20 points in a day, or when an
attack, a war or the end of a ceasefire becomes likely (70%). A heads-up, not a tested
signal: past shocks cost the S&P about 1% on the first day.

## Commands

| | |
|---|---|
| `/cycle` | debate, company checks, proposal for your approval |
| `/approve`, `/approve 50`, `/approve only SYM`, `/approve all except SYM` | all, half, or part of it |
| `/board` | what is ready to buy, big demand that waits for a normal market, and what your other stocks still need |
| `/check SYM` | check one company: business, rebound power, support, resistance (two model calls) |
| `/risk` | which market this is, the plan for it, event odds |
| `/rule` | are the buying rules still working? |
| `/news`, `/news now` | your holdings; free |
| `/watchlist add SYM` | the desk looks here first; a young company comes in without the sales |
| `/unhold SYM` | a stock pinned with `/hold` is never bought |

## Settings

See the "How stocks are picked" block in `.env.example`.

- `IDLE_FUND=QQQ` and `MAX_FUND_PCT=0.70`: the fund for waiting money and how big it may get,
  as a share of the account. Both are needed. Empty and 0 keep that money in cash.
- `GUARD_CONVICTION=alert`: neither the trailing stop nor a position limit sells a company the
  desk holds; you get a message instead. `sell` is the default.
- `CYCLE_EVERY_WEEKS=0`: nothing on a schedule.
- `SEC_USER_AGENT`: a name and email you choose. Empty means no filings, and then the company
  check can't tell a signed contract from an announced one.
- Needs `AGENT_PM_SLEEVE_PCT` above 0 and `STRATEGY_SLEEVE_PCT=0`. With a mechanical sleeve
  the momentum book would trade next to it.

## What can go quietly wrong

The ops watch (`runtime/ops_watch.py`) reports when one of the free watchers has stopped or
can't reach its feed, so silence means calm. A market reading older than a week counts as
unknown, and then nothing is bought. Yahoo sometimes has no accounts for a company: the board
then names it instead of judging it. A fund that can't be used (not tradeable here, pinned,
or your own shares) is named on the card, and its money stays in cash.
