"""Idea board: several independent screens feeding the PM, not one ranking.

Why this exists (2026-12-10). For two months the PM proposed the same four
healthcare names while the regime sleeve read bear. Cause: the PM's only
door for a new name was the slow 126/21 momentum ladder, whose mechanical
picks rebalance quarterly, plus three alternatives from the same ranking.
A 5-month trend ranking cannot see a rotation until months after it
starts, and it cannot see a quality name pulling back to support at all,
because by construction that name has weak recent momentum.

So the PM now reviews ideas from several families, each computed in code
from the runner's own price frame (no tokens, no network):

* ``momentum_slow``        the existing ladder (the system's trading core)
* ``momentum_fast_rel``    ~3-month strength vs the name's own sector
* ``pullback_support``     long-term uptrend intact, 10-35% off the high,
                           sitting on its 200d/50d average, turning up
* ``sector_rotation``      not-yet-extended names in sectors whose
                           leadership is accelerating (1m vs 3m)
* ``defensive_lowvol``     low-vol, low-beta names with positive trend

plus market-level statistics that say whether a rotation is under way:
breadth, sector leadership churn and the momentum factor's recent return.

Nothing here selects weights or creates orders. Every row says which screen
produced it and the exact numbers behind it, so the shadow ledger can grade
which screen earns its place. The slow momentum config itself is unchanged
(docs/winning_config.md): this widens the supply, it does not speed up the
ranking.
"""

from __future__ import annotations

from math import isfinite
from typing import Any

import numpy as np
import pandas as pd

# The live runner loads exactly 252 bars (one trading year). The first
# version required 260 and so returned None on every live run, silently
# (2026-12-10). Every window below fits inside 230 bars.
MIN_BARS = 230

SOURCES = (
    "momentum_slow",
    "momentum_fast_rel",
    "pullback_support",
    "sector_rotation",
    "defensive_lowvol",
)

# How many names from each source the PM MUST review, by market state.
# In risk-off the trend core gets fewer mandatory slots: a 5-month ranking
# is the signal most exposed to a turn, and it is still visible as context.
REVIEW_SLOTS: dict[str, dict[str, int]] = {
    "risk_on": {
        "momentum_slow": 8,
        "momentum_fast_rel": 3,
        "pullback_support": 3,
        "sector_rotation": 3,
        "defensive_lowvol": 1,
    },
    "neutral": {
        "momentum_slow": 5,
        "momentum_fast_rel": 3,
        "pullback_support": 4,
        "sector_rotation": 3,
        "defensive_lowvol": 2,
    },
    "risk_off": {
        "momentum_slow": 3,
        "momentum_fast_rel": 2,
        "pullback_support": 4,
        "sector_rotation": 3,
        "defensive_lowvol": 4,
    },
}


def _r(x: Any, nd: int = 4) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if isfinite(v) else None


def _rsi(series: pd.Series, n: int = 14) -> float | None:
    d = series.diff().dropna().iloc[-(n * 5) :]
    if len(d) < n + 1:
        return None
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean().iloc[-1]
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean().iloc[-1]
    if dn <= 0:
        return 100.0
    return float(100 - 100 / (1 + up / dn))


def _clean(prices: pd.DataFrame) -> pd.DataFrame:
    px = prices.sort_index()
    px = px.loc[:, px.iloc[-MIN_BARS:].notna().mean() >= 0.95]
    return px.ffill(limit=3)


def _sector_of(symbol: str, sector_map: dict[str, str]) -> str:
    return str(sector_map.get(symbol) or "Unknown")


def market_statistics(prices: pd.DataFrame, sector_map: dict[str, str]) -> dict[str, Any]:
    """Is the market rotating? Facts only, computed from the universe itself."""
    px = _clean(prices)
    if px.shape[0] < MIN_BARS or px.shape[1] < 20:
        return {}
    last = px.iloc[-1]
    sma50 = px.iloc[-50:].mean()
    sma200 = px.iloc[-200:].mean()
    ret = px.pct_change(fill_method=None)
    ew = (1 + ret.mean(axis=1).fillna(0)).cumprod()

    hi52 = px.iloc[-252:].max()
    lo52 = px.iloc[-252:].min()
    new_highs = int((last >= hi52 * 0.999).sum())
    new_lows = int((last <= lo52 * 1.001).sum())

    # Momentum factor's last month: top vs bottom decile of the slow ranking
    # formed BEFORE that month. Negative = trend leaders now lagging, the
    # classic signature of a momentum turn.
    formation = px.shift(42).pct_change(105, fill_method=None).iloc[-1].dropna()
    mom_factor_1m = None
    if len(formation) >= 50:
        q = max(5, len(formation) // 10)
        top = formation.nlargest(q).index
        bot = formation.nsmallest(q).index
        r21 = px.iloc[-1] / px.iloc[-22] - 1
        mom_factor_1m = float(r21[top].mean() - r21[bot].mean())

    sectors = sector_strength(px, sector_map)
    churn = None
    if len(sectors) >= 5:
        df = pd.DataFrame(sectors).T
        churn = float(df["rel_1m"].rank().corr(df["rel_3m"].rank(), method="spearman"))

    return {
        "breadth_above_50d": _r((last > sma50).mean(), 3),
        "breadth_above_200d": _r((last > sma200).mean(), 3),
        "equal_weight_vs_200d": _r(ew.iloc[-1] / ew.iloc[-200:].mean() - 1, 4),
        "new_highs": new_highs,
        "new_lows": new_lows,
        "momentum_factor_1m": _r(mom_factor_1m, 4),
        "sector_leadership_rank_corr_1m_vs_3m": _r(churn, 3),
        "notes": (
            "momentum_factor_1m < 0: last month's trend leaders lagged the laggards. "
            "sector rank corr near 0 or negative: this month's leading sectors are "
            "not the last quarter's, i.e. leadership is rotating."
        ),
    }


def market_state(stats: dict[str, Any], regime: str | None) -> str:
    """Three-way label for review-slot allocation. Regime sleeve wins on bear."""
    if (regime or "").lower().startswith("bear"):
        return "risk_off"
    b200 = stats.get("breadth_above_200d")
    mf = stats.get("momentum_factor_1m")
    ew = stats.get("equal_weight_vs_200d")
    if b200 is None:
        return "neutral"
    if b200 < 0.40 or (ew is not None and ew < 0):
        return "risk_off"
    if b200 > 0.60 and (mf is None or mf > -0.02) and (regime or "").startswith("bull/calm"):
        return "risk_on"
    return "neutral"


def sector_strength(px: pd.DataFrame, sector_map: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Equal-weight member index per sector, relative to the whole universe."""
    r21 = px.iloc[-1] / px.iloc[-22] - 1
    r63 = px.iloc[-1] / px.iloc[-64] - 1
    u21, u63 = float(r21.median()), float(r63.median())
    groups: dict[str, list[str]] = {}
    for sym in px.columns:
        groups.setdefault(_sector_of(sym, sector_map), []).append(sym)
    out: dict[str, dict[str, Any]] = {}
    for sector, syms in groups.items():
        if sector == "Unknown" or len(syms) < 5:
            continue
        rel_1m = float(r21[syms].median()) - u21
        rel_3m = float(r63[syms].median()) - u63
        out[sector] = {
            "members": len(syms),
            "rel_1m": _r(rel_1m),
            "rel_3m": _r(rel_3m),
            # Positive: this month's relative strength beats the quarter's
            # pace, i.e. money is moving in now.
            "acceleration": _r(rel_1m - rel_3m / 3.0),
        }
    return out


def _row(source: str, symbol: str, score: float, **facts: Any) -> dict[str, Any]:
    return {
        "source": source,
        "symbol": symbol,
        "score": _r(score),
        **{k: v for k, v in facts.items() if v is not None},
    }


def screen_fast_relative(px: pd.DataFrame, sector_map: dict[str, str], n: int) -> list[dict]:
    r63 = px.shift(5).iloc[-1] / px.shift(5).iloc[-64] - 1
    sec_med = r63.groupby(lambda s: _sector_of(s, sector_map)).median()
    rel = r63 - r63.index.map(lambda s: sec_med.get(_sector_of(s, sector_map), np.nan))
    rel = rel.dropna().sort_values(ascending=False)
    return [
        _row(
            "momentum_fast_rel",
            s,
            float(v),
            ret_3m_skip1w=_r(r63[s]),
            vs_sector=_r(v),
            sector=_sector_of(s, sector_map),
        )
        for s, v in rel.head(n).items()
    ]


def screen_pullback_support(px: pd.DataFrame, sector_map: dict[str, str], n: int) -> list[dict]:
    """Quality trend pulled back to support and starting to turn.

    Requires: 12m return > 0 and a rising 200d average (the long trend is
    intact); 10-35% below the 52w high (a real pullback, not a collapse);
    price within 4% of its 200d or 50d average (sitting on support); and a
    turn — 5d return > 0 or RSI(14) <= 40 (washed out). Score favours being
    closest to support with the deepest reset that still has an intact trend.
    """
    out = []
    for s in px.columns:
        p = px[s].dropna()
        if len(p) < MIN_BARS:
            continue
        last = float(p.iloc[-1])
        sma200 = float(p.iloc[-200:].mean())
        sma200_prev = float(p.iloc[-221:-21].mean())
        sma50 = float(p.iloc[-50:].mean())
        r12 = last / float(p.iloc[-min(len(p), 253)]) - 1  # ~12m, or the full window
        hi = float(p.iloc[-252:].max())
        off_high = 1 - last / hi
        if not (r12 > 0 and sma200 > sma200_prev and 0.10 <= off_high <= 0.35):
            continue
        dist200 = last / sma200 - 1
        dist50 = last / sma50 - 1
        support, dist = ("200d", dist200) if abs(dist200) <= abs(dist50) else ("50d", dist50)
        if abs(dist) > 0.04:
            continue
        r5 = last / float(p.iloc[-6]) - 1
        rsi = _rsi(p)
        if not (r5 > 0 or (rsi is not None and rsi <= 40)):
            continue
        score = off_high - abs(dist) * 2 + max(r5, 0)
        out.append(
            _row(
                "pullback_support",
                s,
                score,
                off_52w_high=_r(off_high, 3),
                support=support,
                dist_to_support=_r(dist, 3),
                rsi14=_r(rsi, 1),
                ret_5d=_r(r5),
                ret_12m=_r(r12, 3),
                sector=_sector_of(s, sector_map),
            )
        )
    out.sort(key=lambda r: r["score"] or 0, reverse=True)
    return out[:n]


def screen_sector_rotation(
    px: pd.DataFrame, sector_map: dict[str, str], sectors: dict[str, dict], n: int
) -> list[dict]:
    """Not-yet-extended names inside the 2 sectors gaining leadership fastest."""
    rising = sorted(
        (k for k, v in sectors.items() if (v.get("acceleration") or 0) > 0),
        key=lambda k: sectors[k]["acceleration"],
        reverse=True,
    )[:2]
    if not rising:
        return []
    r21 = px.iloc[-1] / px.iloc[-22] - 1
    yr = px.iloc[-252:]
    pct = (px.iloc[-1] - yr.min()) / (yr.max() - yr.min())
    rows = []
    for s in px.columns:
        sec = _sector_of(s, sector_map)
        if sec not in rising or not isfinite(float(pct.get(s, np.nan))):
            continue
        if float(pct[s]) > 0.85 or float(r21[s]) <= 0:
            continue  # already extended, or not participating
        rows.append(
            _row(
                "sector_rotation",
                s,
                float(r21[s]) * (1 - float(pct[s])),
                sector=sec,
                sector_acceleration=sectors[sec]["acceleration"],
                ret_1m=_r(r21[s]),
                pctile_52w=_r(pct[s], 2),
            )
        )
    rows.sort(key=lambda r: r["score"] or 0, reverse=True)
    return rows[:n]


def screen_defensive(px: pd.DataFrame, sector_map: dict[str, str], n: int) -> list[dict]:
    ret = px.pct_change(fill_method=None).iloc[-126:]
    mkt = ret.mean(axis=1)
    var = float(mkt.var())
    if var <= 0:
        return []
    vol = ret.iloc[-60:].std() * np.sqrt(252)
    beta = ret.apply(lambda c: c.cov(mkt)) / var
    r126 = px.iloc[-1] / px.iloc[-127] - 1
    ok = (r126 > 0) & (beta < 0.8)
    cand = vol[ok].dropna().sort_values().head(n)
    return [
        _row(
            "defensive_lowvol",
            s,
            -float(v),
            vol_60d=_r(v, 3),
            beta_6m=_r(beta[s], 2),
            ret_6m=_r(r126[s], 3),
            sector=_sector_of(s, sector_map),
        )
        for s, v in cand.items()
    ]


def unavailable_reason(prices: pd.DataFrame | None) -> str | None:
    """Why ``build_idea_board`` would return None, in words for a log/card."""
    if prices is None or getattr(prices, "empty", True):
        return "no price frame"
    px = _clean(prices)
    if px.shape[0] < MIN_BARS:
        return f"only {px.shape[0]} bars, need {MIN_BARS}"
    if px.shape[1] < 20:
        return f"only {px.shape[1]} names with complete history, need 20"
    return None


def build_idea_board(
    prices: pd.DataFrame,
    *,
    sector_map: dict[str, str],
    momentum_ranked: list[str],
    regime: str | None = None,
    per_source: int = 8,
) -> dict[str, Any] | None:
    """Every screen's top names, the market stats and the review slots."""
    if prices is None or getattr(prices, "empty", True):
        return None
    px = _clean(prices)
    if px.shape[0] < MIN_BARS or px.shape[1] < 20:
        return None
    stats = market_statistics(px, sector_map)
    state = market_state(stats, regime)
    sectors = sector_strength(px, sector_map)
    screens: dict[str, list[dict]] = {
        "momentum_slow": [
            _row("momentum_slow", s, float(per_source - i))
            for i, s in enumerate(momentum_ranked[:per_source])
        ],
        "momentum_fast_rel": screen_fast_relative(px, sector_map, per_source),
        "pullback_support": screen_pullback_support(px, sector_map, per_source),
        "sector_rotation": screen_sector_rotation(px, sector_map, sectors, per_source),
        "defensive_lowvol": screen_defensive(px, sector_map, per_source),
    }
    # A screen that silently returns nothing looks exactly like a screen
    # that found nothing. Say which inputs were missing.
    warnings = []
    if not sectors:
        warnings.append(
            "no sector tags (fundamentals cache missing?) - sector_rotation is empty and "
            "momentum_fast_rel is measured vs the whole universe, not the sector"
        )
    warnings += [f"{k}: no names passed this screen" for k, v in screens.items() if not v]
    return {
        "warnings": warnings,
        "market_state": state,
        "regime_sleeve": regime,
        "market_statistics": stats,
        "sector_strength": sectors,
        "review_slots": REVIEW_SLOTS[state],
        "screens": screens,
        "note": (
            "Independent screens, each a reason to LOOK, none a buy signal. "
            "momentum_slow is the system's tested core; the others are unproven "
            "until the shadow ledger grades them."
        ),
    }


def idea_symbols(board: dict[str, Any] | None) -> set[str]:
    if not isinstance(board, dict):
        return set()
    return {
        str(r.get("symbol", "")).upper()
        for rows in (board.get("screens") or {}).values()
        for r in (rows or [])
        if isinstance(r, dict) and r.get("symbol")
    }


def required_from_board(
    board: dict[str, Any] | None,
    *,
    allowed: set[str],
    mechanical: list[str],
) -> tuple[list[str], dict[str, list[str]]]:
    """Mandatory review list: slot-limited per source, deduplicated, eligible only.

    ``mechanical`` (the slow strategy's actual picks) fills the momentum_slow
    slots first, so in risk-on nothing changes for the core.
    """
    if not isinstance(board, dict):
        return [], {}
    slots = board.get("review_slots") or {}
    screens = board.get("screens") or {}
    seen: list[str] = []
    by_source: dict[str, list[str]] = {}
    for source in SOURCES:
        want = int(slots.get(source, 0))
        if source == "momentum_slow":
            pool = list(mechanical) + [str(r.get("symbol")) for r in screens.get(source) or []]
        else:
            pool = [str(r.get("symbol")) for r in screens.get(source) or []]
        picked = []
        for s in dict.fromkeys(x.upper() for x in pool if x):
            if len(picked) >= want:
                break
            if s in allowed and s not in seen:
                picked.append(s)
                seen.append(s)
        by_source[source] = picked
    return seen, by_source
