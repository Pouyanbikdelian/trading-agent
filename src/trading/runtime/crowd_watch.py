r"""Crowded-dump watch — PAPER ONLY. Detects "crowded exit" days and tracks the
rebound of the dumped names, without ever touching the order path.

Why
---
Research 2026-12-02/03 (docs/research/2026-12-02-crowd-alpha-lab.md): on days when
more than 6 of the ~300 most liquid US stocks fall worse than -3 sigma *after
removing market, sector and style moves* (PCA-10 residuals), the names that fell
on NORMAL volume (no news) rebounded +82bp over the next 5 days vs SPY
(ex-2020, ~12 trigger days a year, 60% hit). Single-name drops on quiet days do
not rebound; news-driven (huge-volume) drops keep falling. The thresholds were
chosen in-sample and the price cache holds only today's index members, so the
number is optimistic. This module is the honest next step: track it live, on
paper, before any money goes near it (hard rule #3).

What it does each weekday after the cache refresh
-------------------------------------------------
1. Reads the local price cache (no network), builds factor-neutral residuals.
2. If today is a trigger day, records a paper basket (names, closes, SPY close)
   and returns it for a Telegram note.
3. Grades every paper basket that is 5 trading days old: basket return minus
   SPY return, minus a 20bp round-trip cost, and keeps a running scorecard.

No LLM, no orders, no risk-manager involvement.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trading.core.logging import logger

STATE_FILENAME = "crowd_watch.json"
SCHEDULE_TIMEZONE = "America/New_York"
SCHEDULE_HOUR = 18
SCHEDULE_MINUTE = 55

UNIVERSE = 300  # most liquid names by 20-day median dollar volume
PCA_K = 10  # factors removed (market, sectors, styles)
FIT_DAYS = 252  # factor fit window
Z_DAYS = 60  # residual volatility window
CRASH_Z = -3.0  # residual move counted as a crash
MIN_CRASHES = 7  # "more than 6" crashes = crowded day
QUIET_VOLUME = 2.0  # volume below 2x its 20-day median = no news
HOLD_DAYS = 5
COST_RT = 0.0020  # 20bp round trip, stock leg + SPY hedge, conservative
MAX_NAMES = 700


def _read_cache(data_dir: Path, max_names: int = MAX_NAMES) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Adjusted closes and volumes for every cached equity, last ~400 rows."""
    closes: dict[str, pd.Series] = {}
    vols: dict[str, pd.Series] = {}
    eq = Path(data_dir) / "equity"
    for i, p in enumerate(sorted(eq.glob("*/1[dD].parquet"))):
        if i >= max_names:
            break
        try:
            df = pd.read_parquet(p)
        except Exception:
            continue
        if "close" not in df or "volume" not in df or len(df) < FIT_DAYS + Z_DAYS:
            continue
        df = df.iloc[-400:]
        px = df["adj_close"] if "adj_close" in df else df["close"]
        idx = pd.to_datetime(df.index, utc=True).normalize()
        closes[p.parent.name] = pd.Series(px.to_numpy(dtype=float), index=idx)
        vols[p.parent.name] = pd.Series(df["volume"].to_numpy(dtype=float), index=idx)
    return pd.DataFrame(closes).sort_index(), pd.DataFrame(vols).sort_index()


def _spy_close(data_dir: Path) -> pd.Series | None:
    for sub in ("etf", "equity"):
        for p in (Path(data_dir) / sub / "SPY").glob("1[dD].parquet"):
            df = pd.read_parquet(p)
            px = df["adj_close"] if "adj_close" in df else df["close"]
            s = pd.Series(px.to_numpy(dtype=float), index=pd.to_datetime(df.index, utc=True))
            return s.set_axis(s.index.normalize()).sort_index()
    return None


def _loadings(rets: pd.DataFrame, names: pd.Index, end: int) -> tuple[pd.Index, np.ndarray] | None:
    """PCA loadings (raw-return units) fitted on the FIT_DAYS rows before row `end`."""
    hist = rets[names].iloc[max(0, end - FIT_DAYS) : end]
    hist = hist.dropna(axis=1, thresh=int(FIT_DAYS * 0.9))
    if len(hist) < FIT_DAYS * 0.9 or hist.shape[1] < 100:
        return None
    sd = hist.std().replace(0, np.nan)
    z = ((hist - hist.mean()) / sd).fillna(0.0).to_numpy()
    _, _, vt = np.linalg.svd(z, full_matrices=False)
    return hist.columns, vt[:PCA_K].T * sd.fillna(0).to_numpy()[:, None]


def residuals(closes: pd.DataFrame, volumes: pd.DataFrame) -> dict[str, Any] | None:
    """Factor-neutral residual z-scores and volume ratios for the latest day.

    Mirrors the research construction exactly, because the result turned out to
    depend on it: loadings are refitted at each MONTH START on the 252 days
    before it, and every day is projected only on loadings fitted before that
    month began, so every residual is out-of-sample. (A daily refit whose fit
    window overlaps the 60-day volatility window shrinks the residual sd,
    inflates z, and in replay doubled the trigger count and erased the edge.)
    """
    rets = closes.pct_change(fill_method=None).clip(-0.5, 0.5)
    dollar = closes * volumes
    names = dollar.rolling(20).median().shift(1).iloc[-1].dropna().nlargest(UNIVERSE).index
    n = len(rets)
    first = n - (Z_DAYS + 1)
    if first < FIT_DAYS + 25:
        return None
    months = pd.Index([(d.year, d.month) for d in rets.index])
    res = pd.DataFrame(np.nan, index=rets.index[first:], columns=names)
    t = first
    while t < n:
        m0 = t
        while m0 > 0 and months[m0 - 1] == months[t]:
            m0 -= 1  # start of t's calendar month
        t_end = t
        while t_end < n and months[t_end] == months[t]:
            t_end += 1
        fit = _loadings(rets, names, m0)
        if fit is not None:
            cols, load = fit
            y_all = rets[cols].iloc[t:t_end].to_numpy()
            for k, y in enumerate(y_all):
                ok = np.isfinite(y)
                if ok.sum() < 100:
                    continue
                f, *_ = np.linalg.lstsq(load[ok], y[ok], rcond=None)
                res.loc[rets.index[t + k], cols[ok]] = y[ok] - load[ok] @ f
        t = t_end
    resid_sd = res.iloc[:-1].std()
    zt = res.iloc[-1] / resid_sd
    vol_ratio = volumes[names].iloc[-1] / volumes[names].iloc[-21:-1].median()
    if zt.notna().sum() < 100:
        return None
    return {"date": rets.index[-1], "z": zt, "vol_ratio": vol_ratio}


def detect(closes: pd.DataFrame, volumes: pd.DataFrame) -> dict[str, Any] | None:
    """Return a trigger dict for the latest day, or None (also when data is thin)."""
    r = residuals(closes, volumes)
    if r is None:
        return None
    z, vr = r["z"], r["vol_ratio"]
    crashes = z[z < CRASH_Z]
    quiet = [s for s in crashes.index if np.isfinite(vr.get(s, np.nan)) and vr[s] < QUIET_VOLUME]
    out = {
        "date": r["date"].date().isoformat(),
        "crashes": len(crashes),
        "quiet_names": sorted(quiet),
        "news_names": sorted(set(crashes.index) - set(quiet)),
        "trigger": bool(len(crashes) >= MIN_CRASHES and quiet),
    }
    return out


def _load(state_dir: Path) -> dict[str, Any]:
    try:
        payload = json.loads((Path(state_dir) / STATE_FILENAME).read_text())
        return payload if isinstance(payload, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(state_dir: Path, payload: dict[str, Any]) -> None:
    path = Path(state_dir) / STATE_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".crowd-", suffix=".json")
    with os.fdopen(fd, "w") as fh:
        json.dump(payload, fh, indent=1, default=str)
    os.replace(tmp, path)


def grade(
    events: list[dict[str, Any]], closes: pd.DataFrame, spy: pd.Series
) -> list[dict[str, Any]]:
    """Fill in results for open baskets that are HOLD_DAYS trading days old."""
    graded = []
    dates = closes.index
    for ev in events:
        if ev.get("status") != "open":
            continue
        d0 = pd.Timestamp(ev["date"], tz="UTC")
        after = dates[dates > d0]
        if len(after) < HOLD_DAYS:
            continue
        d1 = after[HOLD_DAYS - 1]
        rets = [
            closes.at[d1, s] / px - 1
            for s, px in ev["entry"].items()
            if s in closes and np.isfinite(closes.at[d1, s]) and px
        ]
        if not rets or d1 not in spy.index or d0 not in spy.index:
            continue
        spy_ret = float(spy[d1] / spy[d0] - 1)
        basket = float(np.mean(rets))
        ev.update(
            status="graded",
            exit_date=d1.date().isoformat(),
            basket_ret=basket,
            spy_ret=spy_ret,
            hedged_net=basket - spy_ret - COST_RT,
        )
        graded.append(ev)
    return graded


def scorecard(events: list[dict[str, Any]]) -> dict[str, Any]:
    done = [e["hedged_net"] for e in events if e.get("status") == "graded"]
    if not done:
        return {"n": 0}
    arr = np.array(done)
    return {"n": len(arr), "mean_bp": float(arr.mean() * 1e4), "hit": float((arr > 0).mean())}


def run(state_dir: Path, data_dir: Path, *, now: datetime | None = None) -> dict[str, Any]:
    """One post-close pass: grade old baskets, detect today's. Never raises on data."""
    now = now or datetime.now(tz=timezone.utc)
    closes, vols = _read_cache(Path(data_dir))
    spy = _spy_close(Path(data_dir))
    state = _load(Path(state_dir))
    events: list[dict[str, Any]] = list(state.get("events") or [])
    result: dict[str, Any] = {"t": now.isoformat(), "new": None, "graded": []}
    if closes.empty or spy is None:
        result["skipped"] = "price cache empty or SPY missing"
        return result
    result["graded"] = grade(events, closes, spy)
    sig = detect(closes, vols)
    if sig is None:
        result["skipped"] = "not enough history for the factor fit"
    else:
        result["latest"] = sig
        already = any(e.get("date") == sig["date"] for e in events)
        if sig["trigger"] and not already:
            last = closes.iloc[-1]
            ev = {
                "date": sig["date"],
                "crashes": sig["crashes"],
                "status": "open",
                "entry": {s: float(last[s]) for s in sig["quiet_names"] if np.isfinite(last[s])},
                "skipped_news_names": sig["news_names"],
            }
            events.append(ev)
            result["new"] = ev
    state.update(events=events[-200:], last_run=result["t"], latest=result.get("latest"))
    state["scorecard"] = scorecard(events)
    result["scorecard"] = state["scorecard"]
    _save(Path(state_dir), state)
    logger.bind(component="crowd_watch").info(
        f"crowd watch: latest={result.get('latest')}, new={bool(result['new'])}, "
        f"graded={len(result['graded'])}"
    )
    return result


def format_new(ev: dict[str, Any]) -> str:
    names = ", ".join(sorted(ev["entry"]))
    return (
        "🧪 *Crowded-dump day (paper only, no orders)*\n"
        f"{ev['crashes']} liquid stocks crashed on factor-neutral moves today. "
        f"Quiet-volume (no-news) names tracked: {names}.\n"
        f"Skipped as news-driven: {', '.join(ev['skipped_news_names']) or 'none'}.\n"
        "_Research: such baskets beat SPY by ~+0.6–0.8% over 5 days after costs. "
        "Grading this one in 5 trading days._"
    )


def format_graded(ev: dict[str, Any], card: dict[str, Any]) -> str:
    return (
        f"🧪 *Crowded-dump paper result* ({ev['date']} → {ev['exit_date']}): "
        f"basket {ev['basket_ret'] * 100:+.2f}%, SPY {ev['spy_ret'] * 100:+.2f}%, "
        f"net after costs {ev['hedged_net'] * 100:+.2f}%.\n"
        f"Running paper score: {card['n']} baskets, avg {card['mean_bp']:+.0f}bp, "
        f"hit {card['hit']:.0%}."
    )
