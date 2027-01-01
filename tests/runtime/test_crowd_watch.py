"""Crowded-dump watch: paper-only detector and grader (runtime/crowd_watch.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from trading.runtime import crowd_watch as cw


def _panel(n_names: int = 150, n_days: int = 380, seed: int = 1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2025-01-01", periods=n_days, tz="UTC")
    market = rng.normal(0.0003, 0.01, n_days)
    rets = market[:, None] + rng.normal(0, 0.015, (n_days, n_names))
    closes = pd.DataFrame(
        100 * np.exp(np.cumsum(rets, axis=0)),
        index=idx,
        columns=[f"S{i:03d}" for i in range(n_names)],
    )
    vols = pd.DataFrame(
        1e6 * (1 + rng.random((n_days, n_names))), index=idx, columns=closes.columns
    )
    return closes, vols


def test_quiet_day_does_not_trigger() -> None:
    closes, vols = _panel()
    sig = cw.detect(closes, vols)
    assert sig is not None and sig["trigger"] is False


def test_crowded_dump_on_normal_volume_triggers_and_skips_news_names() -> None:
    closes, vols = _panel()
    hit = list(closes.columns[:12])
    closes.loc[closes.index[-1], hit] *= 0.88  # -12% idiosyncratic on the last day
    news = hit[:3]
    vols.loc[vols.index[-1], news] *= 10  # three of them on news-sized volume
    sig = cw.detect(closes, vols)
    assert sig["trigger"] is True and sig["crashes"] >= 12
    assert set(news) <= set(sig["news_names"]) and not set(news) & set(sig["quiet_names"])


def test_single_name_crash_is_not_crowded() -> None:
    closes, vols = _panel()
    closes.loc[closes.index[-1], "S000"] *= 0.8
    assert cw.detect(closes, vols)["trigger"] is False


def test_grade_after_hold_days_hedged_and_net_of_cost() -> None:
    idx = pd.bdate_range("2026-01-01", periods=10, tz="UTC")
    closes = pd.DataFrame({"A": np.linspace(100, 110, 10), "B": 100.0}, index=idx)
    spy = pd.Series(np.linspace(500, 505, 10), index=idx)
    ev = {
        "date": idx[2].date().isoformat(),
        "status": "open",
        "entry": {"A": float(closes.at[idx[2], "A"]), "B": 100.0},
    }
    out = cw.grade([ev], closes, spy)
    assert len(out) == 1 and ev["status"] == "graded"
    d1 = idx[2 + cw.HOLD_DAYS]
    basket = ((closes.at[d1, "A"] / closes.at[idx[2], "A"] - 1) + 0) / 2
    assert abs(ev["hedged_net"] - (basket - (spy[d1] / spy[idx[2]] - 1) - cw.COST_RT)) < 1e-12


def test_run_writes_paper_state_and_never_twice(tmp_path) -> None:
    closes, vols = _panel()
    hit = list(closes.columns[:12])
    closes.loc[closes.index[-1], hit] *= 0.88
    data = tmp_path / "data"
    for s in closes:
        d = data / "equity" / s
        d.mkdir(parents=True)
        pd.DataFrame({"close": closes[s], "volume": vols[s]}).to_parquet(d / "1d.parquet")
    d = data / "etf" / "SPY"
    d.mkdir(parents=True)
    pd.DataFrame({"close": closes.mean(axis=1), "volume": 1e7}).to_parquet(d / "1d.parquet")
    first = cw.run(tmp_path / "state", data)
    second = cw.run(tmp_path / "state", data)
    assert first["new"] is not None and second["new"] is None
    assert "Crowded-dump" in cw.format_new(first["new"])
