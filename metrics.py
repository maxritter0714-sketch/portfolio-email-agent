"""Portfolio risk, momentum, and ETF look-through metrics."""
from __future__ import annotations

import io
import logging
import math
import os
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

import market
from analytics import (
    TDAYS,
    buy_hold_returns,
    returns_on_calendar,
    risk_stats,
    to_weekly,
    window_rate,
)
from market import _to_eur_close

log = logging.getLogger(__name__)

# Used only when the ECB can't be reached: its deposit facility rate as of Dec 2026.
FALLBACK_RISK_FREE = 0.025
MIN_HISTORY_DAYS = 60  # a holding with less history is left out of the risk figures
ECB_DEPOSIT_RATE_URL = "https://data-api.ecb.europa.eu/service/data/FM/D.U2.EUR.4F.KR.DFR.LEV"
SOURCE_ECB = "ECB deposit rate"
SOURCE_FALLBACK = "fallback"
SOURCE_OVERRIDE = "RISK_FREE_RATE"


def parse_ecb_rates(text: str) -> pd.Series:
    """The ECB data portal's CSV (`detail=dataonly`) as daily annual rates, 2.5 % → 0.025."""
    raw = pd.read_csv(io.StringIO(text))
    if raw.empty or not {"TIME_PERIOD", "OBS_VALUE"} <= set(raw.columns):
        raise ValueError("no TIME_PERIOD/OBS_VALUE rows in the ECB response")
    rates = pd.Series(pd.to_numeric(raw["OBS_VALUE"], errors="coerce").to_numpy() / 100.0,
                      index=pd.DatetimeIndex(pd.to_datetime(raw["TIME_PERIOD"])), name="risk_free")
    return rates.dropna().sort_index()


_ECB_ATTEMPTS = 2


def fetch_ecb_deposit_rates(start: date) -> pd.Series | None:
    """Daily ECB deposit facility rate from `start` on, or None when the portal can't be reached.

    The portal sometimes takes 20 s or more for a query it hasn't answered
    recently and is fast afterwards, so it gets a long read timeout and a second try.
    """
    for attempt in range(1, _ECB_ATTEMPTS + 1):
        try:
            resp = requests.get(
                ECB_DEPOSIT_RATE_URL,
                params={"format": "csvdata", "detail": "dataonly", "startPeriod": start.isoformat()},
                timeout=(10, 60),
            )
            resp.raise_for_status()
            rates = parse_ecb_rates(resp.text)
            return rates if not rates.empty else None
        except Exception as exc:
            log.warning("Could not fetch the ECB deposit rate (attempt %d/%d: %s)",
                        attempt, _ECB_ATTEMPTS, exc)
    return None


def risk_free_rates(start: date) -> tuple[float | pd.Series, str]:
    """Risk-free rate for Sharpe, Sortino and alpha, and where it comes from.

    RISK_FREE_RATE (annual, 0.025 = 2.5 %) overrides; otherwise the daily ECB
    deposit rate since `start`, which each window averages over its own dates;
    if the ECB can't be reached, FALLBACK_RISK_FREE with a warning.
    """
    raw = os.getenv("RISK_FREE_RATE", "").strip()
    if raw:
        try:
            return float(raw), SOURCE_OVERRIDE
        except ValueError:
            log.warning("Invalid RISK_FREE_RATE=%r — ignored", raw)
    rates = fetch_ecb_deposit_rates(start)
    if rates is not None:
        return rates, SOURCE_ECB
    log.warning("Risk-free rate: ECB unavailable, using the fallback %.2f%%", FALLBACK_RISK_FREE * 100)
    return FALLBACK_RISK_FREE, SOURCE_FALLBACK


def _trailing(arr: np.ndarray, window: int) -> np.ndarray:
    """Last `window` entries, or the full array if shorter.

    Falls back to the full period when history is shorter than the window
    (e.g. a 75-day-old position asked for a 90d slice) so callers degrade to
    the same figure already shown elsewhere as the full-period metric,
    instead of crashing or returning a misleading dummy value.
    """
    return arr[-window:] if len(arr) >= window else arr


def _trailing_sharpe(pr: np.ndarray, window: int, risk_free: float, tdays: int) -> float:
    w = _trailing(pr, window)
    ann_ret = np.mean(w) * tdays
    ann_vol = np.std(w, ddof=1) * np.sqrt(tdays)
    return (ann_ret - risk_free) / ann_vol if ann_vol else 0.0


def _trailing_beta(pr: np.ndarray, sr: np.ndarray, window: int) -> float | None:
    """None when the benchmark window has zero variance (degenerate window).

    A fallback of 1.0 ("moves exactly like the market") would be a specific,
    potentially false claim rather than a neutral default — better to signal
    "no data" and have the caller omit it than risk Claude commenting on a
    fabricated stable beta.
    """
    wp, wb = _trailing(pr, window), _trailing(sr, window)
    cov = np.cov(wp, wb)
    if cov[1, 1] == 0:
        return None
    return float(cov[0, 1] / cov[1, 1])


def _trailing_vol(pr: np.ndarray, window: int, tdays: int) -> float:
    return np.std(_trailing(pr, window), ddof=1) * np.sqrt(tdays)


def _finite(value: object) -> float | None:
    """A plain float, or None for missing and NaN/inf values (shown as "n/a")."""
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def compute_advanced_metrics(positions: list[dict], fx_rates: dict[str, float]) -> dict:
    """Risk figures of today's holdings over the last year, from the dashboard's engine.

    The portfolio is today's holdings held unchanged (`analytics.buy_hold_returns`)
    and the figures come from `analytics.risk_stats`, so the email and the
    dashboard's 1Y column use the same formulas and the same benchmark ETFs.
    Beta, alpha and correlation are against the S&P 500 ETF. A value that
    cannot be computed is None, never a neutral-looking default.
    """
    log.info("Computing advanced metrics…")

    total_val = sum(p["value_eur"] for p in positions)
    if total_val == 0:
        return {}

    prices: dict[str, pd.Series] = {}
    units: dict[str, float] = {}
    for p in positions:
        ticker = p["ticker"]
        try:
            close = market.year_of_closes(ticker)
            if close is None or close.empty or len(close) < MIN_HISTORY_DAYS:
                continue
            eur = _to_eur_close(close, p.get("currency", "USD"), fx_rates).dropna()
        except Exception as exc:
            log.debug("No price history for %s in metrics: %s", ticker, exc)
            continue
        if eur.empty or not float(eur.iloc[-1]):
            continue
        prices[ticker] = eur
        # Share count implied by today's value, so one ticker held twice adds up.
        units[ticker] = units.get(ticker, 0.0) + p["value_eur"] / float(eur.iloc[-1])

    if not prices:
        log.warning("Not enough history for metrics")
        return {}

    px = pd.DataFrame(prices).sort_index()
    port_ret, _coverage = buy_hold_returns(px, pd.Series(units))

    try:
        bench = pd.DataFrame({
            key: _to_eur_close(market.year_of_closes(market.BENCHMARK_ETFS[key][0]), "EUR", fx_rates)
            for key in ("sp500", "world")
        })
    except Exception as exc:
        log.error("Failed to fetch benchmark ETFs for metrics: %s", exc)
        return {}
    bench_ret = returns_on_calendar(bench, px.index).reindex(port_ret.index).fillna(0.0)

    risk_free, risk_free_source = risk_free_rates(port_ret.index[0].date() - timedelta(days=10))
    stats = risk_stats(port_ret, bench_ret["sp500"], bench_ret["world"], risk_free)
    if not stats:
        log.warning("Not enough history for metrics")
        return {}

    pr = port_ret.to_numpy(dtype=float)
    weekly = to_weekly(pd.DataFrame({"p": port_ret, "s": bench_ret["sp500"]})).dropna()
    pr_w = weekly["p"].to_numpy(dtype=float)
    sr_w = weekly["s"].to_numpy(dtype=float)
    enough_weeks = len(pr_w) >= 2

    hhi = sum((p["value_eur"] / total_val) ** 2 for p in positions)
    win_rate = sum(1 for p in positions if p["pl_pct"] > 0) / len(positions) * 100

    metrics = dict(
        sharpe=stats["sharpe"], sortino=stats["sortino"], beta=stats["beta"], alpha=stats["alpha"],
        volatility=stats["volatility"], max_drawdown=stats["max_dd"], calmar=stats["calmar"],
        var_95=stats["var_95"], correlation=stats["correlation"], hhi=hhi, win_rate=win_rate,
        risk_free=stats["risk_free"],
        cvar_95=stats["cvar_95"],
        sharpe_90d=_trailing_sharpe(pr, 90, window_rate(risk_free, port_ret.index[-90:]), TDAYS),
        beta_13w=_trailing_beta(pr_w, sr_w, 13) if enough_weeks else None,
        beta_26w=_trailing_beta(pr_w, sr_w, 26) if enough_weeks else None,
        vol_30d=_trailing_vol(pr, 30, TDAYS),
    )
    metrics = {key: _finite(value) for key, value in metrics.items()}
    # The window the figures cover, so the report can't claim a longer history.
    metrics["window_start"] = stats["start"]
    metrics["window_end"] = port_ret.index[-1].date().isoformat()
    metrics["risk_free_source"] = risk_free_source
    log.info("Metrics: %s", ", ".join(
        f"{key}={metrics[key]:.2f}" for key in ("sharpe", "beta", "max_drawdown", "var_95")
        if metrics[key] is not None
    ))
    return metrics


# Trading days behind each momentum window.
_MOM_1M, _MOM_3M, _MOM_6M = 21, 63, 126
# The price cache holds one year (about 250 closes); the oldest close stands in
# for "12 months ago" only when the name really has about a year of history.
_MOM_YEAR_MIN_BARS = 240


def _growth(now: float, then: float) -> float | None:
    return now / then - 1 if then else None


def compute_momentum_scores(positions: list[dict], fx_rates: dict[str, float]) -> list[dict]:
    """Multi-timeframe momentum per position in EUR, ranked into quartiles.

    `r1m`..`r12m` are plain returns up to the latest close; a window the name
    has no history for is None, never a shorter window in its place. The score
    weights the 3M, 6M and 12M windows measured up to one month ago: momentum
    research ("12-2 momentum", Jegadeesh-Titman) skips the most recent month,
    because 1-month returns tend to revert rather than continue. Only names
    with about a year of history get a score and a quartile, so every ranked
    name is measured over the same windows. Scored names come first, strongest
    first; names with under three months of history are left out.
    """
    scored: list[dict] = []
    unscored: list[dict] = []
    for p in positions:
        close = market.cached_closes(p["ticker"])
        if close is None:
            continue
        eur = _to_eur_close(close, p.get("currency", "USD"), fx_rates).dropna()
        if len(eur) < _MOM_3M:
            continue
        vals = eur.to_numpy(dtype=float)
        current, month_ago = vals[-1], vals[-_MOM_1M]
        has_6m = len(vals) >= _MOM_6M
        has_year = len(vals) >= _MOM_YEAR_MIN_BARS
        row = dict(
            ticker=p["ticker"], name=p["name"], score=None, quartile=None,
            r1m=_growth(current, month_ago),
            r3m=_growth(current, vals[-_MOM_3M]),
            r6m=_growth(current, vals[-_MOM_6M]) if has_6m else None,
            r12m=_growth(current, vals[0]) if has_year else None,
        )
        skip_month = [
            _growth(month_ago, then)
            for then in (vals[-_MOM_3M], vals[-_MOM_6M] if has_6m else 0.0, vals[0])
        ] if has_year else [None]
        if None in skip_month:
            unscored.append(row)
            continue
        row["score"] = 0.35 * skip_month[0] + 0.35 * skip_month[1] + 0.30 * skip_month[2]
        scored.append(row)

    scored.sort(key=lambda d: d["score"])
    n = len(scored)
    for i, d in enumerate(scored):
        d["quartile"] = min(4, i * 4 // n + 1)

    scored.sort(key=lambda d: d["score"], reverse=True)
    return scored + unscored


def compute_lookthrough_exposure(positions: list[dict]) -> list[dict]:
    """Effective per-ticker exposure including ETF look-through.

    Returns two kinds of entries, both presented as neutral fact rather
    than a risk signal — more or hidden exposure to a given name is not
    inherently good or bad, that depends on the reader's own view of it:
      - "amplified": a directly-held position whose true effective exposure
        (direct + embedded in ETFs) is at least 20% higher than the direct
        position alone shows.
      - "hidden": a stock not held directly at all, but with non-trivial
        exposure (>=0.3% of total portfolio value) purely through ETFs.

    ETF `top_holdings` only covers the largest ~10 constituents per fund,
    so this is a conservative floor on both kinds, not exhaustive.
    """
    total_value = sum(p["value_eur"] for p in positions)
    if not total_value:
        return []

    direct: dict[str, float] = {}
    effective: dict[str, float] = {}
    names: dict[str, str] = {}

    for p in positions:
        direct[p["ticker"]] = direct.get(p["ticker"], 0.0) + p["value_eur"]
        effective[p["ticker"]] = effective.get(p["ticker"], 0.0) + p["value_eur"]
        names[p["ticker"]] = p["name"]

    for p in positions:
        for constituent, weight in p.get("holdings_weights", {}).items():
            effective[constituent] = effective.get(constituent, 0.0) + p["value_eur"] * weight
            names.setdefault(constituent, constituent)

    results = []
    for ticker, effective_eur in effective.items():
        direct_eur = direct.get(ticker, 0.0)
        hidden_eur = effective_eur - direct_eur
        hidden_pct = hidden_eur / total_value * 100
        if direct_eur > 0:
            if hidden_eur / direct_eur < 0.20:
                continue
            kind = "amplified"
        else:
            if hidden_pct < 0.3:
                continue
            kind = "hidden"
        results.append(dict(
            ticker=ticker, name=names.get(ticker, ticker), kind=kind,
            direct_eur=direct_eur, effective_eur=effective_eur,
            hidden_eur=hidden_eur, hidden_pct=hidden_pct,
        ))

    results.sort(key=lambda d: d["hidden_eur"], reverse=True)
    return results
