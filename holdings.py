"""
holdings.py

What every broker import shares: the Holding record, the ISIN -> Yahoo Finance
ticker resolution and the writing of portfolio.csv and unmapped_isins.json.
An importer only has to turn its export into a list of Holding.

Ticker resolution, in priority order:
  1. isin_map.json   -- personal overrides (gitignored, optional)
  2. OpenFIGI        -- Bloomberg free bulk API, 100 ISINs per HTTP request
  3. yfinance Search -- slow last resort; unreliable for non-US tickers

Set OPENFIGI_API_KEY in .env for higher rate limits (250 req/min vs 25).
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from paths import DATA_DIR

load_dotenv()


@dataclass
class Holding:
    """One open position as an importer reads it, before it has a ticker."""
    isin: str
    name: str
    shares: float
    avg_buy_price: float  # EUR


# -- Output format -------------------------------------------------------------
OUTPUT_COLUMNS = ("ticker", "name", "shares", "avg_buy_price")
# Written next to the output CSV so agent.py can list skipped holdings in the email.
UNMAPPED_FILENAME = "unmapped_isins.json"

# -- ISIN -> Yahoo Finance ticker overrides ------------------------------------
# Loaded from isin_map.json (gitignored) at startup.
# Use this to correct cases where OpenFIGI picks the wrong exchange listing --
# most common with ETFs that trade on multiple exchanges.
# Copy data/isin_map.json.example to data/isin_map.json and add your own ISINs.
ISIN_TO_TICKER: dict[str, str] = {}
_isin_map_path = DATA_DIR / "isin_map.json"
if _isin_map_path.exists():
    ISIN_TO_TICKER.update(json.loads(_isin_map_path.read_text(encoding="utf-8-sig")))

# -- OpenFIGI -> Yahoo Finance -------------------------------------------------

# OpenFIGI exchange code -> Yahoo Finance ticker suffix
_EXCH_TO_SUFFIX: dict[str, str] = {
    "US": "", "UN": "", "UW": "", "UR": "", "UA": "",  # US exchanges, no suffix
    "GY": ".DE",   # Xetra (Deutsche Borse)
    "LN": ".L",    # London Stock Exchange
    "FP": ".PA",   # Euronext Paris
    "NA": ".AS",   # Euronext Amsterdam
    "SW": ".SW",   # SIX Swiss Exchange
    "AV": ".VI",   # Vienna
    "BB": ".BR",   # Brussels
    "IM": ".MI",   # Milan
    "SM": ".MC",   # Madrid
    "OL": ".OL",   # Oslo
    "DC": ".CO",   # Copenhagen
    "SS": ".ST",   # Stockholm
    "HK": ".HK",   # Hong Kong
    "AU": ".AX",   # ASX
    "JP": ".T",    # Tokyo
    "CT": ".TO",   # Toronto
}

# Preferred exchange codes by ISIN country prefix (first match wins)
_PREFIX_EXCH_PRIORITY: dict[str, list[str]] = {
    "US": ["US", "UN", "UW", "UR", "UA"],
    "CA": ["CT", "US", "UN"],
    "DE": ["GY"],
    "GB": ["LN"],
    "FR": ["FP"],
    "NL": ["NA"],
    "CH": ["SW"],
    "DK": ["DC"],
    "NO": ["OL"],
    "SE": ["SS"],
    "HK": ["HK"],
    "CN": ["HK"],
    "AU": ["AU"],
    "JP": ["JP"],
    "KY": ["US", "UN", "UW"],   # Cayman Islands -> US-listed
    "IE": ["GY", "LN"],         # UCITS ETFs -> Xetra first
    "LU": ["GY", "LN"],         # Luxembourg ETFs -> Xetra first
}

_OPENFIGI_URL = "https://api.openfigi.com/v3/mapping"
_OPENFIGI_BATCH_SIZE = 100
_OPENFIGI_ATTEMPTS = 3


class OpenFigiUnavailable(RuntimeError):
    """OpenFIGI gave no usable answer, as opposed to not knowing an ISIN."""


def _pick_ticker_from_figi(isin: str, candidates: list[dict]) -> str | None:
    """Select the best Yahoo Finance ticker from OpenFIGI candidate results."""
    priority = _PREFIX_EXCH_PRIORITY.get(isin[:2].upper(), [])
    for exch in priority:
        for c in candidates:
            if c.get("exchCode") == exch and c.get("ticker"):
                return c["ticker"] + _EXCH_TO_SUFFIX.get(exch, "")
    for c in candidates:
        exch = c.get("exchCode", "")
        ticker = c.get("ticker", "")
        if ticker and exch in _EXCH_TO_SUFFIX:
            return ticker + _EXCH_TO_SUFFIX[exch]
    return None


def bulk_openfigi_lookup(isins: list[str], verbose: bool = True) -> dict[str, str | None]:
    """Map a list of ISINs to Yahoo Finance tickers via OpenFIGI (100 per request).

    An ISIN OpenFIGI doesn't know maps to None. A request that still fails
    after a few attempts, or keeps answering with fewer results than ISINs,
    raises OpenFigiUnavailable: treating either as "unknown ISIN" would
    silently drop those holdings.
    """
    if not isins:
        return {}
    try:
        import requests
    except ImportError:
        if verbose:
            print("  [openfigi] 'requests' not installed -- skipping.", file=sys.stderr)
        return {isin: None for isin in isins}

    headers = {"Content-Type": "application/json"}
    api_key = os.getenv("OPENFIGI_API_KEY")
    if api_key:
        headers["X-OPENFIGI-APIKEY"] = api_key

    out: dict[str, str | None] = {}
    for i in range(0, len(isins), _OPENFIGI_BATCH_SIZE):
        batch = isins[i : i + _OPENFIGI_BATCH_SIZE]
        payload = [{"idType": "ID_ISIN", "idValue": isin} for isin in batch]
        for attempt in range(1, _OPENFIGI_ATTEMPTS + 1):
            try:
                resp = requests.post(_OPENFIGI_URL, json=payload, headers=headers, timeout=15)
                resp.raise_for_status()
                results = resp.json()
                if not isinstance(results, list) or len(results) != len(batch):
                    # Answers are matched to ISINs by position, so a short reply
                    # would leave the last ISINs without one.
                    raise ValueError(f"expected {len(batch)} results, got {results!r:.200}")
                break
            except Exception as exc:
                if verbose:
                    print(f"  [openfigi] Request failed (attempt {attempt}): {exc}", file=sys.stderr)
                if attempt == _OPENFIGI_ATTEMPTS:
                    raise OpenFigiUnavailable(str(exc)) from exc
                time.sleep(2 * attempt)
        for isin, result in zip(batch, results, strict=True):
            if "error" in result or not result.get("data"):
                out[isin] = None
            else:
                out[isin] = _pick_ticker_from_figi(isin, result["data"])
    return out


# -- yfinance last-resort fallback ---------------------------------------------

def try_yfinance_search(isin: str, name: str) -> str | None:
    """Resolve an unmapped ISIN via yfinance Search API (slow, unreliable)."""
    try:
        import yfinance as yf
        try:
            s = yf.Search(isin, max_results=1)
            quotes = getattr(s, "quotes", [])
            if quotes and quotes[0].get("symbol"):
                return quotes[0]["symbol"]
        except Exception:
            pass
        time.sleep(0.3)
        short_name = name.split("(")[0].strip()
        try:
            s = yf.Search(short_name, max_results=1)
            quotes = getattr(s, "quotes", [])
            if quotes and quotes[0].get("symbol"):
                return quotes[0]["symbol"]
        except Exception:
            pass
    except ImportError:
        pass
    return None


# -- ISIN resolution -----------------------------------------------------------

def resolve_ticker(
    isin: str,
    name: str,
    openfigi_cache: dict[str, str | None] | None = None,
    verbose: bool = True,
) -> str | None:
    """Resolve ISIN -> Yahoo Finance ticker. Priority: overrides -> OpenFIGI -> yfinance."""
    if isin in ISIN_TO_TICKER:
        return ISIN_TO_TICKER[isin]
    if openfigi_cache and openfigi_cache.get(isin):
        return openfigi_cache[isin]
    if verbose:
        print(f"  [search] OpenFIGI miss for {isin} ({name}) -- trying yfinance...")
    return try_yfinance_search(isin, name)


# -- Writing portfolio.csv -----------------------------------------------------

def write_portfolio(
    holdings: list[Holding],
    output_path: str | Path = DATA_DIR / "portfolio.csv",
    verbose: bool = True,
) -> tuple[int, list[str]]:
    """Give each holding its ticker and write portfolio.csv and unmapped_isins.json.

    Returns (number_of_holdings_written, list_of_warning_strings). Raises
    OpenFigiUnavailable before anything is written.
    """
    # ISINs not in the overrides map, once each, for the bulk OpenFIGI lookup
    to_look_up = list(dict.fromkeys(h.isin for h in holdings if h.isin not in ISIN_TO_TICKER))
    openfigi_cache: dict[str, str | None] = {}
    if to_look_up:
        if verbose:
            print(f"Looking up {len(to_look_up)} ISIN(s) via OpenFIGI...")
        openfigi_cache = bulk_openfigi_lookup(to_look_up, verbose=verbose)

    rows: list[dict] = []
    warnings: list[str] = []
    unmapped_rows: list[dict] = []

    for h in holdings:
        ticker = resolve_ticker(h.isin, h.name, openfigi_cache, verbose=verbose)

        if ticker is None:
            msg = (
                f"WARNING: Could not map ISIN '{h.isin}' ({h.name}) to a Yahoo Finance ticker. "
                f"Add it to isin_map.json or check the ISIN on finance.yahoo.com."
            )
            warnings.append(msg)
            unmapped_rows.append({"isin": h.isin, "name": h.name})
            if verbose:
                print(f"  {msg}")
            continue

        rows.append({
            "ticker": ticker,
            "name": h.name,
            "shares": f"{h.shares:.6g}",
            "avg_buy_price": f"{h.avg_buy_price:.4f}",
        })

    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(OUTPUT_COLUMNS), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    # Always rewritten (empty list when all mapped) so a stale file never lingers.
    unmapped_path = Path(output_path).with_name(UNMAPPED_FILENAME)
    unmapped_path.write_text(json.dumps(unmapped_rows, indent=2), encoding="utf-8")

    if verbose:
        print(f"\nWrote {len(rows)} active holdings to '{output_path}'.")
        if warnings:
            print(f"\n{len(warnings)} ISIN(s) could not be mapped -- add them to isin_map.json:")
            for w in warnings:
                print(f"  * {w}")

    return len(rows), warnings


def exit_on_unmapped(warnings: list[str], allow_missing: bool) -> None:
    """End an import with exit code 1 when holdings are missing, unless that is allowed."""
    if warnings and os.getenv("GITHUB_ACTIONS") == "true":
        for w in warnings:
            print(f"::warning title=Unmapped ISIN::{w}")
    if warnings and not allow_missing:
        sys.exit(1)
