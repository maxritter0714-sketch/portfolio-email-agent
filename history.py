"""data/history.csv: one row per trading day with the portfolio's value and index."""
from __future__ import annotations

import csv
import logging
import math
from datetime import date
from datetime import datetime as dt
from typing import Any

import pandas as pd

import market
from market import SP500_INDEX, _to_eur_close, fx_fallback_currencies
from paths import DATA_DIR
from portfolio_io import _is_float

log = logging.getLogger(__name__)


_HISTORY_PATH = DATA_DIR / "history.csv"
_HISTORY_COLS = (
    "date", "issue", "total_value_eur", "sp500_close", "datetime", "source",
    "port_index", "sp500_eur",
)


def _read_history() -> list[dict]:
    if not _HISTORY_PATH.exists():
        return []
    with open(_HISTORY_PATH, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def _indexed_rows(rows: list[dict]) -> list[dict]:
    """Scheduled rows that carry a portfolio index value, oldest first."""
    return [
        r for r in rows
        if r.get("source", "scheduled") == "scheduled"
        and r.get("date")
        and _is_float(r.get("port_index"))
    ]


def _last_indexed_row(rows: list[dict]) -> dict | None:
    """Most recent scheduled row that carries a portfolio index value."""
    indexed = _indexed_rows(rows)
    return indexed[-1] if indexed else None


# The last REPAIR_ROWS indexed rows are recomputed from final closes on every
# run, so a close that was missing or not yet final when a row was written
# heals the next day instead of staying in the chain for good (ADR-025).
REPAIR_ROWS = 10


def _repair_anchor(indexed: list[dict]) -> dict:
    """The row the recent rows are chained from; it and everything before it stay fixed."""
    return indexed[-(REPAIR_ROWS + 1)] if len(indexed) > REPAIR_ROWS else indexed[0]


def next_portfolio_index(
    positions: list[dict], fx_rates: dict[str, float], today: date | None = None,
) -> float:
    """The portfolio's EUR price index for `today`, chained from the repair anchor row.

    Deposits and withdrawals don't move the index: the return is measured on
    the current holdings' share counts, held constant over the period. Trades
    inside the period are therefore only approximated. Starts at 100.
    """
    today = today or date.today()
    indexed = _indexed_rows(_read_history())
    if not indexed:
        return 100.0
    last = indexed[-1]
    if pd.Timestamp(last["date"]).date() >= today:
        return float(last["port_index"])
    anchor = _repair_anchor(indexed)
    return _chained_index(positions, fx_rates, float(anchor["port_index"]),
                          pd.Timestamp(anchor["date"]))


def repaired_index(positions: list[dict], fx_rates: dict[str, float]) -> dict[str, float]:
    """port_index for each row after the repair anchor, recomputed from this run's closes.

    A recomputed value more than MAX_INDEX_MOVE away from the stored one is
    left out: a bad price in this run must not rewrite good rows.
    """
    indexed = _indexed_rows(_read_history())
    if len(indexed) < 2:
        return {}
    anchor = _repair_anchor(indexed)
    anchor_index, since = float(anchor["port_index"]), pd.Timestamp(anchor["date"])
    repaired = {}
    for row in indexed[indexed.index(anchor) + 1:]:
        new = _chained_index(positions, fx_rates, anchor_index, since,
                             until=pd.Timestamp(row["date"]))
        old = float(row["port_index"])
        if old and abs(new / old - 1) > MAX_INDEX_MOVE:
            log.warning("History: index for %s not repaired, %.2f -> %.2f is implausible",
                        row["date"], old, new)
            continue
        repaired[row["date"]] = round(new, 4)
    return repaired


def repaired_sp500_eur(fx_rates: dict[str, float]) -> dict[str, float]:
    """sp500_eur for each row after the repair anchor: its S&P 500 close at that day's FX close.

    A row is written with the FX rate at run time, hours after the close; the
    portfolio side uses the day's FX close, so both lines are put on the same rate.
    """
    indexed = _indexed_rows(_read_history())
    if len(indexed) < 2:
        return {}
    anchor = _repair_anchor(indexed)
    repaired = {}
    for row in indexed[indexed.index(anchor) + 1:]:
        if not _is_float(row.get("sp500_close")) or not math.isfinite(float(row["sp500_close"])):
            continue
        rate = market.eur_rate_on("USD", pd.Timestamp(row["date"]).date(), fx_rates)
        repaired[row["date"]] = round(float(row["sp500_close"]) * rate, 4)
    return repaired


def write_index_repairs(
    repaired: dict[str, float], sp500_eur: dict[str, float] | None = None,
) -> int:
    """Store recomputed port_index (and sp500_eur) values on their scheduled rows; returns how many rows changed."""
    rows = _read_history()
    changed = 0
    for row in rows:
        if row.get("source", "scheduled") != "scheduled" or not _is_float(row.get("port_index")):
            continue
        row_changed = False
        for col, values in (("port_index", repaired), ("sp500_eur", sp500_eur or {})):
            new = values.get(row.get("date", ""))
            if new is None:
                continue
            old = row.get(col)
            if not _is_float(old) or abs(float(old) - new) >= 0.005:
                row[col] = new
                row_changed = True
        changed += row_changed
    if changed:
        with open(_HISTORY_PATH, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(_HISTORY_COLS), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    return changed


def stale_holdings(positions: list[dict], day: date) -> list[tuple[str, date]]:
    """(ticker, date of its latest close) for each holding whose closes end before `day`.

    A run that values such a holding at an older close understates that day's
    move; the next run's repair fixes the row once the close is in.
    """
    stale = []
    for p in positions:
        close = market.cached_closes(p["ticker"])
        if close is None or close.empty:
            continue
        last = pd.Timestamp(close.index[-1]).date()
        if last < day:
            stale.append((p["ticker"], last))
    return stale


def _chained_index(
    positions: list[dict], fx_rates: dict[str, float], anchor_index: float,
    since: pd.Timestamp, until: pd.Timestamp | None = None,
) -> float:
    """`anchor_index` times the holdings' EUR price return from `since` to `until` (default: latest)."""
    moves = _period_moves(positions, fx_rates, since, until)
    start_value = sum(start for _, start, _ in moves)
    end_value = sum(end for _, _, end in moves)
    if not start_value:
        return anchor_index
    return anchor_index * end_value / start_value


def _period_moves(
    positions: list[dict], fx_rates: dict[str, float], since: pd.Timestamp,
    until: pd.Timestamp | None = None,
) -> list[tuple[str, float, float]]:
    """(ticker, EUR value at `since`, EUR value at `until` or the latest close) per holding priced at both ends."""
    moves = []
    for p in positions:
        close = market.cached_closes(p["ticker"])
        if close is None or close.empty:
            continue
        eur = _to_eur_close(close, p.get("currency", "USD"), fx_rates).dropna()
        before = eur[eur.index <= since]
        if before.empty:
            continue
        upto = eur if until is None else eur[eur.index <= until]
        moves.append((p["ticker"], p["shares"] * float(before.iloc[-1]),
                      p["shares"] * float(upto.iloc[-1])))
    return moves


def value_on_day(positions: list[dict], fx_rates: dict[str, float], day: date) -> float:
    """EUR value of the holdings at each one's close on or before `day`, at that day's FX close.

    The positions' own `value_eur` uses the FX rate at run time, which for a
    snapshot is the next day's; the index already uses the day's FX close, so
    the stored total is put on the same rate. A holding without cached closes
    keeps its `value_eur`.
    """
    total = 0.0
    for p in positions:
        close = market.cached_closes(p["ticker"])
        eur = None if close is None else _to_eur_close(close, p.get("currency", "USD"), fx_rates).dropna()
        upto = None if eur is None else eur[eur.index <= pd.Timestamp(day)]
        if upto is None or upto.empty:
            total += float(p.get("value_eur", 0.0))
        else:
            total += p["shares"] * float(upto.iloc[-1])
    return total


# A bad Yahoo price once put a ~5x total into a row; the chained index kept the jump for good.
MAX_INDEX_MOVE = 0.25


def index_jump_blocker(
    positions: list[dict], fx_rates: dict[str, float], new_index: float,
) -> str | None:
    """Reason not to write a row whose index moved more than MAX_INDEX_MOVE since the last one.

    Names the holdings whose EUR value changed most, so the bad price can be found.
    """
    last = _last_indexed_row(_read_history())
    if last is None:
        return None
    last_index = float(last["port_index"])
    if not last_index or abs(new_index / last_index - 1) <= MAX_INDEX_MOVE:
        return None
    moves = _period_moves(positions, fx_rates, pd.Timestamp(last["date"]))
    largest = sorted(moves, key=lambda m: abs(m[2] - m[1]), reverse=True)[:3]
    detail = ", ".join(f"{t} {start:.0f} -> {end:.0f} EUR" for t, start, end in largest)
    return (f"portfolio index moved {new_index / last_index - 1:+.0%} since {last['date']}"
            f" (largest changes: {detail})")


def append_history(
    summary: dict,
    issue_num: int,
    source: str = "scheduled",
    port_index: float | None = None,
    sp500_eur: float | None = None,
    day: date | None = None,
    total_value_eur: float | None = None,
) -> bool:
    """Append one row to history.csv per (date, source) pair; returns whether a row was written.

    `day` is the trading day the prices belong to (default: today), so a
    weekend run after the Friday snapshot finds Friday's row and skips.
    `total_value_eur` overrides the summary's total (see `value_on_day`).
    """
    total = summary["total_value_eur"] if total_value_eur is None else total_value_eur
    today_str = (day or date.today()).isoformat()
    now_str = dt.now().isoformat(timespec="seconds")
    existing: list[dict] = []

    if _HISTORY_PATH.exists():
        has_bom = _HISTORY_PATH.read_bytes()[:3] == b"\xef\xbb\xbf"
        with open(_HISTORY_PATH, newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            existing = list(reader)
            file_cols = [c.strip() for c in (reader.fieldnames or [])]

        missing_cols = set(_HISTORY_COLS) - set(file_cols)
        if has_bom or missing_cols:
            # Migrate: rewrite with full schema; backfill old rows with sensible defaults.
            for row in existing:
                row.setdefault("datetime", row.get("date", ""))
                row.setdefault("source", "scheduled")
            with open(_HISTORY_PATH, "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(_HISTORY_COLS), extrasaction="ignore")
                writer.writeheader()
                writer.writerows(existing)
            log.info("History: migrated schema (added: %s, bom=%s).", missing_cols, has_bom)

        if any(r.get("date") == today_str and r.get("source", "scheduled") == source for r in existing):
            log.info("History: %s entry for %s already exists — skipping.", source, today_str)
            return False

    sp500_series = market.cached_closes(SP500_INDEX)
    if sp500_series is None or sp500_series.empty:
        log.warning("S&P 500 not in cache — history row will have sp500_close=0")
        sp500_close = 0.0
    else:
        sp500_close = float(sp500_series.iloc[-1])

    row: dict[str, Any] = {
        "date": today_str,
        "issue": issue_num,
        "total_value_eur": round(total, 2),
        "sp500_close": round(sp500_close, 4),
        "datetime": now_str,
        "source": source,
        "port_index": round(port_index, 4) if port_index is not None else "",
        "sp500_eur": round(sp500_eur, 4) if sp500_eur is not None else "",
    }
    write_header = not _HISTORY_PATH.exists()
    with open(_HISTORY_PATH, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(_HISTORY_COLS))
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    return True


def history_blockers(
    positions: list[dict],
    skipped: list[dict],
    unknown_fx: list[dict],
    sp500_close: pd.Series | None,
) -> list[str]:
    """Reasons this run's data must not become a history row; empty when it is complete.

    A row built on a missing holding, a guessed currency or a constant FX rate
    looks like any other row but carries a wrong total, so none is written.
    """
    reasons: list[str] = []
    if skipped:
        reasons.append("no price for " + ", ".join(s["ticker"] for s in skipped))
    if unknown_fx:
        reasons.append("no FX rate for " + ", ".join(
            f"{s['ticker']} ({s['currency']})" for s in unknown_fx))
    held = {"GBP" if p.get("currency") in ("GBp", "GBX") else p.get("currency") for p in positions}
    constant = sorted(fx_fallback_currencies() & held)
    if constant:
        reasons.append("FX rate could not be fetched for " + ", ".join(constant))
    if sp500_close is None or sp500_close.empty:
        reasons.append("no S&P 500 close to date the row")
    return reasons


def last_trading_day(close: pd.Series | None, fallback: date | None = None) -> date:
    """Date of the last close in `close` (the S&P 500), else `fallback` or today.

    History rows are dated by the trading day their prices come from, not the
    run date: the Saturday run then reuses Friday's date, and a US holiday
    resolves to the previous session.
    """
    fallback = fallback or date.today()
    if close is None or close.empty:
        return fallback
    last = pd.Timestamp(close.index[-1]).date()
    return min(last, fallback)


def value_change_breakdown(
    current_value: float,
    cashflows: list[dict],
    history: list[dict] | None = None,
    today: date | None = None,
) -> dict | None:
    """Split the value change since a baseline into money paid in vs market gain.

    The baseline is the first history row of the current year, else the first
    row overall. Dividends and interest land on the cash account, so they are
    reported separately and are not part of the value change. None when there
    is no baseline or no cash-flow data.
    """
    if not cashflows:
        return None
    today = today or date.today()
    rows = [
        r for r in (history if history is not None else _read_history())
        if r.get("date") and _is_float(r.get("total_value_eur"))
    ]
    if not rows:
        return None
    this_year = [r for r in rows if r["date"].startswith(str(today.year))]
    base = (this_year or rows)[0]
    since = base["date"]
    period = [c for c in cashflows if since < c["date"] <= today.isoformat()]
    start_value = float(base["total_value_eur"])
    invested = sum(c["invested_eur"] for c in period)
    change = current_value - start_value
    return dict(
        since=date.fromisoformat(since),
        start_value=start_value,
        change=change,
        invested=invested,
        market=change - invested,
        income=sum(c["income_eur"] for c in period),
        flows_as_of=date.fromisoformat(cashflows[-1]["date"]),
    )


def get_history_ytd(current_value: float) -> float | None:
    """Book-value change vs the first January snapshot in history.csv, or None.

    Includes deposits and withdrawals. Not a time-weighted return.
    """
    if not _HISTORY_PATH.exists():
        return None
    current_year = date.today().year
    with open(_HISTORY_PATH, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    jan_rows = [
        r for r in rows
        if r.get("date", "").startswith(f"{current_year}-01")
        and _is_float(r.get("total_value_eur"))
    ]
    if not jan_rows:
        return None
    jan_value = float(jan_rows[0]["total_value_eur"])
    return (current_value - jan_value) / jan_value * 100 if jan_value else None
