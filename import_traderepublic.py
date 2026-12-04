#!/usr/bin/env python3
"""
import_traderepublic.py

Builds portfolio.csv and cashflows.csv from Trade Republic's transaction export
(app: Service -> account statements -> transaction export). The export lists
every booking of the securities and the cash account but no current positions,
so holdings are replayed from the full history.

  portfolio.csv  -- open stock and fund positions. The buy price follows FIFO
                    without order fees, as German tax law and Finanzfluss do:
                    a sale uses up the oldest shares first.
  cashflows.csv  -- per day: money invested incl. fees and taxes (buys minus
                    sells), dividends and interest after tax, and one-off orders.

Crypto, derivatives and subscription rights are left out of the holdings; money
spent on them still counts as invested. Card payments and transfers are dropped,
so both output files are safe for the private data repo. The raw export is NOT:
it contains all private spending and must stay on this machine.

Anything the script cannot interpret (an unknown booking type, more shares sold
than held) stops it before a file is written.

Usage:
    python import_traderepublic.py --input data/tr_transactions.csv
    python import_traderepublic.py --input data/tr_transactions.csv --reconcile
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

from holdings import Holding, OpenFigiUnavailable, exit_on_unmapped, write_portfolio
from import_cashflows import daily_rows, write_cashflows
from import_portfolio import read_holdings
from paths import DATA_DIR

# -- Booking types -------------------------------------------------------------

HELD_CLASSES = {"STOCK", "FUND"}
EXCLUDED_CLASSES = {"CRYPTO", "DERIVATIVE", "SYNTHETIC"}

TRADES = {"BUY", "SELL"}
# One ISIN is swapped for another (or for itself), or its share count changes.
EXCHANGES = {"SPLIT", "MERGER"}
SHARE_CHANGES = {"SPLIT", "BONUS_ISSUE", "BONUS_ISSUE_CANCELLED"}
REMOVALS = {"WORTHLESS"}
# Only ever seen on excluded classes; on a stock or fund they stop the import.
EXCLUDED_ONLY = {"WARRANT_EXERCISE", "CAPITAL_INCR_CASH", "CAPITAL_INCR_CASH_CANCELLED"}

# Payout of an expired derivative: money coming back from an investment.
REDEMPTIONS = {"TILG"}
# EARNINGS and PRE_DETERMINED_TAX_BASE are the yearly advance tax on funds.
INCOME = {"DIVIDEND", "DISTRIBUTION", "DIVIDEND_EQUIVALENT_PAYMENT", "INTEREST_PAYMENT",
          "EARNINGS", "PRE_DETERMINED_TAX_BASE"}
# Private money, and credits that are no return on an investment. Saveback and
# gifted shares show up as a credit plus a normal BUY; only the BUY counts.
IGNORED_CASH = {
    "BENEFITS_SAVEBACK", "BONUS", "GIFT", "KINDERGELD_BONUS", "REFERRAL", "STOCKPERK",
    "CARD_ORDERING_FEE", "CARD_TRANSACTION", "CARD_TRANSACTION_INTERNATIONAL",
    "CARD_TRANSACTION_REFUND", "CARD_TRANSACTION_REFUND_REVERSAL",
    "CUSTOMER_INBOUND", "CUSTOMER_INPAYMENT", "CUSTOMER_INPAYMENT_REVERSAL",
    "CUSTOMER_OUTBOUND_REQUEST",
    "TRANSFER_INBOUND", "TRANSFER_OUTBOUND", "TRANSFER_DIRECT_DEBIT_INBOUND",
    "TRANSFER_INSTANT_INBOUND", "TRANSFER_INSTANT_OUTBOUND",
    "VIBAN_TRANSFER_INBOUND", "VIBAN_TRANSFER_OUTBOUND",
    # Tax refunds and settlements across all trades, not tied to one position.
    "SEC_ACCOUNT", "TAX_OPTIMIZATION",
}

KNOWN_TYPES = {
    "TRADING": TRADES,
    "CASH": REDEMPTIONS | INCOME | IGNORED_CASH,
    "CORPORATE_ACTION": EXCHANGES | SHARE_CHANGES | REMOVALS | EXCLUDED_ONLY,
}

REQUIRED_COLUMNS = {"datetime", "date", "account_type", "category", "type", "asset_class", "name",
                    "symbol", "shares", "amount", "fee", "tax", "currency", "transaction_id"}

# Below this a position is closed; the export carries up to ten decimals.
_EPSILON = 1e-6


class ImportProblem(Exception):
    """The export contains something this script must not guess about."""


@dataclass(frozen=True)
class Row:
    """One booking. `amount` excludes fee and tax, which are signed like it."""
    when: datetime
    day: str
    category: str
    type: str
    asset_class: str
    isin: str
    name: str
    shares: float
    amount: float
    fee: float
    tax: float

    @property
    def cash(self) -> float:
        """What the booking changed on the cash account."""
        return self.amount + self.fee + self.tax

    def __str__(self) -> str:
        # Used in error messages: no amounts, names or counterparties.
        return " ".join(filter(None, (self.day, self.category, self.type, self.asset_class, self.isin)))


# -- Reading -------------------------------------------------------------------

def _number(raw: str | None, column: str, line: int) -> float:
    text = (raw or "").strip()
    if not text:
        return 0.0
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        # A comma could be a decimal or a thousands separator, so no guess here.
        raise ImportProblem(f"line {line}: '{column}' is not a plain number like 1234.56")
    return value


def parse_rows(text: str) -> list[Row]:
    """All bookings of an export in chronological order.

    Raises ImportProblem for anything not understood: missing columns,
    unreadable numbers or dates, foreign-currency bookings, several accounts
    in one file, bookings listed twice and unknown booking types.
    """
    text = text.lstrip("﻿")
    header = text.split("\n", 1)[0]
    delimiter = ";" if header.count(";") > header.count(",") else ","
    reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter)
    missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
    if missing:
        raise ImportProblem(f"missing columns: {', '.join(sorted(missing))}")

    rows: list[Row] = []
    accounts: set[str] = set()
    ids: set[str] = set()
    for raw in reader:
        line = reader.line_num
        if None in raw or None in raw.values():
            raise ImportProblem(f"line {line}: wrong number of columns")
        try:
            when = datetime.fromisoformat(raw["datetime"].strip())
            day = date.fromisoformat(raw["date"].strip()).isoformat()
        except ValueError:
            raise ImportProblem(f"line {line}: unreadable date") from None
        if when.tzinfo is None:
            raise ImportProblem(f"line {line}: 'datetime' has no time zone")
        if raw["amount"].strip() and raw["currency"].strip() != "EUR":
            raise ImportProblem(f"line {line}: booked in {raw['currency']!r}, expected EUR")
        if raw["transaction_id"] in ids:
            raise ImportProblem(f"line {line}: booking listed twice (two exports in one file?)")
        ids.add(raw["transaction_id"])
        accounts.add(raw["account_type"].strip())
        rows.append(Row(
            when=when, day=day,
            category=raw["category"].strip(), type=raw["type"].strip(),
            asset_class=raw["asset_class"].strip(), isin=raw["symbol"].strip(),
            name=raw["name"].strip(),
            **{c: _number(raw[c], c, line) for c in ("shares", "amount", "fee", "tax")},
        ))
    if not rows:
        raise ImportProblem("the export has no bookings")
    if len(accounts) > 1:
        raise ImportProblem(f"several accounts in one file: {', '.join(sorted(accounts))}")
    _check_types(rows)
    return sorted(rows, key=lambda r: r.when)


def _check_types(rows: list[Row]) -> None:
    """Reject booking types and asset classes whose effect on the holdings is unknown."""
    unknown: Counter[str] = Counter()
    for r in rows:
        if r.type not in KNOWN_TYPES.get(r.category, set()):
            unknown[f"{r.category} {r.type} {r.asset_class}".strip()] += 1
        elif r.category != "CASH" and r.asset_class not in HELD_CLASSES | EXCLUDED_CLASSES:
            unknown[f"{r.category} {r.type} with asset class {r.asset_class!r}"] += 1
    if unknown:
        listed = "; ".join(f"{kind} ({n}x)" for kind, n in sorted(unknown.items()))
        raise ImportProblem(f"unknown booking types: {listed}. Add them to import_traderepublic.py.")


def read_export(path: str | Path) -> list[Row]:
    try:
        text = Path(path).read_bytes().decode("utf-8-sig")
    except FileNotFoundError:
        raise ImportProblem(f"'{path}' not found") from None
    except UnicodeDecodeError:
        raise ImportProblem(f"'{path}' is not UTF-8; use the original export file") from None
    return parse_rows(text)


# -- Holdings ------------------------------------------------------------------

@dataclass
class _Lot:
    """Shares bought together, with what was paid for them without fees."""
    bought: datetime
    shares: float
    cost: float


def _held(lots: list[_Lot]) -> float:
    return sum(lot.shares for lot in lots)


def _scale(lots: list[_Lot], factor: float) -> None:
    """Change the share count and keep the total cost, as in a split."""
    for lot in lots:
        lot.shares *= factor


def _remove_oldest(lots: list[_Lot], shares: float, row: Row) -> None:
    """Take `shares` out of the oldest lots first (FIFO)."""
    if shares > _held(lots) + _EPSILON:
        raise ImportProblem(f"{row}: more shares removed than held (is the export complete?)")
    while lots and shares > 0:
        first = lots[0]
        if first.shares <= shares + _EPSILON:
            shares -= first.shares
            lots.pop(0)
        else:
            first.cost *= 1 - shares / first.shares
            first.shares -= shares
            shares = 0
    if _held(lots) < _EPSILON:
        lots.clear()


def _pair_exchanges(rows: list[Row]) -> dict[Row, Row]:
    """Outgoing -> incoming booking of every exchange of one security for another.

    Trade Republic books both sides with the same type and timestamp.
    """
    groups: dict[tuple[str, datetime], list[Row]] = defaultdict(list)
    for r in rows:
        if r.type in EXCHANGES:
            groups[(r.type, r.when)].append(r)
    pairs = {}
    for group in groups.values():
        outgoing = [r for r in group if r.shares < 0]
        incoming = [r for r in group if r.shares > 0]
        if not outgoing or not incoming:
            continue  # a change within one position
        if len(group) != 2:
            raise ImportProblem(f"{group[0]}: several exchanges at once, can't tell which belong together")
        pairs[outgoing[0]] = incoming[0]
    return pairs


def _apply_trade(lots: list[_Lot], row: Row) -> None:
    if row.type == "BUY":
        if row.shares <= 0 or row.amount >= 0:
            raise ImportProblem(f"{row}: a buy needs positive shares and a negative amount")
        lots.append(_Lot(row.when, row.shares, -row.amount))
    else:
        if row.shares >= 0 or row.amount < 0:
            raise ImportProblem(f"{row}: a sale needs negative shares and no negative amount")
        _remove_oldest(lots, -row.shares, row)


def _apply_exchange(position: dict[str, list[_Lot]], out: Row, into: Row) -> None:
    """Move a whole position to the new security; purchase dates and cost go along."""
    lots = position[out.isin]
    held = _held(lots)
    if held < _EPSILON or abs(held + out.shares) > _EPSILON:
        raise ImportProblem(f"{out}: the exchange doesn't cover the whole position")
    position[out.isin] = []
    _scale(lots, into.shares / held)
    position[into.isin] = sorted(position[into.isin] + lots, key=lambda lot: lot.bought)


def _apply_share_change(lots: list[_Lot], row: Row) -> None:
    held = _held(lots)
    if held < _EPSILON or held + row.shares < _EPSILON:
        raise ImportProblem(f"{row}: changes the share count of a position that isn't held before and after")
    _scale(lots, (held + row.shares) / held)


def compute_holdings(rows: list[Row]) -> list[Holding]:
    """Open stock and fund positions after all `rows`, sorted by name."""
    rows = sorted((r for r in rows if r.category != "CASH" and r.asset_class in HELD_CLASSES),
                  key=lambda r: (r.when, r.type == "SELL"))
    for r in rows:
        if not r.isin:
            raise ImportProblem(f"{r}: booking without ISIN")
        if not r.shares or (r.type in REMOVALS and r.shares > 0):
            raise ImportProblem(f"{r}: unexpected share count")
    pairs = _pair_exchanges(rows)
    incoming = set(pairs.values())

    position: dict[str, list[_Lot]] = defaultdict(list)
    names: dict[str, str] = {}
    for r in rows:
        names[r.isin] = r.name or names.get(r.isin, r.isin)
        if r.type in TRADES:
            _apply_trade(position[r.isin], r)
        elif r in pairs:
            _apply_exchange(position, r, pairs[r])
        elif r in incoming:
            continue  # handled with its outgoing side
        elif r.type in SHARE_CHANGES:
            _apply_share_change(position[r.isin], r)
        elif r.type in REMOVALS:
            _remove_oldest(position[r.isin], -r.shares, r)
        else:
            raise ImportProblem(f"{r}: can't tell what this does to the position")

    holdings = []
    for isin, lots in position.items():
        shares = _held(lots)
        if shares >= _EPSILON:
            cost = sum(lot.cost for lot in lots)
            holdings.append(Holding(isin, names[isin], shares, cost / shares))
    return sorted(holdings, key=lambda h: h.name.lower())


# -- Cash flows ----------------------------------------------------------------

def compute_cashflows(rows: list[Row]) -> list[dict]:
    """Daily invested and income totals in the cashflows.csv format.

    A one-off order is recognised by its fee: savings plans, round-ups and
    saveback are free, and an order filled in two parts carries the fee once.
    """
    invested: dict[str, float] = defaultdict(float)
    income: dict[str, float] = defaultdict(float)
    orders: dict[str, int] = defaultdict(int)
    for r in rows:
        if r.type in TRADES | REDEMPTIONS:
            invested[r.day] -= r.cash
            if r.type in TRADES and r.fee:
                orders[r.day] += 1
        elif r.type in INCOME:
            income[r.day] += r.cash
    return daily_rows(invested, income, orders, max((r.day for r in rows), default=""))


# -- Reconciliation with a Finanzfluss export ----------------------------------

# Finanzfluss rounds share counts to three decimals.
_SHARES_TOLERANCE = 0.00051
_PRICE_TOLERANCE = 0.005


@dataclass(frozen=True)
class Comparison:
    """One ISIN in both sources: shares then, shares now, and the buy prices then."""
    isin: str
    name: str
    other_shares: float
    shares_then: float
    shares_now: float
    other_price: float
    price_then: float

    @property
    def shares_match(self) -> bool:
        return abs(self.shares_then - self.other_shares) <= _SHARES_TOLERANCE

    @property
    def price_matches(self) -> bool:
        if not self.other_price or not self.price_then:
            return False
        # Tiny positions: the rounded share count alone moves Finanzfluss' price.
        slack = _PRICE_TOLERANCE + _SHARES_TOLERANCE / self.other_shares
        return abs(self.price_then / self.other_price - 1) <= slack

    @property
    def traded_since(self) -> bool:
        return abs(self.shares_now - self.shares_then) > _EPSILON


def reconcile(rows: list[Row], other: list[Holding], as_of: date) -> list[Comparison]:
    """Compare the holdings on `as_of` with another export taken that day.

    The export may predate some of that day's bookings, so a position that
    only matches the evening before is compared with that state.
    """
    def up_to(day: date) -> dict[str, Holding]:
        return {h.isin: h for h in compute_holdings([r for r in rows if r.day <= day.isoformat()])}

    evening, day_before = up_to(as_of), up_to(as_of - timedelta(days=1))
    now = {h.isin: h for h in compute_holdings(rows)}
    theirs = {h.isin: h for h in other}
    nothing = Holding("", "", 0.0, 0.0)

    out = []
    for isin in sorted(set(evening) | set(theirs)):
        reference = theirs.get(isin, nothing)
        then = min((evening.get(isin, nothing), day_before.get(isin, nothing)),
                   key=lambda h: abs(h.shares - reference.shares))
        out.append(Comparison(
            isin=isin, name=(theirs.get(isin) or evening[isin]).name,
            other_shares=reference.shares, shares_then=then.shares,
            shares_now=now.get(isin, nothing).shares,
            other_price=reference.avg_buy_price, price_then=then.avg_buy_price,
        ))
    return out


def print_reconciliation(comparisons: list[Comparison], as_of: date) -> int:
    """Print the comparison; returns the number of unexplained share differences."""
    wrong = [c for c in comparisons if not c.shares_match]
    prices = [c for c in comparisons if c.shares_match and not c.price_matches]
    traded = [c for c in comparisons if c.shares_match and c.traded_since]
    print(f"Holdings on {as_of}: {len(comparisons) - len(wrong)} of {len(comparisons)} share counts match.")
    if wrong:
        print("\nUNEXPLAINED share differences (Finanzfluss -> Trade Republic, same day):")
        for c in wrong:
            print(f"  {c.isin}  {c.name}: {c.other_shares:g} -> {c.shares_then:g}")
    if prices:
        print("\nBuy price differs although the shares match:")
        for c in prices:
            print(f"  {c.isin}  {c.name}: {c.other_price:.2f} -> {c.price_then:.2f} EUR")
    if traded:
        print("\nExpected: changed by trades after that day (then -> now):")
        for c in traded:
            print(f"  {c.isin}  {c.name}: {c.shares_then:g} -> {c.shares_now:g}")
    return len(wrong)


# -- CLI -----------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build portfolio.csv and cashflows.csv from a Trade Republic transaction export"
    )
    parser.add_argument("--input", required=True, help="Trade Republic transaction export CSV")
    parser.add_argument("--output", default=str(DATA_DIR / "portfolio.csv"),
                        help="Path for portfolio.csv (default: %(default)s)")
    parser.add_argument("--cashflows-output", default=str(DATA_DIR / "cashflows.csv"),
                        help="Path for cashflows.csv (default: %(default)s)")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress per-row output; only print summary and warnings")
    parser.add_argument("--allow-missing", action="store_true",
                        help="Exit 0 even if some ISINs could not be mapped (they are left out)")
    parser.add_argument("--reconcile", nargs="?", metavar="EXPORT",
                        const=str(DATA_DIR / "finanzfluss_export.csv"),
                        help="Only compare with a Finanzfluss export, write nothing "
                             "(default file: %(const)s)")
    parser.add_argument("--as-of", type=date.fromisoformat, metavar="YYYY-MM-DD",
                        help="Day the Finanzfluss export was made (default: its file date)")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    try:
        rows = read_export(args.input)
        if args.reconcile:
            other = read_holdings(args.reconcile, verbose=False)
            as_of = args.as_of or date.fromtimestamp(Path(args.reconcile).stat().st_mtime)
            sys.exit(1 if print_reconciliation(reconcile(rows, other, as_of), as_of) else 0)
        # Everything is computed before the first file is written.
        holdings = compute_holdings(rows)
        flows = compute_cashflows(rows)
        if not args.quiet:
            print(f"Read {len(rows)} bookings up to {flows[-1]['date']} from '{args.input}'.")
        _, warnings = write_portfolio(holdings, args.output, verbose=not args.quiet)
    except ImportProblem as exc:
        print(f"Error: {exc}. Nothing was written.")
        sys.exit(1)
    except OpenFigiUnavailable as exc:
        print(f"Error: OpenFIGI gave no usable answer ({exc}). Nothing was written.")
        sys.exit(1)
    write_cashflows(flows, args.cashflows_output)
    print(f"Wrote {len(flows)} days of cash flows to '{args.cashflows_output}'.")
    exit_on_unmapped(warnings, args.allow_missing)


if __name__ == "__main__":
    main()
