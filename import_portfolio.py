#!/usr/bin/env python3
"""
import_portfolio.py

Converts a portfolio-tracker export CSV into the portfolio.csv format
expected by agent.py. Built-in support for Finanzfluss; add a new ExportConfig
for other portfolio apps that export current positions. Trade Republic exports
transactions instead: see import_traderepublic.py.

Tickers are resolved in holdings.py (isin_map.json -> OpenFIGI -> yfinance).

Usage:
    python import_portfolio.py --input my-export.csv
    python import_portfolio.py --input my-export.csv --output data/portfolio.csv
    python import_portfolio.py --input my-export.csv --quiet
"""

import argparse
import csv
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from holdings import Holding, OpenFigiUnavailable, exit_on_unmapped, write_portfolio
from paths import DATA_DIR

# -- Export format config ------------------------------------------------------

@dataclass
class ExportConfig:
    """Column mapping and number-parsing rules for one portfolio-app export format."""
    col_name: str
    col_isin: str
    col_shares: str
    col_price: str
    col_type: str
    excluded_types: set[str] = field(default_factory=set)
    parse_number: Callable[[str], float] = float


def parse_german_float(raw: str) -> float:
    """Convert a German-locale number string to float. '1.234,56' -> 1234.56

    Empty and 'N/A' are 0. Anything else unreadable raises ValueError: read as
    0, a holding would vanish like a sold position.
    """
    s = raw.strip().strip('"').strip()
    if not s or s == "N/A":
        return 0.0
    return float(s.replace(".", "").replace(",", "."))


# Built-in config for Finanzfluss exports
FINANZFLUSS = ExportConfig(
    col_name="Name",
    col_isin="ISIN",
    col_shares="Anzahl",
    col_price="Kaufpreis",
    col_type="Typ",
    excluded_types={"Zertifikate/OS"},
    parse_number=parse_german_float,
)


# -- CSV I/O -------------------------------------------------------------------

def read_export_csv(filepath: str | Path) -> list[dict]:
    path = Path(filepath)
    if not path.exists():
        print(f"Error: '{filepath}' not found.")
        sys.exit(1)
    with open(filepath, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def read_holdings(
    input_path: str | Path, cfg: ExportConfig = FINANZFLUSS, verbose: bool = True,
) -> list[Holding]:
    """Open positions of an export, without excluded types and zero-share rows."""
    rows = read_export_csv(input_path)
    if rows:
        required_cols = {cfg.col_name, cfg.col_isin, cfg.col_shares, cfg.col_price, cfg.col_type}
        missing_cols = required_cols - set(rows[0].keys())
        if missing_cols:
            print(f"Error: '{input_path}' is missing columns: {', '.join(sorted(missing_cols))}")
            sys.exit(1)
    if verbose:
        print(f"Read {len(rows)} rows from '{input_path}'.")

    def number(row: dict, col: str) -> float:
        try:
            return cfg.parse_number(row.get(col, "0"))
        except ValueError:
            print(f"Error: unreadable {col} {row.get(col)!r} for "
                  f"'{row.get(cfg.col_name, '').strip()}' in '{input_path}'.")
            sys.exit(1)

    holdings = []
    for row in rows:
        if row.get(cfg.col_type, "").strip() in cfg.excluded_types:
            continue
        shares = number(row, cfg.col_shares)
        if shares <= 0:
            continue
        holdings.append(Holding(
            isin=row.get(cfg.col_isin, "").strip(),
            name=row.get(cfg.col_name, "").strip(),
            shares=shares,
            avg_buy_price=number(row, cfg.col_price),
        ))
    return holdings


# -- Main conversion -----------------------------------------------------------

def convert(
    input_path: str,
    output_path: str | Path = DATA_DIR / "portfolio.csv",
    cfg: ExportConfig = FINANZFLUSS,
    verbose: bool = True,
) -> tuple[int, list[str]]:
    """
    Convert a portfolio-app export CSV to portfolio.csv.

    Returns (number_of_holdings_written, list_of_warning_strings).
    """
    return write_portfolio(read_holdings(input_path, cfg, verbose), output_path, verbose)


# -- CLI -----------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a portfolio-app export CSV to portfolio.csv for agent.py"
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to the portfolio-app export CSV",
    )
    parser.add_argument(
        "--output",
        default=str(DATA_DIR / "portfolio.csv"),
        help="Path for the output portfolio.csv (default: %(default)s)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-row output; only print summary and warnings",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Exit 0 even if some ISINs could not be mapped (they are left out)",
    )
    args = parser.parse_args()

    try:
        _, warnings = convert(args.input, args.output, FINANZFLUSS, verbose=not args.quiet)
    except OpenFigiUnavailable as exc:
        print(f"Error: OpenFIGI gave no usable answer ({exc}); portfolio.csv was not rewritten.")
        sys.exit(1)
    exit_on_unmapped(warnings, args.allow_missing)


if __name__ == "__main__":
    main()
