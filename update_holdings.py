#!/usr/bin/env python3
"""
update_holdings.py

One command from a new broker export to the private data repo:

  1. finds the newest Trade Republic or Finanzfluss export in the Downloads
     folder or data/, recognised by its columns, not its name
  2. converts it to portfolio.csv, unmapped_isins.json and cashflows.csv and
     shows what changes compared with the data repo
  3. after a yes, updates data/ and uploads those three files

Finanzfluss keeps positions and account transactions in two exports. Without a
current transactions export, cashflows.csv stays as it is.

The raw exports contain private spending. They are copied to data/ and never
uploaded.

Usage:
    python update_holdings.py
    python update_holdings.py --input path/to/export.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from holdings import UNMAPPED_FILENAME, Holding, OpenFigiUnavailable, write_portfolio
from import_cashflows import daily_cashflows, write_cashflows
from import_portfolio import read_export_csv, read_holdings
from import_traderepublic import (
    ImportProblem,
    compute_cashflows,
    compute_holdings,
    read_export,
)
from paths import DATA_DIR
from tools.newest_holdings import newest_holdings

# The only files that ever leave this machine.
UPLOADS = ("portfolio.csv", UNMAPPED_FILENAME, "cashflows.csv")
DOWNLOADS = Path.home() / "Downloads"
DEFAULT_DATA_REPO = "maxritter0714-sketch/portfolio-agent-data"  # as in the workflows


@dataclass(frozen=True)
class Source:
    """A kind of raw export: its name in data/ and the columns that identify it."""
    label: str
    raw_name: str
    columns: frozenset[str]


TRADE_REPUBLIC = Source("Trade Republic", "tr_transactions.csv",
                        frozenset({"transaction_id", "asset_class", "shares"}))
FINANZFLUSS = Source("Finanzfluss", "finanzfluss_export.csv",
                     frozenset({"ISIN", "Typ", "Anzahl", "Kaufpreis"}))
FINANZFLUSS_TRANSACTIONS = Source("Finanzfluss transactions", "finanzfluss_transactions.csv",
                                  frozenset({"Konto", "Buchungsdatum", "Kategorie", "Betrag"}))
SOURCES = (TRADE_REPUBLIC, FINANZFLUSS, FINANZFLUSS_TRANSACTIONS)


def identify(path: Path) -> Source | None:
    """The kind of export a CSV file is, from its header line."""
    try:
        with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:
            header = set(next(csv.reader(fh), []))
    except (OSError, csv.Error):
        return None
    return next((s for s in SOURCES if s.columns <= header), None)


def find_export(*wanted: Source) -> tuple[Path, Source] | None:
    """The export of a wanted kind saved last, in Downloads or data/."""
    paths = [*DOWNLOADS.glob("*.csv"), *(DATA_DIR / s.raw_name for s in wanted)]
    found = [(p, s) for p in paths if p.is_file() and (s := identify(p)) in wanted]
    return max(found, key=lambda f: f[0].stat().st_mtime, default=None)


def check_covers(flows: list[dict], previous: list[dict]) -> None:
    """Stop when an export reaches less far than the last one in either direction.

    Holdings are replayed from the first booking, so an export of a shorter
    period gives wrong share counts without any other sign of it.
    """
    if flows[-1]["date"] < previous[-1]["date"]:
        raise ImportProblem(f"this export ends on {flows[-1]['date']}, the last one on "
                            f"{previous[-1]['date']}; it is an older file")
    if flows[0]["date"] > previous[0]["date"]:
        raise ImportProblem(f"this export starts on {flows[0]['date']}, the last one on "
                            f"{previous[0]['date']}; export the full history")


def _from_trade_republic(export: Path) -> tuple[list[Holding], list[dict]]:
    rows = read_export(export)
    holdings, flows = compute_holdings(rows), compute_cashflows(rows)
    previous = DATA_DIR / TRADE_REPUBLIC.raw_name
    if previous.exists():
        check_covers(flows, compute_cashflows(read_export(previous)))
    return holdings, flows


def _finanzfluss_cashflows(transactions: Path | None, live: Path) -> list[dict]:
    """Cash flows from the transactions export; empty when it would set the data repo back."""
    flows = daily_cashflows(read_export_csv(transactions)) if transactions else []
    if not flows:
        print("No Finanzfluss transactions export found; cashflows.csv stays as it is.")
        return []
    if live.exists() and (live_flows := read_export_csv(live)):
        try:
            check_covers(flows, live_flows)
        except ImportProblem as exc:
            print(f"cashflows.csv stays as it is, '{transactions}' was not used: {exc}.")
            return []
    return flows


def _shares(path: Path) -> dict[str, tuple[str, float]]:
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return {r["ticker"]: (r["name"], float(r["shares"])) for r in csv.DictReader(fh)}


def position_changes(old: Path, new: Path) -> list[str]:
    """One line per position that was added, sold or changed in size."""
    before, after = _shares(old), _shares(new)
    lines = []
    for ticker in sorted(before.keys() | after.keys()):
        name = (after.get(ticker) or before[ticker])[0]
        was, now = (side.get(ticker, ("", 0.0))[1] for side in (before, after))
        if was != now:
            kind = "new " if not was else "sold" if not now else "    "
            lines.append(f"  {kind} {ticker:<10} {was:g} -> {now:g}  {name}")
    return lines


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8").stdout.strip()


def clone(url: str, target: Path) -> None:
    # Full history, to tell which holdings file is the newest. Line endings stay
    # as written, or every upload from Windows would look like a full rewrite.
    subprocess.run(["git", "clone", "-q", "-c", "core.autocrlf=false", url, str(target)], check=True)


def stage(files: Path, repo: Path) -> list[str]:
    """Copy the upload files into the clone; returns the names that differ from the data repo."""
    for name in _built(files):
        shutil.copyfile(files / name, repo / name)
    _git(repo, "add", "--", *_built(files))
    return _git(repo, "diff", "--cached", "--name-only").splitlines()


def _built(files: Path) -> list[str]:
    return [name for name in UPLOADS if (files / name).exists()]


def _keep_raw(export: Path, source: Source) -> None:
    target = DATA_DIR / source.raw_name
    if export.resolve() != target.resolve():
        shutil.copy2(export, target)
        print(f"Saved the export as '{target}'. '{export}' can be deleted.")


def _confirmed() -> bool:
    try:
        return input("\nUpload to the data repo? [y/N] ").strip().lower() in ("y", "yes", "j", "ja")
    except EOFError:
        return False


def update(export: Path, source: Source, url: str, yes: bool = False, allow_missing: bool = False) -> bool:
    """Convert, show the changes, then update data/ and the data repo; returns False when declined."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        files, repo = Path(tmp) / "files", Path(tmp) / "repo"
        files.mkdir()
        clone(url, repo)

        print(f"{source.label} export: {export}")
        used = [(export, source)]
        if source is TRADE_REPUBLIC:
            holdings, flows = _from_trade_republic(export)
            print(f"Bookings up to {flows[-1]['date']}.")
        else:
            holdings = read_holdings(export, verbose=False)
            transactions = find_export(FINANZFLUSS_TRANSACTIONS)
            flows = _finanzfluss_cashflows(transactions and transactions[0], repo / "cashflows.csv")
            if flows:
                used.append(transactions)

        if not holdings:
            raise ImportProblem(f"'{export}' has no open positions")
        _, warnings = write_portfolio(holdings, files / "portfolio.csv", verbose=False)
        if flows:
            write_cashflows(flows, files / "cashflows.csv")
        for warning in warnings:
            print(warning)
        if warnings and not allow_missing:
            raise ImportProblem("positions without a ticker would be missing from the report; "
                                "add them to isin_map.json or use --allow-missing")

        changes = position_changes(repo / "portfolio.csv", files / "portfolio.csv")
        changed_files = stage(files, repo)
        if changed_files:
            print("\nPositions compared with portfolio.csv in the data repo:")
            print("\n".join(changes) or "  no change in share counts")
            print(f"\nFiles to upload: {', '.join(changed_files)}")
            if not yes and not _confirmed():
                return False
            _git(repo, "commit", "-q", "-m", f"chore: update holdings from {source.label}")
            _git(repo, "push", "-q")
            print("Uploaded.")
        else:
            print("The data repo is already up to date.")

        for name in _built(files):
            shutil.copyfile(files / name, DATA_DIR / name)
        for path, kind in used:
            _keep_raw(path, kind)
        if newest_holdings(repo) != "portfolio.csv":
            print("WARNING: portfolio.csv did not change, so the workflows still use the "
                  "finanzfluss_export.csv uploaded after it. Delete that file in the data repo.")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert the newest broker export and upload the result to the data repo")
    parser.add_argument("--input", type=Path, help="Export to use (default: the newest in Downloads or data/)")
    parser.add_argument("--yes", action="store_true", help="Upload without asking")
    parser.add_argument("--allow-missing", action="store_true",
                        help="Upload even if some ISINs could not be mapped (they are left out)")
    args = parser.parse_args()
    url = f"https://github.com/{os.getenv('PORTFOLIO_DATA_REPO') or DEFAULT_DATA_REPO}.git"
    try:
        found = (args.input, identify(args.input)) if args.input else find_export(TRADE_REPUBLIC, FINANZFLUSS)
        if not found:
            raise ImportProblem(f"no Trade Republic or Finanzfluss export in '{DOWNLOADS}' or '{DATA_DIR}'")
        if found[1] not in (TRADE_REPUBLIC, FINANZFLUSS):
            raise ImportProblem(f"'{found[0]}' is not a Trade Republic export or a Finanzfluss positions export")
        if not update(*found, url, args.yes, args.allow_missing):
            print("Nothing was changed.")
    except ImportProblem as exc:
        sys.exit(f"Error: {exc}. Nothing was changed.")
    except OpenFigiUnavailable as exc:
        sys.exit(f"Error: OpenFIGI gave no usable answer ({exc}). Nothing was changed.")
    except subprocess.CalledProcessError as exc:
        sys.exit(f"Error: git {exc.cmd[3] if len(exc.cmd) > 3 else ''} failed, see above. "
                 "Nothing was uploaded and data/ is unchanged.")


if __name__ == "__main__":
    main()
