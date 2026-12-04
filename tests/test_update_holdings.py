"""Tests for update_holdings.py against a local data repo. All bookings are invented."""
import os
import subprocess

import pytest

import holdings
import update_holdings as up
from import_traderepublic import ImportProblem
from tests.test_traderepublic import ACME, NEWCO, _booking, _buy, _csv, _sell

FF_POSITIONS = ("Name,ISIN,WKN,Typ,Anzahl,Kaufpreis\n"
                f'Acme,{ACME},X,Aktie,"2,5","10,00"\n')
FF_TRANSACTIONS = ("Konto,Buchungsdatum,Kategorie,Betrag,Referenz\n"
                   "Trade Republic Verrechnungskonto,01.03.2026,Wertpapieranlage,-100.00,Buy order X\n")


def _git(*args):
    return subprocess.run(["git", *map(str, args)], check=True, capture_output=True, text=True).stdout


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """(data folder, bare data repo) with an older Finanzfluss export already uploaded."""
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "t")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "t@example.com")
        monkeypatch.setenv(f"GIT_{role}_DATE", "2026-01-01T12:00:00+00:00")
    data, remote, seed = tmp_path / "data", tmp_path / "remote.git", tmp_path / "seed"
    data.mkdir()
    _git("init", "-q", "--bare", "-b", "main", remote)
    _git("init", "-q", "-b", "main", seed)
    (seed / "finanzfluss_export.csv").write_text("old", encoding="utf-8")
    _git("-C", seed, "add", ".")
    _git("-C", seed, "commit", "-qm", "seed")
    _git("-C", seed, "push", "-q", remote, "main")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.delenv(f"GIT_{role}_DATE")
    monkeypatch.setattr(up, "DATA_DIR", data)
    (tmp_path / "downloads").mkdir()
    monkeypatch.setattr(up, "DOWNLOADS", tmp_path / "downloads")
    monkeypatch.setattr(holdings, "ISIN_TO_TICKER", {ACME: "ACME"})
    monkeypatch.setattr(holdings, "bulk_openfigi_lookup", lambda isins, verbose=True: {})
    monkeypatch.setattr(holdings, "try_yfinance_search", lambda isin, name: None)
    return data, remote


def _export(tmp_path, *bookings, name="Transaktionsexport.csv"):
    path = tmp_path / name
    path.write_text(_csv(bookings), encoding="utf-8")
    return path


def _remote_files(remote):
    return set(_git("-C", remote, "ls-tree", "--name-only", "main").split())


def _commits(remote):
    return int(_git("-C", remote, "rev-list", "--count", "main"))


def test_uploads_only_the_three_files(setup, tmp_path, capsys):
    data, remote = setup
    card = _booking("2026-01-02", "CASH", "CARD_TRANSACTION", amount=-5, counterparty_name="Private Person")
    assert up.update(_export(tmp_path, _buy("2026-01-01", 2, 200), card), up.TRADE_REPUBLIC, str(remote), yes=True)
    assert _remote_files(remote) == {"finanzfluss_export.csv", *up.UPLOADS}
    assert "Private Person" not in _git("-C", remote, "log", "-p", "main")
    assert {p.name for p in data.iterdir()} == {"tr_transactions.csv", *up.UPLOADS}
    out = capsys.readouterr().out
    assert "new  ACME       0 -> 2" in out and "WARNING" not in out


def test_the_same_export_again_uploads_nothing(setup, tmp_path, capsys):
    _, remote = setup
    export = _export(tmp_path, _buy("2026-01-01", 2, 200))
    up.update(export, up.TRADE_REPUBLIC, str(remote), yes=True)
    commits = _commits(remote)
    up.update(export, up.TRADE_REPUBLIC, str(remote))
    assert _commits(remote) == commits
    assert "already up to date" in capsys.readouterr().out


def test_declining_changes_nothing(setup, tmp_path, monkeypatch):
    data, remote = setup
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    assert not up.update(_export(tmp_path, _buy("2026-01-01", 2, 200)), up.TRADE_REPUBLIC, str(remote))
    assert _remote_files(remote) == {"finanzfluss_export.csv"}
    assert list(data.iterdir()) == []


@pytest.mark.parametrize("bookings, message", [
    ([_buy("2026-01-01", 2, 200)], "older file"),
    ([_buy("2026-02-01", 1, 100), _buy("2026-03-01", 1, 100)], "full history"),
])
def test_an_older_or_shorter_export_is_refused(setup, tmp_path, bookings, message):
    data, remote = setup
    up.update(_export(tmp_path, _buy("2026-01-01", 2, 200), _buy("2026-02-01", 1, 100)), up.TRADE_REPUBLIC, str(remote), yes=True)
    before, commits = (data / "portfolio.csv").read_bytes(), _commits(remote)
    with pytest.raises(ImportProblem, match=message):
        up.update(_export(tmp_path, *bookings, name="other.csv"), up.TRADE_REPUBLIC, str(remote), yes=True)
    assert (data / "portfolio.csv").read_bytes() == before and _commits(remote) == commits


def test_a_position_without_a_ticker_stops_the_upload_unless_allowed(setup, tmp_path):
    _, remote = setup
    export = _export(tmp_path, _buy("2026-01-01", 1, 10), _buy("2026-01-01", 1, 10, isin=NEWCO))
    with pytest.raises(ImportProblem, match="without a ticker"):
        up.update(export, up.TRADE_REPUBLIC, str(remote), yes=True)
    assert _commits(remote) == 1
    assert up.update(export, up.TRADE_REPUBLIC, str(remote), yes=True, allow_missing=True)


def test_position_changes_lists_bought_sold_and_resized(setup, tmp_path):
    old, new = tmp_path / "old.csv", tmp_path / "new.csv"
    head = "ticker,name,shares,avg_buy_price\n"
    old.write_text(head + "A,Aa,1,1\nB,Bb,2,1\nC,Cc,3,1\n", encoding="utf-8")
    new.write_text(head + "B,Bb,5,1\nC,Cc,3,9\nD,Dd,4,1\n", encoding="utf-8")
    assert [line.split() for line in up.position_changes(old, new)] == [
        ["sold", "A", "1", "->", "0", "Aa"], ["B", "2", "->", "5", "Bb"], ["new", "D", "0", "->", "4", "Dd"]]


def test_find_export_takes_the_file_saved_last_by_its_columns(setup, tmp_path):
    data, _ = setup
    assert up.find_export(up.TRADE_REPUBLIC, up.FINANZFLUSS) is None
    downloads = tmp_path / "downloads"
    trade_republic = _csv([_buy("2026-01-01", 1, 10)])
    for stamp, path, text in (
        (1, downloads / "Transaktionsexport.csv", trade_republic),
        (3, downloads / "any name.csv", trade_republic),
        (2, data / "finanzfluss_export.csv", FF_POSITIONS),
        (8, downloads / "transactions.csv", FF_TRANSACTIONS),
        (9, downloads / "unrelated.csv", "a,b\n1,2\n"),
    ):
        path.write_text(text, encoding="utf-8")
        os.utime(path, (stamp, stamp))
    both = (up.TRADE_REPUBLIC, up.FINANZFLUSS)
    assert up.find_export(*both) == (downloads / "any name.csv", up.TRADE_REPUBLIC)
    os.utime(data / "finanzfluss_export.csv", (5, 5))
    assert up.find_export(*both) == (data / "finanzfluss_export.csv", up.FINANZFLUSS)


def _finanzfluss(tmp_path, transactions=None):
    downloads = tmp_path / "downloads"
    (downloads / "depot.csv").write_text(FF_POSITIONS, encoding="utf-8")
    if transactions:
        (downloads / "transactions.csv").write_text(transactions, encoding="utf-8")
    return downloads / "depot.csv"


def test_finanzfluss_exports_become_the_same_three_files(setup, tmp_path):
    data, remote = setup
    assert up.update(_finanzfluss(tmp_path, FF_TRANSACTIONS), up.FINANZFLUSS, str(remote), yes=True)
    assert _remote_files(remote) == {"finanzfluss_export.csv", *up.UPLOADS}
    assert _git("-C", remote, "show", "main:finanzfluss_export.csv") == "old"  # raw export not uploaded
    assert "ACME,Acme,2.5,10.0000" in _git("-C", remote, "show", "main:portfolio.csv")
    assert "2026-03-01,100.0,0.0,1" in _git("-C", remote, "show", "main:cashflows.csv")
    assert {p.name for p in data.iterdir()} == {
        "finanzfluss_export.csv", "finanzfluss_transactions.csv", *up.UPLOADS}


@pytest.mark.parametrize("transactions", [None, FF_TRANSACTIONS])
def test_finanzfluss_never_sets_newer_cash_flows_back(setup, tmp_path, capsys, transactions):
    _, remote = setup
    up.update(_export(tmp_path, _buy("2026-01-01", 2, 200), _buy("2026-04-01", 1, 100)),
              up.TRADE_REPUBLIC, str(remote), yes=True)
    flows = _git("-C", remote, "show", "main:cashflows.csv")
    up.update(_finanzfluss(tmp_path, transactions), up.FINANZFLUSS, str(remote), yes=True)
    assert _git("-C", remote, "show", "main:cashflows.csv") == flows
    assert "2.5" in _git("-C", remote, "show", "main:portfolio.csv")
    assert "cashflows.csv stays as it is" in capsys.readouterr().out


def test_a_sale_of_everything_is_reported_as_sold(setup, tmp_path, capsys):
    _, remote = setup
    buys = [_buy("2026-01-01", 2, 200), _buy("2026-01-01", 1, 50, isin=NEWCO)]
    holdings.ISIN_TO_TICKER[NEWCO] = "NEW"
    up.update(_export(tmp_path, *buys), up.TRADE_REPUBLIC, str(remote), yes=True)
    up.update(_export(tmp_path, *buys, _sell("2026-02-01", 2, 250)), up.TRADE_REPUBLIC, str(remote), yes=True)
    assert "sold ACME       2 -> 0" in capsys.readouterr().out
