"""Tests for import_traderepublic.py. All bookings are invented."""
import csv
import io
import json
import sys
from datetime import date

import pytest

import holdings
import import_traderepublic as tr
from holdings import Holding

COLUMNS = ["datetime", "date", "account_type", "category", "type", "asset_class", "name", "symbol",
           "shares", "price", "amount", "fee", "tax", "currency", "original_amount",
           "original_currency", "fx_rate", "description", "transaction_id", "counterparty_name",
           "counterparty_iban", "payment_reference", "mcc_code"]
ACME = "US0000000001"
NEWCO = "US0000000002"
FUND = "IE0000000003"


def _booking(day, category, kind, asset_class="", isin="", shares="", amount="", fee="", tax="",
             time="10:00:00.000Z", **other):
    return {"datetime": f"{day}T{time}", "date": day, "account_type": "DEFAULT", "category": category,
            "type": kind, "asset_class": asset_class, "symbol": isin, "name": f"Name {isin}" if isin else "",
            "shares": shares, "amount": amount, "fee": fee, "tax": tax, "currency": "EUR", **other}


def _buy(day, shares, amount, isin=ACME, fee="", **other):
    return _booking(day, "TRADING", "BUY", other.pop("asset_class", "STOCK"), isin, shares, -amount, fee, **other)


def _sell(day, shares, amount, isin=ACME, fee="", **other):
    return _booking(day, "TRADING", "SELL", other.pop("asset_class", "STOCK"), isin, -shares, amount, fee, **other)


def _action(day, kind, shares, isin=ACME, asset_class="STOCK", **other):
    return _booking(day, "CORPORATE_ACTION", kind, asset_class, isin, shares, **other)


def _csv(bookings, delimiter=","):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=COLUMNS, restval="", delimiter=delimiter,
                            quoting=csv.QUOTE_ALL, lineterminator="\n")
    writer.writeheader()
    for n, b in enumerate(bookings):
        writer.writerow({"transaction_id": f"id-{n}", **b})
    return out.getvalue()


def _rows(*bookings):
    return tr.parse_rows(_csv(bookings))


def _holdings(*bookings):
    """{isin: (shares, average buy price)}"""
    return {h.isin: (pytest.approx(h.shares), pytest.approx(h.avg_buy_price))
            for h in tr.compute_holdings(_rows(*bookings))}


# ── Reading ───────────────────────────────────────────────────────────────────

def test_rows_are_sorted_by_time_whatever_the_file_order():
    rows = _rows(_buy("2026-02-01", 1, 10), _buy("2026-01-01", 1, 10))
    assert [r.day for r in rows] == ["2026-01-01", "2026-02-01"]


def test_byte_order_mark_and_semicolons_are_accepted():
    assert len(tr.parse_rows("﻿" + _csv([_buy("2026-01-01", 1, 10)], delimiter=";"))) == 1


@pytest.mark.parametrize("bad", ["1.234,56", "12,5", "abc", "nan"])
def test_unreadable_number_stops_the_import(bad):
    with pytest.raises(tr.ImportProblem, match="line 2: 'shares'"):
        _rows(_buy("2026-01-01", bad, 10))


def test_unknown_booking_type_stops_the_import():
    with pytest.raises(tr.ImportProblem, match=r"TRADING SWAP STOCK \(1x\)"):
        _rows(_booking("2026-01-01", "TRADING", "SWAP", "STOCK", ACME, 1, -10))


def test_depot_transfer_is_unknown_and_stops_the_import():
    # No real example of a transfer between brokers exists yet, so its cost is unknown.
    with pytest.raises(tr.ImportProblem, match="DELIVERY"):
        _rows(_booking("2026-01-01", "DELIVERY", "TRANSFER_IN", "STOCK", ACME, 5))


def test_unknown_asset_class_stops_the_import():
    with pytest.raises(tr.ImportProblem, match="BOND"):
        _rows(_buy("2026-01-01", 1, 10, asset_class="BOND"))


def test_missing_column_foreign_currency_duplicates_and_mixed_accounts_stop_the_import():
    buy = _buy("2026-01-01", 1, 10)
    with pytest.raises(tr.ImportProblem, match="missing columns"):
        tr.parse_rows("a,b\n1,2\n")
    with pytest.raises(tr.ImportProblem, match="USD"):
        _rows({**buy, "currency": "USD"})
    with pytest.raises(tr.ImportProblem, match="twice"):
        _rows({**buy, "transaction_id": "x"}, {**buy, "transaction_id": "x"})
    with pytest.raises(tr.ImportProblem, match="several accounts"):
        _rows(buy, {**buy, "account_type": "OTHER"})


def test_error_messages_carry_no_private_details():
    with pytest.raises(tr.ImportProblem) as err:
        _rows(_booking("2026-01-01", "CASH", "NEW_THING", amount=-12.34, description="Secret Shop",
                       counterparty_name="Jane Doe"))
    assert not any(s in str(err.value) for s in ("12.34", "Secret", "Jane"))


# ── Holdings ──────────────────────────────────────────────────────────────────

def test_single_buy_ignores_the_order_fee():
    assert _holdings(_buy("2026-01-01", 2, 200, fee=-1)) == {ACME: (2, 100)}


def test_several_buys_give_the_weighted_price():
    assert _holdings(_buy("2026-01-01", 1, 100), _buy("2026-02-01", 3, 600)) == {ACME: (4, 175)}


def test_partial_sale_uses_up_the_oldest_shares_first():
    assert _holdings(
        _buy("2026-01-01", 10, 1000), _buy("2026-02-01", 10, 2000), _sell("2026-03-01", 15, 3300),
    ) == {ACME: (5, 200)}


def test_partial_sale_of_one_purchase_keeps_its_price():
    assert _holdings(_buy("2026-01-01", 10, 1000), _sell("2026-02-01", 4, 900)) == {ACME: (6, 100)}


def test_complete_sale_removes_the_position_and_a_new_buy_starts_over():
    sold = [_buy("2026-01-01", 0.1, 10), _buy("2026-01-02", 0.2, 20), _sell("2026-02-01", 0.3, 60)]
    assert _holdings(*sold) == {}
    assert _holdings(*sold, _buy("2026-03-01", 1, 300)) == {ACME: (1, 300)}


def test_savings_plan_fractions():
    plan = [_buy(f"2026-0{m}-02", "0.123456", 25, isin=FUND, asset_class="FUND",
                 description="Savings plan execution") for m in range(1, 5)]
    assert _holdings(*plan) == {FUND: (0.493824, 100 / 0.493824)}


def test_selling_more_than_held_stops_the_import_with_isin_and_date():
    rows = _rows(_buy("2026-01-01", 1, 10), _sell("2026-02-01", 2, 30))
    with pytest.raises(tr.ImportProblem, match=f"2026-02-01.*{ACME}.*more shares removed than held"):
        tr.compute_holdings(rows)


def test_crypto_derivatives_and_rights_are_not_holdings():
    assert _holdings(
        _buy("2026-01-01", 1, 10, isin="XF000BTC0017", asset_class="CRYPTO"),
        _buy("2026-01-01", 1, 10, isin="DE000WARRANT", asset_class="DERIVATIVE"),
        _action("2026-02-01", "WARRANT_EXERCISE", -1, "DE000WARRANT", "DERIVATIVE"),
        _action("2026-02-01", "CAPITAL_INCR_CASH", 5, "DE000RIGHTS0", "SYNTHETIC"),
    ) == {}


# ── Corporate actions ─────────────────────────────────────────────────────────

def test_split_keeps_the_total_cost():
    # 4:1 split, booked as three extra shares per share held
    assert _holdings(_buy("2026-01-01", 2, 800), _action("2026-02-01", "SPLIT", 6)) == {ACME: (8, 100)}


def test_sale_after_a_split_still_takes_the_oldest_shares():
    assert _holdings(
        _buy("2026-01-01", 1, 100), _buy("2026-01-15", 1, 200),
        _action("2026-02-01", "SPLIT", 2), _sell("2026-03-01", 2, 300),
    ) == {ACME: (2, 100)}


def test_reverse_split_within_one_isin():
    assert _holdings(_buy("2026-01-01", 10, 100), _action("2026-02-01", "SPLIT", -9)) == {ACME: (1, 100)}


@pytest.mark.parametrize("kind", ["SPLIT", "MERGER"])
@pytest.mark.parametrize("incoming_first", [False, True])
def test_exchange_for_another_isin_takes_the_cost_along(kind, incoming_first):
    sides = [_action("2026-02-01", kind, -10), _action("2026-02-01", kind, 2, NEWCO)]
    if incoming_first:
        sides.reverse()
    assert _holdings(_buy("2026-01-01", 10, 1000), *sides) == {NEWCO: (2, 500)}


def test_merger_into_a_held_position_keeps_purchase_dates_for_fifo():
    assert _holdings(
        _buy("2026-01-01", 1, 100), _buy("2026-01-15", 1, 300, isin=NEWCO),
        _action("2026-02-01", "MERGER", -1), _action("2026-02-01", "MERGER", 1, NEWCO),
        _sell("2026-03-01", 1, 400, isin=NEWCO),  # the older shares came from the merger
    ) == {NEWCO: (1, 300)}


def test_bonus_shares_and_their_cancellation():
    buy = _buy("2026-01-01", 10, 100)
    bonus = _action("2026-02-01", "BONUS_ISSUE", 10)
    assert _holdings(buy, bonus) == {ACME: (20, 5)}
    assert _holdings(buy, bonus, _action("2026-02-05", "BONUS_ISSUE_CANCELLED", -10)) == {ACME: (10, 10)}


def test_worthless_shares_are_removed():
    assert _holdings(_buy("2026-01-01", 10, 100), _action("2026-02-01", "WORTHLESS", -10)) == {}


@pytest.mark.parametrize("actions", [
    [_action("2026-02-01", "MERGER", -10)],                                    # nothing came in return
    [_action("2026-02-01", "SPLIT", -10)],
    [_action("2026-02-01", "BONUS_ISSUE", 5, NEWCO)],                          # spin-off: cost unknown
    [_action("2026-02-01", "WARRANT_EXERCISE", -10)],                          # only known for derivatives
    [_action("2026-02-01", "MERGER", -4), _action("2026-02-01", "MERGER", 4, NEWCO)],  # partial
    [_action("2026-02-01", "SPLIT", "")],
    [_action("2026-02-01", "MERGER", -10), _action("2026-02-01", "MERGER", 1, NEWCO),
     _action("2026-02-01", "MERGER", 1, FUND)],                                # ambiguous
])
def test_unclear_corporate_actions_stop_the_import(actions):
    rows = _rows(_buy("2026-01-01", 10, 100), *actions)
    with pytest.raises(tr.ImportProblem):
        tr.compute_holdings(rows)


# ── Cash flows ────────────────────────────────────────────────────────────────

def test_cashflows_per_day_without_private_bookings():
    flows = tr.compute_cashflows(_rows(
        _buy("2026-01-01", 1, 100, fee=-1),
        _buy("2026-01-01", 1, 50, description="Savings plan execution"),
        _sell("2026-01-02", 1, 120, fee=-1, tax=-4),
        _booking("2026-01-03", "CASH", "DIVIDEND", "STOCK", ACME, 1, 10, tax=-2.5),
        _booking("2026-01-03", "CASH", "INTEREST_PAYMENT", amount=1.5),
        _booking("2026-01-04", "CASH", "CARD_TRANSACTION", amount=-33),
        _booking("2026-01-05", "CASH", "TRANSFER_INBOUND", amount=500),
        _booking("2026-01-06", "CASH", "TAX_OPTIMIZATION", amount=0, tax=7),
    ))
    assert flows == [
        {"date": "2026-01-01", "invested_eur": 151.0, "income_eur": 0.0, "orders": 1},
        {"date": "2026-01-02", "invested_eur": -115.0, "income_eur": 0.0, "orders": 1},
        {"date": "2026-01-03", "invested_eur": 0.0, "income_eur": 9.0, "orders": 0},
        # last booking day: shows how far the export reaches
        {"date": "2026-01-06", "invested_eur": 0.0, "income_eur": 0.0, "orders": 0},
    ]


def test_order_filled_in_two_parts_counts_once():
    flows = tr.compute_cashflows(_rows(_buy("2026-01-01", 1, 100, fee=-1), _buy("2026-01-01", 0.5, 50)))
    assert flows[0]["orders"] == 1


def test_cancelled_dividend_and_fund_advance_tax_reduce_income():
    flows = tr.compute_cashflows(_rows(
        _booking("2026-01-01", "CASH", "DIVIDEND", "STOCK", ACME, 1, 10, tax=-2),
        _booking("2026-01-01", "CASH", "DIVIDEND", "STOCK", ACME, 1, -10, tax=2),
        _booking("2026-01-01", "CASH", "EARNINGS", "FUND", FUND, amount=0, tax=-3),
    ))
    assert flows[0]["income_eur"] == -3.0


def test_derivatives_count_as_invested_and_saveback_only_through_its_buy():
    flows = tr.compute_cashflows(_rows(
        _buy("2026-01-01", 1, 40, isin="DE000WARRANT", asset_class="DERIVATIVE"),
        _booking("2026-01-01", "CASH", "TILG", "DERIVATIVE", "DE000WARRANT", amount=15),
        _booking("2026-01-01", "CASH", "BENEFITS_SAVEBACK", "FUND", FUND, amount=5),
        _buy("2026-01-01", 0.1, 5, isin=FUND, asset_class="FUND"),
    ))
    assert flows == [{"date": "2026-01-01", "invested_eur": 30.0, "income_eur": 0.0, "orders": 0}]


# ── Reconciliation ────────────────────────────────────────────────────────────

def test_reconcile_separates_later_trades_from_real_differences():
    rows = _rows(
        _buy("2026-01-01", 1.0004, 100), _buy("2026-01-01", 2, 100, isin=NEWCO),
        _buy("2026-01-01", 3, 300, isin=FUND, asset_class="FUND"),
        _buy("2026-03-01", 1, 100),  # after the other export
    )
    other = [Holding(ACME, "Acme", 1.0, 100.0), Holding(NEWCO, "Newco", 5.0, 50.0),
             Holding(FUND, "Fund", 3.0, 120.0)]
    result = {c.isin: c for c in tr.reconcile(rows, other, date(2026, 2, 1))}
    assert result[ACME].shares_match and result[ACME].price_matches and result[ACME].traded_since
    assert not result[NEWCO].shares_match
    assert result[FUND].shares_match and not result[FUND].price_matches
    assert not result[FUND].traded_since


def test_reconcile_accepts_trades_made_after_the_export_on_the_same_day():
    rows = _rows(_buy("2026-01-01", 1, 100), _buy("2026-02-01", 1, 100))
    (c,) = tr.reconcile(rows, [Holding(ACME, "Acme", 1.0, 100.0)], date(2026, 2, 1))
    assert c.shares_match and c.traded_since


# ── Command line ──────────────────────────────────────────────────────────────

def _run(monkeypatch, tmp_path, bookings, *flags):
    export = tmp_path / "tr.csv"
    export.write_text(_csv(bookings), encoding="utf-8")
    monkeypatch.setattr(holdings, "ISIN_TO_TICKER", {ACME: "ACME"})
    monkeypatch.setattr(holdings, "bulk_openfigi_lookup", lambda isins, verbose=True: {})
    monkeypatch.setattr(holdings, "try_yfinance_search", lambda isin, name: None)
    monkeypatch.setattr(sys, "argv", [
        "import_traderepublic.py", "--input", str(export), "--output", str(tmp_path / "portfolio.csv"),
        "--cashflows-output", str(tmp_path / "cashflows.csv"), "--quiet", *flags])
    tr.main()


def test_main_writes_all_files(monkeypatch, tmp_path):
    _run(monkeypatch, tmp_path, [_buy("2026-01-01", 2, 200, fee=-1)])
    assert (tmp_path / "portfolio.csv").read_text(encoding="utf-8").split() == [
        "ticker,name,shares,avg_buy_price", "ACME,Name", f"{ACME},2,100.0000"]
    assert (tmp_path / "cashflows.csv").read_text(encoding="utf-8").split() == [
        "date,invested_eur,income_eur,orders", "2026-01-01,201.0,0.0,1"]
    assert json.loads((tmp_path / "unmapped_isins.json").read_text(encoding="utf-8")) == []


def test_main_exits_1_on_an_unmapped_isin_unless_allowed(monkeypatch, tmp_path):
    bookings = [_buy("2026-01-01", 1, 10), _buy("2026-01-01", 1, 10, isin=NEWCO)]
    with pytest.raises(SystemExit) as err:
        _run(monkeypatch, tmp_path, bookings)
    assert err.value.code == 1
    _run(monkeypatch, tmp_path, bookings, "--allow-missing")
    unmapped = json.loads((tmp_path / "unmapped_isins.json").read_text(encoding="utf-8"))
    assert [u["isin"] for u in unmapped] == [NEWCO]


def test_main_writes_nothing_when_the_export_is_not_understood(monkeypatch, tmp_path):
    with pytest.raises(SystemExit) as err:
        _run(monkeypatch, tmp_path, [_sell("2026-01-01", 1, 10)])
    assert err.value.code == 1
    assert [p.name for p in tmp_path.iterdir()] == ["tr.csv"]
