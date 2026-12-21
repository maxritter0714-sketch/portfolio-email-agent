"""Tests for pure functions across the agent modules."""
import os
from datetime import date as real_date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import charts
import history
import market
import metrics
import portfolio_io
from analytics import window_rate as an_window_rate
from charts import _prepare_pie
from claude_report import (
    _assert_analysis_complete,
    _value_vs_jan_line,
    append_recommendations,
    load_recommendations,
    match_action_ticker,
    open_calls,
    parse_actionable,
    split_analysis,
    track_record,
)
from email_html import (
    _emphasize_numbers,
    _eur_signed,
    _markdown_to_html,
    build_html_email,
)
from history import get_history_ytd
from market import (
    _FX_FALLBACKS,
    _FX_PAIRS,
    _to_eur_close,
    _window_pct,
    get_ticker_classification,
    to_eur_rate,
)
from metrics import (
    FALLBACK_RISK_FREE,
    _trailing,
    _trailing_beta,
    _trailing_sharpe,
    _trailing_vol,
    compute_advanced_metrics,
    compute_lookthrough_exposure,
    compute_momentum_scores,
    parse_ecb_rates,
    risk_free_rates,
)
from news import (
    _extract_text_from_response,
    _first_token,
    _query_name_batches,
    _tag_article_tickers,
)
from portfolio_io import is_send_saturday, issue_number

# ── issue_number ──────────────────────────────────────────────────────────────

def test_issue_number_epoch():
    assert issue_number(real_date(2025, 1, 11)) == 1

def test_issue_number_same_fortnight_off_week():
    assert issue_number(real_date(2025, 1, 18)) == 1

def test_issue_number_second_fortnight():
    assert issue_number(real_date(2025, 1, 25)) == 2

def test_issue_number_before_epoch_is_one():
    assert issue_number(real_date(2025, 1, 1)) == 1


# ── is_send_saturday ──────────────────────────────────────────────────────────

def test_is_send_saturday_epoch():
    assert is_send_saturday(real_date(2025, 1, 11))

def test_is_send_saturday_false_not_saturday():
    assert not is_send_saturday(real_date(2025, 1, 12))  # Sunday

def test_is_send_saturday_false_off_week():
    assert not is_send_saturday(real_date(2025, 1, 18))

def test_is_send_saturday_two_weeks_later():
    assert is_send_saturday(real_date(2025, 1, 25))

def test_is_send_saturday_before_epoch():
    assert not is_send_saturday(real_date(2025, 1, 4))  # Saturday before № 1


# ── One send per Saturday ─────────────────────────────────────────────────────

def test_already_sent_only_on_the_marked_day(tmp_path):
    path = tmp_path / "last_sent.txt"
    assert not portfolio_io.already_sent(real_date(2026, 12, 12), path)
    portfolio_io.mark_sent(real_date(2026, 12, 12), path)
    assert portfolio_io.already_sent(real_date(2026, 12, 12), path)
    assert not portfolio_io.already_sent(real_date(2026, 12, 26), path)


def test_a_run_delayed_into_sunday_still_has_an_issue_to_send():
    saturday = real_date(2026, 12, 12)
    assert portfolio_io.due_saturday(saturday) == saturday
    assert portfolio_io.due_saturday(real_date(2026, 12, 13)) == saturday
    for day in (11, 14, 19, 20):  # Friday, Monday, the off weekend
        assert portfolio_io.due_saturday(real_date(2026, 12, day)) is None
    assert issue_number(real_date(2026, 12, 13)) == issue_number(saturday)


@pytest.mark.parametrize("sent, sunday_skips", [
    (real_date(2026, 12, 12), True),    # went out on Saturday
    (real_date(2026, 12, 13), True),    # an earlier Sunday run sent it
    (real_date(2026, 12, 9), False),    # a forced test email during the week
    (real_date(2026, 11, 28), False),   # the previous issue
])
def test_the_sunday_run_sends_only_what_saturday_missed(tmp_path, sent, sunday_skips):
    path = tmp_path / "last_sent.txt"
    portfolio_io.mark_sent(sent, path)
    assert portfolio_io.already_sent(real_date(2026, 12, 13), path) is sunday_skips


def _run_main(monkeypatch, argv):
    import agent
    calls = []
    monkeypatch.setattr("sys.argv", ["agent.py", *argv])
    monkeypatch.setattr(agent, "due_saturday", lambda: real_date(2026, 12, 12))
    monkeypatch.setattr(agent, "already_sent", lambda: True)
    monkeypatch.setattr(agent, "run_report", lambda **kw: calls.append(kw))
    agent.main()
    return calls


def test_a_later_saturday_run_skips_once_the_issue_went_out(monkeypatch):
    assert _run_main(monkeypatch, []) == []


def test_force_and_preview_ignore_the_sent_marker(monkeypatch):
    assert _run_main(monkeypatch, ["--force"]) == [{"force": True, "preview": False}]
    assert _run_main(monkeypatch, ["--preview"]) == [{"force": False, "preview": True}]


# ── get_ticker_classification ─────────────────────────────────────────────────

def test_classification_etf_sector():
    sector, _ = get_ticker_classification("VUSA", {"quoteType": "ETF", "longName": "Vanguard S&P 500 ETF"})
    assert sector == "ETF"

def test_classification_etf_sp500_region():
    _, region = get_ticker_classification("VUSA", {"quoteType": "ETF", "longName": "Vanguard S&P 500 ETF"})
    assert region == "North America"

def test_classification_etf_no_longname_defaults_global():
    _, region = get_ticker_classification("XYZ", {"quoteType": "ETF"})
    assert region == "Global"

def test_classification_stock_sector_and_region():
    sector, region = get_ticker_classification("AAPL", {"quoteType": "EQUITY", "sector": "Technology", "country": "United States"})
    assert sector == "Technology"
    assert region == "North America"

def test_classification_stock_germany_bucketed():
    _, region = get_ticker_classification("SAP", {"quoteType": "EQUITY", "sector": "Technology", "country": "Germany"})
    assert region == "Europe"

def test_classification_stock_missing_fields():
    sector, region = get_ticker_classification("XYZ", {})
    assert sector == "Other"
    assert region == "Other"


# ── _first_token ──────────────────────────────────────────────────────────────

def test_first_token_simple():
    assert _first_token("Apple Inc.") == "apple"

def test_first_token_skips_stop_words():
    assert _first_token("The Boeing Company") == "boeing"

def test_first_token_empty_string():
    assert _first_token("") == ""


def test_query_name_batches_splits_when_over_budget():
    names = [f"Company Number {i} Holdings PLC" for i in range(20)]
    batches = _query_name_batches(names, max_name_chars=90)
    assert len(batches) > 1
    for clause in batches:
        assert len(clause) <= 90
    joined = " ".join(batches)
    assert "Company Number 0 Holdings PLC" in joined
    assert "Company Number 19 Holdings PLC" in joined


def test_query_name_batches_skips_name_longer_than_budget():
    huge = "X" * 80
    batches = _query_name_batches([huge, "Nvidia"], max_name_chars=20)
    assert batches == ['"Nvidia"']


def test_tag_skips_generic_first_token_apple():
    article = {"headline": "Apple pie brand hits the stock market", "description": ""}
    positions = [{"ticker": "AAPL", "name": "Apple Inc."}]
    assert _tag_article_tickers(article, positions) == []


def test_tag_skips_generic_first_token_meta():
    article = {"headline": "A meta analysis of inflation and the stock market", "description": ""}
    positions = [{"ticker": "META", "name": "Meta Platforms Inc."}]
    assert _tag_article_tickers(article, positions) == []


def test_tag_meta_when_company_name_present():
    article = {"headline": "Meta Platforms reports quarterly earnings", "description": ""}
    positions = [{"ticker": "META", "name": "Meta Platforms Inc."}]
    assert _tag_article_tickers(article, positions) == ["META"]


def test_tag_nvidia_by_distinctive_first_token():
    article = {"headline": "Nvidia raises full-year guidance", "description": ""}
    positions = [{"ticker": "NVDA", "name": "NVIDIA Corporation"}]
    assert _tag_article_tickers(article, positions) == ["NVDA"]


def test_tag_by_ticker_symbol():
    article = {"headline": "NVDA hits a record close", "description": ""}
    positions = [{"ticker": "NVDA", "name": "NVIDIA Corporation"}]
    assert _tag_article_tickers(article, positions) == ["NVDA"]


def test_tag_by_ticker_root_when_suffix_present():
    article = {"headline": "ASML ships more EUV tools", "description": ""}
    positions = [{"ticker": "ASML.AS", "name": "ASML Holding NV"}]
    assert _tag_article_tickers(article, positions) == ["ASML.AS"]


# ── split_analysis ────────────────────────────────────────────────────────────

SAMPLE_ANALYSIS = """\
## (1) Portfolio Performance Summary
Portfolio gained 3.2% this fortnight.

## (2) Benchmark Comparison
Outperformed S&P 500 by 1.5%.

## (3) News & Market Context
Fed pause boosted growth stocks.

## (4) Actionable Suggestions
[TRIM] Reduce NVDA — Concentration risk elevated."""

def test_split_analysis_body_has_sections_1_to_3():
    body, _ = split_analysis(SAMPLE_ANALYSIS)
    assert "(1) Portfolio Performance Summary" in body
    assert "(2) Benchmark Comparison" in body
    assert "(3) News & Market Context" in body

def test_split_analysis_actionable_not_in_body():
    body, _ = split_analysis(SAMPLE_ANALYSIS)
    assert "Actionable" not in body

def test_split_analysis_extracts_actionable_text():
    _, actionable = split_analysis(SAMPLE_ANALYSIS)
    assert "[TRIM]" in actionable


# ── parse_actionable ──────────────────────────────────────────────────────────

def test_parse_actionable_parses_title_and_detail():
    items = parse_actionable("[TRIM] Reduce NVDA — Concentration too high.")
    assert len(items) == 1
    assert items[0]["action"] == "TRIM"
    assert items[0]["title"] == "Reduce NVDA"
    assert "Concentration" in items[0]["detail"]

def test_parse_actionable_multiple_actions():
    text = "[TRIM] Trim A — Detail A.\n[EXIT] Exit B — Detail B.\n[RESEARCH] Check C — Detail C."
    items = parse_actionable(text)
    assert [i["action"] for i in items] == ["TRIM", "EXIT", "RESEARCH"]

def test_parse_actionable_caps_at_five():
    lines = "\n".join(f"[TRIM] Item {i} — Detail {i}." for i in range(8))
    assert len(parse_actionable(lines)) == 5

def test_parse_actionable_keeps_hyphenated_title():
    items = parse_actionable("[ADD] Close the core-ETF shortfall — Core ETFs sit at 38%.")
    assert items[0]["title"] == "Close the core-ETF shortfall"
    assert items[0]["detail"] == "Core ETFs sit at 38%."

def test_parse_actionable_splits_on_spaced_hyphen():
    items = parse_actionable("[TRIM] Reduce NVDA - Too big.")
    assert (items[0]["title"], items[0]["detail"]) == ("Reduce NVDA", "Too big.")

def test_parse_actionable_empty():
    assert parse_actionable("") == []

def test_parse_actionable_case_insensitive():
    items = parse_actionable("[trim] Lower weight — Too concentrated.")
    assert items[0]["action"] == "TRIM"


_POS_NVDA = {"ticker": "NVDA", "name": "NVIDIA Corporation", "price_eur": 120.0}
_POS_AMD = {"ticker": "AMD", "name": "Advanced Micro Devices", "price_eur": 90.0}


def test_match_action_ticker_by_symbol():
    item = {"title": "Reduce NVDA", "detail": "Too large."}
    assert match_action_ticker(item, [_POS_NVDA, _POS_AMD]) == "NVDA"


def test_match_action_ticker_by_company_name():
    item = {"title": "Reduce Nvidia", "detail": "Concentration too high."}
    assert match_action_ticker(item, [_POS_NVDA, _POS_AMD]) == "NVDA"


def test_match_action_ticker_name_in_detail_only():
    item = {"title": "Trim the winner", "detail": "Nvidia still 22% of the book."}
    assert match_action_ticker(item, [_POS_NVDA, _POS_AMD]) == "NVDA"


def test_match_action_ticker_ambiguous_names_returns_none():
    item = {"title": "Reduce Nvidia and AMD", "detail": ""}
    assert match_action_ticker(item, [_POS_NVDA, _POS_AMD]) is None


def test_match_action_ticker_ignores_short_name_token():
    sap = {"ticker": "SAP.DE", "name": "SAP SE", "price_eur": 180.0}
    item = {"title": "Review the software names", "detail": ""}
    assert match_action_ticker(item, [sap]) is None


def test_match_action_ticker_needs_the_symbol_in_capitals():
    now = {"ticker": "NOW", "name": "ServiceNow", "price_eur": 800.0}
    grab = {"ticker": "GRAB", "name": "Grab Holdings", "price_eur": 4.0}
    lower = {"title": "Take profits now", "detail": "Do not grab at falling knives."}
    assert match_action_ticker(lower, [now]) is None
    upper = {"title": "Trim NOW", "detail": "Valuation is stretched."}
    assert match_action_ticker(upper, [now, grab]) == "NOW"
    # The company name still matches in any case.
    by_name = {"title": "Exit grab holdings", "detail": ""}
    assert match_action_ticker(by_name, [now, grab]) == "GRAB"


def test_news_ticker_mention_needs_capitals():
    from news import _ticker_mentioned
    assert _ticker_mentioned("Shares of NOW jumped", "NOW")
    assert not _ticker_mentioned("Markets are calm for now", "NOW")
    assert _ticker_mentioned("ASML.AS rallied", "ASML.AS") and _ticker_mentioned("ASML rallied", "ASML.AS")
    assert not _ticker_mentioned("asml rallied", "ASML.AS")


def test_classify_news_does_not_call_an_unmatched_headline_economy():
    from news import _classify_news
    assert _classify_news("Inflation cools as the Fed holds its rate") == "ECONOMY"
    assert _classify_news("Volcano erupts on remote island") == "WORLD"


_FULL_ANALYSIS = (
    "## (1) Portfolio Performance Summary\nUp on the fortnight.\n\n"
    "## (2) Benchmark Comparison\nBehind all three.\n\n"
    "## (3) News & Market Context\n[IMPLICATION] Rates — Matter for growth names.\n\n"
    "## (4) Actionable Suggestions\n[TRIM] Reduce NVDA — Too big.\n"
)


def test_assert_report_sections_accepts_a_full_report():
    from claude_report import assert_report_sections
    body, actionable = split_analysis(_FULL_ANALYSIS)
    assert_report_sections(body, parse_actionable(actionable))


def test_assert_report_sections_rejects_a_missing_or_empty_section():
    from claude_report import assert_report_sections
    without_benchmarks = _FULL_ANALYSIS.replace("## (2) Benchmark Comparison\nBehind all three.\n\n", "")
    body, actionable = split_analysis(without_benchmarks)
    with pytest.raises(RuntimeError, match="2 of its 3 sections"):
        assert_report_sections(body, parse_actionable(actionable))

    empty_section = _FULL_ANALYSIS.replace("Behind all three.", "")
    body, actionable = split_analysis(empty_section)
    with pytest.raises(RuntimeError, match="2 of its 3 sections"):
        assert_report_sections(body, parse_actionable(actionable))


def test_assert_report_sections_rejects_an_actionable_section_without_items():
    from claude_report import assert_report_sections
    prose_only = _FULL_ANALYSIS.replace("[TRIM] Reduce NVDA — Too big.", "Nothing to do this fortnight.")
    body, actionable = split_analysis(prose_only)
    with pytest.raises(RuntimeError, match="no readable"):
        assert_report_sections(body, parse_actionable(actionable))


def test_ytd_starts_at_the_last_close_of_the_prior_year():
    from market import _ytd_pct_from_close
    idx = pd.to_datetime(["2025-12-30", "2025-12-31", "2026-01-02", "2026-11-13"])
    close = pd.Series([90.0, 100.0, 104.0, 130.0], index=idx)
    assert _ytd_pct_from_close(close, 2026) == pytest.approx(30.0)
    # Listed this year: measured from its first close.
    assert _ytd_pct_from_close(close.iloc[2:], 2026) == pytest.approx(25.0)


# ── Recommendation log ────────────────────────────────────────────────────────

_ITEMS = [
    {"action": "TRIM", "title": "Reduce Nvidia, keep core", "detail": "Too big."},
    {"action": "RESEARCH", "title": "Rebalance towards ETFs", "detail": ""},
]


def test_append_recommendations_creates_log_with_header_and_unmatched_rows(tmp_path, monkeypatch):
    monkeypatch.setattr("claude_report._RECOMMENDATIONS_PATH", tmp_path / "recommendations.csv")
    assert append_recommendations(_ITEMS, [_POS_NVDA], issue_num=12) == 2
    rows = load_recommendations()
    assert [(r["ticker"], r["action"], r["report"]) for r in rows] == [
        ("NVDA", "TRIM", "12"), ("", "RESEARCH", "12")]
    assert rows[0]["title"] == "Reduce Nvidia, keep core"  # comma survives CSV quoting
    assert float(rows[0]["price_eur"]) == pytest.approx(_POS_NVDA["price_eur"])


def test_append_recommendations_appends_new_issue_and_skips_rerun(tmp_path, monkeypatch):
    monkeypatch.setattr("claude_report._RECOMMENDATIONS_PATH", tmp_path / "recommendations.csv")
    append_recommendations(_ITEMS, [_POS_NVDA], issue_num=12)
    assert append_recommendations(_ITEMS, [_POS_NVDA], issue_num=12) == 0
    assert append_recommendations(_ITEMS[:1], [_POS_NVDA], issue_num=13) == 1
    assert [r["report"] for r in load_recommendations()] == ["12", "12", "13"]


def test_load_recommendations_empty_without_log(tmp_path, monkeypatch):
    monkeypatch.setattr("claude_report._RECOMMENDATIONS_PATH", tmp_path / "missing.csv")
    assert load_recommendations() == []


# ── _markdown_to_html ─────────────────────────────────────────────────────────

def test_markdown_implications_become_separate_paragraphs():
    out = _markdown_to_html(
        "[IMPLICATION] Nvidia risk — CEO probe.\n[IMPLICATION] Tech selloff — Hits AMZN."
    )
    assert "[IMPLICATION]" not in out
    assert out.count("<p ") == 2
    assert "<strong>Nvidia risk</strong> — CEO probe." in out

def test_markdown_h2_produces_h3():
    result = _markdown_to_html("## Section Heading")
    assert "<h3" in result and "Section Heading" in result

def test_markdown_bullet_produces_li():
    result = _markdown_to_html("- First item")
    assert "<li" in result and "First item" in result

def test_markdown_bold():
    assert "<strong>bold</strong>" in _markdown_to_html("This is **bold** text.")

def test_markdown_link():
    result = _markdown_to_html("[Click here](https://example.com)")
    assert 'href="https://example.com"' in result and "Click here" in result

def test_markdown_escapes_ampersand():
    result = _markdown_to_html("AT&T reports earnings.")
    assert "&amp;" in result and "&T" not in result

def test_markdown_escapes_angle_brackets():
    result = _markdown_to_html("Price > 100 and < 200.")
    assert "&lt;" in result and "&gt;" in result


# ── _emphasize_numbers ────────────────────────────────────────────────────────

def test_emphasize_numbers_wraps_first_only():
    result = _emphasize_numbers("Up 5% then down 3%")
    assert result.count("<em") == 1

def test_emphasize_numbers_no_numbers():
    assert "<em" not in _emphasize_numbers("No numbers here")


# ── _prepare_pie ──────────────────────────────────────────────────────────────

def test_prepare_pie_max_slices_creates_others():
    items = [("A", 40.0), ("B", 30.0), ("C", 20.0), ("D", 10.0)]
    labels, sizes = _prepare_pie(items, max_slices=2)
    assert labels[:2] == ["A", "B"]
    assert "Others" in labels
    assert sizes[-1] == pytest.approx(30.0)

def test_prepare_pie_no_others_when_all_fit():
    labels, _ = _prepare_pie([("A", 50.0), ("B", 50.0)], max_slices=5)
    assert "Others" not in labels

def test_prepare_pie_min_pct_aggregates_small():
    items = [("Big", 80.0), ("Small", 5.0), ("Tiny", 2.0)]
    labels, _ = _prepare_pie(items, min_pct=10.0)
    assert "Big" in labels
    assert "Others" in labels
    assert "Small" not in labels


# ── _trailing / rolling metrics ─────────────────────────────────────────────

def test_trailing_slices_last_n():
    arr = np.arange(10, dtype=float)
    result = _trailing(arr, 3)
    assert list(result) == [7.0, 8.0, 9.0]

def test_trailing_falls_back_to_full_array_when_shorter():
    arr = np.arange(5, dtype=float)
    result = _trailing(arr, 10)
    assert list(result) == list(arr)

def test_trailing_sharpe_positive_returns_gives_positive_sharpe():
    pr = np.full(60, 0.01)
    pr = pr + np.array([0.001 if i % 2 == 0 else -0.001 for i in range(60)])
    sharpe = _trailing_sharpe(pr, 30, risk_free=0.0, tdays=252)
    assert sharpe > 0

def test_trailing_sharpe_window_larger_than_array_uses_full_array():
    pr = np.full(20, 0.01) + np.array([0.001 if i % 2 == 0 else -0.001 for i in range(20)])
    full = _trailing_sharpe(pr, 90, risk_free=0.0, tdays=252)
    direct = _trailing_sharpe(pr, len(pr), risk_free=0.0, tdays=252)
    assert full == pytest.approx(direct)

def test_trailing_beta_equal_series_is_one():
    pr = np.array([0.01, -0.02, 0.015, -0.005, 0.02, -0.01, 0.012])
    beta = _trailing_beta(pr, pr, window=5)
    assert beta == pytest.approx(1.0)

def test_trailing_beta_window_larger_than_array_uses_full_array():
    pr = np.array([0.01, -0.02, 0.015, -0.005, 0.02])
    sr = np.array([0.008, -0.018, 0.012, -0.004, 0.018])
    full = _trailing_beta(pr, sr, window=90)
    direct = _trailing_beta(pr, sr, window=len(pr))
    assert full == pytest.approx(direct)

def test_trailing_beta_zero_variance_benchmark_returns_none():
    pr = np.array([0.01, -0.02, 0.015, -0.005, 0.02])
    sr = np.full(5, 0.0)
    assert _trailing_beta(pr, sr, window=5) is None

def test_trailing_vol_matches_manual_calculation():
    pr = np.array([0.01, -0.02, 0.015, -0.005, 0.02])
    expected = np.std(pr, ddof=1) * np.sqrt(252)
    assert _trailing_vol(pr, window=5, tdays=252) == pytest.approx(expected)

def test_trailing_vol_window_larger_than_array_uses_full_array():
    pr = np.array([0.01, -0.02, 0.015, -0.005, 0.02])
    full = _trailing_vol(pr, window=90, tdays=252)
    direct = _trailing_vol(pr, window=len(pr), tdays=252)
    assert full == pytest.approx(direct)


# ── compute_momentum_scores ─────────────────────────────────────────────────

def _eur(ticker: str, name: str = "Name") -> dict:
    return {"ticker": ticker, "name": name, "currency": "EUR"}


def _closes(vals) -> pd.Series:
    return pd.Series(np.asarray(vals, dtype=float),
                     index=pd.bdate_range(end="2026-11-13", periods=len(vals)))


def test_compute_momentum_scores_happy_path(monkeypatch):
    length = 250
    vals = np.linspace(50, 300, length)
    vals[0] = 100.0
    vals[length - 126] = 105.0
    vals[length - 63] = 150.0
    vals[length - 21] = 180.0
    vals[-1] = 200.0
    monkeypatch.setattr(market, "_hist_cache", {"AAA": _closes(vals)})

    result = compute_momentum_scores([_eur("AAA", "Alpha Co")], {"EUR": 1.0})

    assert len(result) == 1
    d = result[0]
    assert d["r1m"] == pytest.approx(200 / 180 - 1)
    assert d["r3m"] == pytest.approx(200 / 150 - 1)
    assert d["r6m"] == pytest.approx(200 / 105 - 1)
    assert d["r12m"] == pytest.approx(1.0)
    # The score stops a month ago: 180, not today's 200.
    expected_score = 0.35 * (180 / 150 - 1) + 0.35 * (180 / 105 - 1) + 0.30 * (180 / 100 - 1)
    assert d["score"] == pytest.approx(expected_score)


def test_compute_momentum_score_ignores_a_jump_in_the_last_month(monkeypatch):
    flat = np.full(250, 100.0)
    jumped = flat.copy()
    jumped[-10:] = 150.0
    monkeypatch.setattr(market, "_hist_cache", {"FLAT": _closes(flat), "JUMP": _closes(jumped)})

    rows = {d["ticker"]: d for d in compute_momentum_scores([_eur("FLAT"), _eur("JUMP")], {"EUR": 1.0})}

    assert rows["JUMP"]["r1m"] == pytest.approx(0.5)
    assert rows["JUMP"]["score"] == pytest.approx(rows["FLAT"]["score"]) == pytest.approx(0.0)


def test_compute_momentum_scores_skips_missing_from_cache(monkeypatch):
    monkeypatch.setattr(market, "_hist_cache", {})
    assert compute_momentum_scores([_eur("ZZZ")], {"EUR": 1.0}) == []


def test_compute_momentum_scores_skips_short_history(monkeypatch):
    monkeypatch.setattr(market, "_hist_cache", {"AAA": _closes(np.linspace(100, 110, 50))})
    assert compute_momentum_scores([_eur("AAA")], {"EUR": 1.0}) == []


def test_compute_momentum_scores_short_history_has_no_long_windows_and_no_rank(monkeypatch):
    cache = {"NEW": _closes(np.linspace(100, 150, 90)), "OLD": _closes(np.linspace(100, 150, 250))}
    monkeypatch.setattr(market, "_hist_cache", cache)

    result = compute_momentum_scores([_eur("NEW"), _eur("OLD")], {"EUR": 1.0})

    assert [d["ticker"] for d in result] == ["OLD", "NEW"]
    new = result[1]
    assert new["r3m"] is not None and new["r6m"] is None and new["r12m"] is None
    assert new["score"] is None and new["quartile"] is None
    assert result[0]["quartile"] == 1


def test_compute_momentum_scores_measure_a_dollar_holding_in_euro(monkeypatch):
    idx = pd.bdate_range(end="2026-11-13", periods=250)
    flat_usd = pd.Series(100.0, index=idx)
    eur_per_usd = pd.Series(np.linspace(1.0, 0.8, 250), index=idx)  # the dollar lost 20%
    monkeypatch.setattr(market, "_hist_cache", {"USD1": flat_usd})
    monkeypatch.setattr(market, "_fx_hist_cache", {"USD": eur_per_usd})

    d = compute_momentum_scores([{"ticker": "USD1", "name": "Dollar Co", "currency": "USD"}],
                                {"USD": 0.8})[0]

    assert d["r12m"] == pytest.approx(-0.2)


def test_compute_momentum_scores_quartiles_span_1_to_4_and_sort_descending(monkeypatch):
    def make_series(growth: float, length: int = 250) -> pd.Series:
        vals = np.full(length, 100.0)
        vals[length - 126:] = 100.0 * (1 + growth)
        return _closes(vals)

    growths = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    cache = {f"T{i}": make_series(g) for i, g in enumerate(growths)}
    positions = [_eur(f"T{i}", f"Ticker {i}") for i in range(8)]
    monkeypatch.setattr(market, "_hist_cache", cache)

    result = compute_momentum_scores(positions, {"EUR": 1.0})

    assert [d["ticker"] for d in result] == [f"T{i}" for i in reversed(range(8))]
    expected_quartiles = {f"T{i}": i // 2 + 1 for i in range(8)}
    for d in result:
        assert d["quartile"] == expected_quartiles[d["ticker"]]


def test_prompt_momentum_block_ranks_only_scored_names():
    from claude_report import _build_user_context
    ranked = dict(ticker="OLD", name="Old Co", score=0.1, quartile=1,
                  r1m=0.01, r3m=0.02, r6m=0.03, r12m=0.04)
    unranked = dict(ticker="NEW", name="New Co", score=None, quartile=None,
                    r1m=0.01, r3m=0.02, r6m=None, r12m=None)
    summary = dict(total_value_eur=1000.0, total_pl_eur=0.0, total_pl_pct=0.0, weekly_pct=0.0,
                   fortnight_pct=0.0, monthly_pct=0.0, ytd_pct=0.0)
    text = _build_user_context(
        positions=[], summary=summary, benchmarks=[], port_news=[], gen_news=[],
        metrics={}, momentum=[ranked, unranked],
    )
    assert "Old Co (OLD): Q1 | 1M +1.0% 3M +2.0% 6M +3.0% 12M +4.0%" in text
    assert "New Co" not in text


# ── compute_lookthrough_exposure ────────────────────────────────────────────

def test_lookthrough_amplified_when_etfs_add_20pct_or_more_to_direct_position():
    positions = [
        {"ticker": "ETF", "name": "Some ETF", "value_eur": 1000.0,
         "holdings_weights": {"NVDA": 0.20}},
        {"ticker": "NVDA", "name": "Nvidia", "value_eur": 100.0,
         "holdings_weights": {}},
    ]
    result = compute_lookthrough_exposure(positions)

    nvda = next(d for d in result if d["ticker"] == "NVDA")
    assert nvda["kind"] == "amplified"
    assert nvda["direct_eur"] == pytest.approx(100.0)
    assert nvda["effective_eur"] == pytest.approx(300.0)
    assert nvda["hidden_eur"] == pytest.approx(200.0)
    # The ETF itself has zero hidden exposure (no look-through into itself)
    assert all(d["ticker"] != "ETF" for d in result)

def test_lookthrough_excludes_directly_held_position_amplified_under_20pct():
    positions = [
        {"ticker": "ETF", "name": "Some ETF", "value_eur": 1000.0,
         "holdings_weights": {"NVDA": 0.05}},  # adds 50 on top of 1000 direct = 5%
        {"ticker": "NVDA", "name": "Nvidia", "value_eur": 1000.0,
         "holdings_weights": {}},
    ]
    result = compute_lookthrough_exposure(positions)
    assert all(d["ticker"] != "NVDA" for d in result)

def test_lookthrough_hidden_kind_for_ticker_not_held_directly():
    positions = [
        {"ticker": "ETF", "name": "Some ETF", "value_eur": 1000.0,
         "holdings_weights": {"MSFT": 0.05}},
    ]
    result = compute_lookthrough_exposure(positions)

    msft = next(d for d in result if d["ticker"] == "MSFT")
    assert msft["kind"] == "hidden"
    assert msft["direct_eur"] == pytest.approx(0.0)
    assert msft["effective_eur"] == pytest.approx(50.0)
    assert msft["hidden_eur"] == pytest.approx(50.0)

def test_lookthrough_excludes_hidden_exposure_below_threshold():
    positions = [
        {"ticker": "ETF", "name": "Some ETF", "value_eur": 10_000.0,
         "holdings_weights": {"TINY": 0.002}},  # 0.2% of total, under the 0.3% floor
    ]
    result = compute_lookthrough_exposure(positions)
    assert all(d["ticker"] != "TINY" for d in result)

def test_lookthrough_empty_for_zero_total_value():
    positions = [{"ticker": "AAA", "name": "Alpha", "value_eur": 0.0, "holdings_weights": {}}]
    assert compute_lookthrough_exposure(positions) == []

def test_lookthrough_sorted_descending_by_hidden_eur():
    positions = [
        {"ticker": "ETF1", "name": "ETF One", "value_eur": 1000.0,
         "holdings_weights": {"BIG": 0.10, "SMALL": 0.02}},
    ]
    result = compute_lookthrough_exposure(positions)
    assert [d["ticker"] for d in result] == ["BIG", "SMALL"]


# ── to_eur_rate / FX coverage ────────────────────────────────────────────────

def test_fx_pairs_include_nordic_and_cad():
    for code in ("DKK", "SEK", "NOK", "CAD", "AUD"):
        assert code in _FX_PAIRS
        assert code in _FX_FALLBACKS

def test_to_eur_rate_known_currency_no_fallback():
    rates = {"EUR": 1.0, "USD": 0.9, "DKK": 0.13}
    rate, used_fallback = to_eur_rate("DKK", rates)
    assert rate == pytest.approx(0.13)
    assert used_fallback is False

def test_to_eur_rate_unknown_currency_uses_usd_fallback():
    rates = {"EUR": 1.0, "USD": 0.9}
    rate, used_fallback = to_eur_rate("XYZ", rates)
    assert rate == pytest.approx(0.9)
    assert used_fallback is True

def test_to_eur_rate_gbx_alias():
    rates = {"EUR": 1.0, "USD": 0.9, "GBp": 0.0117, "GBX": 0.0117}
    rate, used_fallback = to_eur_rate("GBX", rates)
    assert rate == pytest.approx(0.0117)
    assert used_fallback is False


def _minimal_email(**kwargs) -> str:
    defaults = dict(
        positions=[],
        summary=dict(
            total_value_eur=10_000.0,
            fortnight_pct=1.0,
            monthly_pct=2.0,
            weekly_pct=0.5,
            ytd_pct=8.0,
            portfolio_yield_pct=1.2,
        ),
        benchmarks=[],
        port_news=[],
        gen_news=[],
        analysis_body="## (1) Summary\nSteady.",
        actionable_items=[],
        headline="Up 1% this fortnight",
        chart_cids={},
        metrics={},
        issue_num=1,
    )
    defaults.update(kwargs)
    return build_html_email(**defaults)

def test_unknown_fx_appears_in_footer_notes():
    html_out = _minimal_email(
        unknown_fx=[{"ticker": "NOVOB.CO", "name": "Novo", "currency": "DKK"}],
    )
    assert "Unknown FX converted via USD fallback: NOVOB.CO (DKK)." in html_out

def test_skipped_tickers_appear_in_footer_notes():
    html_out = _minimal_email(
        skipped=[{"ticker": "NOPE", "name": "Nope Inc", "reason": "404"}],
    )
    assert "Omitted (no price data): NOPE." in html_out

def test_actionable_title_and_detail_are_html_escaped():
    html_out = _minimal_email(
        actionable_items=[{
            "action": "TRIM",
            "title": "<script>alert(1)</script>",
            "detail": "Foo & Bar",
        }],
    )
    assert "<script>" not in html_out
    assert "&lt;script&gt;" in html_out
    assert "Foo &amp; Bar" in html_out


def test_masthead_keeps_price_ytd_and_omits_vs_january_when_missing():
    html_out = _minimal_email()
    assert ">YTD<" in html_out or ">YTD</div>" in html_out
    assert "+8.00%" in html_out
    assert "Vs January" not in html_out
    assert "Includes cash in/out" not in html_out


def test_masthead_shows_vs_january_beside_price_ytd():
    html_out = _minimal_email(
        summary=dict(
            total_value_eur=10_000.0,
            fortnight_pct=1.0,
            monthly_pct=2.0,
            weekly_pct=0.5,
            ytd_pct=8.0,
            value_vs_jan_pct=20.0,
            portfolio_yield_pct=1.2,
        ),
    )
    assert "+8.00%" in html_out
    assert "+20.00%" in html_out
    assert "Vs January" in html_out
    assert "Includes cash in/out" in html_out


def test_masthead_stats_show_lifetime_total_in_euros_only():
    lifetime = dict(since=real_date(2022, 8, 16), invested=8_000.0, gain=2_000.0, pct=25.0, income=0.0)
    html_out = _minimal_email(
        summary=dict(
            total_value_eur=10_800.0,
            fortnight_pct=1.0,
            monthly_pct=8.0,
            weekly_pct=0.5,
            ytd_pct=8.0,
            portfolio_yield_pct=1.2,
            lifetime=lifetime,
        ),
    )
    stats_row = html_out[html_out.index(">Weekly<"):]
    assert ">Monthly<" in stats_row and ">Fortnight<" not in stats_row
    assert "+€800" not in stats_row  # window returns show no euro amount
    assert ">Total<" in stats_row and "+25.00%" in stats_row and "+€2,000" in stats_row
    assert "width:25%" in stats_row


def test_value_vs_jan_line_empty_when_missing():
    assert _value_vs_jan_line({"ytd_pct": 8.0}) == ""


def test_value_vs_jan_line_warns_not_twr():
    line = _value_vs_jan_line({"value_vs_jan_pct": 20.0})
    assert "+20.00%" in line
    assert "not a time-weighted return" in line


def test_get_history_ytd_uses_first_january_row(tmp_path, monkeypatch):
    class FakeDate(real_date):
        @classmethod
        def today(cls):
            return cls(2026, 8, 27)

    hist = tmp_path / "history.csv"
    hist.write_text(
        "date,issue,total_value_eur,sp500_close\n"
        "2026-01-04,1,100000,5000\n"
        "2026-01-11,1,101000,5010\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(history, "_HISTORY_PATH", hist)
    monkeypatch.setattr(market, "date", FakeDate)
    assert get_history_ytd(120_000.0) == pytest.approx(20.0)


def test_get_history_ytd_none_without_january(tmp_path, monkeypatch):
    class FakeDate(real_date):
        @classmethod
        def today(cls):
            return cls(2026, 8, 27)

    hist = tmp_path / "history.csv"
    hist.write_text(
        "date,issue,total_value_eur,sp500_close\n"
        "2026-02-07,3,110000,5100\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(history, "_HISTORY_PATH", hist)
    monkeypatch.setattr(market, "date", FakeDate)
    assert get_history_ytd(120_000.0) is None


# ── EUR conversion for beta / alpha ───────────────────────────────────────────

def test_to_eur_close_leaves_eur_unchanged():
    idx = pd.bdate_range("2025-01-02", periods=3)
    native = pd.Series([10.0, 11.0, 12.0], index=idx)
    out = _to_eur_close(native, "EUR", {"EUR": 1.0})
    assert list(out) == [10.0, 11.0, 12.0]


def test_to_eur_close_usd_uses_daily_fx(monkeypatch):
    idx = pd.bdate_range("2025-01-02", periods=3)
    close = pd.Series([100.0, 100.0, 100.0], index=idx)
    fx = pd.Series([0.8, 0.9, 1.0], index=idx)
    monkeypatch.setattr(market, "_fx_hist_cache", {"USD": fx})
    out = _to_eur_close(close, "USD", {"USD": 0.85})
    assert list(out) == pytest.approx([80.0, 90.0, 100.0])


def test_to_eur_close_gbx_converts_pence_then_gbp_fx(monkeypatch):
    idx = pd.bdate_range("2025-01-02", periods=2)
    close = pd.Series([1000.0, 1100.0], index=idx)
    fx = pd.Series([1.2, 1.2], index=idx)
    monkeypatch.setattr(market, "_fx_hist_cache", {"GBP": fx})
    out = _to_eur_close(close, "GBX", {"GBp": 0.012})
    assert list(out) == pytest.approx([12.0, 13.2])


def test_naive_dates_keeps_each_exchanges_local_trading_day():
    # Yahoo stamps daily bars at local midnight; converting to UTC first moved
    # every Xetra/Hong Kong close to the previous day.
    xetra = pd.Series([1.0], index=pd.DatetimeIndex(["2026-11-30"]).tz_localize("Europe/Berlin"))
    hong_kong = pd.Series([1.0], index=pd.DatetimeIndex(["2026-11-30"]).tz_localize("Asia/Hong_Kong"))
    new_york = pd.Series([1.0], index=pd.DatetimeIndex(["2026-11-30"]).tz_localize("America/New_York"))
    for series in (xetra, hong_kong, new_york):
        assert market._naive_dates(series).index[0] == pd.Timestamp("2026-11-30")


class _FakeTicker:
    ticker = "SXR8.DE"
    fast_info = {"last_price": 728.72}


def _xetra_bars(last_close):
    idx = pd.DatetimeIndex(["2026-11-27", "2026-11-30"]).tz_localize("Europe/Berlin")
    return pd.DataFrame({"Close": [719.18, last_close], "Volume": [26974, 25473]}, index=idx)


def test_unfinalized_close_gets_the_last_price_after_the_session():
    # 1 Dec 00:48 Berlin: Monday's Xetra bar traded but Yahoo has no close yet.
    now = pd.Timestamp("2026-12-01 00:48", tz="Europe/Berlin")
    out = market._fill_unfinalized_close(_FakeTicker(), _xetra_bars(float("nan")), now=now)
    assert list(out["Close"]) == [719.18, 728.72]


def test_unfinalized_close_stays_empty_while_the_session_runs():
    now = pd.Timestamp("2026-11-30 11:00", tz="Europe/Berlin")
    out = market._fill_unfinalized_close(_FakeTicker(), _xetra_bars(float("nan")), now=now)
    assert out["Close"].isna().iloc[-1]


def test_unfinalized_close_leaves_a_final_close_and_an_untraded_bar_alone():
    now = pd.Timestamp("2026-12-01 00:48", tz="Europe/Berlin")
    final = market._fill_unfinalized_close(_FakeTicker(), _xetra_bars(721.0), now=now)
    assert final["Close"].iloc[-1] == 721.0
    untraded = _xetra_bars(float("nan")).assign(Volume=[26974, 0])
    assert market._fill_unfinalized_close(_FakeTicker(), untraded, now=now)["Close"].isna().iloc[-1]


SP500_ETF = market.BENCHMARK_ETFS["sp500"][0]
WORLD_ETF = market.BENCHMARK_ETFS["world"][0]


def _random_walk(idx, seed: int, sigma: float = 0.01) -> pd.Series:
    rets = np.random.default_rng(seed).normal(0.0, sigma, len(idx))
    return pd.Series(100.0 * np.cumprod(1.0 + rets), index=idx)


def test_beta_near_zero_when_usd_holding_is_flat_in_eur(monkeypatch):
    n = 80
    idx = pd.bdate_range("2025-01-02", periods=n)
    fx = pd.Series(np.linspace(0.8, 1.2, n), index=idx)
    usd_stock = 100.0 / fx
    bench = _random_walk(idx, seed=3)
    monkeypatch.setattr(market, "_fx_hist_cache", {"USD": fx})
    monkeypatch.setattr(market, "_hist_cache", {"AAA": usd_stock, SP500_ETF: bench, WORLD_ETF: bench})
    positions = [{
        "ticker": "AAA", "name": "Alpha", "value_eur": 1000.0,
        "pl_pct": 1.0, "currency": "USD",
    }]
    result = compute_advanced_metrics(positions, {"USD": 1.0, "EUR": 1.0})
    assert result["beta"] == pytest.approx(0.0, abs=0.05)


def test_beta_is_none_not_one_when_the_benchmark_never_moves(monkeypatch):
    idx = pd.bdate_range("2025-01-02", periods=80)
    flat = pd.Series(100.0, index=idx)
    monkeypatch.setattr(market, "_hist_cache", {"AAA": _random_walk(idx, seed=5), SP500_ETF: flat, WORLD_ETF: flat})
    positions = [{"ticker": "AAA", "name": "Alpha", "value_eur": 1000.0, "pl_pct": 1.0, "currency": "EUR"}]
    result = compute_advanced_metrics(positions, {"EUR": 1.0})
    assert result["beta"] is None and result["alpha"] is None
    assert result["sharpe"] is not None


def test_beta_uses_weekly_returns_so_one_day_lag_does_not_hide_comovement(monkeypatch):
    # A Xetra listing of a US index moves a day after New York closes.
    # On daily returns that lag drives beta to ~0; on weekly returns it
    # mostly cancels out and beta stays close to 1.
    n = 260
    idx = pd.bdate_range("2025-01-03", periods=n)
    rng = np.random.default_rng(7)
    spx_ret = pd.Series(rng.normal(0.0, 0.01, n), index=idx)
    spx = 100.0 * (1.0 + spx_ret).cumprod()
    lagged = 100.0 * (1.0 + spx_ret.shift(1).fillna(0.0)).cumprod()
    monkeypatch.setattr(market, "_hist_cache", {"LAG": lagged, SP500_ETF: spx, WORLD_ETF: spx})
    positions = [{
        "ticker": "LAG", "name": "Lagged", "value_eur": 1000.0,
        "pl_pct": 1.0, "currency": "EUR",
    }]
    result = compute_advanced_metrics(positions, {"USD": 1.0, "EUR": 1.0})
    assert result["beta"] > 0.6
    assert result["correlation"] > 0.6
    assert result["beta_13w"] is not None and result["beta_26w"] is not None


def test_metrics_name_the_window_they_cover(monkeypatch):
    idx = pd.bdate_range("2025-01-02", periods=80)
    walk = _random_walk(idx, seed=21)
    monkeypatch.setattr(market, "_hist_cache", {"AAA": walk, SP500_ETF: walk, WORLD_ETF: walk})
    positions = [{"ticker": "AAA", "name": "Alpha", "value_eur": 1000.0, "pl_pct": 1.0, "currency": "EUR"}]
    result = compute_advanced_metrics(positions, {"EUR": 1.0})
    # The first close only starts the first return.
    assert result["window_start"] == idx[1].date().isoformat()
    assert result["window_end"] == idx[-1].date().isoformat()


def test_prompt_metrics_heading_names_the_window():
    from claude_report import _build_user_context
    summary = dict(total_value_eur=1000.0, total_pl_eur=0.0, total_pl_pct=0.0, weekly_pct=0.0,
                   fortnight_pct=0.0, monthly_pct=0.0, ytd_pct=0.0)
    metrics = dict(sharpe=0.5, window_start="2025-12-22", window_end="2026-12-18")
    text = _build_user_context(positions=[], summary=summary, benchmarks=[], port_news=[],
                               gen_news=[], metrics=metrics)
    assert "over the last year: 2025-12-22 to 2026-12-18, one year of daily data)" in text


def test_system_prompt_forbids_a_longer_history_claim():
    import claude_report
    assert "never describe them as based on a longer or different period" in claude_report._PROMPT_FORMATTING


def test_email_metrics_equal_the_dashboard_engine(monkeypatch):
    # Same prices in, same figures out: the email must not drift from analytics.risk_stats.
    import analytics as an

    idx = pd.bdate_range("2025-01-02", periods=200)
    a, b = _random_walk(idx, seed=11, sigma=0.02), _random_walk(idx, seed=12, sigma=0.015)
    sp, world = _random_walk(idx, seed=13), _random_walk(idx, seed=14)
    monkeypatch.setattr(market, "_hist_cache", {"AAA": a, "BBB": b, SP500_ETF: sp, WORLD_ETF: world})
    shares = {"AAA": 3.0, "BBB": 5.0}
    positions = [
        {"ticker": t, "name": t, "value_eur": shares[t] * float(px.iloc[-1]), "pl_pct": 1.0, "currency": "EUR"}
        for t, px in (("AAA", a), ("BBB", b))
    ]
    result = compute_advanced_metrics(positions, {"EUR": 1.0})

    port_ret, _ = an.buy_hold_returns(pd.DataFrame({"AAA": a, "BBB": b}), pd.Series(shares))
    expected = an.risk_stats(port_ret, sp.pct_change().dropna(), world.pct_change().dropna(), FALLBACK_RISK_FREE)
    for email_key, engine_key in [
        ("sharpe", "sharpe"), ("sortino", "sortino"), ("beta", "beta"), ("alpha", "alpha"),
        ("volatility", "volatility"), ("max_drawdown", "max_dd"), ("calmar", "calmar"),
        ("var_95", "var_95"), ("cvar_95", "cvar_95"), ("correlation", "correlation"),
    ]:
        assert result[email_key] == pytest.approx(expected[engine_key]), email_key


def test_metrics_eur_benchmark_note_in_footer():
    html_out = _minimal_email(metrics={"sharpe": 1.0, "beta": 1.0, "alpha": 0.0})
    assert "S&amp;P 500 ETF in euro terms" in html_out
    assert "euro returns" in html_out
    assert "Above cost" in html_out


def test_fetch_benchmarks_requests_eur_returns(monkeypatch):
    calls = []

    def fake_price_changes(symbol, fx_rates=None, convert_to_eur=False, as_of=None):
        calls.append((symbol, fx_rates, convert_to_eur))
        return market.PriceData(price=0.0, weekly_pct=1.0, fortnight_pct=2.0,
                                monthly_pct=3.0, ytd_pct=4.0, currency="USD")

    monkeypatch.setattr(market, "get_price_changes", fake_price_changes)
    fx = {"EUR": 1.0, "USD": 0.9}
    result = market.fetch_benchmarks(fx)
    assert len(result) == len(market.BENCHMARKS)
    assert all(rates is fx and to_eur for _, rates, to_eur in calls)


def test_fetch_benchmarks_passes_own_currency_ytd(monkeypatch):
    def fake_price_changes(symbol, fx_rates=None, convert_to_eur=False, as_of=None):
        return market.PriceData(price=0.0, weekly_pct=1.0, fortnight_pct=2.0, monthly_pct=3.0,
                                ytd_pct=18.0, currency="USD", ytd_local_pct=7.9)

    monkeypatch.setattr(market, "get_price_changes", fake_price_changes)
    result = market.fetch_benchmarks({"EUR": 1.0, "USD": 0.9})
    assert all(b["ytd_local_pct"] == 7.9 and b["currency"] == "USD" for b in result)


def test_get_price_changes_ytd_local_ignores_fx(monkeypatch):
    year = real_date.today().year
    idx = pd.DatetimeIndex([pd.Timestamp(year - 1, 12, 31), pd.Timestamp(year, 1, 2)])
    hist = pd.DataFrame({"Close": [100.0, 110.0]}, index=idx)
    fake = SimpleNamespace(history=lambda period: hist, info={},
                           fast_info=SimpleNamespace(currency="USD"))
    monkeypatch.setattr(market.yf, "Ticker", lambda symbol: fake)
    monkeypatch.setattr(market, "_fill_unfinalized_close", lambda ticker, h: h)
    # The euro falls from 1 USD to 0.5 USD: euro return doubles on top of the price move.
    monkeypatch.setattr(market, "_fx_hist_cache", {"USD": pd.Series([1.0, 2.0], index=idx)})
    quote = market.get_price_changes("SPY", fx_rates={"USD": 1.0}, convert_to_eur=True)
    assert quote.ytd_local_pct == pytest.approx(10.0)
    assert quote.ytd_pct == pytest.approx(120.0)


def test_prompt_benchmarks_show_own_currency_ytd():
    from claude_report import _build_user_context
    summary = dict(total_value_eur=1000.0, total_pl_eur=0.0, total_pl_pct=0.0, weekly_pct=0.0,
                   fortnight_pct=0.0, monthly_pct=0.0, ytd_pct=0.0)
    bench = dict(name="S&P 500", weekly_pct=0.0, fortnight_pct=0.0, monthly_pct=0.0,
                 ytd_pct=18.07, ytd_local_pct=7.85, currency="USD")
    text = _build_user_context(positions=[], summary=summary, benchmarks=[bench],
                               port_news=[], gen_news=[], metrics={})
    assert "YTD +18.07% (YTD in USD +7.85%, no FX effect)" in text


def test_prompt_benchmark_line_without_own_currency_ytd_stays_plain():
    from claude_report import _local_ytd_note
    assert _local_ytd_note(dict(name="S&P 500", ytd_pct=1.0)) == ""


def test_system_prompt_asks_for_euro_and_dollar_benchmark_note():
    import claude_report
    text = " ".join(v for k, v in vars(claude_report).items()
                    if k.startswith("_PROMPT") and isinstance(v, str))
    assert "in euro with dividends included" in text
    assert "US dollars" in text


def test_window_pct_follows_daily_fx_when_usd_price_is_flat(monkeypatch):
    idx = pd.bdate_range("2025-01-02", periods=8)
    usd = pd.Series(100.0, index=idx)
    fx = pd.Series([0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 1.0], index=idx)
    monkeypatch.setattr(market, "_fx_hist_cache", {"USD": fx})
    eur = _to_eur_close(usd, "USD", {"USD": 0.9})
    weekly = _window_pct(eur, 6)
    assert weekly == pytest.approx(25.0)


def _fx_bars(dates, opens, closes):
    return pd.DataFrame({"Open": opens, "Close": closes}, index=pd.DatetimeIndex(dates))


def test_fx_rate_at_close_is_the_next_bars_open():
    # Thu, Fri, Mon: Friday's close is the Monday bar's open, not Friday's own bar.
    bars = _fx_bars(["2026-12-17", "2026-12-18", "2026-12-21"],
                    [1.0678, 1.0733, 1.0669], [1.0672, 1.0731, 1.0675])
    rates = market._rates_at_close(bars)
    assert list(rates.index) == list(bars.index)
    assert rates.tolist() == pytest.approx([1.0733, 1.0669, 1.0675])


def test_fx_rate_at_close_skips_a_zero_open():
    bars = _fx_bars(["2026-12-17", "2026-12-18"], [1.07, 0.0], [1.06, 1.08])
    # No usable next open: the day keeps its own bar.
    assert market._rates_at_close(bars).tolist() == pytest.approx([1.06, 1.08])


def test_fx_series_converts_eurusd_at_the_close(monkeypatch):
    idx = pd.DatetimeIndex(["2026-12-17", "2026-12-18", "2026-12-21"]).tz_localize("Europe/London")
    bars = pd.DataFrame({"Open": [1.0, 1.25, 0.8], "Close": [1.0, 1.25, 0.5]}, index=idx)
    monkeypatch.setattr(market.yf, "Ticker", lambda sym: SimpleNamespace(history=lambda period: bars))
    monkeypatch.setattr(market, "_fx_hist_cache", {})
    rates = market._fx_series("USD")
    # EUR per USD = 1 / EURUSD, each day at the next bar's open.
    assert rates.tolist() == pytest.approx([0.8, 1.25, 2.0])
    assert rates.index[0] == pd.Timestamp("2026-12-17")


_ECB_CSV = (
    "KEY,FREQ,REF_AREA,CURRENCY,PROVIDER_FM,INSTRUMENT_FM,PROVIDER_FM_ID,DATA_TYPE_FM,TIME_PERIOD,OBS_VALUE\n"
    "FM.D.U2.EUR.4F.KR.DFR.LEV,D,U2,EUR,4F,KR,DFR,LEV,2026-06-10,2.0\n"
    "FM.D.U2.EUR.4F.KR.DFR.LEV,D,U2,EUR,4F,KR,DFR,LEV,2026-06-11,2.5\n"
)


def test_parse_ecb_rates_gives_daily_fractions():
    rates = parse_ecb_rates(_ECB_CSV)
    assert list(rates.index) == [pd.Timestamp("2026-06-10"), pd.Timestamp("2026-06-11")]
    assert rates.tolist() == pytest.approx([0.02, 0.025])


def test_parse_ecb_rates_rejects_an_empty_answer():
    with pytest.raises(ValueError):
        parse_ecb_rates("KEY,TIME_PERIOD,OBS_VALUE\n")


def test_risk_free_rates_prefers_the_override(monkeypatch):
    monkeypatch.setenv("RISK_FREE_RATE", "0.04")
    monkeypatch.setattr(metrics, "fetch_ecb_deposit_rates", lambda start: pytest.fail("no fetch with an override"))
    assert risk_free_rates(real_date(2026, 1, 1)) == (pytest.approx(0.04), "RISK_FREE_RATE")


def test_risk_free_rates_uses_the_ecb_series(monkeypatch):
    ecb = parse_ecb_rates(_ECB_CSV)
    monkeypatch.setattr(metrics, "fetch_ecb_deposit_rates", lambda start: ecb)
    rates, source = risk_free_rates(real_date(2026, 1, 1))
    assert source == "ECB deposit rate" and rates is ecb


def test_risk_free_rates_falls_back_when_the_ecb_is_down():
    assert risk_free_rates(real_date(2026, 1, 1)) == (pytest.approx(FALLBACK_RISK_FREE), "fallback")


def test_invalid_override_is_ignored_for_the_ecb(monkeypatch):
    monkeypatch.setenv("RISK_FREE_RATE", "nope")
    ecb = parse_ecb_rates(_ECB_CSV)
    monkeypatch.setattr(metrics, "fetch_ecb_deposit_rates", lambda start: ecb)
    assert risk_free_rates(real_date(2026, 1, 1))[1] == "ECB deposit rate"


def test_metrics_report_the_ecb_rate_averaged_over_their_window(monkeypatch):
    idx = pd.bdate_range("2025-01-02", periods=80)
    walk = _random_walk(idx, seed=31)
    monkeypatch.setattr(market, "_hist_cache", {"AAA": walk, SP500_ETF: walk, WORLD_ETF: walk})
    # 2 % for the first half of the window, 3 % after: the average lands between.
    days = pd.date_range(idx[0] - pd.Timedelta(days=10), idx[-1])
    ecb = pd.Series(np.where(days < idx[40], 0.02, 0.03), index=days)
    monkeypatch.setattr(metrics, "fetch_ecb_deposit_rates", lambda start: ecb)
    positions = [{"ticker": "AAA", "name": "Alpha", "value_eur": 1000.0, "pl_pct": 1.0, "currency": "EUR"}]
    result = compute_advanced_metrics(positions, {"EUR": 1.0})
    assert result["risk_free_source"] == "ECB deposit rate"
    assert 0.02 < result["risk_free"] < 0.03
    assert result["risk_free"] == pytest.approx(an_window_rate(ecb, idx[1:]))


def test_prompt_names_the_risk_free_rate():
    from claude_report import _risk_free_line
    line = _risk_free_line({"risk_free": 0.0245, "risk_free_source": "ECB deposit rate"})
    assert line == "Risk-free rate for Sharpe/Sortino/Alpha: ECB deposit rate, 2.45% average over the window\n"
    assert "ECB unavailable" in _risk_free_line({"risk_free": 0.025, "risk_free_source": "fallback"})
    assert _risk_free_line({}) == ""


def test_data_notes_warn_when_the_ecb_rate_was_unavailable():
    from email_html import _risk_free_note
    assert "could not be fetched" in _risk_free_note({"risk_free": 0.025, "risk_free_source": "fallback"})
    assert "ECB deposit rate as the risk-free rate (2.45%" in _risk_free_note(
        {"risk_free": 0.0245, "risk_free_source": "ECB deposit rate"})


# ── _extract_text_from_response ───────────────────────────────────────────────

def test_extract_text_from_response_uses_text_attribute():
    response = SimpleNamespace(content=[SimpleNamespace(text="hello world")])
    assert _extract_text_from_response(response) == "hello world"


def test_extract_text_from_response_empty_content_returns_empty_string():
    response = SimpleNamespace(content=[])
    assert _extract_text_from_response(response) == ""


# ── _eur_signed ────────────────────────────────────────────────────────────────

def test_eur_signed_negative_sign_before_symbol():
    assert _eur_signed(-254.0) == "-€254"


def test_eur_signed_positive_sign_before_symbol():
    assert _eur_signed(254.0) == "+€254"


def test_eur_signed_zero_is_positive():
    assert _eur_signed(0.0) == "+€0"


# ── _assert_analysis_complete ───────────────────────────────────────────────────

def test_assert_analysis_complete_accepts_sentence_ending_in_period():
    _assert_analysis_complete("This is a complete sentence.")


def test_assert_analysis_complete_accepts_action_prefixed_last_line():
    _assert_analysis_complete("Some prose.\n[ACTION] Reduce NVDA — Too concentrated.")


def test_assert_analysis_complete_raises_on_truncated_last_line():
    with pytest.raises(RuntimeError, match="truncated"):
        _assert_analysis_complete("This sentence just cuts off mid")


def test_assert_analysis_complete_raises_on_empty_text():
    with pytest.raises(RuntimeError, match="empty"):
        _assert_analysis_complete("   ")


# ── Deposit-free portfolio index ──────────────────────────────────────────────

def _write_history(path, rows):
    cols = list(history._HISTORY_COLS)
    lines = [",".join(cols)]
    for r in rows:
        lines.append(",".join(str(r.get(c, "")) for c in cols))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_next_portfolio_index_starts_at_100_without_history(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "_HISTORY_PATH", tmp_path / "history.csv")
    assert history.next_portfolio_index([], {"EUR": 1.0}) == 100.0


def test_next_portfolio_index_chains_price_return_not_deposits(tmp_path, monkeypatch):
    hist = tmp_path / "history.csv"
    _write_history(hist, [
        {"date": "2026-10-10", "total_value_eur": 1000, "source": "scheduled", "port_index": 100},
        {"date": "2026-10-12", "total_value_eur": 9000, "source": "manual", "port_index": 500},
    ])
    monkeypatch.setattr(history, "_HISTORY_PATH", hist)
    idx = pd.to_datetime(["2026-10-09", "2026-10-16"])
    monkeypatch.setattr(market, "_hist_cache", {"AAA": pd.Series([10.0, 11.0], index=idx)})
    positions = [{"ticker": "AAA", "shares": 50.0, "currency": "EUR"}]
    # The manual row is ignored; price +10% → index 110 no matter how many shares are held.
    result = history.next_portfolio_index(positions, {"EUR": 1.0}, today=real_date(2026, 10, 17))
    assert result == pytest.approx(110.0)


def test_next_portfolio_index_same_day_returns_last_value(tmp_path, monkeypatch):
    hist = tmp_path / "history.csv"
    _write_history(hist, [{"date": "2026-10-17", "source": "scheduled", "port_index": 104.5}])
    monkeypatch.setattr(history, "_HISTORY_PATH", hist)
    result = history.next_portfolio_index([], {"EUR": 1.0}, today=real_date(2026, 10, 17))
    assert result == 104.5


def _jump_setup(tmp_path, monkeypatch, bad_close):
    hist = tmp_path / "history.csv"
    _write_history(hist, [{"date": "2026-11-20", "source": "scheduled", "port_index": 100}])
    monkeypatch.setattr(history, "_HISTORY_PATH", hist)
    idx = pd.to_datetime(["2026-11-20", "2026-11-23"])
    monkeypatch.setattr(market, "_hist_cache", {
        "AAA": pd.Series([10.0, 10.5], index=idx),
        "BAD": pd.Series([20.0, bad_close], index=idx),
    })
    positions = [{"ticker": "AAA", "shares": 100.0, "currency": "EUR"},
                 {"ticker": "BAD", "shares": 50.0, "currency": "EUR"}]
    new_index = history.next_portfolio_index(positions, {"EUR": 1.0}, today=real_date(2026, 11, 23))
    return history.index_jump_blocker(positions, {"EUR": 1.0}, new_index)


def test_index_jump_blocker_names_the_holding_behind_a_bad_price(tmp_path, monkeypatch):
    # BAD comes back at 100x its price: the index would jump to ~5000.
    reason = _jump_setup(tmp_path, monkeypatch, bad_close=2000.0)
    assert reason is not None
    assert "since 2026-11-20" in reason
    assert "BAD 1000 -> 100000 EUR" in reason


def test_index_jump_blocker_lets_a_normal_day_through(tmp_path, monkeypatch):
    assert _jump_setup(tmp_path, monkeypatch, bad_close=21.0) is None


def test_record_history_writes_nothing_after_an_implausible_jump(monkeypatch):
    import agent
    monkeypatch.setattr(market, "_fx_fallback_used", set())
    monkeypatch.setattr(agent, "sp500_index_close", lambda: _SP500)
    monkeypatch.setattr(agent, "next_portfolio_index", lambda *a, **k: 480.0)
    monkeypatch.setattr(agent, "index_jump_blocker", lambda *a, **k: "portfolio index moved +380%")
    monkeypatch.setattr(agent, "append_history",
                        lambda *a, **k: pytest.fail("a row was written"))
    blockers = agent.record_history([], {"total_value_eur": 1000.0}, {"USD": 0.9}, [], [])
    assert blockers == ["portfolio index moved +380%"]


_REPAIR_IDX = pd.to_datetime(["2026-11-16", "2026-11-17", "2026-11-18"])


def _repair_setup(tmp_path, monkeypatch, stored):
    hist = tmp_path / "history.csv"
    _write_history(hist, [
        {"date": d, "source": "scheduled", "port_index": i}
        for d, i in zip(["2026-11-16", "2026-11-17", "2026-11-18"], stored, strict=True)
    ])
    monkeypatch.setattr(history, "_HISTORY_PATH", hist)
    monkeypatch.setattr(market, "_hist_cache", {"AAA": pd.Series([10.0, 9.0, 9.9], index=_REPAIR_IDX)})
    return [{"ticker": "AAA", "shares": 5.0, "currency": "EUR"}]


def test_repaired_index_recomputes_a_row_that_missed_a_move(tmp_path, monkeypatch):
    # The 17 Nov run missed the -10% close and stored 100; final closes say 90.
    positions = _repair_setup(tmp_path, monkeypatch, [100, 100, 110])
    assert history.repaired_index(positions, {"EUR": 1.0}) == {"2026-11-17": 90.0, "2026-11-18": 99.0}
    assert history.write_index_repairs({"2026-11-17": 90.0, "2026-11-18": 99.0}) == 2
    rows = history._read_history()
    assert [float(r["port_index"]) for r in rows] == [100.0, 90.0, 99.0]


def test_repaired_index_leaves_an_implausible_recompute_out(tmp_path, monkeypatch):
    positions = _repair_setup(tmp_path, monkeypatch, [100, 400, 99])
    assert history.repaired_index(positions, {"EUR": 1.0}) == {"2026-11-18": 99.0}


def test_next_portfolio_index_chains_from_the_repair_anchor(tmp_path, monkeypatch):
    # The drifted 18 Nov value (110) is not carried into the new row.
    positions = _repair_setup(tmp_path, monkeypatch, [100, 100, 110])
    market._hist_cache["AAA"] = pd.Series(
        [10.0, 9.0, 9.9, 10.5], index=_REPAIR_IDX.append(pd.to_datetime(["2026-11-19"])))
    result = history.next_portfolio_index(positions, {"EUR": 1.0}, today=real_date(2026, 11, 19))
    assert result == pytest.approx(105.0)


def test_eur_rate_on_uses_that_days_fx_close(monkeypatch):
    fx = pd.Series([0.90, 0.80], index=pd.to_datetime(["2026-11-17", "2026-11-19"]))
    monkeypatch.setattr(market, "_fx_hist_cache", {"USD": fx})
    assert market.eur_rate_on("USD", real_date(2026, 11, 18), {"USD": 0.5}) == 0.90
    assert market.eur_rate_on("USD", real_date(2026, 11, 19), {"USD": 0.5}) == 0.80
    assert market.eur_rate_on("USD", real_date(2026, 11, 1), {"USD": 0.5}) == 0.5


def test_repaired_sp500_eur_puts_rows_on_the_days_fx_close(tmp_path, monkeypatch):
    # Rows were written with the FX rate at run time (0.5); the day's close says otherwise.
    hist = tmp_path / "history.csv"
    _write_history(hist, [
        {"date": d, "source": "scheduled", "port_index": 100, "sp500_close": 6000, "sp500_eur": 3000}
        for d in ["2026-11-16", "2026-11-17", "2026-11-18"]
    ])
    monkeypatch.setattr(history, "_HISTORY_PATH", hist)
    monkeypatch.setattr(market, "_fx_hist_cache", {"USD": pd.Series([0.85, 0.86, 0.87], index=_REPAIR_IDX)})
    repaired = history.repaired_sp500_eur({"USD": 0.5})
    assert repaired == {"2026-11-17": pytest.approx(5160.0), "2026-11-18": pytest.approx(5220.0)}
    assert history.write_index_repairs({}, repaired) == 2
    assert [float(r["sp500_eur"]) for r in history._read_history()] == pytest.approx([3000.0, 5160.0, 5220.0])


def test_repair_anchor_keeps_older_rows_fixed():
    rows = [{"date": f"2026-10-{d:02d}"} for d in range(1, 15)]
    assert history._repair_anchor(rows) == rows[-(history.REPAIR_ROWS + 1)]
    assert history._repair_anchor(rows[:3]) == rows[0]


def test_value_on_day_uses_that_days_closes_and_fx(monkeypatch):
    # Run-time FX (0.5 USD, 1.0 GBP) is a day later; the row belongs to 17 Nov.
    idx = pd.to_datetime(["2026-11-17", "2026-11-18"])
    monkeypatch.setattr(market, "_hist_cache", {
        "USD1": pd.Series([100.0, 120.0], index=idx),
        "GBX1": pd.Series([500.0, 900.0], index=idx),
        "EUR1": pd.Series([10.0, 11.0], index=idx),
    })
    monkeypatch.setattr(market, "_fx_hist_cache", {
        "USD": pd.Series([0.90, 0.80], index=idx),
        "GBP": pd.Series([1.20, 1.10], index=idx),
    })
    positions = [
        {"ticker": "USD1", "shares": 2.0, "currency": "USD", "value_eur": 120.0},
        {"ticker": "GBX1", "shares": 10.0, "currency": "GBp", "value_eur": 90.0},
        {"ticker": "EUR1", "shares": 3.0, "currency": "EUR", "value_eur": 33.0},
    ]
    value = history.value_on_day(positions, {"USD": 0.5, "GBP": 1.0}, real_date(2026, 11, 17))
    assert value == pytest.approx(2 * 100 * 0.90 + 10 * 5.0 * 1.20 + 3 * 10.0)


def test_value_on_day_keeps_value_eur_without_closes(monkeypatch):
    monkeypatch.setattr(market, "_hist_cache", {
        "LATE": pd.Series([10.0], index=pd.to_datetime(["2026-11-18"])),
    })
    positions = [{"ticker": "NONE", "shares": 1.0, "currency": "EUR", "value_eur": 50.0},
                 {"ticker": "LATE", "shares": 1.0, "currency": "EUR", "value_eur": 10.0}]
    assert history.value_on_day(positions, {"EUR": 1.0}, real_date(2026, 11, 17)) == 60.0


def test_append_history_stores_the_given_total(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "_HISTORY_PATH", tmp_path / "history.csv")
    monkeypatch.setattr(market, "_hist_cache", {market.SP500_INDEX: pd.Series([6000.0])})
    assert history.append_history({"total_value_eur": 1000.0}, 7, day=real_date(2026, 11, 17),
                                  total_value_eur=987.654)
    assert history._read_history()[0]["total_value_eur"] == "987.65"


def test_stale_holdings_names_a_close_missing_for_the_pricing_day(monkeypatch):
    monkeypatch.setattr(market, "_hist_cache", {
        "OLD": pd.Series([1.0], index=pd.to_datetime(["2026-11-18"])),
        "NEW": pd.Series([1.0], index=pd.to_datetime(["2026-11-19"])),
    })
    positions = [{"ticker": "OLD"}, {"ticker": "NEW"}, {"ticker": "NONE"}]
    assert history.stale_holdings(positions, real_date(2026, 11, 19)) == [("OLD", real_date(2026, 11, 18))]


def test_history_chart_skips_rows_without_index(tmp_path, monkeypatch):
    hist = tmp_path / "history.csv"
    _write_history(hist, [
        {"date": f"2026-0{m}-01", "total_value_eur": 1000, "sp500_close": 5000, "source": "scheduled"}
        for m in range(1, 9)
    ])
    monkeypatch.setattr(history, "_HISTORY_PATH", hist)
    assert charts.generate_history_chart() is None


def test_history_chart_handles_a_year_of_daily_rows(tmp_path, monkeypatch):
    hist = tmp_path / "history.csv"
    days = pd.bdate_range("2025-11-10", periods=250)
    _write_history(hist, [
        {"date": d.date().isoformat(), "total_value_eur": 1000, "sp500_close": 5000,
         "source": "scheduled", "port_index": 100 + i * 0.1, "sp500_eur": 4500 + i}
        for i, d in enumerate(days)
    ])
    monkeypatch.setattr(history, "_HISTORY_PATH", hist)
    assert charts.generate_history_chart() is not None


# ── Daily snapshot: rows dated by trading day ─────────────────────────────────

def test_last_trading_day_uses_last_close_not_run_date():
    friday = pd.to_datetime(["2026-11-12", "2026-11-13"]).tz_localize("America/New_York")
    close = pd.Series([7400.0, 7410.0], index=friday)
    assert history.last_trading_day(close, fallback=real_date(2026, 11, 14)) == real_date(2026, 11, 13)


@pytest.mark.parametrize("now, last_day", [
    ("2026-12-02 12:40", 1),   # session open: the day before is the last close
    ("2026-12-02 16:10", 1),   # closing prices may not be in yet
    ("2026-12-02 16:39", 2),
    ("2026-12-03 06:00", 2),   # before the next open
])
def test_an_open_new_york_session_is_not_a_close(monkeypatch, now, last_day):
    idx = pd.to_datetime(["2026-12-01", "2026-12-02"]).tz_localize("America/New_York")
    finished = market._finished_sessions(
        pd.Series([7404.2, 7416.97], index=idx), pd.Timestamp(now, tz="America/New_York"))
    assert history.last_trading_day(finished, fallback=real_date(2026, 12, 3)) == real_date(2026, 12, last_day)


def test_todays_price_never_fills_an_older_bar(monkeypatch):
    # The 1 Dec close is missing while the 2 Dec session trades at 99.
    idx = pd.to_datetime(["2026-11-30", "2026-12-01", "2026-12-02"]).tz_localize("Europe/Berlin")

    class FakeTicker:
        fast_info = {"last_price": 99.0}
        history_metadata = {"currency": "EUR"}
        info: dict = {}

        def __init__(self, symbol):
            pass

        def history(self, period):
            return pd.DataFrame({"Close": [10.0, float("nan"), 99.0], "Volume": [5, 5, 5]}, index=idx)

    monkeypatch.setattr(market.yf, "Ticker", FakeTicker)
    monkeypatch.setattr(market, "_hist_cache", {})
    assert market.get_price_changes("AAA", as_of=real_date(2026, 12, 1)).price == 10.0


def test_bars_after_the_pricing_day_are_ignored():
    # Hong Kong has reopened on the 17th while the last US close is the 16th.
    idx = pd.DatetimeIndex(["2026-11-13 00:00", "2026-11-16 00:00", "2026-11-17 00:00"],
                           tz="Asia/Hong_Kong")
    hist = pd.DataFrame({"Close": [10.0, 11.0, 99.0]}, index=idx)
    kept = market._bars_up_to(hist, real_date(2026, 11, 16))
    assert list(kept["Close"]) == [10.0, 11.0]
    assert market._bars_up_to(hist, None) is hist


def _closes(values):
    return pd.Series(values, index=pd.date_range("2026-12-01", periods=len(values), freq="B"))


def test_a_last_close_in_the_wrong_currency_is_ignored():
    # 8 Dec 2026: LCJP.L's 7 Dec close came back in yen (~4030) under GBP.
    kept = market._drop_price_spikes(_closes([19.43, 19.65, 19.43, 4030.0]), "LCJP.L")
    assert list(kept) == [19.43, 19.65, 19.43]


def test_an_isolated_spike_inside_the_year_is_ignored():
    kept = market._drop_price_spikes(_closes([19.4, 4030.0, 19.2, 19.3]))
    assert list(kept) == [19.4, 19.2, 19.3]
    assert list(market._drop_price_spikes(_closes([19.4, 0.09, 19.2]))) == [19.4, 19.2]


def test_lasting_level_shifts_and_real_moves_are_kept():
    unadjusted_split = _closes([100.0, 101.0, 25.0, 25.5])  # stays at the new level
    assert market._drop_price_spikes(unadjusted_split).equals(unadjusted_split)
    crash = _closes([100.0, 40.0, 38.0])  # -60 % in a day, below the factor
    assert market._drop_price_spikes(crash).equals(crash)
    with_gap = _closes([19.4, float("nan"), 19.5])
    assert market._drop_price_spikes(with_gap).equals(with_gap)


def test_get_price_changes_values_the_holding_at_the_close_before_a_spike(monkeypatch):
    idx = pd.to_datetime(["2026-12-03", "2026-12-04", "2026-12-07"]).tz_localize("Europe/London")

    class FakeTicker:
        fast_info = {"currency": "GBP"}
        history_metadata = {"currency": "GBP"}
        info: dict = {}

        def __init__(self, symbol):
            pass

        def history(self, period):
            return pd.DataFrame({"Close": [19.65, 19.43, 4030.0], "Volume": [5, 5, 5]}, index=idx)

    monkeypatch.setattr(market.yf, "Ticker", FakeTicker)
    monkeypatch.setattr(market, "_hist_cache", {})
    quote = market.get_price_changes("LCJP.L", as_of=real_date(2026, 12, 7))
    assert quote.price == 19.43
    # The stale-close check sees the older last bar, so a later run repairs the row.
    assert pd.Timestamp(market.cached_closes("LCJP.L").index[-1]).date() == real_date(2026, 12, 4)


def test_history_row_carries_the_issue_of_the_pricing_day(monkeypatch):
    import agent
    friday = pd.Series([7400.0], index=pd.to_datetime(["2026-10-30"]))
    written = {}
    monkeypatch.setattr(agent, "sp500_index_close", lambda: friday)
    monkeypatch.setattr(agent, "next_portfolio_index", lambda *a, **k: 100.0)
    monkeypatch.setattr(agent, "index_jump_blocker", lambda *a, **k: None)
    monkeypatch.setattr(agent, "repaired_index", lambda *a, **k: {})
    monkeypatch.setattr(agent, "repaired_sp500_eur", lambda *a, **k: {})
    monkeypatch.setattr(agent, "write_index_repairs", lambda *a, **k: 0)
    monkeypatch.setattr(agent, "eur_rate_on", lambda currency, day, fx_rates: fx_rates[currency])
    monkeypatch.setattr(
        agent, "append_history",
        lambda summary, issue, **kwargs: written.update(issue=issue, day=kwargs["day"]) or True,
    )
    monkeypatch.setattr(market, "_fx_fallback_used", set())
    assert agent.record_history([], {"total_value_eur": 1000.0}, {"USD": 0.9}, [], []) == []
    # Written on the send Saturday (issue 48), the row belongs to Friday (issue 47).
    assert written["day"] == real_date(2026, 10, 30)
    assert written["issue"] == portfolio_io.issue_number(real_date(2026, 10, 30)) == 47


# ── Incomplete data never becomes a history row ───────────────────────────────

_SP500 = pd.Series([7400.0], index=pd.to_datetime(["2026-11-13"]))
_USD_POS = [{"ticker": "AAA", "currency": "USD"}, {"ticker": "VOD.L", "currency": "GBp"}]


def test_history_blockers_empty_when_data_is_complete(monkeypatch):
    monkeypatch.setattr(market, "_fx_fallback_used", {"JPY"})  # not a held currency
    assert history.history_blockers(_USD_POS, [], [], _SP500) == []


def test_history_blockers_name_every_gap(monkeypatch):
    monkeypatch.setattr(market, "_fx_fallback_used", {"GBP", "JPY"})
    reasons = history.history_blockers(
        _USD_POS,
        skipped=[{"ticker": "GONE", "name": "Gone", "reason": "no data"}],
        unknown_fx=[{"ticker": "ODD", "name": "Odd", "currency": "XXX"}],
        sp500_close=None,
    )
    assert reasons == [
        "no price for GONE",
        "no FX rate for ODD (XXX)",
        "FX rate could not be fetched for GBP",
        "no S&P 500 close to date the row",
    ]


def test_record_history_writes_nothing_when_a_holding_has_no_price(monkeypatch):
    import agent
    monkeypatch.setattr(market, "_fx_fallback_used", set())
    monkeypatch.setattr(agent, "sp500_index_close", lambda: _SP500)
    monkeypatch.setattr(agent, "append_history",
                        lambda *a, **k: pytest.fail("a row was written"))
    blockers = agent.record_history(
        [], {"total_value_eur": 1000.0}, {"USD": 0.9},
        skipped=[{"ticker": "GONE", "name": "Gone", "reason": "no data"}], unknown_fx=[],
    )
    assert blockers == ["no price for GONE"]


def test_get_fx_rates_remembers_which_rates_are_constants(monkeypatch):
    class FakeTicker:
        def __init__(self, sym):
            self.sym = sym

        def history(self, period):
            if self.sym == "EURHKD=X":
                raise RuntimeError("no data")
            return pd.DataFrame({"Close": [1.25]})

    monkeypatch.setattr(market.yf, "Ticker", FakeTicker)
    rates = market.get_fx_rates()
    assert market.fx_fallback_currencies() == {"HKD"}
    assert rates["HKD"] == _FX_FALLBACKS["HKD"] and rates["USD"] == pytest.approx(0.8)


def test_listing_currency_reads_history_metadata_before_giving_up():
    class NoFastInfo:
        @property
        def fast_info(self):
            raise RuntimeError("quote endpoint down")

    with_meta = NoFastInfo()
    with_meta.history_metadata = {"currency": "HKD"}
    assert market._listing_currency(with_meta, "3750.HK") == "HKD"

    without = NoFastInfo()
    without.history_metadata = {}
    with pytest.raises(ValueError, match="No listing currency"):
        market._listing_currency(without, "3750.HK")


def test_last_trading_day_falls_back_without_prices():
    assert history.last_trading_day(None, fallback=real_date(2026, 11, 14)) == real_date(2026, 11, 14)
    assert history.last_trading_day(pd.Series(dtype=float), fallback=real_date(2026, 11, 14)) == real_date(2026, 11, 14)


def test_append_history_saturday_run_skips_fridays_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "_HISTORY_PATH", tmp_path / "history.csv")
    monkeypatch.setattr(market, "_hist_cache", {market.SP500_INDEX: pd.Series([7410.0])})
    friday = real_date(2026, 11, 13)
    summary = {"total_value_eur": 32000.0}
    assert history.append_history(summary, 49, port_index=101.0, sp500_eur=6600.0, day=friday) is True
    assert history.append_history(summary, 49, port_index=101.0, sp500_eur=6600.0, day=friday) is False
    rows = history._read_history()
    assert [(r["date"], r["source"]) for r in rows] == [("2026-11-13", "scheduled")]


# ── Upcoming events ───────────────────────────────────────────────────────────

def test_events_from_calendar_keeps_only_window():
    from datetime import datetime
    cal = {
        "Earnings Date": [real_date(2026, 10, 28), real_date(2026, 11, 5)],
        "Ex-Dividend Date": datetime(2026, 11, 30, 0, 0),
        "Dividend Date": real_date(2026, 11, 2),
    }
    events = market.events_from_calendar(cal, "MSFT", "Microsoft", real_date(2026, 10, 29), 14)
    assert [(e["date"], e["kind"]) for e in events] == [(real_date(2026, 11, 5), "Earnings")]


def test_events_from_calendar_handles_empty():
    assert market.events_from_calendar({}, "SXR8.DE", "S&P 500", real_date(2026, 10, 29), 14) == []


def test_lifetime_return_uses_all_cash_flows():
    flows = [
        dict(date="2022-08-16", invested_eur=1000.0, income_eur=0.0),
        dict(date="2025-03-01", invested_eur=-200.0, income_eur=5.0),
        dict(date="2026-10-28", invested_eur=0.0, income_eur=0.0),
    ]
    lt = market.lifetime_return(1000.0, flows)
    assert lt["since"] == real_date(2022, 8, 16)
    assert lt["invested"] == pytest.approx(800.0)
    assert lt["gain"] == pytest.approx(205.0)
    assert lt["pct"] == pytest.approx(25.625)
    assert lt["income"] == pytest.approx(5.0)
    assert market.lifetime_return(1000.0, []) is None


def test_lifetime_return_counts_a_dividend_once_whether_paid_out_or_reinvested():
    base = [dict(date="2026-01-02", invested_eur=1000.0, income_eur=0.0)]
    # Paid out: the depot value stays at 1000, the 10 lands on the cash account.
    paid_out = base + [dict(date="2026-06-01", invested_eur=0.0, income_eur=10.0)]
    # Reinvested: the depot value grows by 10, and so does the money paid in.
    reinvested = base + [dict(date="2026-06-01", invested_eur=10.0, income_eur=10.0)]
    assert market.lifetime_return(1000.0, paid_out)["gain"] == pytest.approx(10.0)
    assert market.lifetime_return(1010.0, reinvested)["gain"] == pytest.approx(10.0)


def test_value_vs_jan_line_appends_lifetime():
    lt = dict(since=real_date(2022, 8, 16), invested=800.0, gain=200.0, pct=25.0, income=5.0)
    line = _value_vs_jan_line({"lifetime": lt})
    assert "Total gain since first purchase (2022-08-16): €+200 (+25.00%)" in line


def test_inline_chart_images_replaces_cid_with_data_uri(tmp_path):
    from agent import inline_chart_images
    png = tmp_path / "pie.png"
    png.write_bytes(b"\x89PNG")
    html = '<img src="cid:chart_pie@portfolio"><img src="cid:chart_bar@portfolio">'
    out = inline_chart_images(html, {"pie": str(png), "bar": str(tmp_path / "missing.png")})
    assert 'src="data:image/png;base64,iVBORw=="' in out
    assert 'src="cid:chart_bar@portfolio"' in out  # unreadable file stays untouched


def test_events_html_caps_rows_and_counts_rest():
    from email_html import _MAX_EVENTS_SHOWN, _events_html
    events = [
        dict(date=real_date(2026, 11, 2), ticker=f"T{i}", name=f"Name {i}", kind="Earnings")
        for i in range(_MAX_EVENTS_SHOWN + 3)
    ]
    out = _events_html(events)
    assert out.count("<tr>") == _MAX_EVENTS_SHOWN + 1  # + header row
    assert "+ 3 more in the next 14 days" in out
    assert "more in the next" not in _events_html(events[:_MAX_EVENTS_SHOWN])


# ── Target allocation ─────────────────────────────────────────────────────────

def test_allocation_drift_groups_and_flags():
    positions = [
        {"ticker": "ETF1", "value_eur": 700.0},
        {"ticker": "STK1", "value_eur": 200.0},
        {"ticker": "OTHER", "value_eur": 100.0},
    ]
    targets = {"tolerance_pct": 5, "groups": [
        {"name": "Core", "target_pct": 60, "tickers": ["ETF1"]},
        {"name": "Stocks", "target_pct": 22, "tickers": ["STK1"]},
    ]}
    rows = {r["name"]: r for r in market.compute_allocation_drift(positions, targets)}
    assert rows["Core"]["actual_pct"] == pytest.approx(70.0)
    assert rows["Core"]["off_target"] is True
    assert rows["Stocks"]["drift_pct"] == pytest.approx(-2.0)
    assert rows["Stocks"]["off_target"] is False
    assert rows["Unassigned"]["target_pct"] is None
    assert rows["Unassigned"]["actual_pct"] == pytest.approx(10.0)


def test_load_targets_missing_file_returns_none(tmp_path):
    assert portfolio_io.load_targets(tmp_path / "targets.json") is None


# ── Recommendation track record ───────────────────────────────────────────────

def _rec(day: str, report: int, ticker: str, action: str) -> dict:
    return dict(date=day, report=str(report), ticker=ticker, action=action, price_eur="", title="")


_TODAY = real_date(2026, 11, 14)


def test_open_calls_keep_the_date_of_the_first_call_when_repeated():
    recs = [
        _rec("2026-09-05", 44, "AAA", "EXIT"),
        _rec("2026-09-19", 45, "AAA", "EXIT"),
        _rec("2026-10-31", 48, "AAA", "EXIT"),
    ]
    assert open_calls(recs, today=_TODAY) == [
        dict(ticker="AAA", action="EXIT", report=44, date="2026-09-05"),
    ]


def test_open_calls_start_a_new_call_when_the_action_changes():
    recs = [
        _rec("2026-06-14", 18, "AAA", "TRIM"),
        _rec("2026-09-05", 44, "AAA", "EXIT"),
        _rec("2026-09-19", 45, "AAA", "EXIT"),
    ]
    assert open_calls(recs, today=_TODAY) == [
        dict(ticker="AAA", action="EXIT", report=44, date="2026-09-05"),
    ]


def test_open_calls_close_after_half_a_year_without_a_repeat():
    recs = [
        _rec("2026-01-10", 27, "OLD", "ADD"),      # last mention too long ago: closed
        _rec("2026-01-10", 27, "BACK", "ADD"),     # mentioned again after a long gap:
        _rec("2026-10-31", 48, "BACK", "ADD"),     # a new call from the later date
        _rec("2026-10-31", 48, "", "RESEARCH"),    # matched no holding
    ]
    assert open_calls(recs, today=_TODAY) == [
        dict(ticker="BACK", action="ADD", report=48, date="2026-10-31"),
    ]


def test_open_calls_ignore_the_current_issue_on_a_rerun():
    recs = [_rec("2026-10-31", 48, "AAA", "TRIM"), _rec("2026-11-14", 49, "AAA", "EXIT")]
    assert open_calls(recs, today=_TODAY, before_issue=49) == [
        dict(ticker="AAA", action="TRIM", report=48, date="2026-10-31"),
    ]


def test_track_record_scores_a_call_like_the_dashboard(tmp_path, monkeypatch):
    import csv

    from analytics import recommendation_record
    from claude_report import RECOMMENDATION_FIELDS

    recs = [
        _rec("2026-09-05", 44, "UP", "TRIM"),
        _rec("2026-10-31", 48, "UP", "TRIM"),
        _rec("2026-09-05", 44, "GONE", "EXIT"),
    ]
    path = tmp_path / "recommendations.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=RECOMMENDATION_FIELDS)
        writer.writeheader()
        writer.writerows(recs)
    monkeypatch.setattr("claude_report._RECOMMENDATIONS_PATH", path)

    idx = pd.to_datetime(["2026-09-04", "2026-10-30", "2026-11-13"])
    prices = pd.DataFrame({"UP": [100.0, 104.0, 110.0]}, index=idx)
    bench = pd.Series([100.0, 110.0, 120.0], index=idx)

    rows = {r["ticker"]: r for r in track_record([{"ticker": "UP"}], prices, bench, before_issue=49)}
    up = rows["UP"]
    # Since the first call (+10%), not since the repeat two weeks ago (+5.8%).
    assert up["ret"] == pytest.approx(0.10) and up["report"] == 44
    # The price rose, but it lagged the MSCI World by 10 points: the TRIM was right.
    assert up["excess"] == pytest.approx(-0.10) and up["hit"] is True and up["held"] is True
    assert rows["GONE"]["held"] is False and rows["GONE"]["hit"] is None

    dashboard = recommendation_record([recs[0]], prices, bench)[0]
    assert {k: up[k] for k in dashboard} == dashboard


def test_recommendation_prices_come_from_the_cache_in_eur(monkeypatch):
    idx = pd.to_datetime(["2026-07-09", "2026-07-10"])
    world = market.BENCHMARK_ETFS["world"][0]
    monkeypatch.setattr(market, "_hist_cache", {
        "APH": pd.Series([69.0, 70.0], index=idx), world: pd.Series([100.0, 101.0], index=idx),
    })
    positions = [{"ticker": "APH", "currency": "EUR"}, {"ticker": "NOHIST", "currency": "EUR"}]
    prices, bench = market.recommendation_prices(positions, {"EUR": 1.0})
    assert list(prices.columns) == ["APH"] and prices["APH"].iloc[-1] == 70.0
    assert bench.iloc[-1] == 101.0


def test_prompt_lists_open_calls_against_the_msci_world():
    from claude_report import _build_prior_calls_context
    text = _build_prior_calls_context([
        dict(ticker="UP", action="TRIM", report=44, date="2026-09-05",
             ret=0.10, bench_ret=0.20, excess=-0.10, hit=True, held=True),
        dict(ticker="RAN", action="TRIM", report=45, date="2026-09-19",
             ret=0.10, bench_ret=0.03, excess=0.07, hit=False, held=True),
        dict(ticker="GONE", action="EXIT", report=44, date="2026-09-05",
             ret=None, bench_ret=0.20, excess=None, hit=None, held=False),
    ])
    assert "UP: TRIM (first made in Report #44, 2026-09-05)" in text
    assert ("+10.0% since first made, MSCI World +20.0%, -10.0 points relative"
            " — call right so far") in text
    assert "+7.0 points relative — call wrong so far" in text
    assert text.endswith("GONE: EXIT (first made in Report #44, 2026-09-05) — no longer in portfolio")
    assert "a TRIM or EXIT is right when it lagged it" in text
    assert _build_prior_calls_context([]) == ""


# ── Optional email sections ───────────────────────────────────────────────────

def test_optional_sections_hidden_when_empty():
    html_out = _minimal_email()
    for label in ("Allocation vs Target", "Coming Up", "Track Record"):
        assert label not in html_out


def test_optional_sections_numbered_after_actionable():
    html_out = _minimal_email(
        events=[{"date": real_date(2026, 11, 5), "kind": "Earnings", "ticker": "MSFT", "name": "Microsoft"}],
        scorecard=[{"ticker": "UP", "action": "ADD", "report": 40, "date": "2026-09-05",
                    "ret": 0.20, "bench_ret": 0.05, "excess": 0.15, "hit": True, "held": True}],
    )
    assert "VII.</span> Coming Up" in html_out
    assert "VIII.</span> Track Record" in html_out
    assert "1 of 1 directional calls" in html_out
    assert "+20.0%" in html_out and "+15.0%" in html_out


# ── Holdings freshness and unmapped ISINs ─────────────────────────────────────

def test_holdings_as_of_prefers_env(monkeypatch):
    monkeypatch.setenv("PORTFOLIO_AS_OF", "2026-06-14")
    assert portfolio_io.holdings_as_of() == real_date(2026, 6, 14)


def test_holdings_as_of_falls_back_to_file_date(tmp_path, monkeypatch):
    monkeypatch.delenv("PORTFOLIO_AS_OF", raising=False)
    monkeypatch.setattr(portfolio_io, "_EXPORT_PATH", tmp_path / "missing.csv")
    monkeypatch.setattr(portfolio_io, "_TR_EXPORT_PATH", tmp_path / "missing_too.csv")
    portfolio = tmp_path / "portfolio.csv"
    portfolio.write_text("ticker\n", encoding="utf-8")
    assert portfolio_io.holdings_as_of(str(portfolio)) == real_date.today()


def test_holdings_as_of_uses_the_newest_broker_export(tmp_path, monkeypatch):
    monkeypatch.delenv("PORTFOLIO_AS_OF", raising=False)
    old, new = tmp_path / "finanzfluss_export.csv", tmp_path / "tr_transactions.csv"
    for path, day in ((old, real_date(2026, 1, 10)), (new, real_date(2026, 2, 20))):
        path.write_text("x\n", encoding="utf-8")
        noon = pd.Timestamp(day).timestamp() + 12 * 3600
        os.utime(path, (noon, noon))
    monkeypatch.setattr(portfolio_io, "_EXPORT_PATH", old)
    monkeypatch.setattr(portfolio_io, "_TR_EXPORT_PATH", new)
    assert portfolio_io.holdings_as_of(tmp_path / "portfolio.csv") == real_date(2026, 2, 20)


def test_load_unmapped_isins_missing_file(tmp_path):
    assert portfolio_io.load_unmapped_isins(tmp_path / "unmapped_isins.json") == []


def test_email_warns_on_stale_holdings_and_lists_unmapped():
    html_out = _minimal_email(
        holdings_as_of=real_date(2020, 1, 1),
        unmapped=[{"isin": "DE000TEST001", "name": "Test AG"}],
    )
    assert "days old" in html_out
    assert "Holdings as of 01 Jan 2020" in html_out
    assert "Test AG (DE000TEST001)" in html_out
    assert "1 holding could not be mapped" in html_out


def test_email_no_warning_for_fresh_holdings():
    html_out = _minimal_email(holdings_as_of=real_date.today())
    assert "days old" not in html_out
    assert "could not be mapped" not in html_out


def test_email_shows_value_breakdown():
    breakdown = dict(since=real_date(2026, 6, 14), start_value=30000.0, change=2500.0,
                     invested=1000.0, market=1500.0, income=20.0,
                     flows_as_of=real_date.today())
    html_out = _minimal_email(summary=dict(
        total_value_eur=32500.0, fortnight_pct=1.0, monthly_pct=2.0, weekly_pct=0.5,
        ytd_pct=8.0, portfolio_yield_pct=1.2, value_breakdown=breakdown,
    ))
    assert "Since 14 Jun 2026" in html_out
    assert "+€1,500" in html_out and "+€1,000" in html_out
    assert "split is unreliable" not in html_out
    assert "Actual gain below." in html_out


def test_email_window_returns_carry_no_euro_amount():
    html_out = _minimal_email(summary=dict(
        total_value_eur=10800.0, fortnight_pct=1.0, monthly_pct=2.0, weekly_pct=0.5,
        ytd_pct=8.0, portfolio_yield_pct=1.2,
    ))
    assert "Returns of today's holdings, held unchanged." in html_out
    assert "Actual gain below." not in html_out
    assert "+€800" not in html_out  # the YTD euro amount of 10,800 at +8 %


# ── portfolio_return ──────────────────────────────────────────────────────────

def test_portfolio_return_is_buy_and_hold_not_end_weighted():
    # Equal start values of 100: one doubles, one halves -> 250 from 200.
    positions = [dict(value_eur=200.0, ytd_pct=100.0), dict(value_eur=50.0, ytd_pct=-50.0)]
    assert market.portfolio_return(positions, "ytd_pct") == pytest.approx(25.0)


def test_portfolio_return_skips_total_loss_and_empty():
    positions = [dict(value_eur=0.0, ytd_pct=-100.0), dict(value_eur=110.0, ytd_pct=10.0)]
    assert market.portfolio_return(positions, "ytd_pct") == pytest.approx(10.0)
    assert market.portfolio_return([], "ytd_pct") == 0.0


# ── Risk panel captions ───────────────────────────────────────────────────────

def test_risk_panel_hidden_without_metrics():
    html_out = _minimal_email(metrics={})
    assert "Primary metric strip" not in html_out and ">Sharpe<" not in html_out
    assert "Risk figures are left out" in html_out


def test_risk_panel_says_it_describes_todays_holdings_and_marks_missing_values():
    html_out = _minimal_email(metrics={"sharpe": 1.0, "beta": None, "alpha": 0.02, "hhi": 0.05})
    assert "today's holdings over the past year, not your track record" in html_out
    assert "n/a" in html_out and "Not enough data" in html_out
    assert "2.0%/yr above what beta explains" in html_out
    assert "Low position concentration" in html_out
    assert "Well diversified" not in html_out and "Outperforms" not in html_out


# ── Positions table ───────────────────────────────────────────────────────────

def test_positions_table_shows_weight_and_window_returns():
    position = dict(
        ticker="AAA", name="Alpha", value_eur=2_500.0,
        fortnight_pct=1.5, monthly_pct=-2.5, ytd_pct=12.0, pl_pct=30.0,
    )
    html_out = _minimal_email(positions=[position])
    header = html_out[html_out.index("<thead>"):html_out.index("</thead>")]
    places = [header.index(f">{label}</th>")
              for label in ("Holding", "Weight", "Value", "2W", "1M", "YTD", "P&amp;L")]
    assert places == sorted(places)
    assert "Shares" not in header
    row = html_out[html_out.index("<tbody>"):html_out.index("</tbody>")]
    for cell in (">25.0%<", ">€2,500<", ">+1.50%<", ">-2.50%<", ">+12.00%<", ">+30.00%<"):
        assert cell in row


def test_dashboard_prices_drop_a_single_bad_last_print(monkeypatch):
    import dashboard

    idx = pd.bdate_range("2026-12-14", periods=5)
    closes = pd.DataFrame({
        "LCUJ.DE": [22.1, 22.1, 22.2, 22.9, 3962.37],   # bad print on the last day
        "SXR8.DE": [711.3, 699.5, 699.1, 722.8, 724.0],
    }, index=idx)
    raw = pd.concat({"Close": closes}, axis=1)  # yf.download's (field, ticker) columns
    monkeypatch.setattr(dashboard.yf, "download", lambda *a, **k: raw)
    prices = dashboard.fetch_eur_prices({"LCUJ.DE": "EUR", "SXR8.DE": "EUR"}, {"EUR": 1.0})
    assert prices["LCUJ.DE"].dropna().iloc[-1] == pytest.approx(22.9)
    assert prices["SXR8.DE"].iloc[-1] == pytest.approx(724.0)
