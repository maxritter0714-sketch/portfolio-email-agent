"""Claude analysis, headline, actionable parsing, and the recommendation log."""
from __future__ import annotations

import csv
import logging
import os
import re
from datetime import date

import anthropic
import pandas as pd

from analytics import recommendation_record
from news import _extract_text_from_response, _first_token, _word_in
from paths import DATA_DIR

log = logging.getLogger(__name__)

DEFAULT_CLAUDE_MODEL = "claude-sonnet-5"
# A call not repeated for this long is closed; a later mention starts a new one.
CALL_MAX_GAP_DAYS = 182
# Append-only log of every recommendation; the prompt and the track record
# derive the open calls from it.
_RECOMMENDATIONS_PATH = DATA_DIR / "recommendations.csv"
RECOMMENDATION_FIELDS = ["date", "report", "ticker", "action", "price_eur", "title"]


def claude_model() -> str:
    """Model for analysis and headline. Override with CLAUDE_MODEL."""
    return os.getenv("CLAUDE_MODEL", "").strip() or DEFAULT_CLAUDE_MODEL


def _lifetime_line(summary: dict) -> str:
    lt = summary.get("lifetime")
    if not lt:
        return ""
    return (
        f"\nTotal gain since first purchase ({lt['since'].isoformat()}): "
        f"€{lt['gain']:+,.0f} ({lt['pct']:+.2f}%) on €{lt['invested']:,.0f} net paid in "
        "(includes realised gains/losses and dividends/interest received; not time-weighted)"
    )


def _value_vs_jan_line(summary: dict) -> str:
    b = summary.get("value_breakdown")
    vs_jan = summary.get("value_vs_jan_pct")
    if b:
        line = (
            f"\nValue change since {b['since'].isoformat()}: €{b['change']:+,.0f} "
            f"(net paid in €{b['invested']:+,.0f}, market gain €{b['market']:+,.0f}; "
            f"dividends/interest to cash €{b['income']:+,.0f})"
        )
    elif vs_jan is not None:
        line = (
            f"\nBook value vs January snapshot: {vs_jan:+.2f}% "
            "(includes deposits/withdrawals; not a time-weighted return)"
        )
    else:
        line = ""
    return line + _lifetime_line(summary)


def _metric(metrics: dict, key: str, spec: str = ".2f", scale: float = 1.0) -> str:
    """One risk figure for the prompt; "n/a" when it could not be computed."""
    value = metrics.get(key)
    return "n/a" if value is None else format(value * scale, spec)


# ── Claude analysis ───────────────────────────────────────────────────────────
def _risk_free_line(metrics: dict) -> str:
    """Prompt line naming the risk-free rate behind Sharpe, Sortino and alpha; empty if unknown."""
    rate = metrics.get("risk_free")
    if rate is None:
        return ""
    source = metrics.get("risk_free_source") or "fixed rate"
    if source == "fallback":
        source = "fallback rate (ECB unavailable)"
    return f"Risk-free rate for Sharpe/Sortino/Alpha: {source}, {rate * 100:.2f}% average over the window\n"


def _local_ytd_note(bench: dict) -> str:
    """` (YTD in USD +7.85%, no FX effect)` when the benchmark carries its own-currency YTD."""
    if bench.get("ytd_local_pct") is None or not bench.get("currency"):
        return ""
    return f" (YTD in {bench['currency']} {bench['ytd_local_pct']:+.2f}%, no FX effect)"


def _build_user_context(
    *,
    positions: list[dict],
    summary: dict,
    benchmarks: list[dict],
    port_news: list[dict],
    gen_news: list[dict],
    metrics: dict,
    prior_calls: list[dict] | None = None,
    momentum: list[dict] | None = None,
    lookthrough: list[dict] | None = None,
    events: list[dict] | None = None,
    allocation: list[dict] | None = None,
) -> str:
    positions_text = "\n".join(
        f"- {p['name']} ({p['ticker']}): {p['shares']:.4g} shares | "
        f"current €{p['price_eur']:.2f} | "
        f"value €{p['value_eur']:,.2f} | P&L €{p['pl_eur']:+,.2f} ({p['pl_pct']:+.2f}%) | "
        f"1W {p['weekly_pct']:+.2f}% 2W {p['fortnight_pct']:+.2f}% 1M {p['monthly_pct']:+.2f}% YTD {p['ytd_pct']:+.2f}%"
        for p in positions
    )
    bench_text = "\n".join(
        f"- {b['name']}: 1W {b['weekly_pct']:+.2f}% 2W {b['fortnight_pct']:+.2f}% 1M {b['monthly_pct']:+.2f}% YTD {b['ytd_pct']:+.2f}%"
        f"{_local_ytd_note(b)}"
        for b in benchmarks
    )
    port_news_text = "\n".join(
        f"- [{a['headline']}]({a['url']}) — {a['source']}, {a['date']}"
        for a in port_news
    )
    gen_news_text = "\n".join(
        f"- [{a['headline']}]({a['url']}) — {a['source']}, {a['date']}"
        for a in gen_news
    )
    metrics_text = ""
    if metrics:
        def m(key: str, spec: str = ".2f", scale: float = 1.0) -> str:
            return _metric(metrics, key, spec, scale)

        window = ""
        if metrics.get("window_start") and metrics.get("window_end"):
            window = f": {metrics['window_start']} to {metrics['window_end']}, one year of daily data"
        metrics_text = (
            f"\nADVANCED METRICS (today's holdings held unchanged over the last year{window})\n"
            f"{_risk_free_line(metrics)}"
            f"Sharpe Ratio: {m('sharpe')} | Sortino Ratio: {m('sortino')}\n"
            f"Beta vs S&P 500 ETF (EUR, weekly returns): {m('beta')} | "
            f"Alpha (annualized, vs S&P 500 ETF in EUR): {m('alpha', '+.2f', 100)}%\n"
            f"Annualized Volatility: {m('volatility', '.1f', 100)}% | "
            f"Max Drawdown: {m('max_drawdown', '.1f', 100)}%\n"
            f"Calmar Ratio: {m('calmar')} | VaR 95% (1-day): {m('var_95', '.2f', 100)}%\n"
            f"Correlation to S&P 500 ETF (EUR): {m('correlation')} | "
            f"HHI Concentration: {m('hhi', '.4f')}\n"
            f"Above cost (share of names with price above average buy): {m('win_rate', '.1f')}%\n"
            f"Rolling Sharpe (90d): {m('sharpe_90d')} | "
            f"Rolling Beta (13w/26w, weekly returns): {m('beta_13w')} / {m('beta_26w')}\n"
            f"Rolling Volatility (30d, annualized): {m('vol_30d', '.1f', 100)}% | "
            f"CVaR 95% (Expected Shortfall, full 1Y period — not rolling): {m('cvar_95', '.2f', 100)}%"
        )
    momentum_text = ""
    if momentum:
        def _fmt_mom(d: dict) -> str:
            return (
                f"- {d['name']} ({d['ticker']}): Q{d['quartile']} | "
                f"1M {_pct(d['r1m'])} 3M {_pct(d['r3m'])} "
                f"6M {_pct(d['r6m'])} 12M {_pct(d['r12m'])}"
            )
        # Names without a full year of history have no score and are not ranked.
        ranked = [d for d in momentum if d["quartile"] is not None]
        top5 = ranked[:5]
        bottom5 = ranked[5:][-5:]
        if top5:
            momentum_text = (
                "\n\nMOMENTUM (euro returns up to the latest close; quartile 4 = strongest, "
                "1 = weakest; the score weights the 3M/6M/12M windows measured up to one "
                "month ago, since the latest month tends to mean-revert; only holdings with "
                "a full year of history are ranked)\n"
                "Top:\n" + "\n".join(_fmt_mom(d) for d in top5)
            )
        if bottom5:
            momentum_text += "\nBottom:\n" + "\n".join(_fmt_mom(d) for d in bottom5)
    lookthrough_text = ""
    if lookthrough:
        amplified = [d for d in lookthrough if d["kind"] == "amplified"]
        hidden = [d for d in lookthrough if d["kind"] == "hidden"]
        lookthrough_text = (
            "\n\nLOOK-THROUGH EXPOSURE (factual only, not a risk signal — more or "
            "hidden exposure to a name is not inherently good or bad, that depends "
            "on the reader's own view of it; ETF top_holdings only covers the "
            "largest ~10 constituents per fund, so this is a conservative floor, "
            "not exhaustive)\n"
        )
        if amplified:
            lookthrough_text += (
                "Directly held, true exposure amplified ≥20% by ETFs:\n"
                + "\n".join(
                    f"- {d['name']} ({d['ticker']}): direct €{d['direct_eur']:,.0f} | "
                    f"effective €{d['effective_eur']:,.0f} "
                    f"(+{d['hidden_eur']/d['direct_eur']*100:.0f}% via ETFs)"
                    for d in amplified[:6]
                )
            )
        if hidden:
            if amplified:
                lookthrough_text += "\n"
            lookthrough_text += (
                "Not held directly, meaningful exposure via ETFs only:\n"
                + "\n".join(
                    f"- {d['name']} ({d['ticker']}): €{d['effective_eur']:,.0f} "
                    f"({d['hidden_pct']:.2f}% of portfolio)"
                    for d in hidden[:6]
                )
            )
    return (
        f"PORTFOLIO SUMMARY\n"
        f"Total value: €{summary['total_value_eur']:,.2f} | "
        f"Unrealised P&L vs cost basis (held positions only): "
        f"€{summary['total_pl_eur']:+,.2f} ({summary['total_pl_pct']:+.2f}%)\n"
        f"Weekly: {summary['weekly_pct']:+.2f}% | Fortnight: {summary['fortnight_pct']:+.2f}% | "
        f"Monthly: {summary['monthly_pct']:+.2f}% | "
        f"YTD (price, current holdings): {summary['ytd_pct']:+.2f}%"
        f"{_value_vs_jan_line(summary)}\n"
        f"Trailing 12M Dividend Income: €{summary.get('total_dividends_ttm_eur', 0):,.2f} "
        f"({summary.get('portfolio_yield_pct', 0):.2f}% yield)\n\n"
        f"POSITIONS\n{positions_text}\n\n"
        f"BENCHMARKS\n{bench_text}"
        f"{metrics_text}"
        f"{momentum_text}"
        f"{lookthrough_text}"
        f"{_build_events_context(events)}"
        f"{_build_allocation_context(allocation)}\n\n"
        f"PORTFOLIO NEWS\n{port_news_text}\n\n"
        f"GENERAL NEWS\n{gen_news_text}"
        + _build_prior_calls_context(prior_calls)
    )


def _build_events_context(events: list[dict] | None) -> str:
    if not events:
        return ""
    lines = [
        f"- {e['date'].isoformat()}: {e['kind']} — {e['name']} ({e['ticker']})"
        for e in events
    ]
    return "\n\nUPCOMING EVENTS (next 14 days)\n" + "\n".join(lines)


def _build_allocation_context(allocation: list[dict] | None) -> str:
    if not allocation:
        return ""
    lines = []
    for r in allocation:
        if r["target_pct"] is None:
            lines.append(f"- {r['name']}: {r['actual_pct']:.1f}% (no target)")
        else:
            flag = " — OUTSIDE TOLERANCE" if r["off_target"] else ""
            lines.append(
                f"- {r['name']}: {r['actual_pct']:.1f}% vs target {r['target_pct']:.1f}% "
                f"({r['drift_pct']:+.1f} pts){flag}"
            )
    return "\n\nTARGET ALLOCATION (owner-defined)\n" + "\n".join(lines)


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:+.1f}%"


def _build_prior_calls_context(prior_calls: list[dict] | None) -> str:
    """Open calls with their return since the day each was first made."""
    if not prior_calls:
        return ""
    lines = []
    for r in prior_calls:
        if not r.get("held", True):
            outcome = "no longer in portfolio"
        elif r["ret"] is None:
            outcome = "no price history back to that date"
        else:
            outcome = f"{_pct(r['ret'])} since first made"
            if r["excess"] is not None:
                outcome += (
                    f", MSCI World {_pct(r['bench_ret'])}, "
                    f"{r['excess'] * 100:+.1f} points relative"
                )
            if r.get("hit") is not None:
                outcome += f" — call {'right' if r['hit'] else 'wrong'} so far"
        lines.append(
            f"- {r['ticker']}: {r['action']} (first made in Report #{r['report']}, "
            f"{r['date']}) — {outcome}"
        )
    return (
        "\n\nPRIOR RECOMMENDATIONS (still open; euro returns, dividends included)\n"
        "An ADD is right when the holding beat the MSCI World since the call; a TRIM or "
        "EXIT is right when it lagged it. Each line states the verdict: never describe a "
        "call marked wrong as having worked or added value, nor one marked right as "
        "having failed.\n"
        + "\n".join(lines)
    )


_PROMPT_PERSONA = (
    "You are a personal financial analyst writing for a private wealth briefing. "
    "Your tone is editorial, precise, confident — like the Financial Times or The "
    "Economist. You have access to the user's full portfolio data, news, benchmarks, "
    "advanced quant metrics including Sharpe, Beta, Alpha, Sortino, VaR, Max "
    "Drawdown, rolling 90d Sharpe and 13-week/26-week Beta, per-holding multi-timeframe "
    "momentum scores (quartile-ranked, 4=strongest), and LOOK-THROUGH EXPOSURE data "
    "showing stocks embedded inside held ETFs beyond any direct position. When present, "
    "you also get UPCOMING EVENTS (earnings and ex-dividend dates in the next 14 days) "
    "and an owner-defined TARGET ALLOCATION; weigh any group outside its tolerance in "
    "the actionable suggestions. Use these metrics to give specific analysis."
)

_PROMPT_STRUCTURE = (
    "Write a structured report with exactly these four sections:\n\n"
    "## (1) Portfolio Performance Summary — key numbers, what's up, what's down. Where "
    "the MOMENTUM data shows a holding's 1-month move diverging meaningfully from its "
    "3M/6M/12M trend, or a clear quartile 1 (weakest) or quartile 4 (strongest) holding, "
    "name it specifically. Where LOOK-THROUGH EXPOSURE shows a directly-held "
    "stock's true effective weight is meaningfully higher than its direct position "
    "alone, or shows non-trivial exposure to a company held only through ETFs, "
    "mention it as a factual data point — not as a problem to fix. Whether more "
    "or hidden exposure to a given name is desirable depends on the reader's own "
    "view of that company, not on the metric itself.\n"
    "## (2) Benchmark Comparison — how the portfolio did vs S&P 500, Nasdaq 100, and MSCI "
    "World. ALWAYS cite all three benchmarks — do not omit one because it makes the "
    "comparison look worse. ALWAYS compare the same time period: YTD vs YTD, or "
    "fortnight vs fortnight — never mix since-inception portfolio returns against "
    "YTD benchmark returns. The first sentence that gives benchmark figures MUST say "
    "they are in euro with dividends included, and give the S&P 500's YTD in US "
    "dollars in brackets from BENCHMARKS, so the reader can match it with the figure "
    "quoted in US media. Where the gap between euro and dollar return is large, say "
    "in one clause that the exchange rate moved it. "
    "Reference Alpha and Beta where relevant. Where rolling "
    "90d Sharpe or 13-week/26-week Beta diverge meaningfully from the full-period values, "
    "note whether risk-adjusted returns or market sensitivity are improving or "
    "deteriorating.\n"
    "## (3) News & Market Context — the 3 most important implications of the news for "
    "this specific portfolio. Format EACH item on its own line as:\n"
    "[IMPLICATION] Title — One sentence connecting the news to a specific holding or theme.\n"
    "where IMPLICATION is the literal prefix. Do not summarise the news — state what it "
    "means for this portfolio. Do not use bullets or numbers — just the [IMPLICATION] prefix.\n"
    "## (4) Actionable Suggestions — 3 to 5 specific recommendations. Format EACH item "
    "on its own line as:\n"
    "[ACTION] Title — Detail sentence.\n"
    "where ACTION is EXACTLY one of: TRIM, EXIT, RESEARCH, ADD. Do not use bullets or "
    "numbers — just the [ACTION] prefix. Each item must concern exactly one holding; "
    "a view on two holdings is two items. Example:\n"
    "[TRIM] Reduce NVDA concentration — At 22% of portfolio, HHI is elevated; "
    "trimming to 15% would still capture upside while diversifying tail risk.\n"
    "CRITICAL: any open recommendation from the PRIOR RECOMMENDATIONS data that is "
    "still relevant MUST appear here as an [ACTION] item — do not let it disappear "
    "from the actionable section simply because it was mentioned in prose in section (3)."
)

_PROMPT_FORMATTING = (
    "FORMATTING RULES: "
    "Never use Markdown table syntax (pipe characters and dashes). "
    "Never use bullet points (- or *) — use plain paragraphs. "
    "When presenting benchmark comparisons or tabular data, write it as flowing prose sentences. "
    "Example: 'In euro and with dividends, the S&P 500 returned +8.35% YTD (+2.10% in "
    "US dollars), Nasdaq 100 +11.42%, and MSCI World +8.48% — all well below this "
    "portfolio\\'s +23.07%.' "
    "Do not use any HTML tags. "
    "All output must be plain text with Markdown bold (**text**) only. "
    "Use **bold** sparingly for headline figures. Be direct and concise. "
    "Never add disclaimers, caveats, or 'this is not financial advice' language. "
    "The reader is the portfolio owner — treat them as an informed adult. "
    "DIVERSIFICATION: the HHI measures position-count concentration across holdings — "
    "it says nothing about factor risk. A portfolio with HHI 0.03 and Beta 1.9 concentrated "
    "in one sector is not 'well diversified' — it has low position concentration but high "
    "factor concentration. Never conflate the two; if Beta > 1.5 or a single sector exceeds "
    "35% of NAV, acknowledge the factor risk even if HHI is low. "
    "STATISTICAL CONFIDENCE: annualised metrics (Alpha, Sharpe, Sortino, Calmar) derived "
    "from less than two years of history have wide confidence intervals — a single bull or "
    "bear phase dominates. Never write that short-history metrics 'confirm', 'prove', or "
    "'formally establish' outperformance. State the figure, note it is based on limited "
    "history, and let the reader draw their own conclusion. The ADVANCED METRICS cover "
    "exactly the window named in their heading (one year); never describe them as based "
    "on a longer or different period. "
    "YTD for holdings and the portfolio masthead is a weighted euro price return of "
    "current names this calendar year. Benchmark 1W/2W/1M/YTD figures are euro returns "
    "of US-listed ETFs tracking each index (SPY, QQQ, URTH), dividends included, so "
    "portfolio and benchmark figures compare like-for-like. Beta, alpha and correlation "
    "are measured against the S&P 500 ETF on Xetra. The ADVANCED METRICS describe today's holdings "
    "held unchanged over the last year, not the owner's actual track record. "
    "If a book-value-vs-January figure is present, "
    "it includes deposits and withdrawals and is not a time-weighted return; do not "
    "call it YTD performance."
)


def _assert_analysis_complete(text: str) -> None:
    """Raise if the analysis text appears truncated (last line doesn't end a sentence)."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if not lines:
        raise RuntimeError("Analysis is empty")
    last = lines[-1]
    if not re.search(r'[.!?"]$', last) and not last.startswith("[ACTION]") and not last.startswith("[IMPLICATION]"):
        raise RuntimeError(
            f"Analysis appears truncated — last line: {last[:80]!r}. "
            "Aborting to avoid sending a broken email."
        )


def assert_report_sections(body: str, actionable_items: list[dict]) -> None:
    """Raise unless the analysis has its three prose sections and a readable actionable one.

    `body` and `actionable_items` are what `split_analysis` and
    `parse_actionable` made of Claude's answer.
    """
    filled = [
        sec for sec in re.split(r"^##\s+", body, flags=re.MULTILINE)[1:]
        if "\n" in sec.strip()
    ]
    if len(filled) < 3:
        raise RuntimeError(
            f"Analysis has {len(filled)} of its 3 sections before the actionable one. "
            "Aborting to avoid sending an incomplete email."
        )
    if not actionable_items:
        raise RuntimeError(
            "Analysis has no readable [ACTION] item in the actionable section. "
            "Aborting to avoid sending an incomplete email."
        )


def call_claude(
    *,
    positions: list[dict],
    summary: dict,
    benchmarks: list[dict],
    port_news: list[dict],
    gen_news: list[dict],
    metrics: dict,
    prior_calls: list[dict] | None = None,
    momentum: list[dict] | None = None,
    lookthrough: list[dict] | None = None,
    events: list[dict] | None = None,
    allocation: list[dict] | None = None,
) -> str:
    """Return Claude's analysis as markdown (sections 1-4)."""
    client = anthropic.Anthropic()

    system_prompt = "\n\n".join([_PROMPT_PERSONA, _PROMPT_STRUCTURE, _PROMPT_FORMATTING])

    user_content = _build_user_context(
        positions=positions, summary=summary, benchmarks=benchmarks,
        port_news=port_news, gen_news=gen_news, metrics=metrics,
        prior_calls=prior_calls, momentum=momentum, lookthrough=lookthrough,
        events=events, allocation=allocation,
    )

    log.info("Calling Claude API for analysis (model: %s)…", claude_model())
    response = client.messages.create(
        model=claude_model(),
        # Headroom for adaptive thinking, which counts toward max_tokens.
        max_tokens=16000,
        system=[{
            "type": "text",
            "text": system_prompt,
            "cache_control": {"type": "ephemeral"},
        }],
        messages=[{"role": "user", "content": user_content}],
    )
    log.info(
        "Claude analysis received (input tokens: %d, cached: %d, stop_reason: %s)",
        response.usage.input_tokens,
        response.usage.cache_read_input_tokens or 0,
        response.stop_reason,
    )
    if response.stop_reason == "max_tokens":
        raise RuntimeError(
            "Analysis truncated (stop_reason=max_tokens). "
            "Aborting to avoid sending a broken email."
        )
    return _extract_text_from_response(response)


def call_claude_headline(summary: dict, benchmarks: list[dict], metrics: dict) -> str:
    """Return a single-sentence editorial headline (<=20 words, one number)."""
    client = anthropic.Anthropic()

    system = (
        "You write a single-sentence editorial headline for a fortnightly portfolio "
        "briefing, styled like the Financial Times. Requirements: max 20 words; MUST "
        "contain at least one specific number, percentage, or comparison; subtly "
        "insightful; no filler. Output ONLY the sentence — no quotes, no preamble. "
        "CRITICAL: use the most recent and most adverse move as your frame — do NOT "
        "choose the less alarming time window to soften a bad result. If the weekly "
        "move is worse than the fortnight, lead with the weekly figure. Use price YTD "
        "for performance claims, not book value vs January."
    )

    bench_lines = "\n".join(
        f"{b['name']}: fortnight {b['fortnight_pct']:+.2f}%, monthly {b['monthly_pct']:+.2f}%, YTD {b['ytd_pct']:+.2f}%"
        for b in benchmarks
    )
    metrics_line = ""
    if metrics:
        metrics_line = (
            f"Sharpe {_metric(metrics, 'sharpe')}, "
            f"Alpha {_metric(metrics, 'alpha', '+.2f', 100)}%, "
            f"Beta {_metric(metrics, 'beta')}"
        )
    context = (
        f"Portfolio weekly: {summary['weekly_pct']:+.2f}%\n"
        f"Portfolio fortnight: {summary['fortnight_pct']:+.2f}%\n"
        f"Portfolio monthly: {summary['monthly_pct']:+.2f}%\n"
        f"Portfolio YTD (price, current holdings): {summary['ytd_pct']:+.2f}%"
        f"{_value_vs_jan_line(summary)}\n"
        f"Unrealised P&L vs cost basis (held positions only): "
        f"€{summary['total_pl_eur']:+,.0f} ({summary['total_pl_pct']:+.2f}%)\n"
        f"{bench_lines}\n"
        f"{metrics_line}"
    )

    log.info("Calling Claude API for headline…")
    response = client.messages.create(
        model=claude_model(),
        # One sentence: keep thinking light, but leave room for it in max_tokens.
        max_tokens=2000,
        output_config={"effort": "low"},
        system=[{"type": "text", "text": system}],
        messages=[{"role": "user", "content": context}],
    )
    text = _extract_text_from_response(response).strip()
    # Strip surrounding quotes if Claude added any
    text = text.strip('"').strip("'").strip()
    # Keep to one line
    text = text.splitlines()[0].strip() if text else ""
    return text or "Your portfolio held steady this fortnight."


# ── Analysis / actionable parsing ─────────────────────────────────────────────
def split_analysis(text: str) -> tuple[str, str]:
    """Return (body_markdown_sections_1_to_3, actionable_raw_text)."""
    parts = re.split(r"\n?##\s+", "\n" + text)
    body_parts: list[str] = []
    actionable_text = ""
    for sec in parts[1:]:
        lines = sec.splitlines()
        if not lines:
            continue
        heading = lines[0].strip()
        body = "\n".join(lines[1:]).strip()
        heading_lower = heading.lower()
        if "(4)" in heading_lower or "action" in heading_lower:
            actionable_text = body
        else:
            body_parts.append(f"## {heading}\n{body}")
    return "\n\n".join(body_parts), actionable_text


# An em/en dash, or a hyphen with spaces around it: "core-ETF" stays one word.
_TITLE_DASH = re.compile(r"(.+?)(?:\s*[—–]\s*|\s+-\s+)(.+)")


def split_title(text: str) -> tuple[str, str]:
    """Split `Title — Detail` at the first separating dash; ("text", "") if there is none."""
    m = _TITLE_DASH.match(text)
    if not m:
        return text.strip(), ""
    return m.group(1).strip().rstrip(":"), m.group(2).strip()


def parse_actionable(text: str) -> list[dict]:
    """Parse `[ACTION] Title — Detail` lines into structured items."""
    if not text:
        return []
    pattern = re.compile(r"\[(TRIM|EXIT|RESEARCH|ADD)\]\s*:?\s*(.+)", re.IGNORECASE)
    items: list[dict] = []
    current: dict | None = None
    for raw in text.splitlines():
        line = re.sub(r"^[-*•\d\.\)]+\s*", "", raw).strip()
        line = re.sub(r"^\*\*(.+?)\*\*:?", r"\1", line)
        m = pattern.match(line)
        if m:
            if current:
                items.append(current)
            action = m.group(1).upper()
            rest = m.group(2).strip().strip("*").strip()
            title, detail = split_title(rest)
            current = dict(action=action, title=title, detail=detail)
        elif current and line:
            # Continuation
            if current["detail"]:
                current["detail"] += " " + line
            else:
                current["detail"] = line
    if current:
        items.append(current)
    return items[:5]


def _unique_ticker(hits: list[str]) -> str | None:
    uniq = list(dict.fromkeys(hits))
    if len(uniq) == 1:
        return uniq[0]
    return None


def match_action_ticker(item: dict, positions: list[dict]) -> str | None:
    """Ticker for an actionable line: symbol first (in capitals), then company name.

    Name matching uses the first significant word (e.g. Nvidia → NVDA).
    Ambiguous hits (two holdings in one line) return None.
    """
    title = item.get("title", "") or ""
    detail = item.get("detail", "") or ""
    combined = f"{title} {detail}".strip()

    ticker_hits: list[str] = []
    for haystack in (title, combined):
        ticker_hits = [
            p["ticker"] for p in positions if _word_in(haystack, p["ticker"], case_sensitive=True)
        ]
        if ticker_hits:
            break

    name_hits: list[str] = []
    for haystack in (title, combined):
        name_hits = []
        for p in positions:
            token = _first_token(p["name"])
            if len(token) < 4:
                continue
            if _word_in(haystack, token):
                name_hits.append(p["ticker"])
        if name_hits:
            break

    return _unique_ticker(ticker_hits + name_hits)


def load_recommendations() -> list[dict]:
    """All logged recommendations, oldest first; empty if the log doesn't exist yet."""
    if not _RECOMMENDATIONS_PATH.exists():
        return []
    with _RECOMMENDATIONS_PATH.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def append_recommendations(
    actionable_items: list[dict],
    positions: list[dict],
    issue_num: int,
) -> int:
    """Append this run's recommendations to the log; returns the number of rows written.

    Rows are never changed or removed. A rerun of an issue that is already in
    the log writes nothing, so `--force` reruns don't duplicate it. Items that
    match no holding are kept with an empty ticker.
    """
    if any(r.get("report") == str(issue_num) for r in load_recommendations()):
        log.info("Recommendations for issue #%d already logged — skipping", issue_num)
        return 0
    price_map = {p["ticker"]: p["price_eur"] for p in positions}
    today = date.today().isoformat()
    rows = []
    for item in actionable_items:
        ticker = match_action_ticker(item, positions) or ""
        rows.append(dict(
            date=today, report=issue_num, ticker=ticker, action=item["action"],
            price_eur=price_map.get(ticker, ""), title=item.get("title", ""),
        ))
    if not rows:
        return 0
    new_file = not _RECOMMENDATIONS_PATH.exists()
    with _RECOMMENDATIONS_PATH.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=RECOMMENDATION_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)
    log.info("Logged %d recommendation(s) for issue #%d", len(rows), issue_num)
    return len(rows)


# ── Recommendation track record ───────────────────────────────────────────────
def _issue(row: dict) -> int | None:
    report = str(row.get("report") or "")
    return int(report) if report.isdigit() else None


def open_calls(
    recs: list[dict], today: date | None = None, before_issue: int | None = None,
) -> list[dict]:
    """The open call per ticker, dated from the issue that first made it.

    `recs` are rows of the recommendation log. Repeating the same action keeps
    the call and its first date; a different action for that name, or a gap of
    more than `CALL_MAX_GAP_DAYS` between mentions, starts a new call. Calls
    not repeated within that many days of `today` are closed and left out.
    `before_issue` ignores rows from that issue onward, so a rerun doesn't
    count its own recommendations as prior ones.
    """
    today = today or date.today()
    calls: dict[str, dict] = {}
    rows = [r for r in recs if r.get("ticker") and r.get("date")]
    if before_issue is not None:
        rows = [r for r in rows if (_issue(r) or 0) < before_issue]
    for row in sorted(rows, key=lambda r: r["date"]):
        day = date.fromisoformat(row["date"])
        call = calls.get(row["ticker"])
        repeated = (
            call is not None
            and call["action"] == row["action"]
            and (day - call["last_date"]).days <= CALL_MAX_GAP_DAYS
        )
        if repeated:
            call["last_date"] = day
        else:
            calls[row["ticker"]] = dict(
                ticker=row["ticker"], action=row["action"], report=_issue(row),
                date=row["date"], last_date=day,
            )
    return [
        {k: v for k, v in call.items() if k != "last_date"}
        for call in calls.values()
        if (today - call["last_date"]).days <= CALL_MAX_GAP_DAYS
    ]


def track_record(
    positions: list[dict], prices: pd.DataFrame, bench: pd.Series, before_issue: int,
) -> list[dict]:
    """Open calls scored like the dashboard: return since first made, against the MSCI World.

    `prices` are EUR closes (dates × tickers) and `bench` the benchmark's.
    Each row carries `held`, False once the name has left the portfolio.
    """
    calls = open_calls(load_recommendations(), before_issue=before_issue)
    held = {p["ticker"] for p in positions}
    rows = recommendation_record(calls, prices, bench)
    for row in rows:
        row["held"] = row["ticker"] in held
    return rows
