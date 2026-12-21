# portfolioAgent — CLAUDE.md

## Project
**Portfolio Email Agent** — sends an HTML portfolio report every other Saturday.
Stack: Python · yfinance · NewsAPI · Anthropic Claude · Gmail SMTP

## Key files
| File | Purpose |
|---|---|
| `agent.py` | CLI: schedule, orchestration, Gmail send |
| `market.py` | FX, prices, benchmarks, events, allocation drift |
| `history.py` | `data/history.csv`: append a day's row, portfolio index (recent rows recomputed each run), value change since the first row |
| `charts.py` | Matplotlib charts for the email; sector, region and currency exposure |
| `portfolio_io.py` | Loads `data/` files (portfolio, targets, cashflows, unmapped ISINs) and the send cadence |
| `metrics.py` | Sharpe/beta/momentum/look-through; risk-free rate = ECB deposit rate averaged per window (`RISK_FREE_RATE` overrides) |
| `dashboard.py` | CLI: builds the interactive dashboard `output/dashboard.html` (prices only, no Claude) |
| `analytics.py` | Pure backtest/risk/XIRR calculations for the dashboard |
| `templates/dashboard.html` | Dashboard layout and JS (Plotly); data injected as JSON |
| `news.py` | NewsAPI + Haiku relevance filter |
| `claude_report.py` | Claude analysis, headline, recommendation log and track record |
| `email_html.py` | HTML email builder |
| `theme.py` | Shared colours for charts and email |
| `holdings.py` | Shared by all imports: `Holding`, ISIN → ticker resolution, writes `data/portfolio.csv` and `data/unmapped_isins.json`. A new broker only needs to produce a list of `Holding` |
| `import_traderepublic.py` | Replays the Trade Republic transaction export → `data/portfolio.csv` (FIFO buy price without fees) and `data/cashflows.csv`; `--reconcile` compares with a Finanzfluss export. Stops on unknown booking types instead of guessing |
| `update_holdings.py` | One command for both sources: newest Trade Republic or Finanzfluss export in Downloads or `data/` (recognised by its columns) → converts it → shows position changes → after a yes, uploads only the three result files to the data repo |
| `import_portfolio.py` | Equal alternative: converts Finanzfluss export CSV → `data/portfolio.csv` |
| `import_cashflows.py` | Alternative: reduces the Finanzfluss transactions export → daily `data/cashflows.csv` (only invested, dividends and one-off order count; private spending stays local) |
| `paths.py` | `DATA_DIR` (`data/`) and `OUTPUT_DIR` (`output/`) — all file locations hang off these; override with `PORTFOLIO_DATA_DIR` / `PORTFOLIO_OUTPUT_DIR` |
| `tools/` | `newest_holdings.py` (used by both workflows: picks the holdings file committed last); `make_demo_data.py` (synthetic portfolio in `docs/demo/`) and `readme_screenshots.py` (Playwright → `docs/images/`) — README screenshots never use real data |
| `data/` | All personal files, gitignored except `*.example`: `tr_transactions.csv` (raw Trade Republic export with all private spending, **never leaves this machine**), `finanzfluss_transactions.csv` (same: private spending, never uploaded), `finanzfluss_export.csv`, `portfolio.csv`, `history.csv`, `recommendations.csv` (append-only log of every recommendation; the prompt, the email's track record and the dashboard all read it), `cashflows.csv`, `isin_map.json`, `targets.json`, `dashboard_note.txt` (optional caveat shown on the dashboard), `last_sent.txt` (date of the last sent issue; later runs that weekend skip the email, a run delayed into Sunday sends only if Saturday did not) |
| `output/` | `agent.log`, `preview.html`, `dashboard.html` (gitignored) |
| `.env` | API keys and Gmail credentials (never commit) |
| `requirements.txt` | Python dependencies |
| `ruff.toml` | Lint rules; CI runs `ruff check .` before `pytest -q` |

## Workflow — updating holdings
**Short way, both sources:** save the export to Downloads and run `python update_holdings.py` (converts, shows the changes, asks before uploading). For Finanzfluss also save the transactions export, otherwise `cashflows.csv` stays as it is.

**By hand, Trade Republic:**
1. Trade Republic app → Service → Kontoauszüge → Transaktionsexport (full history) → save as `data/tr_transactions.csv`. It contains all card payments: never commit, upload or print it
2. Add any new ISIN overrides to `data/isin_map.json` (copy from `data/isin_map.json.example` if it doesn't exist yet — gitignored, never commit)
3. Run: `python import_traderepublic.py --input data/tr_transactions.csv` (writes `portfolio.csv`, `unmapped_isins.json` and `cashflows.csv` in `data/`)
4. Verify `data/portfolio.csv` looks correct
5. Test: `python agent.py --force --preview`
6. Upload only `portfolio.csv`, `unmapped_isins.json` and `cashflows.csv` to the data repo (the data repo itself stays flat; the workflow copies its files into `data/`). If `finanzfluss_export.csv` is there too, the workflows use whichever of the two was committed last (`tools/newest_holdings.py`), so switching sources only takes an upload

An unknown booking type stops the import. Look up what it does, then add it to the type sets at the top of `import_traderepublic.py` with a synthetic test.

**By hand, Finanzfluss:**
1. Export from Finanzfluss → save as `data/finanzfluss_export.csv`
2. Run: `python import_portfolio.py --input data/finanzfluss_export.csv`
3. Optional: export account transactions as `data/finanzfluss_transactions.csv` (gitignored, contains private spending — never upload it), run `python import_cashflows.py --input data/finanzfluss_transactions.csv`, upload only `data/finanzfluss_export.csv` and `data/cashflows.csv` to the data repo

Both imports exit without rewriting `data/portfolio.csv` when a number in the export is unreadable or OpenFIGI stays unreachable or keeps returning fewer results than ISINs; rerun them rather than editing the CSV by hand.

## ISIN map rules
- Resolution priority: `data/isin_map.json` overrides (gitignored, personal) → OpenFIGI bulk API (Bloomberg, free, 100 ISINs per call) → yfinance Search API (slow, unreliable — last resort)
- `isin_map.json` exists to correct cases where OpenFIGI picks the wrong exchange listing (e.g. London vs. Xetra). Irish and Luxembourg UCITS ETFs prefer Xetra (`GY`) over London (`LN`) so Yahoo tickers match the EUR listing you actually hold.
- `update_holdings.py` and the imports resolve tickers locally with `data/isin_map.json`. The copy in the private `portfolio-agent-data` repo only matters when the workflows convert a raw `finanzfluss_export.csv` — keep both in sync in that case
- Zertifikate/OS positions are always excluded
- Positions with `Anzahl = 0` are skipped (sold/zero positions kept for history)

## Commit style
Conventional Commits: `type(scope): description`
Examples: `feat(import): add Fluence Energy ISIN`, `fix(agent): handle missing ticker`

## Session logs
Stored in `.claude/sessions/YYYY-MM-DD-slug.md`
Run `/session-start` at the beginning of each session.
Run `/session-end` at the end to write the handoff log.



