# Six-market result bundle

The current results cover S&P500, Nasdaq100, CSI300, STAR50, SSE50 and CSI1000 from January 2020 through May 2026. STAR50 begins at publication in July 2020. Each market uses the same 41 five-day Alpha158 factors, costs and portfolio proportions. Results are reported separately for each universe. All six use the same last-two-completed-quarter condition selector.

[Full report](summary.md) · [Main figure](main_result.png)

- `performance.csv`: net return, annual return, benchmark-relative return, risk, cost and turnover.
- `daily.csv` and `quarterly.csv`: continuous account series and quarterly gains against original factors.
- `factor_performance.csv` and `factor_summary.csv`: individual factor results and counts.
- `base_operations.csv`, `operations.csv`, `decisions.csv`: transparent base choices, residual decisions and deployed formulas.
- `program_catalog.csv` and `gp_search_log.csv`: GP programs and available generation traces. CSI1000 was recovered from emitted selections and verified saved states; its generation trace is unavailable, as recorded in the audit.
- `quarter_robustness.csv`: exploratory quarter bootstrap, without multiple-testing correction; partial quarters excluded.
- `protocol.json`, `factor_directions.json`, `equivalence_audit.json`: settings, data quality and completed replay checks.
- `main_result.png` / `.svg`: one six-panel cumulative-net-return comparison, in percentages.
- `manifest.json`: SHA256 and sizes of every exported evidence file.

Raw prices, stock-level panels, saved portfolio states and caches remain local. These are development/transfer replays with public-data limitations, not untouched confirmation results.

Refresh from a complete local run with `python scripts/reproduce.py --artifacts`.
