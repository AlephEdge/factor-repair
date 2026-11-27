Native NAV figure: existing curves only

Source:
possible_dir/补充实验/01_最大修复力度/results/daily_nav.csv
SHA256: 56887dcf8d1f048833c3684c1263e9cbd123f32f5f8735af3cadd9ba10e559e6

Selection: scope=paper46, six individual markets, columns A,B_0.5,M6_q_0.5.
The horizontal coordinate is the saved valuation_open field. The selected CSV
retains the original NAV values, including initial1onJuly1,2022. The paper46
window is July2022-April2026orderdates, with final valuations inMay2026.
The sourceexperiment already validated lambda0.5 against all18nativeaccounts.
This addition does not rerun accounts, aggregate returns or compound NAV.

format_existing_nav.py only selects and formats these existing curves in English.
To render the figure from the delivered subset, without any raw data or replays:
  python format_existing_nav.py --source existing_nav_selected.csv --out /path/to/output

The figure uses the same y-axis range in all six panels. Styles distinguish
A(graydashed), B(orange shortdashes), M6(tealsolid), with terminal markers.
existing_nav_provenance.json pins the original source and formatting script.
