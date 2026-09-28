# Public result bundle

This directory is the small, source-control-safe snapshot of the formal
development replay.  The raw market data, saved portfolio states, search
caches, and historical model conversations remain outside Git.

The primary comparison is the complete constrained repair policy `F` against
the untouched factor policy `A`.  The fixed market-state anchor `B` remains in
the files as a mechanism ablation, so the residual search increment `F-B` can
be separated from the full pipeline result.

| Country | Original `A` | Final `F` | `F-A` | Block-bootstrap 95% interval for relative wealth |
|---|---:|---:|---:|---:|
| China | -11.7932% | -7.7794% | +4.0138pp | [-13.217%, +21.565%] |
| US | +58.9814% | +71.3259% | +12.3445pp | [-1.060%, +20.559%] |

Both intervals cross zero.  These are development replays, not independent
confirmatory results.

## Files

- `performance.csv`: full-period return, risk, turnover, and cost metrics.
- `quarterly.csv`: country-policy returns by quarter.
- `operations.csv`: the deployed relative GP program and its causal history
  score for each quarter.
- `decisions.csv`: the expression applied to each factor and universe.
- `program_catalog.csv` and `gp_search_log.csv`: legal programs and the search
  trace.
- `robustness.csv`: country-level concentration and matched block-bootstrap
  diagnostics for both `F-A` (primary) and `F-B` (mechanism).
- `universe_robustness.csv`: the same comparisons for each of the four stock
  universes.
- `quarter_robustness.csv`: cumulative quarterly relative-wealth paths.
- `protocol.json` and `equivalence_audit.json`: frozen settings and replay
  equivalence checks, with workstation paths removed.
- `daily.csv`: daily account series used to reconstruct the main figure.
- `main_result.png`: the maintained `F-A` figure.
- `manifest.json`: SHA256 and byte size for the exported machine-readable
  inputs and audits.

Refresh this bundle from a completed local replay with:

```bash
.venv/bin/python scripts/reproduce.py --artifacts
```
