# Analysis utilities

The current entry point is `scripts/run_unified_study.py`, orchestrated by `scripts/reproduce.py`.

The unified runner reuses `evaluate_market_specific_operations.py` (four condition definitions), `evaluate_online_policy_portfolio.py` (continuous replay), `evaluate_residual_typed_gp.py` (protected residual GP) and `evaluate_typed_repair_gp.py` (quarter views). Other files here support these dependencies or earlier diagnostics; they do not select the current public result.
