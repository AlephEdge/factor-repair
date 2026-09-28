# Analysis scripts

The maintained reproduction path is orchestrated by `scripts/reproduce.py`.
Its current analysis steps are:

1. `build_repair_candidate_panel.py`
2. `evaluate_us_external.py`
3. `evaluate_market_specific_operations.py`
4. `evaluate_residual_typed_gp.py`
5. `audit_residual_typed_gp.py`

`evaluate_online_policy_portfolio.py` and `evaluate_typed_repair_gp.py`
provide shared replay utilities used by those steps. Other development
diagnostics and ablations remain in the local workspace but are excluded from
the public Git tree.
