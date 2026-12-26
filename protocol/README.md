# Archived evaluation plan

The authors froze [this protocol](prospective_protocol.json) locally on
November 22, 2026 for orders from December 2026 through November 2028.
It calls for a single evaluation after settlement. This directory contains
no prospective results and makes no claim of external registration.

The protocol preserves the original filenames and SHA-256 digests.
[Formulas](formulas.csv) and [signs](factor_directions.json) describe
the same 41 factors used in the release. [The code inventory](strategy_code_hashes.json)
identifies files from the historical development snapshot. Those paths and
the locked estimator path refer to that snapshot, which differs from the
reorganized Python package. The inventory does not contain the files themselves.

Run `python -m pytest tests/test_release.py` in the repository root to check
the protocol digest, its three locked inputs and the replay configuration.
