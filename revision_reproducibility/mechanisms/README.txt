Mechanism follow-up for the major revision, 2026-11-22

Source repository was read-only; outputs are in this directory. No portfolio parameter
was selected by searching the outcomes of this follow-up. It is nevertheless a
retrospective explanatory experiment using history already seen during development.

Reproduce the additional replay (one worker, no BLAS oversubscription):
  PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python static_strength_replay.py
Then extract archived comparisons and compute the unified mechanism inference:
  PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python extract_and_analyze.py

The scripts accept QUANTALEPH_ROOT as an environment variable. On another machine,
point it to the same complete data/source snapshot before running them; the
original local repository path is retained only as the default.

All numeric main-text inference should use mechanism_revision_inference.csv:
  46 complete order-months, July2022-April2026;
  50,000 synchronous circular resamples in blocks of3 and6months;
  six contrasts, Bonferroni36for market-specific and separate6for equal-universe;
  seed2026112203+blocklength. Pointwise and adjusted intervals are both provided.
These families cover the listed revision comparisons, not earlier specification search.

The first3 contrasts use original native-inception accounts:
  M6 native minus M2 native;
  M6 native minus M2 with total coefficient strength borrowed from M6;
  M6 native minus M2 with fixed coefficient L1=1 using ONLY20-day inputs.
The last3 contrasts start from the same July2022 M6 state:
  dynamicM6 L1=1 minus dynamicM2 L1=1;
  dynamicM6 L1=1 minus staticM6 L1=1;
  dynamicM2 L1=1 minus staticM2 L1=1.

For a dimension subset D, let w_D(t) contain only that subset's original quarterly
raw coefficients. Native-effective u_D(t)=w_D(t)/max(1,||w_D(t)||1).
Dynamic fixed-strength coefficients are w_D(t)/||w_D(t)||1.
The static vector is the mean of u_D(t) over ONLINE sessions before2022-07-01,
then normalized ONCE to L1=1 and frozen. It is NOT the average of unit vectors.
Zero-vector cases would receive zero repair; no such cases occur after activation.
Both rules use lambda0.5, identical costs/execution, and daily stock characteristics.
The shared budget does not equalize the cross-sectional tilt dispersion or risk.

Existing quarter-state controls are extracted for2022Q3-2026Q1 (15quarters,90market-quarters).
Every branch clones native B cash/holdings before EACH quarter and is compared only
within that quarter. Never compound these reset branches into a multi-quarter NAV.

Archived eight-contrast intervals are retained in archived_mechanism_inference.csv
to explain the previous draft. Do not mix their family-size8/48values with the new
six-contrast family without labeling the different comparison sets.

Integrity checks:
All6new replay markets reproduce nativeM6's saved daily net, benchmark, excess,
turnover and costs with maximum absolute error0. Cloned initial states match exactly;
no voluntary exit limit is exceeded; all4control coefficient L1budgets equal1 within
floating-point precision throughout activation. Each market manifest records input
and output hashes. Monthly nativeM6 returns are independently compared with the
archived mechanism monthly CSV before any inference.
