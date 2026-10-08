# Configurations

`unified_benchmark.json` is the current six-market plan: dates, providers, universes, common factor count, portfolio proportions and costs.

`factor_repair_us.json` supplies the shared 41 observable factor definitions and evaluator defaults. `factor_repair_cn.json` and `us_external_protocol.json` are dependencies of retained data/replay utilities; their old date ranges do not control the unified experiment.

The maintained path is `scripts/reproduce.py`. No LLM or API credential is used for repair.
