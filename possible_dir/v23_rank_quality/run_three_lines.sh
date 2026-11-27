#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
.venv/bin/python -m pytest -q possible_dir/v23_rank_quality/test_research.py
.venv/bin/python possible_dir/v23_rank_quality/prepare.py --resume
.venv/bin/python possible_dir/v23_rank_quality/audit.py --inputs
for line in 1 2 3; do
  .venv/bin/python possible_dir/v23_rank_quality/run_research.py --line "$line" --resume
  .venv/bin/python possible_dir/v23_rank_quality/audit.py --line "$line"
  .venv/bin/python possible_dir/v23_rank_quality/report.py --line "$line"
done
.venv/bin/python possible_dir/v23_rank_quality/summarize.py
