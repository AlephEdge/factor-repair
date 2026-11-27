#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
.venv/bin/python -m pytest -q possible_dir/v23_rank_quality/test_research.py
.venv/bin/python possible_dir/v23_rank_quality/prepare.py --resume
.venv/bin/python possible_dir/v23_rank_quality/audit.py --inputs
.venv/bin/python possible_dir/v23_rank_quality/run_research.py --line 1 --resume
.venv/bin/python possible_dir/v23_rank_quality/audit.py --line 1
.venv/bin/python possible_dir/v23_rank_quality/report.py --line 1
