#!/usr/bin/env python3
"""Build the pinned QuantaAlpha research panel, including 3/10-day internal variants."""
from __future__ import annotations

import argparse
from pathlib import Path

from factor_repair.research_data import prepare_author_data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, default=Path("data/vendor/quantaalpha/cn_data.zip"))
    parser.add_argument(
        "--output", type=Path,
        default=Path("data/research_cn_alpha158_3d5d10d_v3"))
    parser.add_argument("--start", default="2015-10-01")
    parser.add_argument("--end", default="2025-12-31")
    args = parser.parse_args()
    prepare_author_data(args.archive, args.output, args.start, args.end)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
