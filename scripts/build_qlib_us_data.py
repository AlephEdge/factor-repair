#!/usr/bin/env python3
"""Build auditable US cross-market panels from Qlib's public daily snapshot."""
from __future__ import annotations

import argparse
from pathlib import Path

from factor_repair.research_data import prepare_qlib_us_data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--archive', type=Path,
        default=Path('data/vendor/qlib-us-v2/qlib_data_us_1d_latest.zip'))
    parser.add_argument(
        '--output', type=Path,
        default=Path('data/research_us_alpha158_common41_v1'))
    parser.add_argument('--markets', nargs='+', choices=['sp500', 'nasdaq100'],
                        default=['sp500'])
    parser.add_argument('--start', default='2010-01-01')
    parser.add_argument('--end', default='2025-12-31')
    args = parser.parse_args()
    prepare_qlib_us_data(args.archive, args.output, tuple(args.markets),
                         args.start, args.end)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
