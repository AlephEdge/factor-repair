#!/usr/bin/env python3
"""Evaluate saved final signals; no experiment or model is run here."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]

import pandas as pd
from factor_repair.data_provider import DataProvider, file_record
from factor_repair.signal_evaluation import ExecutionSettings, evaluate_signals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--market', required=True)
    parser.add_argument('--start', required=True)
    parser.add_argument('--end', required=True, help='last date of the settled evaluation period')
    parser.add_argument('--signals', action='append', required=True, metavar='NAME=FILE',
                        help='wide CSV/parquet: date, asset, and final score columns; repeat per method')
    parser.add_argument('--output', type=Path, default=ROOT/'runs/signal_evaluation')
    args = parser.parse_args()
    provider = DataProvider(ROOT)
    data = provider.load(args.market, start=args.start, end=args.end, factors=[], features=[])
    signals, sources = {}, {}
    for entry in args.signals:
        name, separator, filename = entry.partition('=')
        if not separator or not name or name in signals:
            parser.error('--signals requires unique NAME=FILE entries')
        path = Path(filename).resolve()
        if path.suffix == '.parquet':
            signals[name] = pd.read_parquet(path)
        elif path.suffix == '.csv':
            signals[name] = pd.read_csv(path, dtype={'asset': str})
        else:
            parser.error('Signal files must be CSV or parquet')
        sources[name] = file_record(path, path.parent)
    result = evaluate_signals(data.execution, signals,
        ExecutionSettings.from_plan(provider.plan, args.market),
        outcomes=data.outcomes, settled_through=args.end)
    args.output.mkdir(parents=True, exist_ok=True)
    result.daily.to_csv(args.output/'daily.csv', index=False)
    result.performance.to_csv(args.output/'performance.csv', index=False)
    result.prediction.to_csv(args.output/'prediction.csv', index=False)
    result.protocol.update(data=data.provenance, signal_files=sources,
        evaluation_sources=[file_record(ROOT/name, ROOT) for name in [
            'scripts/evaluate_signals.py', 'src/factor_repair/signal_evaluation.py',
            'src/factor_repair/execution.py', 'src/factor_repair/evaluation.py']])
    (args.output/'protocol.json').write_text(json.dumps(result.protocol, indent=2)+'\n')
    print(result.performance.to_string(index=False))
    print(f'Written evaluation to {args.output}')


if __name__ == '__main__':
    main()
