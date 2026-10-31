#!/usr/bin/env python3
"""Fit five methods once, then evaluate their saved signals uniformly."""
import os
# Process-local numerical runtime settings, before importing numeric libraries.
for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[name] = '2'
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from factor_repair.method_comparison import run

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan')
    p.add_argument('--markets', nargs='+')
    p.add_argument('--output', type=Path)
    p.add_argument('--no-resume', action='store_true')
    args = p.parse_args()
    if args.plan is None:
        published = ROOT/'results/method_protocol.json'
        current = json.loads(published.read_text()).get('plan', {}) if published.exists() else {}
        args.plan = current.get('configuration', 'configs/method_refinement.json'
            if current.get('independent_refinement') else 'configs/method_comparison.json')
    plan = json.loads((ROOT/args.plan).read_text())
    default_run = plan.get('run_directory',
        'runs/method_refinement' if plan.get('independent_refinement') else 'runs/method_comparison')
    destination = (ROOT/args.output).resolve() if args.output else ROOT/default_run
    destination.mkdir(parents=True, exist_ok=True)
    (destination/'environment.json').write_text(json.dumps(dict(
        python=sys.version, packages={name: version(name) for name in
            ['numpy', 'pandas', 'scipy', 'scikit-learn', 'torch', 'pyarrow']},
        numerical_environment={name: os.environ.get(name) for name in
            ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'KMP_DUPLICATE_LIB_OK']}), indent=2)+'\n')
    print(run(ROOT, args.plan, markets=args.markets, resume=not args.no_resume,
              output=destination), flush=True)
