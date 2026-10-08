#!/usr/bin/env python3
"""Check or reproduce the maintained six-market experiment and public bundle."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]

def run(*args):
    env=os.environ.copy()
    env.setdefault('MPLCONFIGDIR','/tmp/quantaleph-matplotlib')
    env.setdefault('XDG_CACHE_HOME','/tmp/quantaleph-cache')
    subprocess.run([sys.executable,*args],cwd=ROOT,env=env,check=True)

def check():
    plan=json.loads((ROOT/'configs/unified_benchmark.json').read_text())
    missing=[]
    for market in plan['markets']:
        directory=ROOT/plan['data_root']/'panels'/market
        ready=(directory/'quality.json').exists() and bool(list(directory.glob('panel-*.parquet')))
        print(market, 'ready' if ready else 'missing panel')
        if not ready:missing.append(market)
    if missing:raise SystemExit('Prepare data using data/README.md: '+', '.join(missing))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--check',action='store_true')
    modes.add_argument('--all',action='store_true',help='run all six prepared markets, then export')
    modes.add_argument('--artifacts',action='store_true',help='export a completed local replay')
    args=p.parse_args()
    if args.all:
        check();run('scripts/run_unified_study.py','--resume')
    if args.all or args.artifacts:
        run('scripts/summarize_unified_study.py');run('scripts/export_public_results.py')
    else:check()

if __name__=='__main__':main()
