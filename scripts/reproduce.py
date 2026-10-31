#!/usr/bin/env python3
"""Check or reproduce the common five-method experiment and result tables."""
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
    p.add_argument('--plan',help='experiment plan for --all; defaults to the published experiment')
    p.add_argument('--output',type=Path,help='local run directory to execute or export')
    args=p.parse_args()
    if args.plan is None:
        published=ROOT/'results/method_protocol.json'
        current=json.loads(published.read_text()).get('plan',{}) if published.exists() else {}
        args.plan=current.get('configuration', 'configs/method_refinement.json'
            if current.get('independent_refinement') else 'configs/method_comparison.json')
    destination=args.output
    plan_path=ROOT/args.plan
    selected_plan=json.loads(plan_path.read_text()) if plan_path.exists() else {}
    if destination is None and selected_plan.get('profit_refinement'):
        destination=Path(selected_plan['run_directory'])
    if destination is None and args.all:
        plan=json.loads(plan_path.read_text())
        destination=Path(plan.get('run_directory', 'runs/method_refinement'
            if plan.get('independent_refinement') else 'runs/method_comparison'))
    if destination is None:
        manifest=ROOT/'results/manifest.json'
        source=json.loads(manifest.read_text()).get('source','') if manifest.exists() else ''
        destination=Path(source) if source.startswith('runs/') else Path('runs/method_comparison')
    if args.all:
        check()
        if selected_plan.get('profit_refinement'):
            run('scripts/run_profit_study.py','--plan',args.plan,'--output',str(destination),'--run-only')
        else:
            run('scripts/run_method_comparison.py','--plan',args.plan,'--output',str(destination))
    if args.all or args.artifacts:
        if selected_plan.get('profit_refinement'):
            run('scripts/export_profit_refinement.py','--plan',args.plan,'--source',str(destination))
            return
        comparison=ROOT/destination/'protocol.json'
        if comparison.exists() and json.loads(comparison.read_text()).get('complete'):
            run('scripts/export_method_comparison.py','--source',str(destination))
        else:
            raise SystemExit(f'Comparison is missing or incomplete: {destination}; no results exported')
    else:check()

if __name__=='__main__':main()
