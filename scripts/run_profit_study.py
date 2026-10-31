#!/usr/bin/env python3
"""Run the declared profit comparison with frozen development selections."""
from __future__ import annotations

import argparse
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts import run_profit_refinement as replay
from scripts.export_profit_refinement import snapshot_reference
from factor_repair.data_provider import DataProvider, file_record


def selected_parameters(record):
    selected = record.get('selected', {})
    if isinstance(selected, dict) and 'params' in selected:
        return selected['params']
    for key in ('parameters', 'params'):
        if key in record:
            return record[key]
    raise ValueError('Selection must declare frozen parameters')


def configured_methods(plan):
    methods = [method for method in plan['methods'] if method != 'condition']
    if set(methods) != set(replay.METHODS):
        raise ValueError('Declare the four experimental methods and condition reference')
    return {method: (plan['method_modules'][method], plan['selection_files'][method])
            for method in methods}


def run(plan, output, *, methods=None, markets=None, develop=False):
    """Causal fitting is delegated unchanged to each declared adapter.

    The immutable reference is captured before publication. The legacy replay
    summary is not used: assembly compares the completed accounts with that
    reference, independently of whichever experiment is currently public.
    """
    output = Path(output).resolve()
    reference = ROOT / plan['reference']
    snapshot_reference(ROOT / 'results', reference)
    declared = configured_methods(plan)
    retained = set(plan.get('retained_reference_methods', []))
    _active = {method: record for method, record in declared.items() if method not in retained}
    chosen = list(methods or _active)
    if set(chosen) & retained:
        raise ValueError('Requested method retains a frozen reference version; use its original protocol to refit')
    chosen_markets = list(markets or plan['markets'])
    if not set(chosen) <= set(declared) or not set(chosen_markets) <= set(plan['markets']):
        raise ValueError('Unknown method or market')
    for method in chosen:
        _, path = declared[method]
        if develop or not (ROOT / path).exists():
            search = plan['development_searches'][method]
            subprocess.run([sys.executable, str(ROOT / search)], cwd=ROOT, check=True)
    provider = DataProvider(ROOT)

    def selection_for(method):
        name, path = declared[method]
        record = json.loads((ROOT / path).read_text())
        return import_module(name), selected_parameters(record), record, file_record(ROOT / path, ROOT)

    # The replay implementation, checkpoint guards, signal evaluation and
    # execution assumptions are unchanged; only declared adapter loading varies.
    original_loader = replay.selection_for
    try:
        replay.selection_for = selection_for
        for market in chosen_markets:
            for method in chosen:
                directory = plan.get('method_run_directories', {}).get(method)
                target = ROOT / directory if directory else output
                replay.replay(method, market, provider, target)
    finally:
        replay.selection_for = original_loader


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=ROOT / 'configs/profit_refinement.json')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--methods', nargs='+', choices=list(replay.METHODS))
    parser.add_argument('--markets', nargs='+')
    parser.add_argument('--develop', action='store_true', help='recompute the fixed development searches')
    parser.add_argument('--run-only', action='store_true', help='leave publication to the separate exporter')
    args = parser.parse_args(argv)
    plan = json.loads(args.plan.read_text())
    output = args.output or ROOT / plan['run_directory']
    run(plan, output, methods=args.methods, markets=args.markets, develop=args.develop)
    if not args.run_only:
        from scripts.export_profit_refinement import export
        export(output, ROOT / 'results', reference=ROOT / plan['reference'], plan=plan)


if __name__ == '__main__':
    main()
