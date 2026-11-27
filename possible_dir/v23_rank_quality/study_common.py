"""Shared, frozen input cache for the three cap10 research lines."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PLAN = json.loads((ROOT/'configs/unified_benchmark.json').read_text())
C = json.loads((HERE/'protocol.json').read_text())
MARKETS = list(PLAN['markets'])
OUT = ROOT/'runs/v23_rank_quality'
NAMES = {1:'v23_rank_quality', 2:'v24_execution_confirmation', 3:'v25_risk_budget'}


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


v18 = module('v23_native_helpers', HERE.parent/'v18_decision_lifetime/diagnose.py')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def source_fingerprint(market):
    return {'native_inputs': v18.fingerprint(PLAN, market),
            'protocol': sha(HERE/'protocol.json'), 'common': sha(__file__),
            'native_daily': sha(ROOT/f'runs/v20_repair_necessity/{market}/baseline_daily.parquet'),
            'group_definition': sha(HERE.parent/'factor_groups/groups.py')}


def folders(line):
    return ROOT/'runs'/NAMES[line], HERE.parent/NAMES[line]


def native_daily(market):
    import pandas as pd
    d = pd.read_parquet(ROOT/f'runs/v20_repair_necessity/{market}/baseline_daily.parquet')
    return d[d.cap==10].copy()
