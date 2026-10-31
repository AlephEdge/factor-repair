#!/usr/bin/env python3
"""Export the original and simple-B six-market replay without raw stock data."""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / 'runs/unified_six_markets'
DEFAULT_OUTPUT = ROOT / 'results'

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _header(path: Path) -> set[str]:
    first = path.open(encoding="utf-8").readline().rstrip("\r\n")
    return set(first.split(","))


def _portable_string(value: str) -> str:
    """Replace repository-local absolute paths with repository-relative ones."""
    root = str(ROOT.resolve())
    value = value.replace(root + "/", "")
    if value == root:
        return "."
    # Do not publish a workstation path if a later protocol gains one outside
    # the repository.  Preserve its basename so the field remains useful.
    if value.startswith("/") or re.match(r"^[A-Za-z]:[\\/]", value):
        return f"<local-path>/{Path(value).name}"
    return value


def _portable_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _portable_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_portable_json(item) for item in value]
    if isinstance(value, str):
        return _portable_string(value)
    return value


def export(source: Path, output: Path) -> None:
    sys.path.insert(0,str(ROOT))
    from scripts.run_unified_study import input_fingerprint
    from scripts.summarize_unified_study import maintained_accounts, summarize
    source=source.resolve(); output=output.resolve()
    plan=json.loads((ROOT/'configs/unified_benchmark.json').read_text())
    directions=json.loads((source/'factor_directions.json').read_text())['directions']
    manifest=json.loads((source/'manifest.json').read_text())
    if set(manifest['completed_markets'])!=set(plan['markets']) or manifest['missing_markets']:
        raise ValueError('All six markets must finish before public export')
    protocols={}
    for market in plan['markets']:
        protocol=json.loads((source/market/'protocol.json').read_text())
        if protocol['input_fingerprint']!=input_fingerprint(plan,market,directions):
            raise ValueError(f'{market}: data/code fingerprint has changed; rerun first')
        if not protocol['continuous_replay_verified'] or len(protocol['config']['factors'])!=41:
            raise ValueError(f'{market}: incomplete replay audit')
        protocols[market]=protocol
    output.mkdir(parents=True,exist_ok=True)
    files=[]
    for name in ['daily.csv','performance.csv','quarterly.csv']:
        maintained_accounts(pd.read_csv(source/name)).to_csv(output/name,index=False)
        files.append(name)
    tables=[]
    for market in plan['markets']:
        table=pd.read_csv(source/market/'base_operations.csv')
        table['market']=market
        tables.append(table)
    pd.concat(tables,ignore_index=True).to_csv(output/'base_operations.csv',index=False)
    files.append('base_operations.csv')
    files.extend(summarize(source,output))
    audits={'status':'passed','markets':{m:{'input_fingerprint_matches':True,
        'continuous_replay_verified':True} for m in plan['markets']}}
    data_root=ROOT/plan['data_root']
    sources={str(path.relative_to(data_root)):json.loads(path.read_text()) for path in [
        *sorted(data_root.glob('*sources.json')),*sorted((data_root/'membership').glob('*sources.json'))]
        if path.is_file()}
    # Publish the settings that actually affect A/B, rather than inherited
    # settings of retired search experiments in the historical source record.
    config_fields={'factors','factor_formulas','features','horizon','periods_per_year',
        'execution','terminal_normalization','topk','n_drop','buy_cost_bps',
        'sell_cost_bps','investment_fraction','risk_free_annual_rate'}
    protocol_fields={'status','input_fingerprint','market','plan','base_selection_unit',
        'direction_source','quality','continuous_replay_verified','selector_adoption'}
    public_protocols={}
    for market,protocol in protocols.items():
        public_protocols[market]={key:value for key,value in protocol.items() if key in protocol_fields}
        public_protocols[market]['config']={key:value for key,value in protocol['config'].items() if key in config_fields}
    objects={'data_sources.json':sources,'protocol.json':{'policies':['original','market_state'],
        'formula':'B = A * (1 + 0.5 * C0)',
        'conditions':{'liquidity_high_soft':'liquidity > 0','liquidity_low_soft':'liquidity < 0',
            'volatility_high_soft':'volatility > 0','volatility_low_soft':'volatility < 0'},
        'condition_values':[0,1],
        'selection':'best positive mean gain over the last two completed quarters; otherwise original',
        'plan':plan,'markets':public_protocols},'equivalence_audit.json':audits,
             'factor_directions.json':json.loads((source/'factor_directions.json').read_text())}
    for name,obj in objects.items():
        (output/name).write_text(json.dumps(_portable_json(obj),ensure_ascii=False,indent=2)+'\n');files.append(name)
    subprocess.run([sys.executable,str(ROOT/'plots/current_validation/plot_unified.py'),
        '--input',str(output/'daily.csv'),'--output',str(output/'main_result.pdf'),
        '--source',str(source)],check=True,cwd=ROOT)
    files+=['main_result.pdf']
    files+=['validation_performance.csv','validation_comparison.csv','validation_protocol.json']
    for name in files:
        if Path(name).suffix in {'.csv','.json','.md'}:
            content=(output/name).read_text()
            if '/Users/' in content or '/home/' in content:
                raise ValueError(f'{name}: private workstation path')
    # Remove known obsolete exports, never source data or replay archives.
    for name in ['robustness.csv','universe_robustness.csv','operations.csv','decisions.csv',
                 'gp_search_log.csv','program_catalog.csv']:
        (output/name).unlink(missing_ok=True)
    records=[{'path':name,'bytes':(output/name).stat().st_size,'sha256':_sha256(output/name)} for name in sorted(files)]
    (output/'manifest.json').write_text(json.dumps({'source':_portable_string(str(source)),
        'policies':['original','market_state'],'markets':list(plan['markets']),'files':records},indent=2)+'\n')
    print(f'Exported {len(records)} original/B files for six markets to {output}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args();export(args.source,args.output)

if __name__=='__main__':main()
