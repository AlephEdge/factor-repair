#!/usr/bin/env python3
"""Export the completed six-market replay without raw data or local paths."""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import shutil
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
    from run_unified_study import input_fingerprint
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
    for name in ['daily.csv','performance.csv','quarterly.csv','quarter_robustness.csv','factor_summary.csv']:
        shutil.copyfile(source/name,output/name);files.append(name)
    for destination,origin in [('operations.csv','operations.csv'),('decisions.csv','decisions.csv'),
                               ('gp_search_log.csv','logs.csv'),('program_catalog.csv','programs.csv'),
                               ('base_operations.csv','base_operations.csv'),('factor_performance.csv','factor_performance.csv')]:
        tables=[]
        for market in plan['markets']:
            path=source/market/origin
            if not path.exists():continue
            table=pd.read_csv(path);table['market']=market;tables.append(table)
        if not tables:raise ValueError(f'No records for {destination}')
        pd.concat(tables,ignore_index=True).to_csv(output/destination,index=False);files.append(destination)
    # The recovered CSI1000 run retained emitted selections and paired evidence,
    # but its per-generation trace was not recovered. Report that gap explicitly.
    audits={'status':'passed','markets':{m:{'input_fingerprint_matches':True,
        'continuous_replay_verified':True,'generation_trace_available':(source/m/'logs.csv').exists(),
        'recovery':protocols[m].get('recovery')} for m in plan['markets']}}
    data_root=ROOT/plan['data_root']
    sources={str(path.relative_to(data_root)):json.loads(path.read_text()) for path in [
        *sorted(data_root.glob('*sources.json')),*sorted((data_root/'membership').glob('*sources.json'))]
        if path.is_file()}
    objects={'data_sources.json':sources,'protocol.json':{'plan':plan,'markets':protocols},'equivalence_audit.json':audits,
             'factor_directions.json':json.loads((source/'factor_directions.json').read_text())}
    for name,obj in objects.items():
        (output/name).write_text(json.dumps(_portable_json(obj),ensure_ascii=False,indent=2)+'\n');files.append(name)
    shutil.copyfile(source/'summary.md',output/'summary.md');files.append('summary.md')
    subprocess.run([sys.executable,str(ROOT/'plots/current_validation/plot_unified.py'),
        '--input',str(output/'quarterly.csv'),'--output',str(output/'main_result.png')],check=True,cwd=ROOT)
    files+=['main_result.png','main_result.svg']
    for name in files:
        if Path(name).suffix in {'.csv','.json','.md'}:
            content=(output/name).read_text()
            if '/Users/' in content or '/home/' in content:
                raise ValueError(f'{name}: private workstation path')
    # Remove known obsolete exports, never source data or replay archives.
    for name in ['robustness.csv','universe_robustness.csv']:
        (output/name).unlink(missing_ok=True)
    records=[{'path':name,'bytes':(output/name).stat().st_size,'sha256':_sha256(output/name)} for name in sorted(files)]
    (output/'manifest.json').write_text(json.dumps({'source':'runs/unified_six_markets',
        'markets':list(plan['markets']),'files':records},indent=2)+'\n')
    print(f'Exported {len(records)} files for six markets to {output.relative_to(ROOT)}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args();export(args.source,args.output)

if __name__=='__main__':main()
