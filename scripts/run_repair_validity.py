#!/usr/bin/env python3
"""Reuse the audited execution kernel with explicit incumbent-validity schedules.

Only this isolated process configures the kernel's schedule callback and output
root. Published sources and prior results remain unchanged. A separate signature
covers this driver, its rule module, the kernel and immutable input fingerprint;
the old kernel signature alone is never sufficient for a resume.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from factor_repair.sources import save_json
from gp_repair import repair_validity as rules
from scripts import run_event_trigger_repair as kernel
from scripts.run_unified_study import input_fingerprint

OUT=ROOT/'runs/repair_validity'
AUDITS=('relative_20_63_se','break_then_replace','revert_restore','relative_63_126')


def signature(plan,market,directions):
    digest=hashlib.sha256(input_fingerprint(plan,market,directions).encode())
    for p in [Path(__file__),ROOT/'gp_repair/repair_validity.py',ROOT/'scripts/run_event_trigger_repair.py',
              ROOT/'gp_repair/event_repair.py',ROOT/'runs/repair_ablations'/market/'fixed_daily.csv']:
        digest.update(p.read_bytes())
    return digest.hexdigest()


def run_market(plan,market,directions,resume):
    wanted=signature(plan,market,directions)
    done=OUT/market/'protocol.json'
    if resume and done.exists() and json.loads(done.read_text()).get('validity_signature')==wanted:
        print('Already complete',market,flush=True);return
    kernel.OUT=OUT;kernel.POLICIES=rules.POLICIES;kernel.SPEC=rules.SPEC
    kernel.schedules=rules.schedules;kernel.AUDITS=AUDITS
    kernel.run_market(plan,market,directions,False)
    protocol=json.loads(done.read_text())
    protocol.update(validity_signature=wanted,driver='scripts/run_repair_validity.py',
                    rule_source='gp_repair/repair_validity.py',
                    selection='63-day or specified cross-window incumbent/challenger evidence; no market warning',
                    check_log='every eligible rule check, including rejected switches',
                    main_results_untouched=True)
    save_json(done,protocol)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--markets',nargs='+');parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    plan=json.loads((ROOT/'configs/unified_benchmark.json').read_text())
    directions=json.loads((ROOT/'runs/unified_six_markets/factor_directions.json').read_text())['directions']
    markets=args.markets or list(plan['markets'])
    if set(markets)-set(plan['markets']):parser.error('unknown market')
    OUT.mkdir(parents=True,exist_ok=True)
    save_json(OUT/'experiment_spec.json',dict(spec=rules.SPEC,routes=rules.POLICIES,
        hypothesis='keep incumbent unless relative evidence persists; optionally retreat to original',
        all_routes_reported=True,market_specific_rules=False,inspected_data=True,
        screening_file='diagnostic_shadow_labels.csv',
        screening_caveat='overlapping future shadow contrasts are diagnostic, not actual switched-account returns'))
    for m in markets:run_market(plan,m,directions,args.resume)

if __name__=='__main__':main()
