#!/usr/bin/env python3
"""Recover missing histories from explicitly recorded public archives."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
from fetch_unified_data import load_membership

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot',required=True);p.add_argument('--finsaber',required=True)
    args=p.parse_args();plan=json.loads((ROOT/'configs/unified_benchmark.json').read_text())
    root=ROOT/plan['data_root'];need=set()
    for market in ['sp500','nasdaq100']:
        need.update(load_membership(root/'membership'/f'{market}.csv',plan['raw_start'],plan['end']).asset)
    need={s for s in need if not (root/'bars'/f'{s}.parquet').exists()}
    snapshot=pd.read_parquet(args.snapshot);snapshot.ticker=snapshot.ticker.str.replace('.','-',regex=False)
    paper=pd.read_csv(args.finsaber,parse_dates=['date']);paper.symbol=paper.symbol.str.replace('.','-',regex=False)
    recovered=[];missing=[]
    for symbol in sorted(need):
        d=snapshot[(snapshot.ticker==symbol)&snapshot.date.between(plan['raw_start'],'2026-06-03')].copy()
        supplier='github Johnbrick123/sp500-data snapshot-2026-10'
        if d.empty or d.date.min()>pd.Timestamp(plan['end']):
            d=paper[(paper.symbol==symbol)&paper.date.between(plan['raw_start'],'2026-06-03')].copy()
            supplier='finsaber-team/FINSABER-reproduce, price-only author release'
            d=d.rename(columns={'adjusted_close':'adj_close'});d['source']='finsaber'
            d['stock_splits']=0.;d['dividends']=0.
        if d.empty:missing.append(symbol);continue
        d=d.rename(columns={k:k.title() for k in ['open','high','low','close','volume']})
        d=d.rename(columns={'adj_close':'Adj Close','dividends':'Dividends','stock_splits':'Stock Splits'})
        d['source_provider']=supplier
        d['price_basis']=d.source.map({'yahoo':'split_adjusted','tiingo':'unadjusted','finsaber':'unadjusted'})
        d.to_parquet(root/'bars'/f'{symbol}.parquet',index=False)
        recovered.append({'asset':symbol,'source':supplier,'start':str(d.date.min().date()),'end':str(d.date.max().date()),
            'rows':len(d),'underlying_providers':sorted(d.source.unique())})
    (root/'us_supplement_sources.json').write_text(json.dumps({'recovered':recovered,'still_missing':missing,
        'snapshot_sha256':hashlib.sha256(Path(args.snapshot).read_bytes()).hexdigest(),
        'finsaber_sha256':hashlib.sha256(Path(args.finsaber).read_bytes()).hexdigest(),
        'limitations':['FINSABER ends in 2024; active names with no later history remain an explicit coverage hole.',
        'Archived author CSV has no separate split-event ledger; its volume basis is supplier-reported.',
        'Delisting settlement is not supplied; unresolved positions remain in stale-exposure accounting.']},indent=2))
    print(len(recovered),'recovered;',len(missing),'still missing:',missing)

if __name__=='__main__':main()
