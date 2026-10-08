#!/usr/bin/env python3
"""Fetch dated BaoStock SSE50 snapshots; resolve observed weekly changes daily."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import time
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from factor_repair.sources import BaoStock, save_json

def main():
    root=ROOT/'data/unified_2020_2026m5'
    cache=root/'membership/sse50_snapshots'
    cache.mkdir(parents=True,exist_ok=True)
    source=BaoStock(host='114.94.20.42')
    def get(date):
        path=cache/f'{date:%Y-%m-%d}.csv'
        if path.exists(): d=pd.read_csv(path)
        else:
            nonlocal source
            for attempt in range(5):
                try:
                    d=source.query('query_sz50_stocks',date=f'{date:%Y-%m-%d}')
                    break
                except (OSError, ConnectionError):
                    if attempt == 4: raise
                    try: source.close()
                    except OSError: pass
                    time.sleep(2)
                    source=BaoStock(host='114.94.20.42')
            if len(d)!=50: raise ValueError(f'{date}: expected 50 members, got {len(d)}')
            d.to_csv(path,index=False)
        return tuple(sorted(d.code.str.replace('sh.','',regex=False)+'.SS'))
    start,end=pd.Timestamp('2018-01-01'),pd.Timestamp('2026-06-03')
    dates=list(pd.date_range(start,end,freq='7D'))+[end]
    states=[]
    try:
        last_date=dates[0];last=get(last_date);states.append((last_date,last))
        for i,date in enumerate(dates[1:]):
            current=get(date)
            if current!=last:
                # Enumerate the gap instead of attributing the change to the sample date.
                for day in pd.date_range(last_date+pd.Timedelta(days=1),date):
                    value=get(day)
                    if value!=last:states.append((day,value));last=value
            last_date=date
            if i%10==0: print(date.date(),len(states),'regimes',flush=True)
    finally:source.close()
    rows=[]
    for i,(date,members) in enumerate(states):
        stop=states[i+1][0]-pd.Timedelta(days=1) if i+1<len(states) else end
        rows.extend({'asset':a,'start':date.date(),'end':stop.date()} for a in members)
    pd.DataFrame(rows).to_csv(root/'membership/sse50.csv',index=False)
    save_json(root/'membership/sse50_source.json',{
        'provider':'BaoStock query_sz50_stocks','host':source.host,
        'start':str(start.date()),'end':str(end.date()),'weekly_snapshots':True,
        'changed_intervals_resolved_daily':True,
        'limitation':'Changes followed by reversions between identical weekly snapshots are not detectable; supplier dates are not independently announcement-audited.'})

if __name__=='__main__': main()
