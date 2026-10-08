#!/usr/bin/env python3
"""Recover the two Nasdaq-only delisted histories absent from S&P archives."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import pandas as pd
import requests

ROOT=Path(__file__).resolve().parents[1]
BASE='https://www.dolthub.com/api/v1alpha1/post-no-preference/stocks/'

def query(sql,ref='master'):
    for attempt in range(3):
        try:
            response=requests.get(BASE+'master',params={'q':sql},timeout=45);response.raise_for_status()
            payload=response.json()
            if payload.get('query_execution_status')!='Success':raise ValueError(payload.get('query_execution_message'))
            return payload
        except (requests.RequestException,ValueError):
            if attempt==2:raise
            time.sleep(2)

def main():
    root=ROOT/'data/unified_2020_2026m5';cache=root/'dolt_nasdaq_recovery';cache.mkdir(exist_ok=True)
    head=query('SELECT commit_hash FROM dolt_log LIMIT 1')['rows'][0]['commit_hash']
    def year_data(year):
        path=cache/f'{head}-{year}.json'
        if path.exists():return json.loads(path.read_text())
        all_rows=[]
        for quarter in range(1,5):
            period=pd.Period(f'{year}Q{quarter}',freq='Q')
            dates=pd.date_range(period.start_time,period.end_time,freq='B')
            keys=','.join("'"+str(d.date())+"'" for d in dates)
            # The primary key is (date, act_symbol): point sets avoid scanning
            # every other US stock in a whole-year date range.
            sql=f"SELECT * FROM ohlcv WHERE date IN ({keys}) AND act_symbol IN ('SGEN','SPLK') ORDER BY date, act_symbol LIMIT 1000"
            payload=query(sql,head)
            if len(payload['rows'])>=1000:raise ValueError('Truncated response')
            all_rows.extend(payload['rows'])
        payload={'rows':all_rows,'observed_head':head}
        path.write_text(json.dumps(payload));print(year,len(payload['rows']),flush=True);return payload
    # These firms paid no dividends and had no splits during this period.
    # Check the provider's separate event tables instead of assuming that fact.
    for table in ['split','dividend']:
        payload=query(f"SELECT * FROM {table} WHERE ex_date>='2018-01-01' AND act_symbol IN ('SGEN','SPLK') LIMIT 1000",head)
        (cache/f'{table}.json').write_text(json.dumps(payload))
        if payload['rows']:raise ValueError(f'{table}: adjustment events require explicit reconstruction')
    with ThreadPoolExecutor(max_workers=2) as pool:parts=list(pool.map(year_data,range(2018,2025)))
    final_head=query('SELECT commit_hash FROM dolt_log LIMIT 1')['rows'][0]['commit_hash']
    if final_head!=head:raise ValueError('Repository changed during capture; retry the snapshot')
    frame=pd.DataFrame([row for part in parts for row in part['rows']]);frame['date']=pd.to_datetime(frame.date)
    rows=[]
    for symbol in ['SGEN','SPLK']:
        data=frame[frame.act_symbol==symbol].copy()
        if data.empty:raise ValueError(f'{symbol}: no historical data')
        for field in ['open','high','low','close','volume']:data[field]=pd.to_numeric(data[field],errors='raise')
        data=data.rename(columns={field:field.title() for field in ['open','high','low','close','volume']})
        data['Adj Close']=data.Close;data['Dividends']=0.;data['Stock Splits']=0.
        data['price_basis']='unadjusted';data['source_provider']='post-no-preference/stocks on DoltHub'
        path=root/'bars'/f'{symbol}.parquet';data.to_parquet(path,index=False)
        rows.append({'symbol':symbol,'rows':len(data),'start':str(data.date.min().date()),'end':str(data.date.max().date()),
            'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    (root/'dolt_sources.json').write_text(json.dumps({'provider':'post-no-preference/stocks','commit':head,
        'symbols':rows,'event_check':'no splits/dividends in the provider event tables since 2018; adjusted close equals close'},indent=2))
    print(rows,flush=True)

if __name__=='__main__':main()
