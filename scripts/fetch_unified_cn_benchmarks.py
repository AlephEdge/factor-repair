#!/usr/bin/env python3
"""Fetch Chinese benchmark indices (explicitly distinct from the stock feed)."""
import json
from pathlib import Path
import sys
import time
import pandas as pd
import requests

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from factor_repair.sources import BaoStock,save_json

def main():
    plan=json.loads((ROOT/'configs/unified_benchmark.json').read_text())
    root=ROOT/plan['data_root'];source=BaoStock('114.94.20.42')
    manifest=root/'benchmark_sources.json'
    records=json.loads(manifest.read_text()) if manifest.exists() else {}
    try:
        for market,spec in plan['markets'].items():
            if spec['country']!='cn':continue
            symbol=spec['benchmark'];path=root/'bars'/f'{symbol}.parquet'
            if path.exists():
                if market=='star50' and (root/'star50_benchmark_source.json').exists():
                    records[market]=json.loads((root/'star50_benchmark_source.json').read_text())
                continue
            if market=='star50':
                url='https://yunhq.sse.com.cn:32042/v1/sh1/dayk/000688?begin=-3000&end=-1&period=1'
                response=requests.get(url,timeout=40);response.raise_for_status()
                payload=response.json()
                if payload.get('code')!='000688' or not payload.get('kline'):raise ValueError('Missing STAR50 exchange index history')
                frame=pd.DataFrame(payload['kline'],columns=['date','Open','High','Low','Close','Volume','amount'])
                frame.date=pd.to_datetime(frame.date.astype(str))
                frame=frame[frame.date.between(plan['raw_start'],'2026-06-03')]
                frame['Adj Close']=frame.Close;frame['Stock Splits']=0.;frame['Dividends']=0.
                frame.to_parquet(path,index=False)
                records[market]={'provider':'Shanghai Stock Exchange public dayk API','url':url,'code':'000688','rows':len(frame)}
                save_json(root/'star50_benchmark_source.json',records[market])
                print(market,len(frame),flush=True);continue
            code='sh.'+symbol.split('.')[0]
            for attempt in range(5):
                try:
                    frame=source.query('query_history_k_data_plus',code=code,
                        fields='date,open,high,low,close,volume,amount',
                        start_date=plan['raw_start'],end_date='2026-06-03',frequency='d',adjustflag='3')
                    break
                except (OSError,ConnectionError):
                    if attempt==4:raise
                    try:source.close()
                    except OSError:pass
                    time.sleep(2);source=BaoStock('114.94.20.42')
            if frame.empty:
                records[market]={'status':'missing','provider':'BaoStock'}
                print(market,'empty benchmark',flush=True);continue
            frame['date']=pd.to_datetime(frame.date)
            for name in ['open','high','low','close','volume','amount']:
                frame[name]=pd.to_numeric(frame[name],errors='raise')
            frame=frame.rename(columns={k:k.title() for k in ['open','high','low','close','volume']})
            frame['Adj Close']=frame.Close
            frame['Stock Splits']=0.;frame['Dividends']=0.
            frame.to_parquet(path,index=False)
            records[market]={'status':'downloaded','provider':'BaoStock','code':code,'rows':len(frame)}
            print(market,len(frame),flush=True)
    finally:source.close()
    save_json(manifest,records)

if __name__=='__main__':main()
