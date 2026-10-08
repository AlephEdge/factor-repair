#!/usr/bin/env python3
"""Build all six common OHLCV panels without silently changing membership."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))
from fetch_unified_data import load_membership, sha
from factor_repair.research_data import constituent_mask, market_panel, US_COMMON_FACTORS
from factor_repair.sources import save_json


def build(plan,market):
    root=ROOT/plan['data_root'];spec=plan['markets'][market]
    members=load_membership(root/'membership'/f'{market}.csv',plan['raw_start'],plan['end'])
    benchmark_path=root/'bars'/f"{spec['benchmark']}.parquet"
    if not benchmark_path.exists():
        raise FileNotFoundError(f'{market}: missing benchmark {benchmark_path}')
    benchmark=pd.read_parquet(benchmark_path).set_index('date')
    benchmark.index=pd.DatetimeIndex(benchmark.index)
    dates=benchmark.index[(benchmark.index>=plan['raw_start']) & (benchmark.index<='2026-06-03')]
    benchmark=benchmark.loc[dates]
    ratio=benchmark['Adj Close']/benchmark.Close
    benchmark=pd.DataFrame({'open':benchmark.Open*ratio,'close':benchmark['Adj Close']})
    assets=sorted(members.asset.unique())
    keys=['open','high','low','close','volume','vwap','amount','raw_open','raw_close']
    wide={k:pd.DataFrame(np.nan,index=dates,columns=assets) for k in keys}
    absent=[]
    community=ROOT/'data/vendor/qlib-cn-community-20260609/extracted'
    community_dates=pd.to_datetime((community/'calendars/day.txt').read_text().split()) if spec['country']=='cn' else None
    def read_feature(code,field):
        path=community/'features'/code/f'{field}.day.bin'
        raw=np.fromfile(path,dtype='<f4')
        offset=int(raw[0])
        return pd.Series(raw[1:].astype(float),index=community_dates[offset:offset+len(raw)-1]).reindex(dates)
    for asset in assets:
        if spec['country']=='cn':
            code=('sh' if asset.endswith('.SS') else 'sz')+asset.split('.')[0]
            if not (community/'features'/code/'close.day.bin').exists():
                absent.append(asset);continue
            for key in ['open','high','low','close','volume','vwap','amount']:
                wide[key][asset]=read_feature(code,key)
            adjustment=read_feature(code,'factor')
            wide['raw_open'][asset]=wide['open'][asset]/adjustment
            wide['raw_close'][asset]=wide['close'][asset]/adjustment
            # Qlib's source uses lots/factor and thousand RMB respectively.
            wide['volume'][asset]*=100
            wide['amount'][asset]*=1000
            continue
        path=root/'bars'/f'{asset}.parquet'
        if not path.exists(): absent.append(asset);continue
        d=pd.read_parquet(path).set_index('date').reindex(dates)
        adj=d['Adj Close']/d.Close
        for k in ['open','high','low','close']:
            wide[k][asset]=d[k.title()]*adj
        # Volume factors use split-adjusted shares. Dividend adjustment is not
        # allowed to alter liquidity, which is raw contemporaneous dollar volume.
        split=d['Stock Splits'].fillna(0).replace(0,1).cumprod()
        # Yahoo's reported OHLC and share counts already share a split-adjusted
        # basis. Tiingo's archive contains raw prices and raw share counts.
        basis=d.get('price_basis',pd.Series('split_adjusted',index=d.index)).fillna('split_adjusted')
        raw_basis=basis.eq('unadjusted')
        volume=d.Volume.where(~raw_basis,d.Volume*(split.iloc[-1]/split))
        wide['volume'][asset]=volume
        wide['amount'][asset]=d.Close*d.Volume
        wide['raw_open'][asset]=d.Open
        wide['raw_close'][asset]=d.Close
    membership=constituent_mask(members,dates,assets)
    panel,quality=market_panel(wide,membership,benchmark,
        profile='us_public' if spec['country']=='us' else 'cn_public',
        factor_names=US_COMMON_FACTORS)
    # STAR-board depositary receipts use 689xxx rather than 688xxx. Correct
    # their opening-limit masks on the same raw-price basis (20%, not 10%).
    if spec['country']=='cn':
        for asset in assets:
            if not asset.startswith('689'):continue
            raw_open=wide['raw_open'][asset]
            previous=wide['raw_close'][asset].shift(1)
            upper=np.floor(previous*1.20*100+.5)/100
            lower=np.floor(previous*.80*100+.5)/100
            trade=np.isfinite(wide['open'][asset])&wide['open'][asset].gt(0)
            mask=panel.asset.eq(asset);index=pd.DatetimeIndex(panel.loc[mask,'date'])
            panel.loc[mask,'can_buy']=(trade&raw_open.lt(upper-.001)).reindex(index).to_numpy()
            panel.loc[mask,'can_sell']=(trade&raw_open.gt(lower+.001)).reindex(index).to_numpy()
    panel=panel[panel.date.between(plan['raw_start'],plan['end'])]
    output=root/'panels'/market;output.mkdir(parents=True,exist_ok=True)
    for year,part in panel.groupby(panel.date.dt.year):
        part.to_parquet(output/f'panel-{year}.parquet',index=False)
    quality.update(missing_history_assets=absent,missing_history_count=len(absent),
        bar_source='Qlib CN community 20260609 (Tushare)' if spec['country']=='cn' else 'Yahoo Finance + archived Yahoo/Tiingo/FINSABER/Dolt supplements; see per-symbol records',membership_sha256=sha(root/'membership'/f'{market}.csv'),
        formal_start=spec['start'],formal_end=plan['end'],strict_execution_ready=False)
    annual=[]
    for year,part in panel.groupby(panel.date.dt.year):
        eligible=part.groupby('date').eligible.sum()
        counts=membership.loc[eligible.index].sum(axis=1)
        annual.append({'year':int(year),'member_feature_coverage':float((eligible/counts.replace(0,np.nan)).mean()),
                       'min_eligible':int(eligible.min()),'max_members':int(counts.max())})
    quality['annual_coverage']=annual
    save_json(output/'quality.json',quality)
    print(market,len(panel),'rows',len(absent),'missing histories',flush=True)
    return quality


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',default='configs/unified_benchmark.json')
    p.add_argument('--markets',nargs='+')
    args=p.parse_args();plan=json.loads((ROOT/args.plan).read_text())
    results={};errors={}
    for market in args.markets or plan['markets']:
        try: results[market]=build(plan,market)
        except (FileNotFoundError,ValueError) as e:errors[market]=str(e);print(market,e,flush=True)
    for market in plan['markets']:
        path=ROOT/plan['data_root']/'panels'/market/'quality.json'
        if market not in results and path.exists():results[market]=json.loads(path.read_text())
    missing=sorted(set(plan['markets'])-set(results))
    save_json(ROOT/plan['data_root']/'panel_manifest.json',{'status':'incomplete' if errors or missing else 'all_panels_built',
              'plan_sha256':sha(ROOT/args.plan),'markets':results,'errors':errors,'missing_markets':missing})
    if errors:raise SystemExit(1)

if __name__=='__main__':main()
