#!/usr/bin/env python3
"""Convert pinned US/China historical constituent intervals to one schema."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
US_COMMIT='dd1604c5176176f6cf6418c2a4bab0277b51d4ff'
CN_URL='https://github.com/chenditc/investment_data/releases/download/2026-06-09/qlib_bin.tar.gz'
CN_SHA256='3b1f6af8c73bf0ea30aee9c1d15ec5caf88e377f6201f53cd5d2fc7eba002afd'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--us-repo',required=True,type=Path)
    p.add_argument('--cn-root',type=Path,default=ROOT/'data/vendor/qlib-cn-community-20260609/extracted')
    p.add_argument('--output',type=Path,default=ROOT/'data/unified_2020_2026m5/membership')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True);sources={}
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=args.us_repo,text=True).strip()
    if commit!=US_COMMIT:raise ValueError(f'Use pinned US membership commit {US_COMMIT}; found {commit}')
    for market in ['sp500','nasdaq100']:
        path=args.us_repo/'history'/f'{market}.csv'
        frame=pd.read_csv(path,dtype=str)
        result=pd.DataFrame({'asset':frame.symbol.str.replace('.','-',regex=False),
            'start':pd.to_datetime(frame['opt-in']),
            'end':pd.to_datetime(frame['opt-out'].fillna('2026-06-04'))-pd.Timedelta(days=1)})
        result=result[result.start<=pd.Timestamp('2026-05-31')]
        # Invalid legacy empty intervals before the requested history are not used.
        result=result[result.end>=pd.Timestamp('2018-01-01')]
        if (result.start>result.end).any():raise ValueError(f'{market}: reversed interval')
        result.to_csv(args.output/f'{market}.csv',index=False,date_format='%Y-%m-%d')
        sources[market]={'repository':'https://github.com/unliftedq/index-constitution','commit':commit,
            'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'end_semantics':'opt-out exclusive converted to inclusive'}
    for market in ['csi300','csi1000']:
        path=args.cn_root/'instruments'/f'{market}.txt'
        frame=pd.read_csv(path,sep='\t',names=['asset','start','end'],dtype=str)
        frame.asset=frame.asset.str[2:]+frame.asset.str[:2].str.lower().map({'sh':'.SS','sz':'.SZ'})
        frame.to_csv(args.output/f'{market}.csv',index=False)
        sources[market]={'url':CN_URL,'archive_sha256':CN_SHA256,
            'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'end_semantics':'Qlib inclusive interval'}
    (args.output/'sources.json').write_text(json.dumps(sources,indent=2))

if __name__=='__main__':main()
