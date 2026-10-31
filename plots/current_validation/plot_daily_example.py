#!/usr/bin/env python3
"""One requested daily-detail example, separate from the unchanged main figure."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from plots.current_validation import plot_unified as common
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import PercentFormatter
import pandas as pd


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--market',choices=list(common.NAMES),default=None)
    parser.add_argument('--output',type=Path,default=ROOT/'results/daily_returns.pdf')
    args=parser.parse_args()
    if args.output.suffix.lower()!='.pdf':parser.error('Output must be PDF')
    data=pd.read_csv(ROOT/'results/method_daily.csv')
    comparison=pd.read_csv(ROOT/'results/method_comparison.csv')
    protocol=json.loads((ROOT/'results/method_protocol.json').read_text())
    prepared=common.prepare_method_figure(data,comparison,protocol)
    methods=prepared['methods']
    markets=[args.market] if args.market else list(common.NAMES)
    labels={m:common.METHOD_LABELS.get(m,m.replace('_',' ').title()) for m in methods}
    labels.update(protocol['plan'].get('method_labels',{}))
    if len(markets)==1:
        fig,axes=plt.subplots(1,1,figsize=(12.5,6.8),facecolor='white',squeeze=False)
    else:
        fig,axes=plt.subplots(3,2,figsize=(18,15),facecolor='white',squeeze=False)
    palette=list(common.METHOD_COLORS.values());handles=None
    for ax,market in zip(axes.ravel(),markets):
        daily=prepared['accounts'][market][['original',*methods]]
        wealth=(1+daily).cumprod()-1
        ax.plot(wealth.index,wealth.original,color='#687483',lw=1.8,ls='--',label='Original A',zorder=4)
        for index,method in enumerate(methods):
            ax.plot(wealth.index,wealth[method],lw=1.35,color=common.METHOD_COLORS.get(method,palette[index]),label=labels[method])
        handles=ax.get_legend_handles_labels()
        ax.set_title(common.NAMES[market],loc='left',fontsize=15,pad=10,fontweight='bold')
        ax.set_ylabel('Cumulative net return',fontsize=10)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        locator=mdates.AutoDateLocator(minticks=5,maxticks=7)
        ax.xaxis.set_major_locator(locator);ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        ax.axhline(0,color='#9AA2AD',lw=.7)
        ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
        ax.margins(x=.01,y=.09)
    fig.suptitle('Daily cumulative net returns | six markets' if len(markets)>1 else common.NAMES[markets[0]],
                 fontsize=22,fontweight='bold',y=.98)
    fig.legend(*handles,loc='upper center',bbox_to_anchor=(.5,.95),ncol=3,frameon=False,fontsize=12)
    fig.text(.5,.018,'41 equal-weight factor accounts | after trading costs | Jan 2024 - May 2026 | every trading day, no smoothing',
             ha='center',fontsize=11,color='#526171')
    fig.subplots_adjust(left=.065,right=.98,top=.875,bottom=.07,hspace=.32,wspace=.20)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,format='pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
    manifest_path=ROOT/'results/manifest.json'
    if args.output.resolve()==(ROOT/'results/daily_returns.pdf').resolve() and manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        entry=dict(path=args.output.name,bytes=args.output.stat().st_size,
                   sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),source=manifest['source'])
        manifest['files']=sorted([row for row in manifest['files'] if row['path']!=args.output.name]+[entry],key=lambda row:row['path'])
        manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    print('Daily points: '+', '.join(f'{m}={len(prepared["accounts"][m])}' for m in markets))


if __name__=='__main__':main()
