#!/usr/bin/env python3
"""The sole main figure: cumulative net returns, original versus full repair."""
import argparse
import os
from pathlib import Path
import tempfile
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'quantaleph-matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME',str(Path(tempfile.gettempdir())/'quantaleph-cache'))
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['svg.hashsalt']='quantaleph-six-market-v2'
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
NAMES={'sp500':'S&P 500','nasdaq100':'Nasdaq 100','csi300':'CSI 300',
       'star50':'STAR 50','sse50':'SSE 50','csi1000':'CSI 1000'}


def cumulative_quarters(data,market):
    """Compound the published daily aggregate accounts, never factor returns."""
    part=data[data.market==market].copy()
    part['date']=pd.to_datetime(part.date)
    series=part[part.policy.isin(['original','residual_typed_gp'])].pivot(index='date',columns='policy',values='net_return').sort_index()
    if series.empty or series.isna().any().any():raise ValueError(f'{market}: unpaired daily accounts')
    wealth=(1+series).cumprod()-1
    return wealth.groupby(wealth.index.to_period('Q').astype(str)).last()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'results/daily.csv')
    p.add_argument('--output',type=Path,default=ROOT/'results/main_result.png')
    args=p.parse_args();data=pd.read_csv(args.input)
    quarters=[str(q) for q in pd.period_range('2020Q1','2026Q2',freq='Q')]
    x=np.arange(len(quarters));original_color='#697383';repair_color='#007f86'
    fig,axes=plt.subplots(3,2,figsize=(18,14),sharex=True)
    for ax,(market,title) in zip(axes.flat,NAMES.items()):
        values=cumulative_quarters(data,market).reindex(quarters)
        a=values.original.to_numpy();f=values.residual_typed_gp.to_numpy();valid=np.isfinite(a)&np.isfinite(f)
        ax.plot(x,a,color=original_color,lw=2.2,ls='--',marker='o',ms=3.5,label='Original factors')
        ax.plot(x,f,color=repair_color,lw=2.6,marker='o',ms=3.8,label='Repaired factors')
        ax.fill_between(x,a,f,where=valid&(f>=a),color='#30aa88',alpha=.17,interpolate=True)
        ax.fill_between(x,a,f,where=valid&(f<a),color='#d76757',alpha=.17,interpolate=True)
        last=np.flatnonzero(valid)[-1];delta=f[last]-a[last]
        ax.set_title(f'{title}   |   Final advantage {delta*100:+.2f}pp',loc='left',fontsize=14,fontweight='bold',pad=12)
        # Endpoint values stay legible even when the two curves are close.
        ax.text(.02,.95,f'Original {a[last]:+.2%}   →   Repaired {f[last]:+.2%}',
                transform=ax.transAxes,va='top',fontsize=11,color='#333')
        ax.axhline(0,color='#aaa',lw=.8);ax.axvspan(len(x)-1.5,len(x)-.5,color='#eee',zorder=-1)
        for position in x:ax.axvline(position,color='#ddd',ls=':',lw=.5,zorder=0)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_xticks(x,quarters,rotation=65,ha='right',fontsize=7.5)
        ax.tick_params(axis='x',labelbottom=True);ax.grid(axis='y',alpha=.25)
        ax.spines[['top','right']].set_visible(False);ax.margins(y=.19)
    axes[0,0].legend(loc='lower right',frameon=False,fontsize=10)
    fig.supylabel('Cumulative net return',fontsize=13)
    fig.suptitle('Original versus repaired factors · 41 equal-weight factor accounts · after costs',fontsize=18,y=.985)
    fig.text(.5,.018,'Quarter-end cumulative returns; shaded area is the return gap. Each panel has its own percentage scale. 2026Q2 is through May.',ha='center',fontsize=10,color='#555')
    fig.tight_layout(rect=(.02,.04,1,.96));args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=170)
    svg=args.output.with_suffix('.svg');fig.savefig(svg,metadata={'Date':None})
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')

if __name__=='__main__':main()
