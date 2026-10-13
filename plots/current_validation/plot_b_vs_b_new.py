#!/usr/bin/env python3
"""A, the original B and B_new on one figure: cumulative net returns after costs."""
import argparse
import os
from pathlib import Path
import tempfile
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'quantaleph-matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME',str(Path(tempfile.gettempdir())/'quantaleph-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
NAMES={'sp500':'S&P 500','nasdaq100':'Nasdaq 100','csi300':'CSI 300',
       'star50':'STAR 50','sse50':'SSE 50','csi1000':'CSI 1000'}
# policy, label, color, line style, width
LINES=[('original','A (original factors)','#697383','--',2.0),
       ('market_state','B (single condition)','#c8862a','-',2.4),
       ('B_new','B_new (volatility/liquidity blend)','#007f86','-',2.6)]


def daily_returns(data,market,policies):
    part=data[(data.market==market)&data.policy.isin(policies)].copy()
    part['date']=pd.to_datetime(part.date)
    return part.pivot(index='date',columns='policy',values='net_return').sort_index()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original',type=Path,default=ROOT/'runs/unified_six_markets/daily.csv')
    p.add_argument('--b-new',type=Path,default=ROOT/'runs/unified_six_markets_b_new/daily.csv')
    p.add_argument('--output',type=Path,default=ROOT/'runs/unified_six_markets_b_new/b_vs_b_new.png')
    args=p.parse_args();old=pd.read_csv(args.original);new=pd.read_csv(args.b_new)
    quarters=[str(q) for q in pd.period_range('2020Q1','2026Q2',freq='Q')]
    x=np.arange(len(quarters));rows=[]
    fig,axes=plt.subplots(3,2,figsize=(18,14),sharex=True)
    for ax,(market,title) in zip(axes.flat,NAMES.items()):
        base=daily_returns(old,market,['original','market_state'])
        extra=daily_returns(new,market,['original','B_new'])
        if extra.empty:
            ax.text(.5,.5,'B_new not run yet',transform=ax.transAxes,ha='center',va='center',fontsize=14,color='#999')
            ax.set_title(title,loc='left',fontsize=14,fontweight='bold',pad=12)
        else:
            # Same panels, directions and executor, so A must match day by day.
            if not base.index.equals(extra.index) or not np.allclose(base.original,extra.original,rtol=1e-10,atol=1e-12):
                raise ValueError(f'{market}: A differs between the two runs')
            wealth=(1+base.join(extra.B_new)).cumprod()-1
            values=wealth.groupby(wealth.index.to_period('Q').astype(str)).last().reindex(quarters)
            for policy,label,color,style,width in LINES:
                ax.plot(x,values[policy].to_numpy(),color=color,ls=style,lw=width,marker='o',ms=3.5,label=label)
            b=values.market_state.to_numpy();b_new=values.B_new.to_numpy();valid=np.isfinite(b)&np.isfinite(b_new)
            ax.fill_between(x,b,b_new,where=valid&(b_new>=b),color='#30aa88',alpha=.17,interpolate=True)
            ax.fill_between(x,b,b_new,where=valid&(b_new<b),color='#d76757',alpha=.17,interpolate=True)
            final=wealth.iloc[-1];delta=final.B_new-final.market_state
            ax.set_title(f'{title}   |   B_new − B {delta*100:+.2f}pp',loc='left',fontsize=14,fontweight='bold',pad=12)
            ax.text(.02,.95,f'A {final.original:+.2%}   B {final.market_state:+.2%}   B_new {final.B_new:+.2%}',
                    transform=ax.transAxes,va='top',fontsize=11,color='#333')
            rows.append({'market':market,'A':final.original,'B':final.market_state,'B_new':final.B_new,'B_new - B':delta})
        ax.axhline(0,color='#aaa',lw=.8);ax.axvspan(len(x)-1.5,len(x)-.5,color='#eee',zorder=-1)
        for position in x:ax.axvline(position,color='#ddd',ls=':',lw=.5,zorder=0)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_xticks(x,quarters,rotation=65,ha='right',fontsize=7.5)
        ax.tick_params(axis='x',labelbottom=True);ax.grid(axis='y',alpha=.25)
        ax.spines[['top','right']].set_visible(False);ax.margins(y=.19)
    handles=[plt.Line2D([],[],color=color,ls=style,lw=width,label=label) for _,label,color,style,width in LINES]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.955),ncol=3,frameon=False,fontsize=11)
    fig.supylabel('Cumulative net return',fontsize=13)
    fig.suptitle('Original B versus B_new · 41 equal-weight factor accounts · after costs',fontsize=18,y=.985)
    fig.text(.5,.018,'Quarter-end cumulative returns; shaded area is the B_new − B gap. Each panel has its own percentage scale. 2026Q2 is through May.',
             ha='center',fontsize=10,color='#555')
    fig.tight_layout(rect=(.02,.04,1,.93));args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=170)
    fig.savefig(args.output.with_suffix('.svg'),metadata={'Date':None})
    if rows:
        table=pd.DataFrame(rows).set_index('market')*100
        print('Final cumulative net return (%)');print(table.round(2).to_string())

if __name__=='__main__':main()
