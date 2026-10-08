#!/usr/bin/env python3
"""Render the six-market quarterly repair advantage with one common scale."""
import argparse
from pathlib import Path
import os
import tempfile
os.environ.setdefault("MPLCONFIGDIR",str(Path(tempfile.gettempdir())/"quantaleph-matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME",str(Path(tempfile.gettempdir())/"quantaleph-cache"))
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['svg.hashsalt']='quantaleph-six-market-v1'
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
NAMES={'sp500':'S&P 500','nasdaq100':'Nasdaq 100','csi300':'CSI 300',
       'star50':'STAR 50','sse50':'SSE 50','csi1000':'CSI 1000'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'results/quarterly.csv')
    p.add_argument('--output',type=Path,default=ROOT/'results/main_result.png')
    args=p.parse_args();data=pd.read_csv(args.input)
    quarters=[str(q) for q in pd.period_range('2020Q1','2026Q2',freq='Q')];x=np.arange(len(quarters))
    fig,axes=plt.subplots(3,2,figsize=(18,13),sharex=True,sharey=True)
    limits=data.gain.abs().max()*100*1.12
    for ax,(market,title) in zip(axes.flat,NAMES.items()):
        ax.axhline(0,color='#333333',lw=1.2,label='Original factor')
        for policy,label,color in [('market_state','Simple repair','#168a95'),('residual_typed_gp','Repair + GP','#d56d27')]:
            values=data[(data.market==market)&(data.policy==policy)].set_index('quarter').gain.reindex(quarters)*100
            ax.plot(x,values,color=color,lw=1.8,marker='o',ms=3.6,label=label)
        for position in x:ax.axvline(position,color='#ddd',ls='--',lw=.55,zorder=0)
        ax.axvspan(len(x)-1.5,len(x)-.5,color='#eee',zorder=-1)
        ax.set_title(title,loc='left',fontsize=14,fontweight='bold')
        ax.set_ylim(-limits,limits);ax.set_xticks(x,quarters,rotation=65,ha='right',fontsize=7)
        ax.tick_params(axis='x',labelbottom=True);ax.grid(axis='y',alpha=.3)
        ax.spines[['top','right']].set_visible(False)
    axes[0,0].legend(loc='upper left',frameon=False,fontsize=9)
    fig.supylabel('Quarterly net return advantage vs original factors (percentage points)',fontsize=12)
    fig.suptitle('41 equal-weight factor accounts • quarterly formula reset • after transaction costs',fontsize=17,y=.985)
    fig.text(.5,.016,'2026Q2 is partial through May. STAR50 begins after publication in July 2020. Public data limitations are reported with the results.',ha='center',fontsize=10,color='#555')
    fig.tight_layout(rect=(.02,.035,1,.96));args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=170)
    svg=args.output.with_suffix('.svg')
    fig.savefig(svg,metadata={'Date':None})
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')

if __name__=='__main__':main()
