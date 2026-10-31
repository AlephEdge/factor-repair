#!/usr/bin/env python3
"""Six-market cumulative returns and the fixed paired permutation diagnostic."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
import tempfile
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'quantaleph-matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME',str(Path(tempfile.gettempdir())/'quantaleph-cache'))
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype']=42
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
NAMES={'sp500':'S&P 500','nasdaq100':'Nasdaq 100','csi300':'CSI 300',
       'star50':'STAR 50','sse50':'SSE 50','csi1000':'CSI 1000'}
METHODS=('condition','error_correction','measurement_recovery','learned_repair','decision_focused')
METHOD_LABELS={'condition':'Condition baseline','error_correction':'Error correction',
               'measurement_recovery':'Measurement recovery','learned_repair':'Learned repair',
               'decision_focused':'Decision focused'}
METHOD_COLORS={'condition':'#0072B2','error_correction':'#D55E00',
               'measurement_recovery':'#009E73','learned_repair':'#9467BD',
               'decision_focused':'#B58B00'}
REGIONS=(('China',('csi300','star50','sse50','csi1000')),
         ('United States',('sp500','nasdaq100')))


def cumulative_quarters(data,market):
    """Compound the published daily aggregate accounts, never factor returns."""
    part=data[data.market==market].copy()
    part['date']=pd.to_datetime(part.date)
    series=part[part.policy.isin(['original','market_state'])].pivot(index='date',columns='policy',values='net_return').sort_index()
    if series.empty or set(series.columns)!={'original','market_state'} or series.isna().any().any():
        raise ValueError(f'{market}: unpaired original/B daily accounts')
    wealth=(1+series).cumprod()-1
    return wealth.groupby(wealth.index.to_period('Q').astype(str)).last()


def paired_method_daily(data,market,*,include_permuted=True,method_names=METHODS):
    """Require one complete, common daily account grid within each market."""
    required={'market','method','date','net_return'}
    if not required.issubset(data.columns):
        raise ValueError(f'Method daily table is missing columns: {sorted(required-set(data.columns))}')
    methods=['original',*method_names]
    if include_permuted:
        methods += ['permuted_'+method for method in methods.copy()]
    part=data.loc[data.market.eq(market)&data.method.isin(methods),
                  ['method','date','net_return']].copy()
    part['date']=pd.to_datetime(part.date,errors='raise')
    part['net_return']=pd.to_numeric(part.net_return,errors='raise')
    if part.duplicated(['method','date']).any():
        raise ValueError(f'{market}: duplicate method/date daily accounts')
    if part.empty or set(part.method)!=set(methods):
        missing=sorted(set(methods)-set(part.method))
        raise ValueError(f'{market}: missing method daily accounts: {missing}')
    wide=part.pivot(index='date',columns='method',values='net_return').reindex(columns=methods).sort_index()
    if wide.index.hasnans or not np.isfinite(wide.to_numpy()).all():
        raise ValueError(f'{market}: unpaired or non-finite method daily accounts')
    return wide


def cumulative_method_quarters(data,market):
    """Compound all five published net accounts and their original reference."""
    daily=paired_method_daily(data,market,include_permuted=False)
    wealth=(1+daily).cumprod()-1
    return wealth.groupby(wealth.index.to_period('Q').astype(str)).last()


def method_comparison_groups(comparison,methods=METHODS):
    """Keep every method and signed value; the final group is a market mean."""
    required={'market','method','real_gain_pp','permuted_gain_pp','repair_dependence_pp'}
    if not required.issubset(comparison.columns):
        raise ValueError(f'Method comparison is missing columns: {sorted(required-set(comparison.columns))}')
    if comparison.duplicated(['market','method']).any():
        raise ValueError('Duplicate market/method comparison rows')
    expected=pd.MultiIndex.from_product([list(NAMES),methods],names=['market','method'])
    actual=pd.MultiIndex.from_frame(comparison[['market','method']])
    if set(actual)!=set(expected):
        raise ValueError('Method comparison must contain all five methods for all six markets')
    numeric=comparison.set_index(['market','method']).reindex(expected)[
        ['real_gain_pp','permuted_gain_pp','repair_dependence_pp']].apply(pd.to_numeric,errors='raise')
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError('Non-finite method comparison values')
    result=[]
    for region,markets in REGIONS:
        table=numeric.repair_dependence_pp.unstack('method').loc[list(markets),list(methods)]
        table.loc['market_mean']=table.mean(axis=0)
        result.append((region,table))
    return result


def signal_reliance_groups(accounts,methods):
    """Fixed-method reliance: normal versus shuffled A, no baseline subtraction.

    Use paired daily NET returns, annualized arithmetically in percentage
    points. This is model reliance under the specified perturbation, not a
    comparison with a separately fitted context-only model or a causal effect.
    """
    rows={market:{method:float((daily[method]-daily['permuted_'+method]).mean()*25200)
                 for method in methods} for market,daily in accounts.items()}
    values=pd.DataFrame.from_dict(rows,orient='index').reindex(columns=methods)
    if set(values.index)!=set(NAMES) or not np.isfinite(values.to_numpy()).all():
        raise ValueError('Reliance requires complete paired accounts for all markets')
    groups=[]
    for region,markets in REGIONS:
        table=values.loc[list(markets)].copy()
        table.loc['market_mean']=table.mean(axis=0)
        groups.append((region,table))
    return groups


def prepare_method_figure(data,comparison,protocol):
    """Validate exported evaluations without fitting models or running reports."""
    plan=protocol.get('plan',{})
    planned=plan.get('methods',[])
    if len(planned)!=5 or len(set(planned))!=5 or any(
            not isinstance(name,str) or name=='original' or name.startswith('permuted_') for name in planned):
        raise ValueError('Protocol must declare exactly five distinct comparison methods')
    methods=tuple(planned)
    test=plan.get('test',[])
    if len(test)!=2:
        raise ValueError('Protocol must provide a two-date test interval')
    start,end=pd.to_datetime(test,errors='raise')
    if pd.isna(start) or pd.isna(end) or start>end:
        raise ValueError('Invalid protocol test interval')
    factors=protocol.get('factors',[])
    factor_count=factors if isinstance(factors,int) else len(factors)
    if factor_count!=41:
        raise ValueError('Protocol must identify all 41 factor accounts')
    if plan.get('permutation_seed',0)!=0:
        raise ValueError('This figure requires the declared seed-0 permutation diagnostic')
    if protocol.get('complete') is False:
        raise ValueError('Method comparison protocol is incomplete')
    if 'market' not in data or set(data.market)!=set(NAMES):
        raise ValueError('Method daily table must contain all six markets')
    allowed={'original',*methods}
    allowed |= {'permuted_'+method for method in allowed.copy()}
    if 'method' not in data or set(data.method)!=allowed:
        raise ValueError('Method daily table must contain original, five methods and their permuted accounts')
    groups=method_comparison_groups(comparison,methods)
    exported=comparison.set_index(['market','method'])
    accounts={}
    for market in NAMES:
        daily=paired_method_daily(data,market,method_names=methods)
        if daily.index.min()<start or daily.index.max()>end:
            raise ValueError(f'{market}: daily accounts fall outside the protocol test interval')
        for method in methods:
            gain=daily[method]-daily.original
            permuted_gain=daily['permuted_'+method]-daily.permuted_original
            actual=np.array([gain.mean(),permuted_gain.mean(),(gain-permuted_gain).mean()])*252*100
            expected=exported.loc[(market,method),
                ['real_gain_pp','permuted_gain_pp','repair_dependence_pp']].to_numpy(dtype=float)
            if not np.allclose(actual,expected,rtol=1e-7,atol=1e-8):
                raise ValueError(f'{market}/{method}: comparison does not match paired daily net returns')
        accounts[market]=daily
    actual_start=min(table.index.min() for table in accounts.values())
    actual_end=max(table.index.max() for table in accounts.values())
    quarters=[str(q) for q in pd.period_range(actual_start.to_period('Q'),actual_end.to_period('Q'),freq='Q')]
    last_quarter=actual_end.to_period('Q')
    # The protocol defines the observation cutoff; market holidays alone do not
    # make a completed quarter partial.
    partial=min(end,last_quarter.end_time.normalize())<last_quarter.end_time.normalize()
    return dict(methods=methods,accounts=accounts,groups=groups,
                reliance_groups=signal_reliance_groups(accounts,methods),quarters=quarters,partial=partial,
                start=start,end=end,factor_count=factor_count)


def plot_method_figure(data,comparison,protocol,output,preservation=None):
    """One vector PDF: five methods, six markets, and the paired diagnostic."""
    prepared=prepare_method_figure(data,comparison,protocol)
    methods=prepared['methods']
    if preservation is not None and 'evaluated_date_count' in preservation:
        for market, accounts in prepared['accounts'].items():
            rows=preservation.loc[preservation.market.eq(market)]
            if not ((rows.evaluated_date_count==len(accounts)).all() and
                    (pd.to_datetime(rows.evaluated_start)==accounts.index.min()).all() and
                    (pd.to_datetime(rows.evaluated_end)==accounts.index.max()).all()):
                raise ValueError(f'{market}: preservation dates differ from the return comparison')
    labels={method:METHOD_LABELS.get(method,method.replace('_',' ').title()) for method in methods}
    labels.update(protocol.get('plan',{}).get('method_labels',{}))
    colors={method:METHOD_COLORS.get(method,list(METHOD_COLORS.values())[index])
            for index,method in enumerate(methods)}
    quarters=prepared['quarters'];x=np.arange(len(quarters))
    with_preservation=preservation is not None
    heights=(3.5,1.05,1.05,1.05) if with_preservation else (3.5,1.05,1.05)
    fig=plt.figure(figsize=(28,46 if with_preservation else 38),facecolor='white')
    sections=fig.add_gridspec(len(heights),1,height_ratios=heights,hspace=.24)
    panels=sections[0].subgridspec(3,2,hspace=.34,wspace=.20)
    handles=None
    for panel,(market,title) in zip(panels,NAMES.items()):
        inner=panel.subgridspec(2,1,height_ratios=(2.6,1),hspace=.07)
        ax=fig.add_subplot(inner[0]);gap_ax=fig.add_subplot(inner[1],sharex=ax)
        daily=prepared['accounts'][market][['original',*methods]]
        wealth=(1+daily).cumprod()-1
        values=wealth.groupby(wealth.index.to_period('Q').astype(str)).last().reindex(quarters)
        ax.plot(x,values.original,color='#7B8492',lw=1.9,ls='--',label='Original reference',zorder=2)
        for method in methods:
            color=colors[method]
            ax.plot(x,values[method],color=color,lw=2.3,marker='o',ms=3.3,
                    label=labels[method],zorder=3)
            gap_ax.plot(x,(values[method]-values.original)*100,color=color,lw=1.8,marker='o',ms=2.7)
        handles=ax.get_legend_handles_labels()
        ax.set_title(title,loc='left',fontsize=21,fontweight='bold',pad=12)
        ax.set_ylabel('Cumulative net return',fontsize=14)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.tick_params(axis='x',labelbottom=False)
        gap_ax.set_ylabel('Method − original\n(pp)',fontsize=12)
        gap_ax.set_xticks(x,quarters,rotation=60,ha='right',fontsize=11)
        for axis in (ax,gap_ax):
            if prepared['partial']:
                axis.axvspan(len(x)-1.5,len(x)-.5,color='#ECEEF1',zorder=0)
            for position in x:
                axis.axvline(position,color='#DEE2E7',ls=':',lw=.6,zorder=0)
            axis.axhline(0,color='#77808C',lw=.85,zorder=1)
            axis.grid(axis='y',alpha=.23)
            axis.spines[['top','right']].set_visible(False)
            axis.tick_params(axis='y',labelsize=12)
            axis.set_xlim(-.25,len(x)-.75)
            axis.margins(y=.16)
    for row,key,title,ylabel in (
        (1,'reliance_groups','D1: normal A vs shuffled A','D1 (pp/year)'),
        (2,'groups','D1 minus D0: gain contrast','D1 minus D0 (pp/year)')):
        groups=prepared[key]
        all_values=np.concatenate([table.to_numpy().ravel() for _,table in groups])
        minimum=min(0,float(all_values.min()));maximum=max(0,float(all_values.max()))
        padding=max(maximum-minimum,.1)*.25
        lower=sections[row].subgridspec(1,2,wspace=.20)
        shared=None
        for panel,(region,table) in zip(lower,groups):
            ax=fig.add_subplot(panel,sharey=shared)
            if shared is None: shared=ax
            centers=np.arange(len(table));width=.145
            ax.axvspan(len(table)-1.5,len(table)-.5,color='#F1F3F6',zorder=0)
            for index,method in enumerate(methods):
                values=table[method].to_numpy()
                positions=centers+(index-(len(methods)-1)/2)*width
                bars=ax.bar(positions,values,width=width*.92,color=colors[method],zorder=3)
                ax.bar_label(bars,labels=[f'{value:+.3f}' for value in values],
                             padding=5,rotation=90,fontsize=10)
            tick_labels=[NAMES.get(market,'Equal-weight\nmarket mean') for market in table.index]
            ax.set_xticks(centers,tick_labels,fontsize=13)
            ax.set_xlim(-.55,len(table)-.45)
            ax.set_ylim(minimum-padding,maximum+padding)
            ax.axhline(0,color='#596574',lw=1)
            ax.set_ylabel(ylabel,fontsize=14)
            ax.tick_params(axis='y',labelsize=12)
            ax.grid(axis='y',alpha=.22,zorder=0)
            ax.spines[['top','right']].set_visible(False)
            ax.set_title(f'{region} | {title}',loc='left',fontsize=18,fontweight='bold',pad=22)
    if with_preservation:
        sys.path.insert(0,str(ROOT))
        from plots.current_validation.plot_preservation import draw_preservation_panels
        lower=sections[3].subgridspec(1,2,wspace=.20)
        axes=[fig.add_subplot(panel) for panel in lower]
        groups=draw_preservation_panels(preservation,methods,labels,colors,axes)
        for ax,(region,_) in zip(axes,groups):
            ax.set_title(f'{region} | Preservation of A',loc='left',fontsize=18,fontweight='bold',pad=22)
            ax.set_ylabel('Spearman correlation: final F vs original A',fontsize=14)
    fig.suptitle('Five repair methods · six markets',fontsize=30,y=.989,fontweight='bold')
    date_label=f"{prepared['start']:%d %b %Y} – {prepared['end']:%d %b %Y}"
    fig.text(.5,.970,f"{prepared['factor_count']} equal-weight factor accounts · after trading costs · test {date_label}",
             ha='center',fontsize=17,color='#485364')
    fig.legend(*handles,loc='upper center',bbox_to_anchor=(.5,.953),
               ncol=3,frameon=False,fontsize=16,columnspacing=2.5,handlelength=2.7)
    ending=f" Grey ending band: partial {quarters[-1]}." if prepared['partial'] else ''
    footnotes=[
        'Top: compounded daily net returns; lower strips show method − original cumulative return in percentage points.'+ending,
        'D1 = R(B) − R(B shuffled). Positive: the fixed method performs better with normal A.',
        'D1 − D0 = [R(B) − R(A)] − [R(B shuffled) − R(A shuffled)]; diagnostic only.',
        'Paired daily net-return differences, annualized at 252 days/year (pp/year); region means weight markets equally.',
        'One joint-vector permutation, seed 0; frozen models/adaptation. Not a context-only retrained comparison, significance test or causal effect.'
    ]
    if with_preservation:
        footnotes.append('Bottom: daily cross-sectional Spearman(F, A), averaged within factor, then across factors; unchanged A = 1. Undefined days excluded; preservation is not profitability.')
    positions=(.065,.055,.045,.035,.025,.015) if with_preservation else (.075,.061,.047,.033,.019)
    for position,line in zip(positions,footnotes):
        fig.text(.5,position,line,ha='center',fontsize=13,color='#485364')
    fig.subplots_adjust(left=.065,right=.98,top=.92 if with_preservation else .902,
                        bottom=.09 if with_preservation else .125)
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,format='pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
    for suffix in ('.png','.svg'):
        output.with_suffix(suffix).unlink(missing_ok=True)


def plot_legacy_figure(args,data):
    sys.path[:0]=[str(ROOT),str(ROOT/'src')]
    from scripts.validate_study import report
    # The figure and the fixed post-test refer to the same published accounts.
    study=pd.read_csv(args.source/'daily.csv')
    columns=['market','policy','date','net_return']
    actual=data[data.policy.isin(['original','market_state'])][columns].sort_values(columns[:3]).reset_index(drop=True)
    expected=study[study.policy.isin(['original','market_state'])][columns].sort_values(columns[:3]).reset_index(drop=True)
    pd.testing.assert_frame_equal(actual,expected)
    report(args.source,args.output.parent)
    quarters=[str(q) for q in pd.period_range('2020Q1','2026Q2',freq='Q')]
    x=np.arange(len(quarters));original_color='#697383';repair_color='#007f86'
    fig=plt.figure(figsize=(24,29),facecolor='white')
    sections=fig.add_gridspec(2,1,height_ratios=(3.4,1),hspace=.24)
    panels=sections[0].subgridspec(3,2,hspace=.38,wspace=.20)
    legend_handles=None
    for panel,(market,title) in zip(panels,NAMES.items()):
        inner=panel.subgridspec(2,1,height_ratios=(2.2,1),hspace=.08)
        ax=fig.add_subplot(inner[0]);gap_ax=fig.add_subplot(inner[1],sharex=ax)
        values=cumulative_quarters(data,market).reindex(quarters)
        a=values.original.to_numpy();b=values.market_state.to_numpy();valid=np.isfinite(a)&np.isfinite(b)
        ax.plot(x,a,color=original_color,lw=2.2,ls='--',marker='o',ms=3.5,label='Original A')
        ax.plot(x,b,color=repair_color,lw=2.6,marker='o',ms=3.8,label='Simple repair B')
        legend_handles=ax.get_legend_handles_labels()
        last=np.flatnonzero(valid)[-1];delta=b[last]-a[last]
        ax.set_title(f'{title}   |   Final advantage {delta*100:+.2f}pp',loc='left',fontsize=18,fontweight='bold',pad=14)
        ax.text(.02,.95,f'A {a[last]:+.2%}   →   B {b[last]:+.2%}',
                transform=ax.transAxes,va='top',fontsize=14,color='#333')
        gap=(b-a)*100
        gap_ax.plot(x,gap,color=repair_color,lw=1.7,marker='o',ms=3)
        gap_ax.fill_between(x,0,gap,where=valid&(gap>=0),color='#30aa88',alpha=.25,interpolate=True)
        gap_ax.fill_between(x,0,gap,where=valid&(gap<0),color='#d76757',alpha=.25,interpolate=True)
        gap_ax.axhline(0,color='#697383',lw=.9)
        gap_ax.set_ylabel('B − A (pp)',fontsize=12)
        for axis in (ax,gap_ax):
            axis.axvspan(len(x)-1.5,len(x)-.5,color='#eee',zorder=-1)
            for position in x:axis.axvline(position,color='#ddd',ls=':',lw=.5,zorder=0)
            axis.grid(axis='y',alpha=.25)
            axis.spines[['top','right']].set_visible(False)
        ax.axhline(0,color='#aaa',lw=.8)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_ylabel('Cumulative net return',fontsize=13);ax.tick_params(axis='x',labelbottom=False)
        ax.tick_params(axis='y',labelsize=12);gap_ax.tick_params(axis='y',labelsize=11)
        gap_ax.set_xticks(x,quarters,rotation=65,ha='right',fontsize=10)
        ax.margins(y=.24);gap_ax.margins(y=.17)
    # Validation is a post-test, not an additional trading strategy.
    comparison=pd.read_csv(args.output.parent/'validation_comparison.csv').set_index('market')
    comparison=comparison.loc[list(NAMES)]
    lower=sections[1].subgridspec(1,2,wspace=.20)
    regions=[('China',['csi300','star50','sse50','csi1000']),
             ('United States',['sp500','nasdaq100'])]
    all_values=[]
    for _,markets in regions:
        values=comparison.loc[markets,'repair_dependence_pp'].to_numpy()
        all_values.extend([*values,values.mean()])
    minimum,maximum=min(0,min(all_values)),max(0,max(all_values))
    padding=max(maximum-minimum,.1)*.24
    for panel,(region,markets) in zip(lower,regions):
        ax=fig.add_subplot(panel)
        values=comparison.loc[markets,'repair_dependence_pp'].to_numpy()
        values=np.r_[values,values.mean()]
        labels=[*[NAMES[market] for market in markets],'Market mean']
        positions=np.arange(len(values))
        ax.axvspan(len(values)-1.5,len(values)-.5,color='#f1f3f6',zorder=0)
        bars=ax.bar(positions,values,width=.56,
                    color=['#007f86' if value>=0 else '#d99a46' for value in values],zorder=3)
        ax.bar_label(bars,labels=[f'{value:+.3f}' for value in values],padding=8,fontsize=16)
        ax.axhline(0,color='#4e5968',lw=1.2)
        ax.set_xticks(positions,labels,fontsize=14)
        ax.set_ylim(minimum-padding,maximum+padding)
        ax.set_ylabel('Real repair gain − permuted repair gain (pp/year)',fontsize=13)
        ax.tick_params(axis='y',labelsize=13)
        ax.grid(axis='y',alpha=.22,zorder=0)
        ax.spines[['top','right']].set_visible(False)
        ax.set_title(f'{region} | paired repair gain',
                     loc='left',fontsize=19,fontweight='bold',pad=22)
        ax.text(0,-.15,'Positive: real A adds more repair gain. Mean: equal weight across these markets.',
                transform=ax.transAxes,fontsize=12,color='#485364')
    fig.legend(*legend_handles,loc='upper center',bbox_to_anchor=(.5,.954),
               ncol=2,frameon=False,fontsize=17)
    fig.suptitle('Factor repair · six markets · returns and validation',fontsize=26,y=.990,fontweight='bold')
    fig.text(.5,.969,'41 equal-weight factor accounts · after trading costs · January 2020–May 2026',
             ha='center',fontsize=16,color='#485364')
    fig.text(.5,.027,'Top: quarter-end cumulative returns and B − A gaps; every quarter is labelled. Grey ending band: partial 2026Q2.',
             ha='center',fontsize=13,color='#485364')
    fig.text(.5,.016,'Bottom: (B − A) − (permuted B − permuted A), annualized daily net difference. Seed 0; one diagnostic draw, not a significance test.',
             ha='center',fontsize=13,color='#485364')
    fig.subplots_adjust(left=.065,right=.98,top=.915,bottom=.09)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,format='pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
    for suffix in ['.png','.svg']:
        args.output.with_suffix(suffix).unlink(missing_ok=True)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    method_input=ROOT/'results/method_daily.csv'
    p.add_argument('--input',type=Path,default=method_input if method_input.exists() else ROOT/'results/daily.csv')
    p.add_argument('--output',type=Path,default=ROOT/'results/main_result.pdf')
    p.add_argument('--comparison',type=Path,help='Five-method comparison table; defaults to the input directory')
    p.add_argument('--protocol',type=Path,help='Five-method protocol JSON; defaults to the input directory')
    p.add_argument('--preservation',type=Path,help='Optional F-versus-A correlation panels; defaults to verified input-directory data')
    p.add_argument('--source',type=Path,default=ROOT/'runs/unified_six_markets',
                   help='Published source accounts for the legacy A/B figure only')
    args=p.parse_args(argv)
    if args.output.suffix.lower()!='.pdf':
        p.error('--output must be a PDF file')
    data=pd.read_csv(args.input)
    if 'method' in data.columns:
        prefix='method_' if args.input.name.startswith('method_') else ''
        comparison=args.comparison or args.input.parent/f'{prefix}comparison.csv'
        protocol=args.protocol or args.input.parent/f'{prefix}protocol.json'
        record=json.loads(protocol.read_text())
        correlation=args.preservation or args.input.parent/'method_preservation.csv'
        expected=record.get('assembly',{}).get('preservation_files',{}).get('method_preservation.csv')
        if not args.preservation and correlation.exists() and expected and hashlib.sha256(correlation.read_bytes()).hexdigest()!=expected:
            raise ValueError('Preservation data differs from its recorded checksum')
        preservation=pd.read_csv(correlation) if correlation.exists() and (
            args.preservation or record.get('preservation')) else None
        plot_method_figure(data,pd.read_csv(comparison),record,args.output,preservation=preservation)
    else:
        plot_legacy_figure(args,data)


if __name__=='__main__':main()
