#!/usr/bin/env python3
"""Six-market comparison charts and a compact audit for the fixed A-relative study."""
from __future__ import annotations
import json
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/quantaleph-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import a_relative_replay as s

OUT=s.HERE/'results/a_relative'
MARKETS=s.P['markets']
NAMES=dict(zip(MARKETS,['标普500','纳斯达克100','沪深300','科创50','上证50','中证1000']))
COLORS={'A':'#768192','B':'#c7882b','M6_q':'#218f87','M6_A_q':'#7950c2','M6_gateA_q':'#c65375'}
LABELS={'A':'A：原始因子','B':'B：原修复','M6_q':'M6_q：原版',
        'M6_A_q':'M6_A_q：对照 A 决定方向和力度','M6_gateA_q':'M6_gateA_q：仅增加 A 门槛'}
font=Path('/System/Library/Fonts/Hiragino Sans GB.ttc')
font_manager.fontManager.addfont(str(font))
plt.rcParams.update({'font.family':[font_manager.FontProperties(fname=str(font)).get_name(),'DejaVu Sans'],
    'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
    'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','svg.hashsalt':'m6_a_relative'})
TOL=1e-10


def monthly(values,market,start=None):
    result=(1+values).groupby(values.index.to_period('M')).prod()-1
    begin=pd.Timestamp(start or s.r.c.PLAN['markets'][market]['start'])
    keep=(result.index.start_time>=begin)&(result.index.end_time.normalize()<=pd.Timestamp('2026-04-30'))
    return result.loc[keep]


def plot_paths(all_daily,comparisons,candidate,name,title):
    keys=['A','B','M6_q',candidate]
    quarters=pd.period_range('2020Q1','2026Q2',freq='Q');x=np.arange(len(quarters))
    fig,axes=plt.subplots(3,2,figsize=(18,14),sharex=True)
    for ax,market in zip(axes.flat,MARKETS):
        d=all_daily[market][keys]
        wealth=(1+d).cumprod()-1
        values=wealth.groupby(wealth.index.to_period('Q')).last().reindex(quarters)
        for key in keys:
            ax.plot(x,values[key],color=COLORS[key],ls='--' if key=='A' else '-',
                    lw=1.9 if key=='A' else 2.5,marker='o',ms=3,label=LABELS[key])
        end=wealth.iloc[-1]
        wins=comparisons[(comparisons.market==market)&(comparisons.method==candidate)&(comparisons.period=='common_46months')].set_index('reference').win_rate
        note=(f'A {end.A:+.1%}    B {end.B:+.1%}\n'
              f'M6_q {end.M6_q:+.1%}    {candidate} {end[candidate]:+.1%}  （差 {100*(end[candidate]-end.M6_q):+.1f} 个百分点）\n'
              f'近46月新版胜率：对 A {wins.A:.1%} / B {wins.B:.1%} / M6_q {wins.M6_q:.1%}')
        ax.text(.015,.98,note,transform=ax.transAxes,va='top',fontsize=9.3,linespacing=1.6,
                color='#303c48',bbox=dict(facecolor='white',edgecolor='none',alpha=.88,pad=2))
        ax.set_title(NAMES[market],loc='left',fontsize=15,fontweight='bold',pad=12)
        ax.axhline(0,color='#aaa',lw=.8)
        ax.axvspan(quarters.get_loc('2025Q3')-.45,quarters.get_loc('2025Q3')+.45,color='#f9edcf',zorder=-1)
        ax.axvspan(len(x)-1.45,len(x)-.55,color='#eee',zorder=-1)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_xticks(x,[str(q) for q in quarters],rotation=65,ha='right',fontsize=7.3)
        ax.tick_params(axis='x',labelbottom=True)
        ax.grid(axis='y',alpha=.2)
        low=float(np.nanmin(values.to_numpy()));high=float(np.nanmax(values.to_numpy()));span=max(.1,high-low)
        ax.set_ylim(low-.12*span,high+.37*span)
    handles=[plt.Line2D([],[],color=COLORS[k],ls='--' if k=='A' else '-',lw=2.4,label=LABELS[k]) for k in keys]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.926),ncol=4,frameon=False,fontsize=11)
    fig.suptitle(title,fontsize=20,y=.988,fontweight='bold')
    fig.text(.5,.947,'41 个因子账户日收益等权后复利 · 扣除交易费用 · 每日主动退出股票上限 10%',ha='center',fontsize=11,color='#526171')
    fig.supylabel('累计净收益（各市场独立纵轴）',fontsize=13)
    fig.text(.5,.035,'季度末取点；回测始于 2020 年，科创50始于 2020-07-24；终点为 2026-05-28。黄色：2025Q3；灰色：尚未结束的 2026Q2。',ha='center',fontsize=10,color='#526171')
    fig.text(.5,.016,'近46月 = 2022年7月至2026年4月。胜率比较各月自身收益；本图使用 M6 风格修复本身，不含参考 combo 图中叠加的额外修复。',ha='center',fontsize=10,color='#526171')
    fig.tight_layout(rect=(.025,.06,1,.9))
    fig.savefig(OUT/(name+'.png'),dpi=170)
    fig.savefig(OUT/(name+'.svg'),metadata={'Date':None})
    plt.close(fig)


def win_chart(comp):
    q=comp[comp.period=='common_46months'].set_index(['market','method','reference'])
    pairs=[('M6_q','A'),('M6_A_q','A'),('M6_q','B'),('M6_A_q','B'),('M6_A_q','M6_q'),('M6_A_q','both')]
    values=np.array([[q.loc[(m,k,b),'win_rate'] for k,b in pairs] for m in MARKETS])
    fig,ax=plt.subplots(figsize=(13.2,5.7))
    ax.imshow(values,cmap='RdYlGn',vmin=.25,vmax=.75,aspect='auto')
    ax.set_xticks(np.arange(6),['原版 > A','新版 > A','原版 > B','新版 > B','新版 > 原版','新版 > A且B'],fontsize=11)
    ax.set_yticks(np.arange(6),[NAMES[m] for m in MARKETS],fontsize=12)
    for i,m in enumerate(MARKETS):
        for j,(k,b) in enumerate(pairs):
            row=q.loc[(m,k,b)]
            ax.text(j,i,f'{row.win_rate:.1%}\n{int(row.wins)}/46',ha='center',va='center',fontsize=12,color='#17313c')
    ax.tick_params(length=0)
    fig.suptitle('改为对照 A 后，是否更经常有效？',fontsize=19,fontweight='bold',y=.98)
    fig.text(.5,.035,'2022年7月—2026年4月，46个完整月；比较当月净收益，平局仍计入分母。新版 = M6_A_q。',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.07,1,.92))
    fig.savefig(OUT/'monthly_win_rates.png',dpi=170)
    fig.savefig(OUT/'monthly_win_rates.svg',metadata={'Date':None});plt.close(fig)


def bootstrap(common):
    keys=[(m,method) for m in MARKETS for method in s.METHODS[3:]]
    delta=np.column_stack([(common[m][method]-common[m].M6_q).to_numpy()*100 for m,method in keys])
    assert delta.shape==(46,12)
    rng=np.random.default_rng(20261110);starts=rng.integers(46,size=(50000,16))
    indices=((starts[:,:,None]+np.arange(3))%46).reshape(50000,-1)[:,:46]
    counts=np.zeros((50000,46));np.add.at(counts,(np.arange(50000)[:,None],indices),1/46)
    samples=counts@delta;limits=np.quantile(samples,[.025,.975,.025/12,1-.025/12],axis=0)
    return pd.DataFrame([{'market':m,'method':method,'mean_delta_pp':delta[:,j].mean(),
        'ci95_low_pp':limits[0,j],'ci95_high_pp':limits[1,j],
        'family_low_pp':limits[2,j],'family_high_pp':limits[3,j],
        'n_months':46,'block_months':3,'draws':50000,'family_contrasts':12}
        for j,(m,method) in enumerate(keys)])


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    alld={};common={};comparisons=[];performance=[];weights=[];paths=[];decisions=[];manifests={}
    periods={'full':(None,'2026-05-28'),'common_46months':('2022-07-01','2026-04-30'),
             'pre_2025Q3':(None,'2025-06-30'),'2025Q3':('2025-07-01','2025-09-30'),
             'post_2025Q3':('2025-10-01','2026-05-28')}
    for market in MARKETS:
        folder=s.OUT/market;manifest=json.loads((folder/'manifest.json').read_text());manifests[market]=manifest
        assert manifest['status']=='complete'
        assert manifest['sources']=={str(p.relative_to(s.ROOT)):s.r.c.sha(p) for p in s.paths(market)}
        assert all(s.r.c.sha(folder/k)==v for k,v in manifest['outputs'].items())
        d=pd.read_parquet(folder/'daily.parquet');f=pd.read_parquet(folder/'factor_daily.parquet')
        pdaily=d.pivot(index='date',columns='method',values='net_return')[s.METHODS]
        dates=pdaily.index;names=manifest['factor_names'];nf=len(names)
        fd=f.set_index(['date','method'])[names].unstack('method').reindex(dates)
        for method in s.METHODS:
            factor=fd.xs(method,axis=1,level=1)[names]
            np.testing.assert_allclose(factor.mean(axis=1),pdaily[method],rtol=0,atol=1e-15)
        alld[market]=pdaily
        cum=(1+pdaily).cumprod()-1
        qr=cum.groupby(cum.index.to_period('Q')).last().rename_axis('quarter').reset_index()
        qr['quarter']=qr.quarter.astype(str);qr.insert(0,'market',market);paths.append(qr)
        for period,(begin,end) in periods.items():
            sample=pdaily.loc[begin:end]
            for method in s.METHODS:
                nav=np.r_[1.,np.cumprod(1+sample[method].to_numpy())]
                performance.append({'market':market,'method':method,'period':period,
                    'start':sample.index[0],'end':sample.index[-1],'total_net_return':nav[-1]-1,
                    'max_drawdown':float((nav/np.maximum.accumulate(nav)-1).min())})
        for period,begin in [('all_complete_months',None),('common_46months','2022-07-01')]:
            month=monthly(pdaily,market,begin);factor_month=monthly(fd,market,begin)
            if period=='common_46months':assert len(month)==46;common[market]=month
            for method in ['M6_q',*s.METHODS[3:]]:
                for reference in ['A','B','M6_q','both']:
                    if method==reference:continue
                    refs=['A','B'] if reference=='both' else [reference]
                    delta=np.minimum.reduce([(month[method]-month[b]).to_numpy() for b in refs])
                    factor=factor_month.xs(method,axis=1,level=1)[names]
                    fdelta=np.minimum.reduce([(factor-factor_month.xs(b,axis=1,level=1)[names]).to_numpy() for b in refs])
                    win=delta>TOL;fwin=fdelta>TOL
                    comparisons.append({'market':market,'method':method,'reference':reference,'period':period,
                        'months':len(delta),'wins':int(win.sum()),'win_rate':win.mean(),
                        'mean_delta_pp':delta.mean()*100,'median_delta_pp':np.median(delta)*100,
                        'factors_winning_majority':int((fwin.mean(axis=0)>.5).sum()),
                        'months_majority_factors':float((fwin.mean(axis=1)>.5).mean())})
        pol=pd.read_parquet(folder/'policies.parquet')
        for period,(begin,end) in periods.items():
            p=pol[pol.date.between(pd.Timestamp(begin or '1900-01-01'),pd.Timestamp(end))]
            for method,g in p.groupby('method'):
                v=g[s.DIMS].to_numpy();l1=abs(v).sum(axis=1)
                weights.append({'market':market,'method':method,'period':period,'mean_l1':l1.mean(),
                    'zero_dimension_fraction':float((v==0).mean()),'all_zero_fraction':float((l1==0).mean()),
                    'saturated_fraction':float((l1>=1-1e-12).mean())})
        dec=pd.read_csv(folder/'decisions.csv');dec.insert(0,'market',market);decisions.append(dec)
    comp=pd.DataFrame(comparisons);perf=pd.DataFrame(performance);weight=pd.DataFrame(weights);infer=bootstrap(common)
    for name,table in [('monthly_comparisons',comp),('performance',perf),('weight_diagnostics',weight),
                       ('paired_inference',infer),('quarter_end_cumulative',pd.concat(paths)),('quarterly_decisions',pd.concat(decisions))]:
        table.to_csv(OUT/(name+'.csv'),index=False)
    plot_paths(alld,comp,'M6_A_q','m6_vs_a_relative','M6_q 改为“候选修复能否胜过 A”，会怎样？')
    plot_paths(alld,comp,'M6_gateA_q','m6_vs_a_gate','辅助对照：保留 M6_q 原权重，只关闭不如 A 的维度')
    win_chart(comp)
    full=perf[perf.period=='full'].pivot(index='market',columns='method',values='total_net_return')
    recent=comp[comp.period=='common_46months'].set_index(['market','method','reference'])
    rows=[]
    for m in MARKETS:
        row={'market':m,'A_total_pct':100*full.loc[m,'A'],'B_total_pct':100*full.loc[m,'B'],
             'M6_q_total_pct':100*full.loc[m,'M6_q'],'M6_A_q_total_pct':100*full.loc[m,'M6_A_q'],
             'new_minus_M6_pp':100*(full.loc[m,'M6_A_q']-full.loc[m,'M6_q']),
             'gate_minus_M6_pp':100*(full.loc[m,'M6_gateA_q']-full.loc[m,'M6_q'])}
        for reference in ['A','B','M6_q','both']:
            row['new_month_win_vs_'+reference]=recent.loc[(m,'M6_A_q',reference),'win_rate']
        rows.append(row)
    summary=pd.DataFrame(rows);summary.to_csv(OUT/'summary.csv',index=False)
    text=[
        'M6_q 改成对照 A：固定规则历史实验（2026-11-10）',
        '主图：m6_vs_a_relative.png / .svg；辅助门槛图：m6_vs_a_gate.png / .svg；月胜率图：monthly_win_rates.png / .svg。',
        '',
        '新版 M6_A_q：每个维度看过去126个交易日，先在偏高/偏低中选平均日净收益较好的一侧；它相对A的平均日收益差必须大于0，否则该维度不修复。',
        '力度由领先A的幅度除以该候选自己的历史尺度决定，再按原来的六维归一化、季度冻结和每日股票评分执行。历史尺度为绝对平均收益差的扩展90%分位，至少250个有效历史均值。',
        '辅助版 M6_gateA_q：只给原版增加相同A门槛；关闭的维度不重新分配给其他维度。因此它保留其余权重，帮助判断效果来自开关还是权重重算。',
        '共同条件：仅用到t-2收益，lambda=0.5，六维不变，41个因子，10%主动退出股票只数上限，买5/卖15基点费用，2020起相同现金初始状态，持仓连续。科创50从2020-07-24起。',
        '对照用的A是与候选同日起步的影子A；并非用今日实盘账户与2018起步候选混配。原始A/B/M6_q已按日、按41个因子逐一复核，误差为0。',
        '权重归零意味着恢复A的打分规则；已有持仓仍需受调仓限制逐步变化，不代表立即复制独立A账户的收益。',
        '',
        '全期累计净收益和近46个月胜率：'
    ]
    for row in rows:
        text.append(f"{NAMES[row['market']]}：A {row['A_total_pct']:+.2f}%，B {row['B_total_pct']:+.2f}%，M6_q {row['M6_q_total_pct']:+.2f}%，新版 {row['M6_A_q_total_pct']:+.2f}%；新版较M6_q {row['new_minus_M6_pp']:+.2f}个百分点，近46月胜过M6_q的比例 {row['new_month_win_vs_M6_q']:.1%}。")
    improvements=int((summary.new_minus_M6_pp>0).sum())
    strong=int(((infer.family_low_pp>0)&(infer.method=='M6_A_q')).sum())
    text.extend(['',f'全期新版在{improvements}/6市场累计收益高于原版；这不足以说明所有市场都该替换原版。',
        f'46个月配对月收益差的3个月区组自助法，同时校正12项对照后，新版显著为正的市场数为{strong}/6。详见paired_inference.csv；这只是对这段重复使用历史的统计描述。',
        '为什么可能没有一致提升：原版看的是高低两种修复的相对强弱；新版还引入候选对A的共同涨落，并重新缩放、重新分配六维权重。主图变化不能全归因于“不修复”开关，需结合辅助图。',
        '在共同46个月内，六个市场的新规则都没有出现六个维度同时关闭；平均总修复强度仍约0.92至1.00。因此，这个版本增加了逐维度筛选，但未形成经常整体停用修复的开关。',
        '同时，候选影子账户是单一维度二元乘分，真实M6采用六维连续乘分且持仓受限；某个影子候选历史上胜过A，不保证组合后的实际M6未来也能胜过A。',
        '',
        '口径：各因子账户日收益先等权平均，再逐日复利；主图季度末取点。2026Q2只到05-28。胜率只使用完整月，近46月为2022-07至2026-04；平局不算胜，仍在分母。',
        '本图比较M6自身；参考的b_vs_ml_combo.svg包含额外repair，所以其中M6曲线与本图并非同一版本。',
        '本次无参数搜索；规则在新回测前固定，但2020—2026历史已被多次研究，不是全新未见样本。',
        '',
        '复现：.venv/bin/python possible_dir/m6_explained/a_relative_replay.py --resume --workers 2',
        '作图：.venv/bin/python possible_dir/m6_explained/a_relative_plot.py'
    ])
    (OUT/'实验说明.txt').write_text('\n'.join(text)+'\n')
    audit={'protocol_sha256':s.r.c.sha(s.HERE/'a_relative_protocol.json'),
           'analysis_sha256':s.r.c.sha(Path(__file__)),
           'baseline_max_error':max(max(m['factor_daily_max_error'],m['portfolio_daily_max_error']) for m in manifests.values()),
           'markets':{m:{k:v[k] for k in ['sessions','start','end','topk','n_drop','signal_audit']} for m,v in manifests.items()},
           'source_manifests':{m:s.r.c.sha(s.OUT/m/'manifest.json') for m in MARKETS},
           'outputs':{p.name:s.r.c.sha(p) for p in OUT.iterdir() if p.name!='validation.json'}}
    (OUT/'validation.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False)+'\n')
    print(summary.to_string(index=False))
    print(infer.to_string(index=False))
    print('Saved',OUT,flush=True)


if __name__=='__main__':main()
