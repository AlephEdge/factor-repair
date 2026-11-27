"""Paired scores, continuous-account metrics, market detail and a two-panel PNG."""
from pathlib import Path
import json
import os
import tempfile

import numpy as np
import pandas as pd

from experiment import HERE,ROOT,OUT,RESULTS,P,MODELS,MARKETS,ORIGIN,align_saved_g,model_paths,draw,sha,r

TOL=P['tolerance_pp']
LABEL={'M6_q':'M6','FFN_q':'FFN','Tree_S1':'树 S1','Kalman_exp':'卡尔曼'}
COLORS={'M6_q':'#5c6876','FFN_q':'#176e75','Tree_S1':'#ad594b','Kalman_exp':'#6b5b99'}
NAMES=dict(zip(MARKETS,['标普500','纳斯达克100','沪深300','科创50','上证50','中证1000']))


def total(r,axis=0):
    return np.expm1(np.log1p(r).sum(axis=axis))


def annual(r,days):
    return 100*np.expm1(np.log1p(r).sum(axis=0)*365.2425/days)


def interval(values):
    n=len(values)
    rng=np.random.default_rng(P['seed'])
    starts=rng.integers(n,size=(5000,(n+2)//3))
    draws=((starts[:,:,None]+np.arange(3))%n).reshape(len(starts),-1)[:,:n]
    return np.quantile(np.asarray(values)[draws].mean(axis=1),[.025,.975])


def production_check(market, calendar, dates, m6, raw, starts):
    """Independent single-sleeve executor for a drawn date and its following anniversary."""
    from factor_repair.execution import long_only_portfolio
    draws=[d for d in starts if d!=ORIGIN]
    anchor=draws[(len(draws)-1)//2]
    i=starts.index(anchor)
    pair=calendar[calendar.start.eq(anchor)].sort_values('number').iloc[:2]
    first,second=pair['first']
    final=pair['last'].iloc[-1]
    cols=['date','asset','eligible','can_buy','can_sell','mark_return','stale_mark','benchmark_return']
    cache=r.c.OUT/'cache'/market
    frame=pd.read_parquet(cache/'frame.parquet',columns=cols,filters=[('date','<=',final)])
    assert frame.date.is_monotonic_increasing
    cfg=r.c.v18.study.configuration(r.c.PLAN,market)
    base=np.load(cache/'ranks.npy',mmap_mode='r')[0,:len(frame)]
    native=np.load(cache/'tilts.npy',mmap_mode='r')[1,:len(frame)]
    scores=base*(1+.5*native)
    result=long_only_portfolio(frame,scores,cfg,snapshot_dates=[first,second])
    snapshots=result.attrs['pretrade_snapshots']
    visible=(dates>=first)&(dates<=final)
    error=float(abs(result.loc[dates[visible],'net_return'].to_numpy()-m6[visible,0]).max())
    for j,model in enumerate(MODELS[1:]):
        g=align_saved_g(frame,model_paths(model,market)[1],'g_all' if model=='FFN_q' else 'g_style')
        for mode,begin in enumerate([first,second]):
            interval_days=(dates>=begin)&(dates<=final)
            select=frame.date.ge(begin).to_numpy()
            actual=long_only_portfolio(frame.loc[select],(base*(1+.5*g))[select],cfg,initial_state=snapshots[begin])
            saved=raw[interval_days,i,mode,j,0]
            assert actual.index.equals(dates[interval_days])
            error=max(error,float(abs(actual.net_return.to_numpy()-saved).max()))
    assert error<2e-11,(market,error)
    return dict(start=first.date().isoformat(),second_start=second.date().isoformat(),last=final.date().isoformat(),
                first_factor_max_error=error)


def collect():
    starts,candidates=draw()
    windows,accounts,audits=[],[],{}
    independent={}
    cap_errors=[]
    overlap=[]
    for market in MARKETS:
        dest=OUT/market
        audit=json.loads((dest/'audit.json').read_text())
        for name,hashval in audit['outputs'].items():
            assert sha(dest/name)==hashval
        assert audit['inputs'][str((HERE/'protocol.json').relative_to(ROOT))]==sha(HERE/'protocol.json')
        cap_errors.append(audit['excess_exits'])
        audits[market]=audit['reference_max_error']
        calendar=pd.read_csv(dest/'calendar.csv',parse_dates=['start','first','last','mark'])
        with np.load(dest/'accounts.npz') as f:
            dates=pd.DatetimeIndex(f['dates'])
            marks=pd.DatetimeIndex(f['marks'])
            raw,m6=f['net'],f['baseline']
            assert list(f['models'])==MODELS and list(pd.DatetimeIndex(f['starts']))==starts
        independent[market]=production_check(market,calendar,dates,m6,raw,starts)
        calendar_days=(marks-dates).days.to_numpy()
        assert np.all(calendar_days>0) and (marks[:-1]==dates[1:]).all()
        common=dates>=max(starts)
        overlap.append(dict(market=market,union_days=len(dates),common_days=int(common.sum())))
        in_q2=(dates.to_period('Q').astype(str)=='2025Q2')
        months=dates.to_period('M')
        source_dates=pd.DatetimeIndex(pd.read_parquet(rpath(market),columns=['date']).date.unique()).sort_values()
        first_of_month=pd.Series(source_dates,index=source_dates.to_period('M')).groupby(level=0).min()
        for a,start in enumerate(starts):
            active=dates>=start
            native_daily=m6.mean(axis=1)
            continuous=np.column_stack([native_daily,raw[:,a,0].mean(axis=2)])
            assert np.isfinite(continuous[active]).all()
            pnl=total(continuous[active])*100
            cagr=annual(continuous[active],calendar_days[active].sum())
            on_common=annual(continuous[common],calendar_days[common].sum())
            without=active&~in_q2
            ex=annual(continuous[without],calendar_days[without].sum())
            # Count only complete civil months, locating the first local open in the full source.
            # The first month of the union starts after its first open unless the union starts
            # at the canonical month boundary; use the original cache calendar instead.
            monthly=[]
            for month in months[active].unique():
                if first_of_month[month]<start:
                    continue
                mask=months==month
                monthly.append(100*total(continuous[mask]))
            monthly=np.stack(monthly)
            equity=np.vstack([np.ones(len(MODELS)),np.cumprod(1+continuous[active],axis=0)])
            drawdown=100*(equity/np.maximum.accumulate(equity,axis=0)-1).min(axis=0)
            for k,model in enumerate(MODELS):
                accounts.append(dict(market=market,start=start,model=model,orders=int(active.sum()),
                    last_order=dates[-1],terminal_mark=marks[-1],total_return_pp=pnl[k],total_gain_pp=pnl[k]-pnl[0],
                    cagr_pp=cagr[k],cagr_gain_pp=cagr[k]-cagr[0],common_cagr_gain_pp=on_common[k]-on_common[0],
                    ex_2025Q2_cagr_gain_pp=ex[k]-ex[0],max_drawdown_pp=drawdown[k],full_months=len(monthly),
                    month_wins=int(np.sum(monthly[:,k]-monthly[:,0]>TOL))))
            for w in calendar[calendar.start==start].itertuples():
                mask=(dates>=w.first)&(dates<=w.last)
                assert np.any(mask) and marks[mask][-1]==w.mark
                base=m6[mask]
                for j,mode in enumerate(('continuous','paired')):
                    sub=np.concatenate([base[:,None,:],raw[mask,a,j]],axis=1)
                    ret=100*total(sub.mean(axis=2))
                    sleeves=100*total(sub)
                    for k,model in enumerate(MODELS):
                        factor_diff=sleeves[k]-sleeves[0]
                        windows.append(dict(market=market,start=start,number=w.number,first=w.first,last=w.last,mark=w.mark,
                            sessions=int(mask.sum()),complete=w.complete,days_2025Q2=int((mask&in_q2).sum()),mode=mode,
                            model=model,net_pp=ret[k],m6_pp=ret[0],gain_pp=ret[k]-ret[0],winning_factors=int(sum(factor_diff>TOL))))
    assert max(cap_errors)==0
    checks=dict(markets=len(MARKETS),factors=41,candidates=len(candidates),random_starts=len(starts)-1,reference=ORIGIN.date().isoformat(),
                reference_errors=audits,independent_executor=independent,max_exit_excess=max(cap_errors),calendar_overlap=overlap)
    return pd.DataFrame(windows),pd.DataFrame(accounts),checks


def rpath(market):
    return ROOT/'runs/v23_rank_quality/cache'/market/'frame.parquet'


def score(windows,accounts):
    full=windows[windows.complete].copy()
    # Drop the one complete window with greatest date overlap with 2025Q2 per market/start.
    periods=full[['market','start','number','days_2025Q2']].drop_duplicates()
    idx=periods.groupby(['market','start']).days_2025Q2.idxmax()
    omit=periods.loc[idx,['market','start','number','days_2025Q2']]
    assert omit.days_2025Q2.gt(0).all()
    full=full.merge(omit.drop(columns='days_2025Q2').assign(omit=True),on=['market','start','number'],how='left')
    full['omit']=full['omit'].eq(True)
    output=[]
    for (start,mode,model),group in full.groupby(['start','mode','model']):
        q=group.groupby('number').gain_pp.mean().sort_index()
        assert group.groupby('number').market.nunique().eq(len(MARKETS)).all()
        lo,hi=interval(q)
        cv=accounts[(accounts.start==start)&(accounts.model==model)]
        assert len(cv)==6
        output.append(dict(start=start,role='control' if start==ORIGIN else 'draw',mode=mode,model=model,
            complete_windows=len(q),market_windows=len(group),market_window_wins=int((group.gain_pp>TOL).sum()),
            market_win_rate=(group.gain_pp>TOL).mean(),majority_factor_rate=(group.winning_factors>=21).mean(),
            market_window_ties=int((group.gain_pp.abs()<=TOL).sum()),equal_market_window_wins=int((q>TOL).sum()),
            majority_factor_wins=int((group.winning_factors>=21).sum()),mean_net_pp=group.net_pp.mean(),
            mean_gain_pp=q.mean(),median_market_window_pp=group.gain_pp.median(),lo_pp=lo,hi_pp=hi,
            ex_star_mean_gain_pp=group.loc[group.market.ne('star50'),'gain_pp'].mean(),
            after_first_window_gain_pp=group.loc[group.number.gt(0),'gain_pp'].mean(),
            ex_q2_window_gain_pp=group.loc[~group.omit,'gain_pp'].mean(),
            total_return_pp=cv.total_return_pp.mean() if mode=='continuous' else np.nan,
            total_gain_pp=cv.total_gain_pp.mean() if mode=='continuous' else np.nan,
            cagr_pp=cv.cagr_pp.mean() if mode=='continuous' else np.nan,
            cagr_gain_pp=cv.cagr_gain_pp.mean() if mode=='continuous' else np.nan,
            common_cagr_gain_pp=cv.common_cagr_gain_pp.mean() if mode=='continuous' else np.nan,
            ex_2025Q2_cagr_gain_pp=cv.ex_2025Q2_cagr_gain_pp.mean() if mode=='continuous' else np.nan,
            monthly_wins=int(cv.month_wins.sum()) if mode=='continuous' else np.nan,
            monthly_cases=int(cv.full_months.sum()) if mode=='continuous' else np.nan))
    scorecard=pd.DataFrame(output)
    market=full.groupby(['start','market','mode','model']).agg(full_windows=('number','size'),mean_net_pp=('net_pp','mean'),
        mean_gain_pp=('gain_pp','mean'),wins=('gain_pp',lambda x:int((x>TOL).sum())),
        breadth_windows=('winning_factors',lambda x:int((x>=21).sum()))).reset_index()
    return scorecard,market


def verify_old(scorecard):
    previous=pd.read_csv(ROOT/'possible_dir/m6_explained/results/ml_capacity/summary.csv').set_index('method')
    control=scorecard[(scorecard.start==ORIGIN)&(scorecard['mode']=='paired')].set_index('model')
    for key,old in [('FFN_q','native_FFN'),('Tree_S1','native_S1')]:
        z=control.loc[key]
        assert len(control)==4 and z.market_windows==96
        for name,before in [('mean_gain_pp','avg_quarter_pp'),('ex_q2_window_gain_pp','omit_2025Q2_pp')]:
            assert abs(z[name]-previous.loc[old,before])<2e-9
        assert z.market_window_wins==previous.loc[old,'win_market_quarters']


def across_starts(scorecard):
    rows=[]
    scopes=['mean_gain_pp','ex_q2_window_gain_pp','ex_star_mean_gain_pp','after_first_window_gain_pp',
            'market_window_wins','majority_factor_wins']
    for (mode,model),g in scorecard.groupby(['mode','model']):
        random=g[g.role=='draw']
        control=g[g.role=='control'].iloc[0]
        metrics=scopes+(['cagr_pp','cagr_gain_pp','common_cagr_gain_pp','ex_2025Q2_cagr_gain_pp','total_return_pp','total_gain_pp']
                         if mode=='continuous' else [])
        for name in metrics:
            v=random[name]
            count_metric=name in ('market_window_wins','majority_factor_wins')
            rows.append(dict(mode=mode,model=model,metric=name,original=control[name],
                             minimum=v.min(),median=v.median(),maximum=v.max(),
                             positive_starts=np.nan if count_metric else int((v>TOL).sum()),
                             majority_starts=int((v>random.market_windows/2).sum()) if count_metric else np.nan,
                             total_starts=len(v)))
    return pd.DataFrame(rows)


def figure(scorecard,by_market):
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'quantaleph-matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=Path('/System/Library/Fonts/Supplemental/Arial Unicode.ttf')
    if font.is_file():
        plt.rcParams['font.family']=FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,
                         'font.size':11,'text.color':'#223548','axes.labelcolor':'#34495b','axes.edgecolor':'#c0cbd0'})
    fig,axs=plt.subplots(2,1,figsize=(11,7.6))
    fig.subplots_adjust(left=.11,right=.96,top=.81,bottom=.14,hspace=.63)
    fig.suptitle('换一个启动日，复杂模型还能否胜过 M6？',x=.06,y=.986,ha='left',fontsize=20)
    fig.text(.06,.91,'六个市场等权，各有 41 个因子。横轴为实际启动日，空心菱形为原起点，虚线为 M6。',color='#4d606e')
    keys=[('continuous','cagr_gain_pp','连续持仓至同一终点','年化收益差（百分点）'),
          ('paired','mean_gain_pp','每三个月重新从同一 M6 持仓出发','三个月平均差（百分点）')]
    unique=sorted(scorecard.start.unique())
    from matplotlib.lines import Line2D
    for ax,(mode,col,title,unit) in zip(axs,keys):
        data=scorecard[scorecard['mode']==mode]
        ax.axhline(0,color='#566270',ls='--',lw=1)
        for j,k in enumerate(MODELS[1:]):
            z=data[data.model==k].set_index('start').reindex(unique)
            xx=np.arange(len(z))+.14*(j-1)
            is_control=z.role.eq('control').to_numpy()
            ax.scatter(xx[~is_control],z.loc[~is_control,col],s=48,c=COLORS[k],label=LABEL[k],zorder=3)
            ax.scatter(xx[is_control],z.loc[is_control,col],s=57,marker='D',edgecolor=COLORS[k],facecolor='white',lw=1.8,zorder=3)
        ax.set(xticks=np.arange(len(unique)),xticklabels=[pd.Timestamp(d).strftime('%m-%d') for d in unique],ylabel=unit)
        ax.set_title(title,loc='left',fontsize=13,pad=8)
        ax.grid(axis='y',alpha=.18)
        ax.margins(y=.2)
    handles=[Line2D([0],[0],marker='o',ls='',color=COLORS[k],label=LABEL[k]) for k in MODELS[1:]]
    fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.956,.887),ncol=3,frameon=False)
    fig.text(.06,.046,'每个点均包含六市场。十个起点共享大部分历史，点的分散程度衡量起点敏感性。',color='#4d606e',fontsize=10)
    fig.savefig(RESULTS/'start_sensitivity.png',dpi=180,facecolor='white')
    plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(12.5,5.0),sharex=True,sharey=True)
    fig.subplots_adjust(left=.105,right=.97,top=.74,bottom=.22,wspace=.15)
    fig.suptitle('同一次随机启动，在六个市场结果相同吗？',x=.055,y=.975,ha='left',fontsize=20)
    fig.text(.055,.864,'每三个月从相同的 M6 持仓比较。线段为十个随机起点的范围，圆点为中位数，空心菱形为原起点。',color='#4d606e')
    frame=by_market[by_market['mode']=='paired']
    for ax,model in zip(axs,MODELS[1:]):
        ax.axvline(0,color='#74818a',ls='--',lw=1)
        for i,m in enumerate(MARKETS):
            g=frame[(frame.market==m)&(frame.model==model)]
            rand=g[g.start!=ORIGIN].mean_gain_pp
            fixed=g[g.start==ORIGIN].mean_gain_pp.iloc[0]
            ax.plot([rand.min(),rand.max()],[i,i],lw=3,c=COLORS[model],solid_capstyle='round')
            ax.scatter(rand.median(),i,color=COLORS[model],s=45,zorder=3)
            ax.scatter(fixed,i+.15,marker='D',s=34,edgecolor='#34495b',facecolor='white',zorder=3)
        ax.set(title=LABEL[model],yticks=np.arange(len(MARKETS)),yticklabels=[NAMES[k] for k in MARKETS],ylim=(5.65,-.55))
        ax.grid(axis='x',alpha=.18)
    fig.text(.52,.105,'费后收益相对 M6 的三个月平均差（百分点）',ha='center')
    fig.text(.055,.034,'正数表示该模型领先。各起点和各指数共享行情，线段表示实际观察到的范围。',color='#4d606e',fontsize=10)
    fig.savefig(RESULTS/'market_sensitivity.png',dpi=180,facecolor='white')
    plt.close(fig)


def write_table(df,name):
    df.to_csv(RESULTS/(name+'.csv'),index=False,float_format='%.11g')


def main():
    windows,accounts,checks=collect()
    scorecard,by_market=score(windows,accounts)
    verify_old(scorecard)
    write_table(windows,'windows')
    write_table(accounts,'continuous_accounts')
    write_table(by_market,'market_results')
    write_table(scorecard,'by_start')
    write_table(across_starts(scorecard),'robustness')
    figure(scorecard,by_market)
    checks['original_ml_capacity_comparison']='matched FFN and S1 means, wins, 2025Q2 exclusions'
    (RESULTS/'validation.json').write_text(json.dumps(checks,indent=2))
    print(scorecard[(scorecard['mode']=='paired')&(scorecard.model!='M6_q')].pivot(
        index='start',columns='model',values='mean_gain_pp').round(4).to_string())


if __name__=='__main__':
    main()
