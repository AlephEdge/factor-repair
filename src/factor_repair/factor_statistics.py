"""Descriptive factor repair rates; never selects or fits a repair."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

RETURN_TOLERANCE = 1e-10  # Return fraction, solely to ignore floating-point equality.


def factor_groups(configuration, factors):
    mapping={factor:group for group,record in configuration['groups'].items() for factor in record['members']}
    members=[factor for record in configuration['groups'].values() for factor in record['members']]
    if len(members)!=len(set(members)) or set(members)!=set(factors):
        raise ValueError('Factor groups must be disjoint and cover the evaluated factors exactly')
    return mapping


def ranking_statistics(observations, original, repaired, factors):
    """Measure changes to eligible within-day rankings, not raw score scales."""
    keys=['date','asset']
    index=pd.MultiIndex.from_frame(observations[keys])
    before=original.set_index(keys).reindex(index)[factors].to_numpy(float)
    after=repaired.set_index(keys).reindex(index)[factors].to_numpy(float)
    eligible=observations.eligible.to_numpy(bool)
    changed=np.zeros(len(factors),int);days=np.zeros(len(factors),int)
    original_constant=np.zeros(len(factors),int);correlation=np.zeros(len(factors));correlation_days=np.zeros(len(factors),int)
    for loc in observations.groupby('date',sort=True).indices.values():
        loc=np.asarray(loc);loc=loc[eligible[loc]]
        if len(loc)<2:continue
        a=rankdata(before[loc],axis=0);b=rankdata(after[loc],axis=0)
        changed+=np.any(a!=b,axis=0);days+=1
        a-=a.mean(axis=0);b-=b.mean(axis=0)
        norm_a=(a*a).sum(axis=0);norm_b=(b*b).sum(axis=0)
        valid=(norm_a>0)&(norm_b>0)
        original_constant+=norm_a==0
        correlation+=np.divide((a*b).sum(axis=0),np.sqrt(norm_a*norm_b),out=np.zeros(len(factors)),where=valid)
        correlation_days+=valid
    return pd.DataFrame(dict(signal=factors,ranking_changed_dates=changed,ranking_dates=days,
        original_constant_dates=original_constant,
        mean_rank_correlation=np.divide(correlation,correlation_days,out=np.full(len(factors),np.nan),where=correlation_days>0)))


def _outcome(delta):
    return np.where(delta>RETURN_TOLERANCE,'win',np.where(delta < -RETURN_TOLERANCE,'loss','tie'))


def descriptive_tables(performance, daily, ranking, groups, cutoff):
    """Compare each factor with itself, preserving market and quarter pairing.

    Success is a strictly larger net cumulative return over the paired period.
    Rates count observed cells, not independent Bernoulli trials or p-values.
    """
    performance=performance.rename(columns={'signal':'factor'}).copy()
    daily=daily.rename(columns={'signal':'factor'}).copy()
    ranking=ranking.rename(columns={'signal':'factor'}).copy()
    keys=['market','method','factor']
    daily['date']=pd.to_datetime(daily.date)
    for name,table in [('performance',performance),('daily',daily),('ranking',ranking)]:
        cell_keys=keys+['date'] if name=='daily' else keys
        if table[cell_keys].isna().any().any():
            raise ValueError(f'Missing {name} evaluation keys')
        if table.duplicated(cell_keys).any():
            raise ValueError(f'Duplicate {name} method/factor evaluation cells')
    # Validate the complete grid before any inner joins can discard absent cells.
    markets=pd.concat([table.market for table in [performance,daily,ranking]]).unique()
    all_methods=pd.concat([table.method for table in [performance,daily,ranking]]).unique()
    methods=[method for method in all_methods if method!='original']
    if not len(markets) or 'original' not in all_methods or not methods or not groups:
        raise ValueError('Original and repaired factor evaluation cells are required')
    expected=pd.MultiIndex.from_product([markets,all_methods,list(groups)],names=keys)
    for name,table in [('performance',performance),('daily',daily),('ranking',ranking)]:
        actual=pd.MultiIndex.from_frame(table[keys].drop_duplicates())
        if len(expected.difference(actual)) or len(actual.difference(expected)):
            raise ValueError(f'Incomplete or unexpected {name} method/factor evaluation cells')
    for market,part in daily.groupby('market',sort=False):
        # With unique daily keys and complete cells, equal counts against the
        # market's union of dates require every account to use every same date.
        counts=part.groupby(['method','factor'],sort=False).date.nunique()
        if not counts.eq(part.date.nunique()).all():
            raise ValueError(f'Unpaired factor account dates in {market}')
    baseline=performance[performance.method.eq('original')].drop(columns='method')
    baseline=baseline.rename(columns={column:'original_'+column for column in baseline if column not in ['market','factor']})
    cases=performance[performance.method.ne('original')].merge(baseline,on=['market','factor'],validate='many_to_one')
    cases['total_gain']=cases.net_total_return-cases.original_net_total_return
    cases['annual_gain_pp']=100*(cases.annual_return-cases.original_annual_return)
    cases['outcome']=_outcome(cases.total_gain)
    cases['sharpe_gain']=cases.sharpe-cases.original_sharpe
    cases['drawdown_gain_pp']=100*(cases.original_max_drawdown-cases.max_drawdown)
    cases['profitable_after']=cases.net_total_return>RETURN_TOLERANCE
    cases['profitable_before']=cases.original_net_total_return>RETURN_TOLERANCE
    cases['material_win_1pp']=cases.annual_gain_pp>=1.
    cases=cases.merge(ranking,on=keys,validate='one_to_one')
    cases['ranking_changed']=cases.ranking_changed_dates>0
    path_fields=['net_return','cost','turnover','cash_weight']
    original=daily[daily.method.eq('original')][['market','factor','date',*path_fields]]
    original=original.rename(columns={column:'original_'+column for column in path_fields})
    paired=daily[daily.method.ne('original')].merge(original,on=['market','factor','date'],validate='many_to_one')
    if paired[['original_'+column for column in path_fields]].isna().any().any():
        raise ValueError('Unpaired factor account dates')
    paired['account_path_changed']=np.any(np.column_stack([
        np.abs(paired[column]-paired['original_'+column])>1e-12 for column in path_fields]),axis=1)
    paths=paired.groupby(keys,sort=False).account_path_changed.any().rename('account_path_changed').reset_index()
    cases=cases.merge(paths,on=keys,validate='one_to_one')
    cases['group']=cases.factor.map(groups)
    if cases.group.isna().any():raise ValueError('Missing factor category')
    daily['quarter']=daily.date.dt.to_period('Q').astype(str)
    quarterly=daily.groupby(keys+['quarter'],sort=False).net_return.agg(lambda values:np.prod(1+values)-1).rename('net_total_return').reset_index()
    original_q=quarterly[quarterly.method.eq('original')].drop(columns='method').rename(columns={'net_total_return':'original_net_total_return'})
    quarters=quarterly[quarterly.method.ne('original')].merge(original_q,on=['market','factor','quarter'],validate='many_to_one')
    quarters['gain_pp']=100*(quarters.net_total_return-quarters.original_net_total_return)
    quarters['outcome']=_outcome(quarters.net_total_return-quarters.original_net_total_return)
    quarters['partial']=pd.PeriodIndex(quarters.quarter,freq='Q').end_time.normalize()>pd.Timestamp(cutoff)
    quarters['group']=quarters.factor.map(groups)

    def summarize(columns):
        records=[]
        for values,part in cases.groupby(columns,sort=False):
            values=values if isinstance(values,tuple) else (values,)
            row=dict(zip(columns,values));wins=int(part.outcome.eq('win').sum());losses=int(part.outcome.eq('loss').sum())
            changed=int(part.account_path_changed.sum());rank_changed=int(part.ranking_changed.sum())
            changed_wins=int((part.account_path_changed&part.outcome.eq('win')).sum())
            row.update(factors=part.factor.nunique(),markets=part.market.nunique(),cases=len(part),
                wins=wins,losses=losses,ties=int(part.outcome.eq('tie').sum()),success_rate=wins/len(part),
                ranking_changed_cases=rank_changed,account_changed_cases=changed,account_changed_wins=changed_wins,
                success_when_account_changed=changed_wins/changed if changed else np.nan,
                mean_factor_annual_gain_pp=part.annual_gain_pp.mean(),median_factor_annual_gain_pp=part.annual_gain_pp.median(),
                mean_total_gain_pp=part.total_gain.mean()*100,
                profitable_before=int(part.profitable_before.sum()),profitable_after=int(part.profitable_after.sum()),
                became_profitable=int((~part.profitable_before&part.profitable_after).sum()),
                lost_profitability=int((part.profitable_before&~part.profitable_after).sum()),
                improved_and_profitable=int((part.profitable_after&part.outcome.eq('win')).sum()),
                material_wins_1pp=int(part.material_win_1pp.sum()),
                mean_sharpe_gain=part.sharpe_gain.mean(),mean_drawdown_gain_pp=part.drawdown_gain_pp.mean())
            q=quarters
            for column,value in zip(columns,values):q=q[q[column].eq(value)]
            row.update(quarter_cases=len(q),quarter_wins=int(q.outcome.eq('win').sum()),
                quarter_losses=int(q.outcome.eq('loss').sum()),quarter_ties=int(q.outcome.eq('tie').sum()),
                quarter_success_rate=q.outcome.eq('win').mean())
            records.append(row)
        return pd.DataFrame(records)
    by_method=summarize(['method']);by_factor=summarize(['method','factor']);by_group=summarize(['method','group'])
    # Group-account performance uses mean daily sleeve returns, then compounds.
    # Averaging factor CAGRs would answer a different question.
    grouped=daily.assign(group=daily.factor.map(groups)).groupby(['market','method','group','date'],sort=False).net_return.mean().reset_index()
    group_records=[]
    for (market,method,group),part in grouped.groupby(['market','method','group'],sort=False):
        wealth=np.prod(1+part.net_return)
        group_records.append(dict(market=market,method=method,group=group,
            annual_return=wealth**(252/len(part))-1,net_total_return=wealth-1))
    group_performance=pd.DataFrame(group_records)
    a=group_performance[group_performance.method.eq('original')].drop(columns='method').rename(columns={'annual_return':'original_annual_return','net_total_return':'original_net_total_return'})
    group_gain=group_performance[group_performance.method.ne('original')].merge(a,on=['market','group'],validate='many_to_one')
    group_gain['group_annual_gain_pp']=100*(group_gain.annual_return-group_gain.original_annual_return)
    grouped_gains=group_gain.groupby(['method','group']).group_annual_gain_pp.agg(['mean',lambda values:int((values>1e-8).sum())]).reset_index()
    grouped_gains.columns=['method','group','group_portfolio_annual_gain_pp','group_portfolio_winning_markets']
    by_group=by_group.merge(grouped_gains,on=['method','group'],validate='one_to_one')
    return dict(cases=cases,by_method=by_method,by_factor=by_factor,by_group=by_group,quarters=quarters,group_performance=group_gain)
