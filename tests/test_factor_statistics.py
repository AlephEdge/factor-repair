import numpy as np
import pandas as pd
import pytest
from factor_repair.factor_statistics import factor_groups, ranking_statistics, descriptive_tables


def test_group_membership_is_exhaustive_and_disjoint():
    config={'groups':{'g':{'members':['A','B']}}}
    assert factor_groups(config,['B','A'])=={'A':'g','B':'g'}
    with pytest.raises(ValueError):factor_groups(config,['A'])
    config['groups']['h']={'members':['A']}
    with pytest.raises(ValueError):factor_groups(config,['A','B'])


def test_rank_changes_ignore_monotone_rescaling_and_measure_reversal():
    obs=pd.DataFrame({'date':pd.Timestamp('2024-01-02'),'asset':['a','b','c','d'],
                      'eligible':[True,True,True,False],'A':[1.,2.,3.,100.]})
    original=obs[['date','asset','A']]
    scaled=original.assign(A=original.A*7+1)
    assert ranking_statistics(obs,original,scaled,['A']).ranking_changed_dates.iloc[0]==0
    reversed_=original.assign(A=-original.A)
    result=ranking_statistics(obs,original,reversed_,['A']).iloc[0]
    assert result.ranking_changed_dates==1
    assert result.mean_rank_correlation==pytest.approx(-1.)


def toy():
    rows=[];performance=[];ranking=[]
    dates=pd.to_datetime(['2024-03-28','2024-03-29','2024-04-01'])
    for market in ['m','n']:
        for factor in ['A','B']:
            value={('m','A'):.01,('m','B'):0.,('n','A'):-.01,('n','B'):.02}[market,factor]
            for method in ['original','repair']:
                r=0. if method=='original' else value
                total=(1+r)**len(dates)-1
                performance.append(dict(market=market,method=method,signal=factor,
                    net_total_return=total,annual_return=(1+total)**(252/len(dates))-1,
                    sharpe=0.,max_drawdown=max(0.,-total)))
                ranking.append(dict(market=market,method=method,signal=factor,
                    ranking_changed_dates=int(r!=0),ranking_dates=3))
                for date in dates:
                    rows.append(dict(market=market,method=method,signal=factor,date=date,
                        net_return=r,cost=0.,turnover=0.,cash_weight=0.))
    return pd.DataFrame(performance),pd.DataFrame(rows),pd.DataFrame(ranking)


def test_success_rates_pair_each_factor_and_keep_ties_out_of_conditional_denominator():
    perf,daily,rank=toy()
    tables=descriptive_tables(perf,daily,rank,{'A':'g','B':'g'},'2024-04-30')
    row=tables['by_method'].iloc[0]
    assert (row.cases,row.wins,row.losses,row.ties)==(4,2,1,1)
    assert row.success_rate==.5
    assert row.success_when_account_changed==pytest.approx(2/3)
    assert row.profitable_before==0 and row.profitable_after==2
    assert (row.quarter_cases,row.quarter_wins,row.quarter_losses,row.quarter_ties)==(8,4,2,2)
    assert tables['quarters'].partial.sum()==4
    assert (tables['by_factor'].wins==1).all()
    assert (tables['by_factor'].cases==2).all()


def test_group_returns_average_daily_accounts_before_compounding():
    perf,daily,rank=toy()
    tables=descriptive_tables(perf,daily,rank,{'A':'g','B':'g'},'2024-04-30')
    group=tables['group_performance'].set_index('market')
    assert group.loc['m','annual_return']==pytest.approx(1.005**252-1)
    assert group.loc['n','annual_return']==pytest.approx(1.005**252-1)
    assert not np.isclose(tables['by_group'].group_portfolio_annual_gain_pp.iloc[0],
                          tables['by_group'].mean_factor_annual_gain_pp.iloc[0])


@pytest.mark.parametrize('methods',[['original'],['repair'],['original','repair']])
def test_missing_interior_dates_cannot_change_the_paired_period(methods):
    perf,daily,rank=toy()
    missing=(daily.market.eq('m')&daily.signal.eq('A')&daily.method.isin(methods)
             &daily.date.eq(pd.Timestamp('2024-03-29')))
    with pytest.raises(ValueError,match='Unpaired factor account dates'):
        descriptive_tables(perf,daily.loc[~missing],rank,{'A':'g','B':'g'},'2024-04-30')


@pytest.mark.parametrize('table_name',['performance','daily','ranking'])
@pytest.mark.parametrize('method',['original','repair'])
def test_missing_whole_account_cells_are_rejected(table_name,method):
    perf,daily,rank=toy()
    tables={'performance':perf,'daily':daily,'ranking':rank}
    table=tables[table_name]
    missing=table.market.eq('m')&table.method.eq(method)&table.signal.eq('A')
    tables[table_name]=table.loc[~missing]
    with pytest.raises(ValueError,match=f'Incomplete or unexpected {table_name}'):
        descriptive_tables(tables['performance'],tables['daily'],tables['ranking'],
                           {'A':'g','B':'g'},'2024-04-30')


def test_consistently_missing_account_cells_still_cannot_shrink_denominators():
    tables=[]
    for table in toy():
        missing=table.market.eq('m')&table.method.eq('repair')&table.signal.eq('A')
        tables.append(table.loc[~missing])
    with pytest.raises(ValueError,match='Incomplete or unexpected performance'):
        descriptive_tables(*tables,{'A':'g','B':'g'},'2024-04-30')


def test_group_members_cannot_disappear_from_every_input():
    tables=[table.loc[table.signal.ne('B')] for table in toy()]
    with pytest.raises(ValueError,match='Incomplete or unexpected performance'):
        descriptive_tables(*tables,{'A':'g','B':'g'},'2024-04-30')


def test_original_ranking_cells_must_also_be_unique():
    perf,daily,rank=toy()
    rank=pd.concat([rank,rank.loc[rank.method.eq('original')].iloc[[0]]],ignore_index=True)
    with pytest.raises(ValueError,match='Duplicate ranking'):
        descriptive_tables(perf,daily,rank,{'A':'g','B':'g'},'2024-04-30')


def test_conditional_success_counts_only_wins_in_changed_accounts():
    dates=pd.bdate_range('2024-01-01',periods=500)
    performance=[];daily=[];ranking=[]
    # Subthreshold daily differences can compound past the cumulative-return
    # tolerance. Such a win belongs outside the changed-account cohort.
    for factor,base,change in [('A',.01,5e-13),('B',0.,1e-4)]:
        for method in ['original','repair']:
            value=base+(change if method=='repair' else 0.)
            total=(1+value)**len(dates)-1
            performance.append(dict(market='m',method=method,signal=factor,
                net_total_return=total,annual_return=(1+total)**(252/len(dates))-1,
                sharpe=0.,max_drawdown=0.))
            ranking.append(dict(market='m',method=method,signal=factor,
                ranking_changed_dates=0,ranking_dates=len(dates)))
            for date in dates:
                daily.append(dict(market='m',method=method,signal=factor,date=date,
                    net_return=value,cost=0.,turnover=0.,cash_weight=0.))
    tables=descriptive_tables(pd.DataFrame(performance),pd.DataFrame(daily),
                              pd.DataFrame(ranking),{'A':'g','B':'g'},'2025-12-31')
    cases=tables['cases'].set_index('factor')
    assert cases.loc['A','outcome']=='win'
    assert not cases.loc['A','account_path_changed']
    for table_name in ['by_method','by_group']:
        row=tables[table_name].iloc[0]
        assert (row.wins,row.account_changed_cases,row.account_changed_wins)==(2,1,1)
        assert row.success_when_account_changed==1.
    factor=tables['by_factor'].set_index('factor').loc['A']
    assert factor.account_changed_wins==0
    assert np.isnan(factor.success_when_account_changed)


def test_positive_drawdown_gain_means_smaller_drawdown():
    perf,daily,rank=toy()
    perf['max_drawdown']=np.where(perf.method.eq('original'),.3,.1)
    tables=descriptive_tables(perf,daily,rank,{'A':'g','B':'g'},'2024-04-30')
    assert tables['cases'].drawdown_gain_pp.to_numpy()==pytest.approx(np.full(4,20.))
    assert tables['by_method'].mean_drawdown_gain_pp.iloc[0]==pytest.approx(20.)


def test_profitability_transitions_distinguish_rescues_and_losses():
    perf,daily,rank=toy()
    # A/m becomes profitable, A/n loses profitability, B/m stays profitable,
    # and B/n improves while remaining unprofitable.
    totals={('m','A'):(-.1,.1),('n','A'):(.1,-.1),
            ('m','B'):(.1,.2),('n','B'):(-.2,-.1)}
    for index,row in perf.iterrows():
        value=totals[row.market,row.signal][int(row.method=='repair')]
        perf.loc[index,'net_total_return']=value
        perf.loc[index,'annual_return']=(1+value)**(252/3)-1
        daily.loc[daily.market.eq(row.market)&daily.method.eq(row.method)
                  &daily.signal.eq(row.signal),'net_return']=(1+value)**(1/3)-1
    tables=descriptive_tables(perf,daily,rank,{'A':'g','B':'g'},'2024-04-30')
    for table_name in ['by_method','by_group']:
        row=tables[table_name].iloc[0]
        assert (row.profitable_before,row.profitable_after)==(2,2)
        assert (row.became_profitable,row.lost_profitability)==(1,1)
        assert row.improved_and_profitable==2
    factors=tables['by_factor'].set_index('factor')
    assert (factors.loc['A','became_profitable'],factors.loc['A','lost_profitability'])==(1,1)
    assert (factors.loc['B','became_profitable'],factors.loc['B','lost_profitability'])==(0,0)
