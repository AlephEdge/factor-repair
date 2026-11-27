"""Typeset audited revision CSVs. Statistical estimation lives in the analysis scripts."""
import csv
from pathlib import Path

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
MARKETS=['sp500','nasdaq100','csi300','star50','sse50','csi1000']
NAMES=dict(zip(MARKETS,['S\\&P 500','Nasdaq 100','CSI 300','STAR 50','SSE 50','CSI 1000']))
NAMES['equal_universe']='Equal-universe mean'
CONTRASTS={'M6_minus_A':r'$M_6-A$','B_minus_A':r'$B-A$','M6_minus_B':r'$M_6-B$'}
def read(folder,name):
    with (BASE/folder/name).open() as f:return list(csv.DictReader(f))
def num(x,d=3,sign=False):return f'{float(x):+.{d}f}' if sign else f'{float(x):.{d}f}'
def ci(a,b):return '['+num(a,3,True)+', '+num(b,3,True)+']'
out=[]
def table(command,caption,label,columns,header,rows,small=True):
    out.extend([r'\newcommand{'+chr(92)+command+r'}{%',r'\begin{table}[htbp]',r'\centering',
                r'\caption{'+caption+'}',r'\label{'+label+'}',r'\small' if small else '',
                r'\setlength{\tabcolsep}{5pt}',r'\begin{tabular}{'+columns+'}',r'\toprule',
                header+r' \\',r'\midrule'])
    out.extend(rows);out.extend([r'\bottomrule',r'\end{tabular}',r'\end{table}}',''])

inf=read('statistics','primary_inference.csv')
rows=[]
for market in [*MARKETS,'equal_universe']:
    for j,contrast in enumerate(CONTRASTS):
        r=next(r for r in inf if r['market']==market and r['contrast']==contrast and r['block_months']=='3')
        cells=[NAMES[market] if j==0 else '',CONTRASTS[contrast],num(r['mean_pp'],3,True),ci(r['point_low'],r['point_high']),ci(r['family_low'],r['family_high']),num(r['win_pct'],1)]
        rows.append(' & '.join(cells)+r' \\')
    if market!='equal_universe':rows.append(r'\addlinespace[3pt]')
table('PairedResultsTable',r'Monthly paired net-return comparisons, July 2022--April 2026: 46 complete order-months. The primary contrast is $M_6-A$. Means and intervals are in percentage points per month. All rows use the same 50,000 synchronous circular resamples with three-month blocks. Adjusted intervals cover separate families of 18 market-level and three aggregate contrasts. Win rates count strictly positive paired differences; the aggregate win rate uses 46 concurrent universe means.',
      'tab:paired-primary','llrccr',r'Universe & Contrast & Mean & Pointwise 95\% & Adjusted 95\% & Win (\%)',rows)

end=read('statistics','endpoint_sensitivity.csv');rows=[]
for market in [*MARKETS,'equal_universe']:
    values=[]
    for c in ['M6_minus_A','M6_minus_B']:
        for window in ['Jul2022_Mar2026','Jul2022_Apr2026']:
            r=next(r for r in end if r['market']==market and r['contrast']==c and r['window']==window)
            values.append(num(r['mean_pp'],3,True))
    rows.append(' & '.join([NAMES[market],*values])+r' \\')
table('EndpointTable',r'Endpoint sensitivity on the same monthly scale: the contrasts are $M_6-A$ and $M_6-B$. Means are pp/month; the 45-month window ends in March 2026 and the 46-month window adds April. These are dependent window perturbations, not independent validation samples.',
      'tab:endpoint','lrrrr',r'Universe & vs. $A$, 45 mo. & vs. $A$, 46 mo. & vs. $B$, 45 mo. & vs. $B$, 46 mo.',rows)

risk=read('statistics','risk_cost_table.csv');rows=[]
for market in MARKETS:
    for j,method in enumerate(['A','B','M6_q']):
        r=next(r for r in risk if r['market']==market and r['method']==method)
        values=[num(r[k],2) for k in ['cumulative_net_pct','annual_vol_pct','max_drawdown_depth_pct','mean_daily_two_sided_turnover_pct','mean_daily_fee_bp']]
        rows.append(' & '.join([NAMES[market] if j==0 else '',r'$M_6$' if method=='M6_q' else '$'+method+'$',*values])+r' \\')
    if market!=MARKETS[-1]:rows.append(r'\addlinespace[3pt]')
table('RiskCostTable',r'Risk and implementation costs for all three native strategies over the same 46 order-months. Return, annualized daily volatility ($\sqrt{252}$ scaling), maximum drawdown depth and daily gross turnover are percentages. Turnover is purchases plus sales divided by pre-trade NAV. Fees are mean basis points of NAV per day, already deducted from returns.',
      'tab:risk-cost','llrrrrr',r'Universe & Method & Return & Volatility & Drawdown & Turnover/day & Fee bp/day',rows)

mechanism=read('mechanisms','mechanism_revision_inference.csv')
mlabels={
'M6_minus_M2_native':r'Native $M_6-M_2$',
'M6_minus_M2_matched_G':r'Extra windows, matched native $\ell_1$',
'M6_minus_M2_fixed_L1':r'Native $M_6$ minus pure-20-day $M_2$, fixed $\ell_1=1$',
'M6_dynamic_L1_minus_M2_dynamic_L1':r'Six minus two dimensions, both $\ell_1=1$, common start',
'M6_dynamic_minus_static_L1':r'Six-dimensional dynamic minus static, $\ell_1=1$',
'M2_dynamic_minus_static_L1':r'Two-dimensional dynamic minus static, $\ell_1=1$'}
available=[r for r in mechanism if r['market']=='equal_universe' and r['block_months']=='3']
print('Mechanism contrast identifiers:',[r['contrast'] for r in available])
rows=[]
for r in available:
    label=mlabels.get(r['contrast'],r['contrast'].replace('_',r'\_'))
    rows.append(' & '.join([label,num(r['mean_pp'],3,True),ci(r['point_low_pp'],r['point_high_pp']),ci(r['adjusted_low_pp'],r['adjusted_high_pp'])])+r' \\')
table('MechanismControlTable',r'Additional mechanism controls: equal-universe mean monthly differences (pp), 46 order-months. The last three rows clone the same July 2022 $M_6$ state; the first three use native-inception paths. Three-month synchronous blocks, 50,000 draws; adjusted intervals cover the six displayed aggregate contrasts. Full market-level results use a separate 36-comparison family. These controls are not additional terms in the Shapley identity.',
      'tab:mechanism-controls','p{6.2cm}rcc',r'Contrast & Mean & Pointwise 95\% & Adjusted 95\%',rows)

stress=read('statistics','slippage_strategy_summary.csv');rows=[]
for bp in [0,5,10,20]:
    values=[num(next(r['cumulative_net_pct'] for r in stress if r['market']=='equal_universe' and r['method']==m and float(r['extra_cost_bp_per_traded_nav'])==bp),2) for m in ['A','B','M6_q']]
    rows.append(' & '.join([str(bp),*values])+r' \\')
table('CostStressTable',r'Additional execution-cost accounting stress. Entries are cumulative net returns (\%) averaged over six initially equal local wealth paths. Extra basis points apply to each dollar of observed two-sided turnover, on top of the original 5/15 bp buy/sell costs. Native trades remain fixed; this is not an impact or participation-constrained fill simulation.',
      'tab:cost-stress','rrrr',r'Extra bp per traded NAV & $A$ & $B$ & $M_6$',rows)

rows=[]
for file,key,title in [('leave_year_out.csv','omitted_year','Year '),('leave_universe_out.csv','omitted_market','Universe: ')]:
    data=read('statistics',file)
    identifiers=list(dict.fromkeys(r[key] for r in data if r['market']=='equal_universe'))
    for omitted in identifiers:
        part=[r for r in data if r['market']=='equal_universe' and r[key]==omitted]
        cells=[title+(NAMES.get(omitted,omitted)),part[0]['n_months']]
        cells += [num(next(r['mean_pp'] for r in part if r['contrast']==c),3,True) for c in CONTRASTS]
        rows.append(' & '.join(cells)+r' \\')
    if key=='omitted_year':rows.append(r'\midrule')
table('DeletionTable',r'Deletion sensitivity of the equal-universe mean monthly paired difference (pp). Year deletions remove only months within July 2022--April 2026, so 2022 and 2026 are partial-year segments. Universe deletions retain all 46 months and average the remaining five universes. No new holdout is created.',
      'tab:deletion','lrrrr',r'Omitted segment & Months & $M_6-A$ & $B-A$ & $M_6-B$',rows)

branches=read('mechanisms','same_B_state_quarter_summary.csv');rows=[]
for market in [*MARKETS,'equal_universe']:
    r=next(r for r in branches if r['method']=='M6_q' and r['market']==market)
    rows.append(' & '.join([NAMES[market],num(r['mean_same_B_state_pp'],3,True),num(r['mean_continuous_pp'],3,True),num(80.0 if market=='equal_universe' else r['branch_win_pct'],1)])+r' \\')
table('BranchTable',r'Quarterly $M_6-B$ comparisons from July 2022 through March 2026: 15 complete quarters per universe. Each branch starts from $B$\textquotesingle s identical pre-trade holdings and cash at that quarter\textquotesingle s first open. Means are pp/quarter. The aggregate win rate counts positive concurrent universe means across 15 quarters. Reset branches are separate experiments and cannot be compounded into a continuous strategy.',
      'tab:branches','lrrr',r'Universe & Common $B$ state & Native continuous & Branch wins (\%)',rows)

exposures=read('statistics','benchmark_exposure.csv');adjust=read('statistics','paired_benchmark_adjustment.csv');rows=[]
for market in MARKETS:
    betas=[num(next(r['beta'] for r in exposures if r['market']==market and r['method']==m and r['hac_lag']=='3'),3) for m in ['A','B','M6_q']]
    a=next(r for r in adjust if r['market']==market and r['contrast']=='M6_minus_A' and r['hac_lag']=='3')
    rows.append(' & '.join([NAMES[market],*betas,num(a['intercept_pp'],3,True),ci(a['intercept_low'],a['intercept_high'])])+r' \\')
table('BenchmarkTable',r'Descriptive benchmark-exposure adjustment, 46 monthly observations. Each strategy\textquotesingle s return is regressed on its own universe\textquotesingle s raw index return. The last columns regress $M_6-A$ on the same index, with an intercept and Bartlett HAC standard errors (three lags, normal 95\% intervals, no multiplicity correction). Intercepts and their intervals are pp/month. This is not an industry-, size- or risk-free-adjusted alpha.',
      'tab:benchmark','lrrrrr',r'Universe & $\beta_A$ & $\beta_B$ & $\beta_{M_6}$ & Paired intercept & HAC interval',rows)

rows=[];stalerows=[]
for market in MARKETS:
    path=BASE/'execution'/f'capacity_{market}.csv'
    if not path.exists():continue
    data=read('execution',path.name)
    r=next(r for r in data if r['method']=='M6_q' and float(r['aum_local'])==1e8)
    rows.append(' & '.join([NAMES[market],r['currency'],num(r['weighted_p95_participation_pct'],3),num(r['trade_weight_above_1pct_adv_pct'],3),num(r['trade_weight_above_5pct_adv_pct'],3),num(r['missing_adv_trade_pct'],3)])+r' \\')
    data=read('execution',f'stale_{market}.csv')
    base={m:next(x for x in data if x['method']==m and float(x['haircut'])==0) for m in ['A','B','M6_q']}
    shock={m:next(x for x in data if x['method']==m and float(x['haircut'])==1) for m in ['A','B','M6_q']}
    stalerows.append(' & '.join([NAMES[market],*[num(100*float(base[m]['endpoint_stale_fraction']),2) for m in ['A','B','M6_q']],num(float(base['M6_q']['net_return_pct'])-float(base['A']['net_return_pct']),2,True),num(float(shock['M6_q']['net_return_pct'])-float(shock['A']['net_return_pct']),2,True)])+r' \\')
table('CapacityTable',r'Illustrative $M_6$ capacity footprint at a fixed current NAV of 100 million in the local currency. Participation divides gross executed asset orders, summed across equal-capital sleeves without netting, by lagged 20-session average traded amount (ADV). All numeric entries are percentages. P95 is trade-value-weighted. The last columns report shares of gross traded NAV. Full 1/10/100 million results for $A,B,M_6$ are in the package; daily ADV does not measure opening-auction liquidity.',
      'tab:capacity','llrrrr',r'Universe & Currency & P95 participation & Above 1\% ADV & Above 5\% ADV & Missing ADV',rows)
table('StaleTable',r'Terminal stale-valuation stress. The first three columns give stale holdings as percentages of aggregate endpoint wealth. The last columns give the cumulative $M_6-A$ return difference (pp), before and after writing all flagged terminal stale holdings down to zero in both accounts. This is a conditional endpoint haircut, not an estimate of actual delisting recovery or an event-time replay.',
      'tab:stale','lrrrrr',r'Universe & $A$ stale & $B$ stale & $M_6$ stale & Native $M_6-A$ & Haircut $M_6-A$',stalerows)

(HERE/'revision_tables.tex').write_text('\n'.join(out).rstrip()+'\n')
print('Wrote revision_tables.tex')

# The clock/cadence controls have a separate exploratory pointwise family.
timing_path=BASE/'timing'/'timing_account_inference.csv'
if timing_path.exists():
    timing=read('timing',timing_path.name)
    labels={
      ('M6_full_2018','M6_q'):r'$M_6$: complete settlements, 2018 shadows',
      ('M6_full_2019','M6_q'):r'$M_6$: complete settlements, 2019 shadows',
      ('M6_zero_2019','M6_q'):r'$M_6$: native zero fill, 2019 shadows',
      ('B_settlement_2Q','B'):r'$B$: two completed settlement quarters',
      ('M6_semiannual','M6_q'):r'$M_6$: January/July coefficient updates',
      ('B_1Q','B'):r'$B$: one completed evidence quarter',
      ('B_4Q','B'):r'$B$: four completed evidence quarters',
      ('lookback63_q','M6_q'):r'$M_6$: 63-session evidence',
      ('lookback252_q','M6_q'):r'$M_6$: 252-session evidence (with fallback)',
      ('observed_only_q','M6_q'):r'$M_6$: observed-only native evidence',
      ('M6_full_2019','M6_full_2018'):r'Complete settlements: 2019 minus 2018 shadows'}
    old_len=len(out);rows=[]
    for r in timing:
        if r['market']!='equal_universe' or r['block_months']!='3':continue
        key=(r['method'],r['reference']);assert key in labels,key
        ref=r'$B$' if r['reference']=='B' else (r'$M_6$, full 2018' if r['reference']=='M6_full_2018' else r'$M_6$')
        rows.append(' & '.join([labels[key],ref,num(r['mean_pp'],3,True),ci(r['ci95_low_pp'],r['ci95_high_pp'])])+r' \\')
    table('TimingControlTable',r'Evidence-clock and cadence interventions: equal-universe monthly paired differences (pp), 46 order-months. Each deployed control copies its appropriate native reference\textquotesingle s July 2022 cash and holdings. All intervals use the same 50,000 synchronous three-month-block draws and are pointwise exploratory 95\% intervals, without multiplicity adjustment. The final row contrasts two complete-shadow controls. Full market results and six-month blocks are supplied in the package.',
          'tab:timing-controls','p{7.5cm}lrc',r'Intervention & Reference & Mean & Pointwise 95\%',rows)
    (HERE/'timing_tables.tex').write_text('\n'.join(out[old_len:])+'\n\\TimingControlTable\n')
    print('Wrote timing_tables.tex')
