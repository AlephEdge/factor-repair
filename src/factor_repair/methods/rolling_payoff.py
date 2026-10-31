"""Fit and select own-factor curves on one recent window, then freeze forward.

There is no internal validation split. All in-window candidate returns are
explicitly in-sample: the curve was fitted on those same settled labels.
"""
from dataclasses import asdict, dataclass
import numpy as np
import pandas as pd
from . import profit_payoff as source
from ..signal_evaluation import ExecutionSettings, evaluate_signals


@dataclass(frozen=True)
class CurveSetting:
    target: str
    months: int
    amplitude: float
    smoothness: float = .02


def choose(sleeves, factors):
    """Two small coordinate passes on aggregate wealth, with own-A safeguards.

Every nonzero choice must first beat its original sleeve in this same history.
Starting from all original sleeves, only strictly improving aggregate changes
are accepted. Thus both individual and aggregate in-sample comparisons retain
the exact zero-repair option. This says nothing about the following quarter.
"""
    names=['original']+sorted(set(sleeves.method)-{'original'})
    tables=[sleeves.loc[sleeves.method.eq(name)].pivot(index='date',columns='signal',values='net_return').reindex(columns=factors)
            for name in names]
    dates=tables[0].index
    if any(not t.index.equals(dates) or not np.isfinite(t.to_numpy()).all() for t in tables):
        raise ValueError('Candidate account dates and factors must align')
    values=np.stack([t.to_numpy(float) for t in tables])
    wealth=np.log1p(values).sum(axis=1)
    permitted=wealth>=wealth[0]-1e-12
    choices=np.zeros(len(factors),dtype=int);portfolio=values[0].mean(axis=1)
    score=float(np.log1p(portfolio).sum())
    for _ in range(2):
        changed=0
        for j in range(len(factors)):
            proposed=portfolio[None,:]+(values[:,:,j]-values[choices[j],:,j])/len(factors)
            scores=np.log1p(proposed).sum(axis=1);scores[~permitted[:,j]]=-np.inf
            best=int(np.argmax(scores))
            if scores[best]>score+1e-12:
                choices[j]=best;portfolio=proposed[best];score=float(scores[best]);changed+=1
        if not changed:break
    record=[dict(factor=f,choice=names[choices[j]],
                 original_log_wealth=float(wealth[0,j]),selected_log_wealth=float(wealth[choices[j],j]))
            for j,f in enumerate(factors)]
    audit=dict(original_log_wealth=float(np.log1p(values[0].mean(axis=1)).sum()),
               selected_log_wealth=score,selection_days=len(dates),
               nonzero_factors=int(np.sum(choices!=0)))
    return {f:names[choices[j]] for j,f in enumerate(factors)},record,audit


def fit(history,*,cutoff,factors,directions,months):
    if months not in (3,6):raise ValueError('Use the fixed 3/6-month comparison')
    cutoff=pd.Timestamp(cutoff);start=cutoff-pd.DateOffset(months=months)
    factors=source._validate(factors,directions)
    # Fit and select using exactly the same prior window; no validation reserve.
    ends=history.outcomes.groupby('date').label_end.max()
    allowed=ends[(ends.index>=start)&(ends.index<cutoff)&(ends<cutoff)].index
    observations=history.observations.loc[history.observations.date.isin(allowed)].reset_index(drop=True)
    execution=history.execution.loc[history.execution.date.isin(allowed)].reset_index(drop=True)
    if observations.empty:raise ValueError('No settled local selection history')
    settings=ExecutionSettings(**history.provenance['execution_settings'])
    original=observations[source.KEYS].copy()
    original[factors]=observations[factors].to_numpy()*np.array([directions[f] for f in factors])
    signals={'original':original};bank={}
    for target in ('rank','return'):
        bank[target]=source.fit_shape(history,cutoff,factors=factors,directions=directions,
            settings=CurveSetting(target,months,1.))
        for amplitude in (.5,1.):
            from dataclasses import replace
            model=replace(bank[target],settings=CurveSetting(target,months,amplitude))
            signals[f'{target}__a{amplitude:g}']=source.predict(model,observations,factors=factors,directions=directions)
    evaluation=evaluate_signals(execution,signals,settings,prediction_diagnostics=False,include_signal_accounts=True)
    choices,records,audit=choose(evaluation.signal_daily,factors)
    corrections={};parameters={}
    for factor in factors:
        if choices[factor]=='original':
            corrections[factor]=tuple(np.zeros(len(source.KNOTS)))
            parameters[factor]=CurveSetting('return',months,0.)
        else:
            target,amplitude=choices[factor].split('__a')
            corrections[factor]=bank[target].corrections[factor]
            parameters[factor]=CurveSetting(target,months,float(amplitude))
    model=source.PayoffModel(corrections,dict(directions),CurveSetting('return',months,0.),
        str(cutoff),asdict(settings),{},7,parameters)
    model.selection=dict(method='rolling_payoff',months=months,cutoff=str(cutoff),
        history_start=str(observations.date.min()),history_end=str(observations.date.max()),
        max_selection_label_end=str(ends.loc[allowed].max()),
        max_fitting_label_end=str(history.supervised(cutoff,start=start).label_end.max()),
        internal_validation=False,selection_is_in_sample=True,
        objective='same-window after-cost aggregate log wealth; per-factor gain cannot be negative in selection',
        choices=records,audit=audit)
    return model,evaluation


def predict(model,observations,*,factors,directions):
    if (pd.to_datetime(observations.date)<pd.Timestamp(model.training_cutoff)).any():
        raise ValueError('Deployment observations must follow the fitting cutoff')
    return source.predict(model,observations,factors=factors,directions=directions)
