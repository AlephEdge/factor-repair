"""Component ablations of the existing nine-term adaptive ridge.

No new observations, basis terms, prediction coefficients or hidden layers.
Shared prior remains at most 18 parameters; at most nine coefficients per factor.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from factor_repair.methods import refined_learned_repair as base
from factor_repair.method_comparison import subset, native_signals

MASKS={'full':(0,1,2,3,4,5,6,7,8),'linear':(0,), 'shape':(0,1,2),
       'conditional':(0,3,4,5),'without_market':(0,1,2,3,4,6,7,8), 'market_only':(0,5)}
_CACHE={}


def candidates():
    out=[dict(identity=True)]
    for name in MASKS:
        out.append(dict(mask=name,support_days=126,half_life=63,update_months=1))
    out.extend([dict(mask='full',support_days=63,half_life=21,update_months=1),
                dict(mask='full',support_days=252,half_life=126,update_months=1),
                dict(mask='full',support_days=126,half_life=63,update_months=3)])
    out.extend([dict(mask='full',support_days=126,half_life=63,update_months=1,prior_strength=value) for value in [.1,1.]])
    return out


def _mask(params):
    value=np.zeros(9)
    value[list(MASKS[params['mask']])]=1.
    return value


def _masked(stats,mask):
    return base.DailyStatistics(stats.dates,stats.label_ends,
        stats.covariance*mask[None,None,:,None]*mask[None,None,None,:],
        stats.cross*mask[None,None,:],stats.target_square)


def _statistics_key(history,factors,signs,begin,cutoff):
    """Fingerprint observed history and strictly settled labels, never future targets."""
    digest=hashlib.sha256(json.dumps(dict(market=history.market,
        factors=factors,signs=signs.tolist(),begin=str(begin),cutoff=str(cutoff)),
        sort_keys=True).encode())
    observations=history.observations[base.KEYS+['eligible','liquidity','volatility','regime']+factors]
    outcomes=history.outcomes
    # All past settlement times affect which complete dates are available.
    # Validity and target values enter the key only after strict settlement.
    metadata=outcomes[base.KEYS+['label_end']]
    settled=outcomes.loc[pd.to_datetime(outcomes.label_end)<cutoff,
        base.KEYS+['label_end','label_valid','target']]
    for table in (observations,metadata,settled):
        digest.update(repr((tuple(table.columns),tuple(map(str,table.dtypes)),len(table))).encode())
        digest.update(pd.util.hash_pandas_object(table,index=False).to_numpy(np.uint64).tobytes())
    return digest.hexdigest()


def fit(history,*,cutoff,factors,directions,params,output=None,seed=7):
    cutoff=pd.Timestamp(cutoff);factors,signs=base._selected(factors,directions)
    if params.get('identity'):return dict(identity=True,params=params)
    mask=_mask(params)
    # Fixed training history length, component count never increases.
    begin=max(cutoff-pd.DateOffset(months=36),history.observations.date.min())
    local=subset(history,begin,cutoff-pd.Timedelta(days=1))
    key=_statistics_key(local,factors,signs,begin,cutoff)
    if key not in _CACHE:
        _CACHE[key]=base._daily_statistics(local,factors,signs,cutoff=cutoff)
        if len(_CACHE)>12:_CACHE.pop(next(iter(_CACHE)))
    stats=_masked(_CACHE[key],mask)
    tasks=base._tasks(stats,factors,begin,cutoff,params['support_days'],params['half_life'])
    if 'prior_strength' in params:
        mean=np.zeros(9);mean[0]=1/np.sqrt(3)
        precision=np.full(9,np.log(params['prior_strength']));losses=[]
    elif len(tasks):
        mean,precision,losses=base._train(tasks,seed)
    else:
        mean,precision=base._initial();losses=[]
    mean*=mask
    model=base._new_model(mean,precision,params['support_days'],params['half_life'],factors,directions)
    model.update(params=dict(params),mask=mask,cutoff=str(cutoff),identity=False)
    if output is not None:
        output=Path(output);output.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(losses).to_csv(output/'training_loss.csv',index=False)
        pd.DataFrame(tasks.records).to_csv(output/'training_tasks.csv',index=False)
        (output/'settings.json').write_text(json.dumps(dict(params=params,cutoff=str(cutoff),
            train_start=str(begin),tasks=len(tasks),active_terms=int(mask.sum()),
            max_terms=9,prior_parameters=18,target='settled next-day return ranks',
            complexity_increased=False),indent=2)+'\n')
    return model


def predict(model,observations,*,factors,directions,history=None):
    if model.get('identity'):return native_signals(observations,factors,directions)
    if history is None:raise ValueError('Causal adaptation requires history')
    factors,signs=base._selected(factors,directions)
    for factor in factors:
        if factor in model['directions'] and directions[factor]!=model['directions'][factor]:
            raise ValueError('Common directions cannot change after fitting')
    frame=base._observations(observations,factors)
    cadence=model['params']['update_months'];mask=model['mask']
    def origin(date):return pd.Timestamp(date.year,((date.month-1)//cadence)*cadence+1,1)
    decisions=frame.date.map(origin);latest=decisions.max()
    metadata=base._metadata(history,latest);selected=pd.DatetimeIndex([])
    for date in decisions.unique():selected=selected.union(base._available(metadata,date)[-model['support_days']:])
    stats=_masked(base._daily_statistics(history,factors,signs,cutoff=latest,selected=selected,metadata=metadata),mask)
    out=np.empty((len(frame),len(factors)));records=[]
    for date in sorted(decisions.unique()):
        days=np.flatnonzero((stats.dates<date)&(stats.label_ends<date))[-model['support_days']:]
        theta=np.broadcast_to(model['mean'],(len(factors),9)).copy()
        if len(days)>=base.MIN_SUPPORT:
            weights=base._weights(len(days),model['half_life'])
            cov=np.einsum('d,dfij->fij',weights,stats.covariance[days])
            cross=np.einsum('d,dfi->fi',weights,stats.cross[days])
            theta=base._adapt(model['mean'],model['log_precision'],cov,cross)
        theta*=mask
        for _,day in frame.loc[decisions==date].groupby('date',sort=True):
            out[day.index]=np.einsum('fnp,fp->nf',base._basis(day,factors,signs),theta)
        records.append(dict(decision=str(pd.Timestamp(date).date()),support_days=len(days),
            support_label_end_max=str(stats.label_ends[days].max().date()) if len(days) else None,
            coefficients=theta.tolist(),active_terms=int(mask.sum())))
    result=frame[['date','asset']].copy();result[factors]=out
    model['adaptation_records']=records
    return result
