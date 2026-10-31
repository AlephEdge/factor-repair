"""Small incumbent/challenger rules; no market warning or fitted predictor.

Rank the original and four immutable repairs on settled shadow returns. Require
relative evidence before switching a real account; never splice shadow PnL.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .event_repair import CANDIDATES,compound

POLICIES=('quarterly_63','relative_20_63','relative_20_63_se',
          'break_then_replace','agreement_20_63_126','revert_restore','relative_63_126')
SPEC=dict(minimum_settled_sessions=126,selection_sessions=63,
          confirmation_sessions=[20,63],long_confirmation_sessions=126,
          check='first session of each week',cooldown_sessions=20,
          paired_standard_errors=1.,second_layer=False,
          formula='A * (1 + 0.5 * C); or A',market_specific_parameters=False)
NAMES={'quarterly_63':'季度更新·63日选择','relative_20_63':'新修复双窗口占优',
       'relative_20_63_se':'双窗口占优＋误差门槛','break_then_replace':'旧修复失效才换',
       'agreement_20_63_126':'三个窗口认同同一修复','revert_restore':'仅撤回与恢复原补丁',
       'relative_63_126':'新修复长期优势确认'}


def best(history,window):
    # Original first: exact ties retain A, not an arbitrary extra condition.
    return max(('original',*CANDIDATES),key=lambda p:compound(history[p].iloc[-window:]))


def advantage(history,new,old,window):
    return compound(history[new].iloc[-window:])-compound(history[old].iloc[-window:])


def evidence(history,new,old):
    paired=(history[new]-history[old]).iloc[-63:]
    return dict(advantage_20=advantage(history,new,old,20),
                advantage_63=advantage(history,new,old,63),
                paired_mean_63=float(paired.mean()),
                paired_se_63=float(paired.std(ddof=1)/np.sqrt(len(paired))),
                old_gain_20=advantage(history,old,'original',20),
                old_gain_63=advantage(history,old,'original',63))


def decision(policy,history,active,anchor):
    leader=best(history,63)
    if policy=='quarterly_63':return leader,'calendar_quarter',evidence(history,leader,active)
    if policy=='revert_restore':
        anchor20=advantage(history,anchor,'original',20)
        anchor63=advantage(history,anchor,'original',63)
        new='original' if active==anchor and anchor20<0 and anchor63<0 else active
        if active=='original' and anchor20>0 and anchor63>0:new=anchor
        return new,'withdraw_or_restore_anchor',dict(anchor_gain_20=anchor20,anchor_gain_63=anchor63)
    e=evidence(history,leader,active)
    positive=e['advantage_20']>0 and e['advantage_63']>0
    reliable=e['paired_mean_63']>e['paired_se_63']
    if policy=='relative_20_63':
        return (leader if positive else active),'two_relative_windows',e
    if policy=='relative_20_63_se':
        return (leader if positive and reliable else active),'relative_windows_and_se',e
    if policy=='agreement_20_63_126':
        agree=best(history,20)==leader==best(history,126)
        return (leader if agree and reliable else active),'three_window_agreement',e
    if policy=='relative_63_126':
        leader=best(history,126)
        e=evidence(history,leader,active)
        paired=(history[leader]-history[active]).iloc[-126:]
        reliable=float(paired.mean())>float(paired.std(ddof=1)/np.sqrt(len(paired)))
        confirmed=advantage(history,leader,active,63)>0 and advantage(history,leader,active,126)>0
        return (leader if confirmed and reliable else active),'long_relative_advantage',e
    if policy=='break_then_replace':
        broken=e['old_gain_20']<0 and e['old_gain_63']<0
        candidate_valid=advantage(history,leader,'original',20)>0 and advantage(history,leader,'original',63)>0
        if active=='original':new=leader if candidate_valid and reliable else active
        elif broken:new=leader if candidate_valid else 'original'
        else:new=active
        return new,'old_loses_to_original_twice',e
    raise ValueError(policy)


def schedules(dates,shadows,features,initial='original'):
    if not shadows.index.equals(features.index) or not shadows.index.is_monotonic_increasing:
        raise ValueError('aligned sorted settlement index required')
    dates=pd.DatetimeIndex(dates)
    active={p:initial for p in POLICIES};last={p:-10000 for p in POLICIES}
    selected=[];checks=[];previous=None
    for i,date in enumerate(dates):
        n=int(shadows.index.searchsorted(date,side='left'))
        history=shadows.iloc[:n]
        weekly=previous is None or date.to_period('W')!=previous.to_period('W')
        quarterly=previous is None or date.to_period('Q')!=previous.to_period('Q')
        for policy in POLICIES:
            check=quarterly if policy=='quarterly_63' else weekly and i-last[policy]>=20
            if n>=126 and check:
                old=active[policy]
                new,reason,metrics=decision(policy,history,old,initial)
                changed=new!=old
                if changed:last[policy]=i
                active[policy]=new
                max_end=shadows.index[n-1];assert max_end<date
                checks.append(dict(date=date,policy=policy,previous=old,candidate=new,
                    changed=changed,reason=reason,predicted_gain=advantage(history,new,old,63),
                    evidence_count=126,max_label_end=max_end,flags=reason if changed else 'hold',**metrics))
            selected.append(dict(date=date,policy=policy,candidate=active[policy]))
        previous=date
    return pd.DataFrame(selected),pd.DataFrame(checks)
