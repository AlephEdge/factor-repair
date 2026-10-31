"""A small score adjustment selected by executed, after-cost decisions."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

from factor_repair.signal_evaluation import evaluate_signals, ExecutionSettings


def _score(observations, factors, directions, theta, scale):
    z = observations[factors].to_numpy(float)*np.array([directions[f] for f in factors])
    l = observations.liquidity.to_numpy(float)[:, None]
    v = observations.volatility.to_numpy(float)[:, None]
    q = np.clip(observations.regime.to_numpy(float)/scale, -3, 3)[:, None]
    t = theta
    residual = t[0]*l+t[1]*v+t[2]*z*l+t[3]*z*v+t[4]*z*q+t[5]*l*v
    scores = z+.25*np.tanh(residual)
    return pd.concat([observations[['date', 'asset']].reset_index(drop=True),
                      pd.DataFrame(scores.astype('float32'), columns=factors)], axis=1)


def _objective(data, table, settings):
    evaluation = evaluate_signals(data.execution, {'candidate': table}, settings,
        outcomes=data.outcomes, settled_through=data.provenance['actual_end'],
        prediction_diagnostics=False)
    return float(np.log1p(evaluation.daily.net_return).mean()*252)


def fit(train, validation, *, factors, directions, output, seed=7):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # Candidate budget is fixed before examining any test data.
    candidates = np.vstack([np.zeros(6), qmc.Sobol(6, scramble=True, seed=seed).random_base2(4)*4-2])
    l = train.observations.loc[train.observations.eligible, 'regime'].to_numpy(float)
    scale = max(float(np.std(l)), 1e-6)
    # Common settings are supplied as data provenance by the study coordinator.
    settings = ExecutionSettings(**train.provenance['execution_settings'])
    rows = []
    started = time.monotonic()
    for i, theta in enumerate(candidates):
        table = _score(train.observations, factors, directions, theta, scale)
        value = _objective(train, table, settings)
        rows.append(dict(candidate=i, train_objective=value,
                         **{f'theta{j}': float(t) for j, t in enumerate(theta)}))
        pd.DataFrame(rows).to_csv(output/'search.csv', index=False)
        print(f'decision_focused train {i+1}/{len(candidates)}: {value:.6f}; {time.monotonic()-started:.1f}s', flush=True)
    ranked = np.argsort([-row['train_objective'] for row in rows])[:4]
    selected = sorted(set([0, *ranked.tolist()]))
    for i in selected:
        table = _score(validation.observations, factors, directions, candidates[i], scale)
        rows[i]['validation_objective'] = _objective(validation, table, settings)
    best = max(selected, key=lambda i: (rows[i]['validation_objective'], -i))
    pd.DataFrame(rows).to_csv(output/'search.csv', index=False)
    model = dict(theta=candidates[best], scale=scale, selected=int(best), seed=seed)
    (output/'settings.json').write_text(json.dumps(dict(
        candidates=len(candidates), retained=selected, selected=int(best),
        objective='mean daily net log return times 252; same executed account rule',
        expression='z + 0.25*tanh(theta dot [l,v,z*l,z*v,z*q,l*v])',
        train=[train.provenance['actual_start'], train.provenance['actual_end']],
        validation=[validation.provenance['actual_start'], validation.provenance['actual_end']],
        seed=seed, theta=candidates[best].tolist(), regime_scale=scale,
        seconds=time.monotonic()-started), indent=2)+'\n')
    return model


def predict(model, observations, *, factors, directions, history=None):
    return _score(observations, factors, directions, model['theta'], model['scale'])
