"""Bounded own-factor recovery using supervised conditional signed payoff.

Every output is A_j + alpha*clip(A_j,-1,1)*tanh(g_j(X)). Each head g_j
estimates 4 E[A_j R_rank | X] from strictly settled historical opening
returns. Thus the correction is a reliability gate on that same measurement,
not a substitute common return score. MSE fits the conditional head; only the
common execution evaluator chooses the three predeclared outer settings.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import pandas as pd

KEYS = ['date', 'asset']
DEFAULTS = dict(alpha=.35, epochs=10, width=64, learning_rate=.001,
                weight_decay=.01, target_scale=4., max_rows=120000, batch_size=4096)


def _torch():
    import torch
    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(2)
    except RuntimeError:
        pass
    return torch


def _request(factors, directions):
    factors = tuple(factors)
    if not factors or len(set(factors)) != len(factors):
        raise ValueError('Supply distinct factors')
    if any(directions.get(f) not in (-1, 1) for f in factors):
        raise ValueError('Supply explicit directions')
    return factors


def _check(frame, columns):
    if not set(KEYS+list(columns)) <= set(frame):
        raise ValueError('Missing observations')
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError('Invalid observation keys')
    if not np.isfinite(frame[list(columns)].to_numpy(float)).all():
        raise ValueError('Nonfinite observations')


def _inputs(frame, columns, factors, directions):
    x = frame[list(columns)].to_numpy(np.float32).copy()
    signs = np.array([directions[f] for f in factors], np.float32)
    x[:, :len(factors)] *= signs
    return np.concatenate([x, x[:, :len(factors)]**2], axis=1)


@dataclass
class Model:
    factors: tuple
    directions: dict
    columns: tuple
    mean: np.ndarray
    scale: np.ndarray
    network: object
    settings: dict


def fit(history, *, cutoff, factors, directions, params, output=None, seed=7):
    factors = _request(factors, directions)
    cfg = dict(DEFAULTS, **params)
    if not 0 <= float(cfg['alpha']) <= 1:
        raise ValueError('Correction alpha must be in [0,1]')
    cutoff = pd.Timestamp(cutoff)
    columns = tuple(factors)+tuple(c for c in history.features if c not in factors)
    source = history.observations
    _check(source, columns)
    train = history.supervised(cutoff)
    if train.empty:
        raise ValueError('No settled eligible training rows')
    if not ((train.date < cutoff) & (train.label_end < cutoff)).all():
        raise ValueError('Training rows must strictly precede cutoff')
    # Whole-date return ranks avoid market-direction supervision and heavy tails.
    y = 2*train.groupby('date').target.rank(pct=True).to_numpy(np.float32)-1
    a = train[list(factors)].to_numpy(np.float32)*np.array([directions[f] for f in factors])
    target = (float(cfg['target_scale'])*a*y[:, None]).astype(np.float32)
    x = _inputs(train, columns, factors, directions)
    rng = np.random.default_rng(seed)
    used = np.arange(len(train))
    if len(used) > cfg['max_rows']:
        used = np.sort(rng.choice(used, int(cfg['max_rows']), replace=False))
    x, target = x[used], target[used]
    mean = x.mean(0).astype(np.float32)
    scale = np.maximum(x.std(0), .05).astype(np.float32)
    x = np.clip((x-mean)/scale, -5, 5).astype(np.float32)
    torch = _torch()
    torch.manual_seed(seed)
    network = torch.nn.Sequential(torch.nn.Linear(x.shape[1], cfg['width']),
        torch.nn.GELU(), torch.nn.Linear(cfg['width'], cfg['width']),
        torch.nn.GELU(), torch.nn.Linear(cfg['width'], len(factors)))
    optimizer = torch.optim.AdamW(network.parameters(), lr=cfg['learning_rate'],
                                   weight_decay=cfg['weight_decay'])
    tx, ty = torch.from_numpy(x), torch.from_numpy(target)
    generator = torch.Generator().manual_seed(seed+1)
    losses = []
    # Fixed epochs: no quarter-outcome or reconstruction-MSE checkpoint selection.
    for epoch in range(int(cfg['epochs'])):
        network.train()
        total = 0.
        order = torch.randperm(len(tx), generator=generator)
        for start in range(0, len(tx), cfg['batch_size']):
            idx = order[start:start+cfg['batch_size']]
            optimizer.zero_grad(set_to_none=True)
            estimate = network(tx[idx])
            loss = torch.nn.functional.mse_loss(estimate, ty[idx])
            loss.backward()
            optimizer.step()
            total += float(loss.detach())*len(idx)
        losses.append(dict(epoch=epoch+1, conditional_signed_payoff_mse=total/len(tx)))
    network.eval()
    settings = dict(cfg, cutoff=str(cutoff.date()), rows_available=len(train), rows_used=len(tx),
        training_start=str(train.date.min().date()), training_end=str(train.date.max().date()),
        max_label_end=str(train.label_end.max().date()), seed=seed, threads=2,
        head='4 E[oriented A_j * cross-sectional settled-return rank | observed context]',
        equation='A_j + alpha * clip(A_j,-1,1) * tanh(head_j(X))',
        correction_bound=float(cfg['alpha']), original_A_coefficient=1.,
        checkpoint='fixed final epoch; no validation-MSE selection',
        execution_settings=history.provenance.get('execution_settings'))
    model = Model(factors, {f:int(directions[f]) for f in factors}, columns,
                  mean, scale, network, settings)
    if output is not None:
        path = Path(output)
        path.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(losses).to_csv(path/'loss.csv', index=False)
        (path/'settings.json').write_text(json.dumps(settings, indent=2, default=str)+'\n')
        torch.save(dict(state_dict=network.state_dict(), mean=mean, scale=scale,
            factors=factors, columns=columns, directions=model.directions,
            settings=settings), path/'model.pt')
    return model


def predict(model, observations, *, factors, directions, history=None):
    factors = _request(factors, directions)
    if factors != model.factors or any(directions[f] != model.directions[f] for f in factors):
        raise ValueError('Prediction factors/directions must match fit')
    frame = observations if isinstance(observations, pd.DataFrame) else observations.observations
    _check(frame, model.columns)
    a = frame[list(factors)].to_numpy(float)*np.array([directions[f] for f in factors])
    alpha = float(model.settings['alpha'])
    if alpha == 0:
        recovered = a
    else:
        x = _inputs(frame, model.columns, factors, directions)
        x = np.clip((x-model.mean)/model.scale, -5, 5).astype(np.float32)
        torch = _torch()
        chunks = []
        model.network.eval()
        with torch.inference_mode():
            for start in range(0, len(x), model.settings['batch_size']):
                chunks.append(model.network(torch.from_numpy(x[start:start+model.settings['batch_size']])).numpy())
        head = np.concatenate(chunks) if chunks else np.empty_like(a)
        recovered = a+alpha*np.clip(a, -1, 1)*np.tanh(head)
    result = frame[KEYS].copy()
    result[list(factors)] = recovered
    return result
