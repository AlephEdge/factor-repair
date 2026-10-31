"""Own-factor-only calibration with polynomial, boosted-tree and MLP learners.

Each head sees exactly one oriented A. Repeated input values are aggregated
with sufficient statistics: weighted squared-error fitting is unchanged up to
an additive constant. No quantization of training inputs is used. A dense grid
only stores the fitted correction for inexpensive, reproducible interpolation.
"""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
import numpy as np
import pandas as pd

GRID = np.linspace(-1., 1., 2049)
KEYS = ['date', 'asset']


def training_statistics(history, cutoff, factors, directions, months, target):
    cutoff = pd.Timestamp(cutoff)
    table = history.supervised(cutoff, start=max(pd.Timestamp('2019-01-01'),
        cutoff-pd.DateOffset(months=int(months))))
    if table.empty or not ((table.date < cutoff) & (table.label_end < cutoff)).all():
        raise ValueError('Need strictly settled historical observations')
    if target == 'rank':
        y = table.groupby('date').target.rank(pct=True).to_numpy()*2-1
    elif target == 'return':
        y = table.target.clip(-.1, .1)
        y = (y-y.groupby(table.date).transform('mean')).to_numpy()
    else:
        raise ValueError('Unknown supervision target')
    weight = 1/table.groupby('date').date.transform('size').to_numpy(float)
    weight /= weight.sum()
    scale = max(float(np.sqrt(np.sum(weight*y*y))), 1e-8)
    y = y/scale
    statistics = []
    for factor in factors:
        if directions.get(factor) not in (-1, 1):
            raise ValueError('Explicit factor directions required')
        a = table[factor].to_numpy(float)*directions[factor]
        if not np.isfinite(a).all() or (np.abs(a) > 1.0000001).any():
            raise ValueError('Expected original ranks in [-1,1]')
        x, indices = np.unique(a, return_inverse=True)
        mass = np.bincount(indices, weights=weight)
        average = np.bincount(indices, weights=weight*y)/mass
        counts = np.bincount(indices)
        statistics.append((x, average, mass, counts))
    return statistics, dict(training_start=str(table.date.min()),
        training_end=str(table.date.max()), max_label_end=str(table.label_end.max()),
        rows=len(table), target_scale=scale)


def _mlp(statistics, settings, seed, factors):
    import torch
    torch.set_num_threads(2)
    heads, size = len(statistics), max(len(row[0]) for row in statistics)
    x, y, mass = [np.zeros((heads, size), np.float32) for _ in range(3)]
    for i, (a, target, weights, _) in enumerate(statistics):
        x[i, :len(a)], y[i, :len(a)], mass[i, :len(a)] = a, target, weights
    tx, ty, tw = torch.from_numpy(x[..., None]), torch.from_numpy(y), torch.from_numpy(mass)
    dimensions = [1]+[int(settings['width'])]*int(settings['depth'])+[1]
    weights, biases = [], []
    generators = [torch.Generator().manual_seed(int.from_bytes(
        hashlib.sha256(f'{seed}|{factor}'.encode()).digest()[:8], 'little') % (2**63-1))
        for factor in factors]
    for incoming, outgoing in zip(dimensions[:-1], dimensions[1:]):
        initial = torch.stack([torch.randn(incoming, outgoing, generator=generator)
                               for generator in generators])*np.sqrt(2/(incoming+outgoing))
        weights.append(torch.nn.Parameter(initial))
        biases.append(torch.nn.Parameter(torch.zeros(heads, 1, outgoing)))
    def forward(values):
        for index, (w, b) in enumerate(zip(weights, biases)):
            values = torch.bmm(values, w)+b
            if index < len(weights)-1:
                values = torch.tanh(values)
        return values[..., 0]
    optimizer = torch.optim.AdamW(weights+biases, lr=float(settings.get('learning_rate', .003)),
                                  weight_decay=float(settings['regularization']))
    losses = []
    for step in range(int(settings['steps'])):
        optimizer.zero_grad(set_to_none=True)
        # Summed independent heads keep a factor's gradient invariant to which
        # other heads happen to share a computational batch.
        loss = ((forward(tx)-ty).square()*tw).sum()
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite own-factor MLP loss')
        loss.backward()
        optimizer.step()
        if step == 0 or (step+1) % 25 == 0:
            losses.append(dict(step=step+1, weighted_mean_square=float(loss.detach())/heads))
    with torch.inference_mode():
        grid = torch.tensor(np.broadcast_to(GRID[None, :, None], (heads, len(GRID), 1)).copy(), dtype=torch.float32)
        values = forward(grid).numpy().astype(float)
        final = (((forward(tx)-ty).square()*tw).sum(dim=1)).numpy()
    state = dict(dimensions=dimensions, weights=[w.detach().numpy() for w in weights],
                 biases=[b.detach().numpy() for b in biases])
    return values, final, state, losses


def fit(history, *, cutoff, factors, directions, params, seed=7):
    factors = list(factors)
    statistics, record = training_statistics(history, cutoff, factors, directions,
                                            params['months'], params['target'])
    try:
        from threadpoolctl import threadpool_limits
        threads = threadpool_limits(limits=2)
    except ImportError:
        threads = nullcontext()
    learners, losses = [], []
    with threads:
        if params['family'] == 'mlp':
            fitted, error, learners, losses = _mlp(statistics, params, seed, factors)
        else:
            fitted, error = [], []
            for x, y, mass, counts in statistics:
                if params['family'] == 'polynomial':
                    design = np.polynomial.legendre.legvander(x, int(params['degree']))
                    gram = design.T@(mass[:, None]*design)
                    penalty = np.diag([0., 0.]+[float(params['regularization'])]*(design.shape[1]-2))
                    coefficient = np.linalg.lstsq(gram+penalty, design.T@(mass*y), rcond=None)[0]
                    prediction = design@coefficient
                    curve = np.polynomial.legendre.legval(GRID, coefficient)
                    learners.append(coefficient)
                elif params['family'] == 'boosted_tree':
                    from sklearn.ensemble import HistGradientBoostingRegressor
                    # Exact repeated-x aggregation retains weighted MSE, but
                    # leaf-size semantics below are explicitly unique scores.
                    estimator = HistGradientBoostingRegressor(max_iter=int(params['steps']),
                        max_depth=int(params['depth']), max_leaf_nodes=2**int(params['depth']),
                        min_samples_leaf=int(params['min_leaf']), max_bins=255,
                        l2_regularization=float(params['regularization']),
                        learning_rate=.08, early_stopping=False, random_state=seed)
                    estimator.fit(x[:, None], y, sample_weight=mass*len(x))
                    prediction, curve = estimator.predict(x[:, None]), estimator.predict(GRID[:, None])
                    learners.append(estimator)
                else:
                    raise ValueError('Unknown own-factor model family')
                fitted.append(curve)
                error.append(float(np.sum(mass*(prediction-y)**2)))
            fitted, error = np.asarray(fitted), np.asarray(error)
    linear = np.column_stack([np.ones(len(GRID)), GRID])
    curvature = fitted-(linear@np.linalg.lstsq(linear, fitted.T, rcond=None)[0]).T
    curvature -= curvature[:, len(GRID)//2, None]
    curvature /= np.maximum(np.abs(curvature).max(axis=1, keepdims=True), 1e-8)
    if not np.isfinite(curvature).all():
        raise FloatingPointError('Nonfinite correction curve')
    return dict(factors=factors, directions=dict(directions), cutoff=str(pd.Timestamp(cutoff)),
        params=dict(params), curves=curvature, learners=learners, losses=losses,
        record=dict(record, mean_training_error=float(np.mean(error)),
                    unique_scores=[len(row[0]) for row in statistics],
                    interpolation_points=len(GRID), training_input_quantization=False))


def predict(model, observations, *, factors, directions, amplitude):
    if not np.isfinite(amplitude) or not 0 <= amplitude <= 1:
        raise ValueError('Amplitude must lie in [0,1]')
    if observations.duplicated(KEYS).any():
        raise ValueError('Duplicate observations')
    result = observations[KEYS].copy()
    eligible = observations.eligible.to_numpy(bool)
    for factor in factors:
        if directions.get(factor) != model['directions'].get(factor):
            raise ValueError('Directions differ from fit')
        a = observations[factor].to_numpy(float)*directions[factor]
        if not np.isfinite(a[eligible]).all():
            raise ValueError('Nonfinite eligible original signal')
        a = np.where(eligible, a, 0.)
        index = model['factors'].index(factor)
        delta = np.interp(a, GRID, model['curves'][index])
        result[factor] = np.where(eligible, a+amplitude*delta, 0.).astype('float32')
    return result
