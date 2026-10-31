"""Controlled Noise2Noise recovery, separate from return-based factor repair.

The reference Z is the observed ranked factor vector, not a latent financial
truth. Training receives independent Z + epsilon_1 and Z + epsilon_2. No
outcome, execution return, or reference-target validation loss selects weights.
Actual predictions feed the supplied, complete observations into the network
without adding noise. Consequently their sigma=0 distortion must be reported
alongside the controlled-noise experiment.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

KEYS = ['date', 'asset']
# Fixed before fitting; never select channels using validation or test results.
PASSTHROUGH_FACTORS = ('OPEN0', 'CNTN5', 'CNTD5', 'SUMN5', 'SUMD5',
                       'VSUMN5', 'VSUMD5')
NOISE_SIGMA = .3
MAX_TRAIN_ROWS = 200_000
MAX_VALIDATION_ROWS = 50_000
MAX_DIAGNOSTIC_ROWS = 50_000
MAX_EPOCHS = 20
BATCH_SIZE = 4096
PATIENCE = 4
LEARNING_RATE = 1e-3


@dataclass
class MeasurementModel:
    factors: tuple[str, ...]
    modeled_factors: tuple[str, ...]
    passthrough_factors: tuple[str, ...]
    directions: dict[str, int]
    network: Any
    linear_coefficient: np.ndarray
    settings: dict


def _torch():
    # Lazy loading keeps this optional research dependency out of other methods.
    import torch
    torch.set_num_threads(min(2, torch.get_num_threads()))
    try:
        torch.set_num_interop_threads(min(2, torch.get_num_interop_threads()))
    except RuntimeError:
        # PyTorch forbids changing this pool once parallel work has started.
        pass
    return torch


def _network(torch, channels):
    return torch.nn.Sequential(
        torch.nn.Linear(channels, 64), torch.nn.GELU(),
        torch.nn.Linear(64, 64), torch.nn.GELU(),
        torch.nn.Linear(64, channels))


def _observations(data):
    frame = data if isinstance(data, pd.DataFrame) else data.observations
    if not isinstance(frame, pd.DataFrame):
        raise TypeError('Expected ResearchData or an observation DataFrame')
    return frame


def _validate_factors(factors, directions):
    factors = tuple(factors)
    if not factors or len(set(factors)) != len(factors):
        raise ValueError('Supply distinct nonempty factor names')
    if any(directions.get(name) not in (-1, 1) for name in factors):
        raise ValueError('Supply an explicit +1/-1 direction for each factor')
    return factors


def _check_frame(frame, factors):
    missing = set(KEYS + list(factors)) - set(frame)
    if missing:
        raise ValueError(f'Missing observation columns: {sorted(missing)}')
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError('Missing or duplicate observation keys')
    if not np.isfinite(frame[list(factors)].to_numpy(float)).all():
        raise ValueError('Nonfinite measurement observations')


def _eligible_period(data, factors, start, end):
    frame = _observations(data)
    _check_frame(frame, factors)
    if 'eligible' not in frame:
        raise ValueError('Fitting and diagnostics require observed eligibility')
    if not frame.eligible.isin([False, True, 0, 1]).all():
        raise ValueError('Invalid observed eligibility')
    dates = pd.to_datetime(frame.date)
    mask = frame.eligible.astype(bool)
    if start is not None:
        mask &= dates >= pd.Timestamp(start)
    if end is not None:
        mask &= dates <= pd.Timestamp(end)
    selected = frame.loc[mask].reset_index(drop=True)
    if selected.empty:
        raise ValueError('No eligible observations in the specified period')
    return selected


def _sample(frame, maximum, seed):
    if len(frame) <= maximum:
        return frame
    indices = np.sort(np.random.default_rng(seed).choice(len(frame), maximum, replace=False))
    return frame.iloc[indices].reset_index(drop=True)


def _values(frame, factors, directions):
    sign = np.asarray([directions[name] for name in factors], dtype=np.float32)
    return frame[list(factors)].to_numpy(dtype=np.float32) * sign


def _period_record(frame, sampled):
    return {'start': str(pd.to_datetime(frame.date).min().date()),
            'end': str(pd.to_datetime(frame.date).max().date()),
            'eligible_rows_available': len(frame), 'eligible_rows_used': len(sampled),
            'dates': int(frame.date.nunique())}


def _network_values(network, values):
    torch = _torch()
    predictions = []
    network.eval()
    with torch.inference_mode():
        for start in range(0, len(values), BATCH_SIZE):
            batch = torch.from_numpy(np.ascontiguousarray(values[start:start+BATCH_SIZE]))
            predictions.append(network(batch).cpu().numpy())
    if not predictions:
        return np.empty_like(values)
    return np.concatenate(predictions)


def _linear_values(coefficient, values):
    # The final coefficient row is an intercept; estimated only from noisy pairs.
    return values @ coefficient[:-1] + coefficient[-1]


def _mean_square_difference(first, second):
    difference = np.asarray(first, dtype=np.float64)-np.asarray(second, dtype=np.float64)
    return float(np.mean(difference*difference))


def fit(train, validation, *, factors, directions, output, seed=7):
    """Fit only Nasdaq training observations and independent 2023 noisy pairs.

    The caller supplies the common Nasdaq100 data. Eligible dates are explicitly
    restricted to 2019--2022 and 2023 here, independently of label availability.
    ``output`` receives state, settings, all epoch losses, and controlled MSEs.
    """
    factors = _validate_factors(factors, directions)
    modeled = tuple(name for name in factors if name not in PASSTHROUGH_FACTORS)
    if not modeled:
        raise ValueError('At least one non-passthrough measurement channel is required')
    passthrough = tuple(name for name in factors if name in PASSTHROUGH_FACTORS)
    # Access only observations: neither label validity nor outcomes define rows.
    train_frame = _eligible_period(train, factors, '2019-01-01', '2022-12-31')
    validation_frame = _eligible_period(validation, factors, '2023-01-01', '2023-12-31')
    train_used = _sample(train_frame, MAX_TRAIN_ROWS, seed+1)
    validation_used = _sample(validation_frame, MAX_VALIDATION_ROWS, seed+2)
    z_train = _values(train_used, modeled, directions)
    z_validation = _values(validation_used, modeled, directions)

    torch = _torch()
    torch.manual_seed(seed)
    network = _network(torch, len(modeled)).cpu()
    optimizer = torch.optim.Adam(network.parameters(), lr=LEARNING_RATE)
    training_generator = torch.Generator(device='cpu').manual_seed(seed+11)
    validation_generator = torch.Generator(device='cpu').manual_seed(seed+12)
    train_tensor = torch.from_numpy(z_train)
    validation_tensor = torch.from_numpy(z_validation)
    # A fixed pair avoids selecting epochs on fluctuating validation noise.
    validation_input = validation_tensor+NOISE_SIGMA*torch.randn(
        validation_tensor.shape, generator=validation_generator)
    validation_target = validation_tensor+NOISE_SIGMA*torch.randn(
        validation_tensor.shape, generator=validation_generator)
    best_loss, best_epoch, epochs_without_improvement = float('inf'), 0, 0
    best_state = None
    losses = []
    for epoch in range(1, MAX_EPOCHS+1):
        network.train()
        total_loss = 0.
        order = torch.randperm(len(train_tensor), generator=training_generator)
        for offset in range(0, len(order), BATCH_SIZE):
            reference = train_tensor[order[offset:offset+BATCH_SIZE]]
            noisy_input = reference+NOISE_SIGMA*torch.randn(
                reference.shape, generator=training_generator)
            noisy_target = reference+NOISE_SIGMA*torch.randn(
                reference.shape, generator=training_generator)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(network(noisy_input), noisy_target)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach())*len(reference)
        network.eval()
        validation_loss = 0.
        with torch.inference_mode():
            for offset in range(0, len(validation_tensor), BATCH_SIZE):
                target = validation_target[offset:offset+BATCH_SIZE]
                loss = torch.nn.functional.mse_loss(
                    network(validation_input[offset:offset+BATCH_SIZE]), target)
                validation_loss += float(loss)*len(target)
        validation_loss /= len(validation_tensor)
        improved = validation_loss < best_loss-1e-7
        if improved:
            best_loss, best_epoch = validation_loss, epoch
            best_state = copy.deepcopy(network.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        losses.append({'epoch': epoch, 'train_noisy_pair_mse': total_loss/len(train_tensor),
                       'validation_noisy_pair_mse': validation_loss,
                       'new_best': improved})
        if epochs_without_improvement >= PATIENCE:
            break
    if best_state is None:
        raise RuntimeError('Noise2Noise fitting did not produce a finite checkpoint')
    network.load_state_dict(best_state)
    network.eval()

    # A cheap, independently sampled Noise2Noise linear reference. There is no
    # ridge search and no clean-reference objective in estimation or selection.
    linear_rng = np.random.default_rng(seed+21)
    linear_input = z_train.astype(np.float64)+linear_rng.normal(0, NOISE_SIGMA, z_train.shape)
    linear_target = z_train.astype(np.float64)+linear_rng.normal(0, NOISE_SIGMA, z_train.shape)
    design = np.column_stack([linear_input, np.ones(len(linear_input))])
    linear_coefficient = np.linalg.lstsq(design, linear_target, rcond=None)[0]
    linear_validation = _linear_values(linear_coefficient, validation_input.numpy())
    settings = {
        'method': 'measurement_recovery_noise2noise', 'seed': seed,
        'factors': list(factors), 'modeled_factors': list(modeled),
        'passthrough_factors': list(passthrough),
        'fixed_exclusion_rule': list(PASSTHROUGH_FACTORS),
        'directions': {name: int(directions[name]) for name in factors},
        'output_orientation': 'each output equals its public native value times the fixed direction',
        'architecture': [len(modeled), 64, 64, len(modeled)], 'activation': 'GELU',
        'optimizer': 'Adam', 'learning_rate': LEARNING_RATE, 'batch_size': BATCH_SIZE,
        'noise_sigma': NOISE_SIGMA, 'noise_distribution': 'independent zero-mean Gaussian per row/channel/view',
        'noise_units': 'stored oriented ranked-factor units; no standardization',
        'max_epochs': MAX_EPOCHS, 'epochs_run': len(losses), 'patience': PATIENCE,
        'best_epoch': best_epoch, 'best_validation_noisy_pair_mse': best_loss,
        'linear_validation_noisy_pair_mse': _mean_square_difference(
            linear_validation, validation_target.numpy()),
        'checkpoint_selection': 'minimum fixed independent validation noisy-pair MSE only',
        'max_train_rows': MAX_TRAIN_ROWS, 'max_validation_rows': MAX_VALIDATION_ROWS,
        'max_diagnostic_rows': MAX_DIAGNOSTIC_ROWS,
        'row_sampling': 'uniform without replacement, deterministic seeds; eligible observations only',
        'train_period': _period_record(train_frame, train_used),
        'validation_period': _period_record(validation_frame, validation_used),
        'train_provenance': getattr(train, 'provenance', {}),
        'validation_provenance': getattr(validation, 'provenance', {}),
        'uses_returns_or_outcomes': False,
        'reference_limitation': 'Z is the original observed factor vector, not latent financial truth',
        'actual_prediction_input': 'complete supplied factor observations; no extra noise',
        'interpretation': 'controlled recovery MSE is separate from real-input financial performance',
        'linear_baseline': 'ordinary least squares with intercept; fresh independent noisy input/target pair',
        'torch_threads': torch.get_num_threads(),
        'torch_interop_threads': torch.get_num_interop_threads(),
        'runtime_environment': {name: os.environ.get(name) for name in [
            'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'KMP_DUPLICATE_LIB_OK']},
    }
    model = MeasurementModel(factors, modeled, passthrough,
                             {name: int(directions[name]) for name in factors},
                             network, linear_coefficient, settings)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(losses).to_csv(output/'training_loss.csv', index=False)
    (output/'settings.json').write_text(json.dumps(settings, indent=2, default=str)+'\n')
    torch.save({'state_dict': best_state, 'settings': settings}, output/'model.pt')
    np.savez(output/'linear_n2n.npz', coefficient=linear_coefficient,
             factors=np.asarray(modeled), directions=np.asarray([directions[f] for f in modeled]))
    diagnostics = pd.concat([
        recovery_diagnostics(model, train_used, factors=factors, directions=directions,
                             split='train', seed=seed+31),
        recovery_diagnostics(model, validation_used, factors=factors, directions=directions,
                             split='validation', seed=seed+32)], ignore_index=True)
    diagnostics.to_csv(output/'controlled_recovery_mse.csv', index=False)
    return model


def _validate_model_request(model, factors, directions):
    factors = _validate_factors(factors, directions)
    if factors != model.factors:
        raise ValueError('Prediction factor order must match the fitted public factor order')
    if any(directions[name] != model.directions[name] for name in factors):
        raise ValueError('Prediction directions must match the fixed fitted directions')
    return factors


def predict(model, observations, *, factors, directions, history=None):
    """Return every supplied row, with 34 network and seven oriented passthroughs.

    ``history`` is deliberately unnecessary: no date-keyed prediction cache or
    fit operation participates in prediction or the joint-vector permutation.
    """
    factors = _validate_model_request(model, factors, directions)
    frame = _observations(observations)
    _check_frame(frame, factors)
    result = frame[KEYS].copy()
    # Preserve the observed precision of the seven literal passthrough columns.
    result[list(factors)] = frame[list(factors)].mul(
        pd.Series(model.directions).reindex(factors))
    values = _values(frame, model.modeled_factors, directions)
    result[list(model.modeled_factors)] = _network_values(model.network, values)
    return result[KEYS+list(factors)]


def recovery_diagnostics(model, observations, *, factors, directions,
                         split='test', seed=7001):
    """Audit fixed weights on controlled sigma=.3 and sigma=0 reference inputs.

    Only the fixed modeled channels are scored. Each estimator gets aggregate
    and per-channel MSE against the original observed reference; these values
    never select a checkpoint. The same noisy input is used by all estimators.
    This function is suitable for each held-out market and does not retrain.
    """
    factors = _validate_model_request(model, factors, directions)
    eligible = _eligible_period(observations, factors, None, None)
    frame = _sample(eligible, MAX_DIAGNOSTIC_ROWS, seed)
    reference = _values(frame, model.modeled_factors, directions)
    rng = np.random.default_rng(seed+1)
    rows = []
    for sigma in (0., NOISE_SIGMA):
        inputs = reference.copy()
        if sigma:
            inputs += rng.normal(0, sigma, reference.shape).astype(np.float32)
        estimates = {'identity': inputs,
                     'mlp_n2n': _network_values(model.network, inputs),
                     'linear_n2n': _linear_values(model.linear_coefficient, inputs)}
        for estimator, estimate in estimates.items():
            squared = (estimate.astype(np.float64)-reference.astype(np.float64))**2
            per_factor = np.mean(squared, axis=0)
            common = {'split': split, 'estimator': estimator, 'sigma': sigma,
                      'rows': len(frame), 'eligible_rows_available': len(eligible),
                      'channels': len(model.modeled_factors),
                      'start': str(pd.to_datetime(frame.date).min().date()),
                      'end': str(pd.to_datetime(frame.date).max().date()),
                      'reference': 'original observed factors; not latent financial truth',
                      'purpose': 'sigma0_input_distortion' if sigma == 0 else 'controlled_noise_recovery'}
            rows.append(dict(common, factor='__mean__', mse=float(per_factor.mean())))
            rows.extend(dict(common, factor=name, mse=float(mse))
                        for name, mse in zip(model.modeled_factors, per_factor))
    return pd.DataFrame(rows)
