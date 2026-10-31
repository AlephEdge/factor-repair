"""Bounded denoising experiments; original measurement checkpoints stay fixed."""
from dataclasses import dataclass
import copy
import numpy as np
import pandas as pd
from . import measurement_recovery as base


@dataclass
class RecoveryModel:
    factors: tuple
    modeled: tuple
    directions: dict
    network: object
    parameters: dict
    residual_scale: np.ndarray


def corrupt(torch, values, mode, sigma, rate, generator):
    if mode == 'masked':
        mask = torch.rand(values.shape, generator=generator) < rate
        return torch.cat([values.masked_fill(mask, 0.), mask.float()], dim=1), values, mask
    noise = sigma * torch.randn(values.shape, generator=generator)
    if mode == 'sparse':
        noise *= (torch.rand(values.shape, generator=generator) < rate)
    if mode not in ('dense', 'sparse'):
        raise ValueError('Unknown corruption')
    # Independent target noise preserves the expected clean-target MSE optimum.
    target_noise = sigma * torch.randn(values.shape, generator=generator)
    if mode == 'sparse':
        target_noise *= (torch.rand(values.shape, generator=generator) < rate)
    return values + noise, values + target_noise, torch.ones_like(values, dtype=torch.bool)


def estimates(model, values):
    torch = base._torch()
    if model.parameters['mode'] != 'masked':
        return base._network_values(model.network, values.astype('float32'))
    out = np.empty_like(values)
    # Target-blind prediction: its own value is absent, mask is explicitly known.
    for j in range(values.shape[1]):
        x = values.astype('float32', copy=True)
        mask = np.zeros_like(x); mask[:, j] = 1.; x[:, j] = 0.
        out[:, j] = base._network_values(model.network, np.concatenate([x, mask], axis=1))[:, j]
    return out


def fit(train_values, validation_values, factors, modeled, directions, parameters, seed=7):
    torch = base._torch(); torch.manual_seed(seed)
    p = parameters; channels = len(modeled)
    network = torch.nn.Sequential(torch.nn.Linear(channels*(2 if p['mode']=='masked' else 1),64),
        torch.nn.GELU(),torch.nn.Linear(64,64),torch.nn.GELU(),torch.nn.Linear(64,channels))
    optimizer = torch.optim.Adam(network.parameters(), lr=.001)
    generator = torch.Generator().manual_seed(seed+11)
    vg = torch.Generator().manual_seed(seed+12)
    train = torch.from_numpy(np.asarray(train_values,dtype='float32'))
    validation = torch.from_numpy(np.asarray(validation_values,dtype='float32'))
    vi, vt, vm = corrupt(torch, validation, p['mode'], p['sigma'], p['rate'], vg)
    best = float('inf'); state = None; stale = 0; records = []
    for epoch in range(1,151):
        network.train(); total = 0.; count = 0
        order = torch.randperm(len(train),generator=generator)
        for start in range(0,len(train),4096):
            z = train[order[start:start+4096]]
            x,y,mask = corrupt(torch,z,p['mode'],p['sigma'],p['rate'],generator)
            if not mask.any(): continue
            loss = ((network(x)-y)**2)[mask].mean()
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            total += float(loss.detach())*int(mask.sum()); count += int(mask.sum())
        network.eval(); val_sum = 0.; val_count = 0
        with torch.inference_mode():
            for start in range(0,len(validation),4096):
                mask=vm[start:start+4096]; diff=(network(vi[start:start+4096])-vt[start:start+4096])**2
                val_sum += float(diff[mask].sum()); val_count += int(mask.sum())
        loss=val_sum/max(val_count,1)
        if loss < best-1e-7:
            best=loss; state=copy.deepcopy(network.state_dict()); stale=0
        else: stale += 1
        records.append(dict(epoch=epoch,train_loss=total/max(count,1),validation_loss=loss))
        if stale>=10: break
    network.load_state_dict(state); network.eval()
    model=RecoveryModel(tuple(factors),tuple(modeled),dict(directions),network,dict(p),np.ones(channels))
    # Robust scale from TRAIN observations only; never calibrated on replay data.
    residual=np.abs(estimates(model,train_values)-train_values)
    model.residual_scale=np.maximum(np.median(residual,axis=0)*1.4826,.05)
    return model,pd.DataFrame(records)


def signals(model, observations, weight, gate, *, estimate=None):
    base._check_frame(observations,model.factors)
    result=observations[base.KEYS].copy()
    result[list(model.factors)]=observations[list(model.factors)].mul(pd.Series(model.directions))
    values=result[list(model.modeled)].to_numpy(dtype=float)
    prediction=estimates(model,values) if estimate is None else estimate
    correction=prediction-values
    if gate:
        correction=correction*(np.abs(correction)>gate*model.residual_scale)
    # Bounded adjustment retains at least half A for weight<=.5.
    result[list(model.modeled)]=values+weight*correction
    return result[base.KEYS+list(model.factors)]
