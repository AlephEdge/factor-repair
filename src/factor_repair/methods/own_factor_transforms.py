"""Output transforms for the same fitted own-factor learners."""
import numpy as np
from . import own_factor_capacity as base


def raw_grid(model):
    params=model['params']
    if params['family']=='polynomial':
        return np.stack([np.polynomial.legendre.legval(base.GRID,c) for c in model['learners']])
    if params['family']=='boosted_tree':
        return np.stack([learner.predict(base.GRID[:,None]) for learner in model['learners']])
    if params['family']=='mlp':
        state=model['learners'];heads=len(model['factors'])
        values=np.broadcast_to(base.GRID[None,:,None],(heads,len(base.GRID),1)).astype(np.float32).copy()
        for index,(weights,bias) in enumerate(zip(state['weights'],state['biases'])):
            values=values@weights+bias
            if index<len(state['weights'])-1:values=np.tanh(values)
        return values[...,0]
    raise ValueError('Unknown model family')


def predict(model,observations,*,factors,directions,amplitude,mode='curvature'):
    if mode=='curvature':
        return base.predict(model,observations,factors=factors,directions=directions,amplitude=amplitude)
    if mode!='direct':raise ValueError('Unknown correction mode')
    # A bounded residual toward the learned conditional payoff. No linear
    # component is removed. A=0 need not remain zero under this broader map.
    if '_direct_curves' not in model:
        model['_direct_curves']=np.tanh(raw_grid(model)-base.GRID[None,:])
    view=dict(model,curves=model['_direct_curves'])
    return base.predict(view,observations,factors=factors,directions=directions,amplitude=amplitude)
