"""Slow conditions built only from labels settled before the decision date."""
import numpy as np
import pandas as pd

from .evaluation import daily_ic


def add_condition_states(frame, cfg):
    if 'label_end' not in frame:
        raise ValueError('Dynamic conditions require explicit label_end timestamps')
    dates = pd.DatetimeIndex(frame.date.drop_duplicates())
    valid = frame.get('label_valid', pd.Series(True, index=frame.index)).astype(bool)
    # Conservative publication time: every contributing daily label must have settled.
    settled = frame.loc[valid].groupby('date').label_end.max().cummax()

    def available(series, window, refresh=1):
        history = series.rolling(window, min_periods=window).mean()
        events = pd.DataFrame({'value': history, 'settled': settled}).dropna()
        events = events.sort_values('settled').drop_duplicates('settled', keep='last')
        result = np.zeros(len(dates))
        if len(events):
            indices = np.searchsorted(events.settled.to_numpy(), dates.to_numpy(), side='left') - 1
            okay = indices >= 0
            result[okay] = events.value.to_numpy()[indices[okay]]
        # Monthly-sized blocks, anchored to the complete panel rather than each split.
        if refresh > 1:
            result = result[(np.arange(len(dates)) // refresh) * refresh]
        return pd.Series(result, index=dates)

    breadth = frame.loc[valid].assign(up=lambda x: (x.target > 0).astype(float))
    breadth = 2 * breadth.groupby('date').up.mean().reindex(dates) - 1
    state_columns = {
        'market_breadth': frame.date.map(available(breadth, 20)).to_numpy()}
    counts = frame.loc[valid].groupby('date').size().reindex(dates, fill_value=0)
    for factor in cfg.factors:
        series = pd.Series(daily_ic(frame, frame[factor].to_numpy()), index=dates)
        series = series.where(counts >= 5)
        state_columns[f'recent_ic_{factor}'] = frame.date.map(
            available(series, 60, 20)).to_numpy()
    # Add the slow state block once. Repeated column insertion fragments the
    # multi-million-row research frame and makes every later evaluation slower.
    return pd.concat(
        [frame, pd.DataFrame(state_columns, index=frame.index)], axis=1)
