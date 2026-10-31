"""Long-only daily execution with locked positions, cash, and side-specific costs."""
from __future__ import annotations

import weakref
import numpy as np
import pandas as pd

_CACHE = {}


def execution_arrays(frame):
    key = id(frame)
    if key in _CACHE and _CACHE[key][0]() is frame:
        return _CACHE[key][1]
    dates = pd.DatetimeIndex(sorted(frame.date.unique()))
    assets = sorted(frame.asset.unique())
    ti = dates.get_indexer(frame.date)
    ai = pd.Index(assets).get_indexer(frame.asset)
    shape = (len(dates), len(assets))
    arrays = {'dates': dates, 'assets': assets, 'ti': ti, 'ai': ai, 'shape': shape}
    for field in ['eligible', 'can_buy', 'can_sell', 'mark_return', 'stale_mark']:
        value = np.zeros(shape, dtype=bool if field != 'mark_return' else float)
        value[ti, ai] = frame[field].to_numpy()
        arrays[field] = value
    arrays['benchmark_return'] = frame.groupby('date', sort=True).benchmark_return.first().to_numpy()
    _CACHE[key] = (weakref.ref(frame, lambda _: _CACHE.pop(key, None)), arrays)
    return arrays


def long_only_portfolio(frame, signal, cfg, cost_multiplier=1.0,
                        initial_state=None, snapshot_dates=None):
    """Execute a long-only account, optionally from a saved pre-trade state.

    ``initial_state`` and ``snapshot_dates`` are used by causal counterfactual
    diagnostics.  A snapshot is taken immediately before the named session's
    rebalance, so several candidate actions can branch from exactly the same
    cash and holdings.  Ordinary backtests omit both arguments and retain the
    previous behaviour.
    """
    data = execution_arrays(frame)
    signal = np.asarray(signal, float)
    scores = np.full(data['shape'], -np.inf)
    scores[data['ti'], data['ai']] = signal
    scores[~data['eligible']] = -np.inf
    n = data['shape'][1]
    if initial_state is None:
        holdings = np.zeros(n)
        cash = 1.0
    else:
        if not isinstance(initial_state, dict):
            raise TypeError('initial_state must be a mapping')
        positions = initial_state.get('positions', {})
        if not isinstance(positions, dict):
            raise TypeError('initial_state positions must be a mapping')
        unknown = set(positions) - set(data['assets'])
        if unknown and any(abs(float(positions[name])) > 1e-12 for name in unknown):
            raise ValueError(f'Initial holdings missing from execution frame: {sorted(unknown)}')
        holdings = np.asarray([
            float(positions.get(asset, 0.0)) for asset in data['assets']
        ])
        cash = float(initial_state.get('cash', 0.0))
        if (not np.isfinite(cash) or not np.isfinite(holdings).all()
                or cash < -1e-9 or (holdings < -1e-9).any()
                or cash + holdings.sum() <= 0):
            raise ValueError('Invalid initial portfolio state')
    requested_snapshots = {
        pd.Timestamp(value) for value in (snapshot_dates or ())
    }
    snapshots = {}
    buy_fee = cfg.buy_cost_bps * cost_multiplier / 10000
    sell_fee = cfg.sell_cost_bps * cost_multiplier / 10000
    rows = []
    for t, date in enumerate(data['dates']):
        if date in requested_snapshots:
            snapshots[date] = {
                'cash': float(cash),
                'positions': {
                    data['assets'][i]: float(value)
                    for i, value in enumerate(holdings) if value > 1e-12
                },
            }
        nav = cash + holdings.sum()
        if not np.isfinite(nav) or nav <= 0:
            raise ValueError('Nonpositive portfolio NAV')
        eligible = data['eligible'][t]
        ranked = np.flatnonzero(eligible)
        # No rank signal => cash target, including the original-input deletion control.
        if len(ranked) < 2 or np.std(scores[t, ranked]) < 1e-12:
            desired_set = set()
        else:
            ranked = ranked[np.argsort(-scores[t, ranked], kind='stable')]
            held = set(np.flatnonzero(holdings > 1e-12))
            retained = held & set(ranked)
            # Sell at most n_drop weak incumbents; membership removals are separate exits.
            rank_map = {int(asset): i for i, asset in enumerate(ranked)}
            exits = sorted(retained, key=lambda i: rank_map[i], reverse=True)
            for asset in exits[:cfg.n_drop]:
                if rank_map[asset] >= cfg.topk:
                    retained.remove(asset)
            desired_set = set(retained)
            for asset in ranked:
                if len(desired_set) >= cfg.topk:
                    break
                desired_set.add(int(asset))
        target = np.zeros(n)
        if desired_set:
            # Fixed max position size; fewer tradable names means cash, not leverage.
            target[list(desired_set)] = nav * cfg.investment_fraction / cfg.topk
        sell = np.maximum(holdings - target, 0)
        blocked_sell = sell[~data['can_sell'][t]].sum()
        sell[~data['can_sell'][t]] = 0
        holdings -= sell
        cash += sell.sum() * (1 - sell_fee)
        buy = np.maximum(target - holdings, 0)
        blocked_buy = buy[~data['can_buy'][t]].sum()
        buy[~data['can_buy'][t]] = 0
        requested = buy.sum()
        if requested:
            buy *= min(1., max(cash, 0.) / (requested * (1 + buy_fee)))
        holdings += buy
        cash -= buy.sum() * (1 + buy_fee)
        if cash < -1e-9:
            raise ValueError('Execution exceeded cash budget')
        fees = sell.sum() * sell_fee + buy.sum() * buy_fee
        stale_weight = holdings[data['stale_mark'][t]].sum() / nav
        gross = float(holdings @ data['mark_return'][t] / nav)
        holdings *= 1 + data['mark_return'][t]
        end_nav = cash + holdings.sum()
        net = end_nav / nav - 1
        rows.append((date, gross, (sell.sum()+buy.sum())/nav, net, fees/nav,
                     data['benchmark_return'][t], net-data['benchmark_return'][t],
                     cash/end_nav, stale_weight, blocked_buy/nav, blocked_sell/nav))
    # End-of-window holdings are valued, not assumed sold on an untradeable date.
    result = pd.DataFrame(rows, columns=['date', 'gross_return', 'turnover', 'net_return', 'cost',
        'benchmark_return', 'excess_return', 'cash_weight', 'stale_weight', 'blocked_buy', 'blocked_sell']).set_index('date')
    result.attrs['terminal_positions'] = {data['assets'][i]: float(v) for i, v in enumerate(holdings) if v > 1e-12}
    result.attrs['terminal_cash'] = float(cash)
    result.attrs['terminal_state'] = {
        'cash': float(cash),
        'positions': dict(result.attrs['terminal_positions']),
    }
    result.attrs['pretrade_snapshots'] = snapshots
    return result


def average_long_only_portfolios(frame, signals, cfg, cost_multiplier=1.0,
                                 initial_states=None,
                                 return_terminal_states=False,
                                 return_individual_accounts=False):
    """Execute independent sleeves together and return their daily mean.

    This is the batched equivalent of calling :func:`long_only_portfolio` for
    every row of ``signals`` and then averaging the account columns used by
    the research protocol.  Trading rules and each sleeve's cash/holdings stay
    independent; batching only shares immutable market arrays and DataFrame
    construction.  It is useful for GP counterfactuals where dozens of factor
    sleeves branch from the same date window.

    With ``return_individual_accounts=True``, the returned frame also carries
    ``attrs['individual_accounts']``: the same daily economic columns before
    averaging, indexed by date and the zero-based input signal row (account).
    This records each existing execution path without rerunning any account.
    """
    data = execution_arrays(frame)
    values = np.asarray(signals, float)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2 or values.shape[1] != len(frame):
        raise ValueError('signals must have shape (accounts, frame rows)')
    account_count = values.shape[0]
    if account_count < 1:
        raise ValueError('signals must contain at least one account')

    scores = np.full((account_count, *data['shape']), -np.inf)
    scores[:, data['ti'], data['ai']] = values
    scores[:, ~data['eligible']] = -np.inf
    asset_count = data['shape'][1]

    if initial_states is None:
        states = [None] * account_count
    else:
        states = list(initial_states)
        if len(states) != account_count:
            raise ValueError('initial_states must match the signal count')
    holdings = np.zeros((account_count, asset_count))
    cash = np.ones(account_count)
    known_assets = set(data['assets'])
    for account_index, state in enumerate(states):
        if state is None:
            continue
        if not isinstance(state, dict):
            raise TypeError('each initial state must be a mapping')
        positions = state.get('positions', {})
        if not isinstance(positions, dict):
            raise TypeError('initial_state positions must be a mapping')
        unknown = set(positions) - known_assets
        if unknown and any(abs(float(positions[name])) > 1e-12
                           for name in unknown):
            raise ValueError(
                f'Initial holdings missing from execution frame: {sorted(unknown)}')
        holdings[account_index] = np.asarray([
            float(positions.get(asset, 0.0)) for asset in data['assets']
        ])
        cash[account_index] = float(state.get('cash', 0.0))
    if (not np.isfinite(cash).all() or not np.isfinite(holdings).all()
            or (cash < -1e-9).any() or (holdings < -1e-9).any()
            or ((cash + holdings.sum(axis=1)) <= 0).any()):
        raise ValueError('Invalid initial portfolio state')

    buy_fee = cfg.buy_cost_bps * cost_multiplier / 10000
    sell_fee = cfg.sell_cost_bps * cost_multiplier / 10000
    columns = [
        'net_return', 'benchmark_return', 'excess_return', 'turnover', 'cost',
        'cash_weight', 'stale_weight', 'blocked_buy', 'blocked_sell',
    ]
    individual_rows = (
        np.empty((len(data['dates']), account_count, len(columns)))
        if return_individual_accounts else None
    )
    rows = []
    for t, date in enumerate(data['dates']):
        nav = cash + holdings.sum(axis=1)
        if not np.isfinite(nav).all() or (nav <= 0).any():
            raise ValueError('Nonpositive portfolio NAV')
        eligible = data['eligible'][t]
        eligible_assets = np.flatnonzero(eligible)
        target = np.zeros_like(holdings)
        if len(eligible_assets) >= 2:
            for account_index in range(account_count):
                candidate_scores = scores[account_index, t, eligible_assets]
                if np.std(candidate_scores) < 1e-12:
                    continue
                ranked = eligible_assets[
                    np.argsort(-candidate_scores, kind='stable')]
                held = set(np.flatnonzero(
                    holdings[account_index] > 1e-12))
                retained = held & set(ranked)
                rank_map = {
                    int(asset): rank for rank, asset in enumerate(ranked)
                }
                exits = sorted(
                    retained, key=lambda asset: rank_map[asset], reverse=True)
                for asset in exits[:cfg.n_drop]:
                    if rank_map[asset] >= cfg.topk:
                        retained.remove(asset)
                desired = set(retained)
                for asset in ranked:
                    if len(desired) >= cfg.topk:
                        break
                    desired.add(int(asset))
                if desired:
                    target[account_index, list(desired)] = (
                        nav[account_index] * cfg.investment_fraction / cfg.topk)

        sell = np.maximum(holdings - target, 0)
        blocked_sell = sell[:, ~data['can_sell'][t]].sum(axis=1)
        sell[:, ~data['can_sell'][t]] = 0
        holdings -= sell
        cash += sell.sum(axis=1) * (1 - sell_fee)
        buy = np.maximum(target - holdings, 0)
        blocked_buy = buy[:, ~data['can_buy'][t]].sum(axis=1)
        buy[:, ~data['can_buy'][t]] = 0
        requested = buy.sum(axis=1)
        active = requested != 0
        if active.any():
            scale = np.ones(account_count)
            scale[active] = np.minimum(
                1.0,
                np.maximum(cash[active], 0.0)
                / (requested[active] * (1 + buy_fee)),
            )
            buy *= scale[:, None]
        holdings += buy
        cash -= buy.sum(axis=1) * (1 + buy_fee)
        if (cash < -1e-9).any():
            raise ValueError('Execution exceeded cash budget')
        fees = sell.sum(axis=1) * sell_fee + buy.sum(axis=1) * buy_fee
        stale_weight = holdings[:, data['stale_mark'][t]].sum(axis=1) / nav
        gross = (holdings * data['mark_return'][t]).sum(axis=1) / nav
        holdings *= 1 + data['mark_return'][t]
        end_nav = cash + holdings.sum(axis=1)
        net = end_nav / nav - 1
        benchmark = np.full(account_count, data['benchmark_return'][t])
        account_rows = np.column_stack((
            net,
            benchmark,
            net - benchmark,
            (sell.sum(axis=1) + buy.sum(axis=1)) / nav,
            fees / nav,
            cash / end_nav,
            stale_weight,
            blocked_buy / nav,
            blocked_sell / nav,
        ))
        rows.append((date, account_rows.mean(axis=0)))
        if individual_rows is not None:
            individual_rows[t] = account_rows

    result = pd.DataFrame(
        [row for _, row in rows],
        index=pd.DatetimeIndex([date for date, _ in rows], name='date'),
        columns=columns,
    )
    if individual_rows is not None:
        result.attrs['individual_accounts'] = pd.DataFrame(
            individual_rows.reshape(-1, len(columns)),
            index=pd.MultiIndex.from_product(
                [data['dates'], range(account_count)], names=['date', 'account']),
            columns=columns,
        )
    if return_terminal_states:
        result.attrs['terminal_states'] = [
            {
                'cash': float(cash[account_index]),
                'positions': {
                    data['assets'][asset_index]: float(value)
                    for asset_index, value in enumerate(holdings[account_index])
                    if value > 1e-12
                },
            }
            for account_index in range(account_count)
        ]
    return result
