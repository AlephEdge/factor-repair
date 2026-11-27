"""v5_long core (from b_ml_v2's style_model.py): forecast style-spread returns and turn them
into a daily style tilt, on medium/long style dimensions.

Six style dimensions: liquidity and volatility over 1, 5 and 20 days. For each market and
day the target is the next 21 trading days' mean return of the dimension's "high" minus
"low" shadow account. One model pooled over the six markets forecasts all six spreads;
forecasts become weights w_k in [-1, 1] and the stock tilt is
g = sum_k w_k * x_k / max(1, sum_k |w_k|). Changes from v2: the dimensions are liq5, liq20,
liq60, vol5, vol20, vol60 (no 1-day ones); the forecast horizon is a parameter (21 or 63
days, the purge gap following it); weights can be smoothed over time (smooth); stability()
measures how often the style bets change. The six standardized level features are added to
the table by train.load_table. See README.md (Chinese) in this folder.
"""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.mixture import GaussianMixture

DIMS = ['liq5', 'liq20', 'liq60', 'vol5', 'vol20', 'vol60']
MARKETS = ['sp500', 'nasdaq100', 'csi300', 'star50', 'sse50', 'csi1000']
REGIONS = [['sp500', 'nasdaq100'], ['csi300', 'star50', 'sse50', 'csi1000']]
WINDOWS = [1, 5, 21, 63, 126, 252]
HORIZON = 21
LABEL_LAG = 2           # a spread return of day d is known at the open of d+1, plus one day of buffer
PURGE = HORIZON + 1     # a target starting on day t is fully known at the open of day t+H+1 (walk_forward uses horizon + 1)
STATE_COLUMNS = ['mkt5', 'mkt21', 'mktvol21', 'disp5', 'disp21', 'breadth5',
                 'liq5', 'liq21', 'vol5', 'vol21', 'liqvolcorr21']
MARKET_FEATURES = ['mvol1', 'mvol5', 'mvol1_ratio', 'mvol5_ratio', 'mliq1', 'mliq5']
GMM_STATES = 4
RIDGE_ALPHA = 10.0
TREE_PARAMS = dict(learning_rate=0.05, max_leaf_nodes=4, l2_regularization=1.0, max_iter=300)
PATIENCE = 20
VALIDATION_FRACTION = 0.2
W_QUANTILE = 0.9
MIN_TRAIN_ROWS = 250


def market_state_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Copied from b_ml_v1: daily market state from realized targets, day t uses days <= t-2."""
    d = frame.loc[frame.eligible.astype(bool) & frame.label_valid.astype(bool),
                  ['date', 'target', 'liquidity', 'volatility']]
    by_day = d.groupby('date').target
    x = pd.DataFrame({'mkt': by_day.mean(), 'disp': by_day.std(),
                      'breadth': (d.target > 0).groupby(d.date).mean()})
    for column, name in [('liquidity', 'liq'), ('volatility', 'vol')]:
        x[name] = (d[d[column] > 0].groupby('date').target.mean()
                   - d[d[column] < 0].groupby('date').target.mean())
    x = x.reindex(np.sort(frame.date.unique()))
    s = pd.DataFrame({
        'mkt5': x.mkt.rolling(5).sum(), 'mkt21': x.mkt.rolling(21).sum(),
        'mktvol21': x.mkt.rolling(21).std(), 'disp5': x.disp.rolling(5).mean(),
        'disp21': x.disp.rolling(21).mean(), 'breadth5': x.breadth.rolling(5).mean(),
        'liq5': x.liq.rolling(5).sum(), 'liq21': x.liq.rolling(21).sum(),
        'vol5': x.vol.rolling(5).sum(), 'vol21': x.vol.rolling(21).sum(),
        'liqvolcorr21': x.liq.rolling(21).corr(x.vol)})
    return s.shift(LABEL_LAG)[STATE_COLUMNS]


def spreads(shadow: pd.DataFrame) -> pd.DataFrame:
    """Daily return of each dimension's high-minus-low shadow account."""
    r = shadow.pivot(index='date', columns='candidate', values='net_return')
    return pd.DataFrame({k: r[f'{k}_high'] - r[f'{k}_low'] for k in DIMS})


def cross_market(spread_by_market: dict, dates_by_market: dict) -> dict:
    """Mean trailing-63-day spread of the other markets in the same region, as of each date."""
    trailing = {m: s.reindex(dates_by_market[m]).fillna(0.0).rolling(63).sum().shift(LABEL_LAG)
                for m, s in spread_by_market.items()}
    out = {}
    for market, dates in dates_by_market.items():
        peers = [m for region in REGIONS if market in region for m in region if m != market and m in trailing]
        frames = []
        for peer in peers:
            # Backward as-of join: only peer values already known on or before the date.
            left = pd.DataFrame({'date': dates})
            right = trailing[peer].rename_axis('date').reset_index().sort_values('date')
            frames.append(pd.merge_asof(left, right, on='date', direction='backward')[DIMS].to_numpy())
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)   # dates before any peer has data
            out[market] = pd.DataFrame(np.nanmean(frames, axis=0) if frames else np.nan, index=dates, columns=DIMS)
    return out


def market_table(market, dates, spread, state, short, cross, online_start, horizon=HORIZON) -> pd.DataFrame:
    """One row per trading day: features known at the open, 21-day targets and B's baseline."""
    s = spread.reindex(dates).fillna(0.0)   # quarter-end days whose labels settle next quarter
    columns = {}
    for k in DIMS:
        for window in WINDOWS:
            columns[f'{k}_sum{window}'] = s[k].rolling(window).sum().shift(LABEL_LAG)
        columns[f'{k}_sd63'] = s[k].rolling(63).std().shift(LABEL_LAG)
        columns[f'{k}_cross63'] = cross[k].reindex(dates)
        columns[f'y_{k}'] = s[k].rolling(horizon).mean().shift(-(horizon - 1))
        columns[f'base_{k}'] = s[k].rolling(126).mean().shift(LABEL_LAG)
    for c in STATE_COLUMNS:
        columns[f'state_{c}'] = state[c].reindex(dates)
    for c in MARKET_FEATURES:
        columns[c] = short[c].reindex(dates)
    table = pd.DataFrame(columns, index=dates)
    table.insert(0, 'market', market)
    table['pos'] = np.arange(len(table))
    table['online'] = table.index >= pd.Timestamp(online_start)
    return table.rename_axis('date').reset_index()


def feature_columns(table):
    return [c for c in table.columns if c not in ('market', 'date', 'pos', 'online')
            and not c.startswith(('y_', 'base_'))]


def design(table, fit, columns):
    """Standardize on fit rows, add GMM state posteriors fit on those rows, add market dummies."""
    X = table[columns].to_numpy(float)
    mean, std = X[fit].mean(axis=0), X[fit].std(axis=0)
    std[std == 0] = 1
    Z = (X - mean) / std
    states = [columns.index(f'state_{c}') for c in STATE_COLUMNS]
    S = Z[:, states]
    ok = np.isfinite(S).all(axis=1)
    gmm = GaussianMixture(GMM_STATES, covariance_type='full', n_init=3, random_state=0,
                          reg_covar=1e-3).fit(S[fit & ok])
    posterior = np.full((len(Z), GMM_STATES), 1 / GMM_STATES)
    posterior[ok] = gmm.predict_proba(S[ok])
    dummies = np.column_stack([(table.market == m).to_numpy(float) for m in MARKETS])
    return np.column_stack([Z, posterior[:, :-1], dummies])


def scaled_targets(table, fit):
    """Targets divided by each market's standard deviation on the fit rows."""
    Y = table[[f'y_{k}' for k in DIMS]].to_numpy(float)
    scale = np.ones_like(Y)
    for _, idx in table.groupby('market').indices.items():
        rows = idx[fit[idx]]
        sd = Y[rows].std(axis=0) if len(rows) > 1 else np.ones(len(DIMS))
        sd[~np.isfinite(sd) | (sd == 0)] = 1
        scale[idx] = sd
    return Y / scale


def calibrate(f, y):
    """Least-squares shrinkage of a forecast on held-out targets, clipped to [0, 1]."""
    ff = f @ f
    return float(np.clip(f @ y / ff, 0, 1)) if ff > 0 else 0.0


def tilt(w, x):
    """g = sum_k w_k x_k / max(1, sum_k |w_k|): one confident dimension gets its full tilt."""
    w = np.nan_to_num(np.asarray(w, float))
    return (x * w).sum(axis=-1) / np.maximum(1.0, np.abs(w).sum(axis=-1))


def tree(max_iter=TREE_PARAMS['max_iter'], rows=1000, early=False):
    return HistGradientBoostingRegressor(**{**TREE_PARAMS, 'max_iter': max_iter}, random_state=0,
                                         min_samples_leaf=max(50, int(0.05 * rows)), early_stopping=early,
                                         n_iter_no_change=PATIENCE, scoring='loss')


def fit_predict(kind, X, Y, train, masks, val=None, best=None):
    """Fit once on train rows (S0 ridge or S1 trees); return predictions for each mask and the
    S1 iteration counts (chosen on val when given, otherwise taken from best)."""
    if kind == 's0':
        model = Ridge(alpha=RIDGE_ALPHA).fit(X[train], Y[train])
        return [model.predict(X[m]) for m in masks], None
    outs, chosen = [np.zeros((m.sum(), len(DIMS))) for m in masks], []
    for j in range(len(DIMS)):
        if val is not None:
            model = tree(rows=train.sum(), early=True).fit(X[train], Y[train, j], X_val=X[val], y_val=Y[val, j])
            b = int(np.argmax(model.validation_score_))      # 0 means no tree beat the constant
        else:
            b = best[j]
            model = tree(b, train.sum()).fit(X[train], Y[train, j]) if b else None
        chosen.append(b)
        if not b:
            continue                                         # no signal: forecast 0, i.e. no bet
        for out, m in zip(outs, masks):
            if val is None or b >= model.n_iter_:
                out[:, j] = model.predict(X[m])
            else:
                out[:, j] = next(h for i, h in enumerate(model.staged_predict(X[m]), 1) if i == b)
    return outs, chosen


def walk_forward(table, kind, refits=None, horizon=HORIZON):
    """Quarterly expanding-window refits; returns daily forecasts/weights and a refit log.
    Targets are `horizon`-day means, so training and validation rows stay horizon + 1 days apart."""
    purge = horizon + 1
    refits = refits if refits is not None else pd.date_range('2020-01-01', table.date.max(), freq='QS')
    columns = feature_columns(table)
    complete = np.isfinite(table[columns].to_numpy(float)).all(axis=1)
    has_y = np.isfinite(table[[f'y_{k}' for k in DIMS]].to_numpy(float)).all(axis=1)
    forecasts = np.full((len(table), len(DIMS)), np.nan)
    weights = np.zeros((len(table), len(DIMS)))
    log = []
    for i, start in enumerate(refits):
        end = refits[i + 1] if i + 1 < len(refits) else pd.Timestamp.max
        first = table[table.date >= start].groupby('market').pos.min()
        limit = table.market.map(first).fillna(table.pos.max() + purge + 1).to_numpy()
        train = complete & has_y & (table.pos.to_numpy() <= limit - purge)
        pred = complete & (table.date >= start).to_numpy() & (table.date < end).to_numpy()
        row = {'refit': str(start.date()), 'train_rows': int(train.sum()), 'pred_rows': int(pred.sum())}
        if train.sum() < MIN_TRAIN_ROWS or not pred.any():
            log.append({**row, 'status': 'too_few_rows'})
            continue
        # Hold out the last 20% of training dates, with a purge gap before them.
        days = np.sort(table.date[train].unique())
        cut = days[int(len(days) * (1 - VALIDATION_FRACTION))]
        cut_pos = (table.market.map(table[table.date >= cut].groupby('market').pos.min())
                   .fillna(table.pos.max() + 1).to_numpy())
        val = train & (table.pos.to_numpy() >= cut_pos)
        early = train & (table.pos.to_numpy() <= cut_pos - purge)
        X = design(table, early, columns)
        Y = scaled_targets(table, early)
        (f_val,), best = fit_predict(kind, X, Y, early, [val], val=val)
        lam = np.array([calibrate(f_val[:, j], Y[val, j]) for j in range(len(DIMS))])
        X = design(table, train, columns)
        Y = scaled_targets(table, train)
        (f_train, f_pred), _ = fit_predict(kind, X, Y, train, [train, pred], best=best)
        q = np.quantile(np.abs(lam * f_train), W_QUANTILE, axis=0)
        w = np.where(q > 0, np.clip(lam * f_pred / np.where(q > 0, q, 1), -1, 1), 0.0)
        forecasts[pred], weights[pred] = f_pred, w
        log.append({**row, 'status': 'fit', 'early_rows': int(early.sum()), 'val_rows': int(val.sum()),
                    **{f'lambda_{k}': lam[j] for j, k in enumerate(DIMS)},
                    **{f'q_{k}': q[j] for j, k in enumerate(DIMS)},
                    **({f'iter_{k}': best[j] for j, k in enumerate(DIMS)} if best else {})})
    out = table[['market', 'date', 'online']].copy()
    for j, k in enumerate(DIMS):
        out[f'f_{k}'], out[f'w_{k}'] = forecasts[:, j], weights[:, j]
        out[f'y_{k}'], out[f'base_{k}'] = table[f'y_{k}'], table[f'base_{k}']
    return out, pd.DataFrame(log)


def skill(out):
    """Out-of-sample skill on each market's first trading day of every month (no label overlap)."""
    first = out.groupby(['market', out.date.dt.to_period('M')]).date.transform('min') == out.date
    rows = out[out.online & first & out[[f'y_{k}' for k in DIMS]].notna().all(axis=1)
               & out[[f'f_{k}' for k in DIMS]].notna().all(axis=1)]
    records = []
    for scope, part in [('ALL', rows), *rows.groupby('market')]:
        rec = {'scope': scope, 'months': len(part)}
        for k in DIMS:
            rec[f'model_{k}'] = spearmanr(part[f'f_{k}'], part[f'y_{k}'])[0] if len(part) > 2 else np.nan
            rec[f'base_{k}'] = spearmanr(part[f'base_{k}'], part[f'y_{k}'])[0] if len(part) > 2 else np.nan
        rec['model_mean'] = np.nanmean([rec[f'model_{k}'] for k in DIMS])
        rec['base_mean'] = np.nanmean([rec[f'base_{k}'] for k in DIMS])
        W = part[[f'w_{k}' for k in DIMS]].to_numpy()
        Yv = part[[f'y_{k}' for k in DIMS]].to_numpy()
        # Daily-mean style return the tilt earned, and B's analogue: bet the sign of the stronger
        # of its two 20-day trailing scores, one dimension at a time.
        rec['model_payoff_bp'] = 1e4 * np.mean((W * Yv).sum(axis=1) / np.maximum(1, np.abs(W).sum(axis=1)))
        base = part[['base_liq20', 'base_vol20']].to_numpy()
        pick = np.abs(base).argmax(axis=1)
        chosen = base[np.arange(len(base)), pick]
        realized = part[['y_liq20', 'y_vol20']].to_numpy()[np.arange(len(base)), pick]
        rec['base_payoff_bp'] = 1e4 * np.mean(np.sign(chosen) * realized)
        records.append(rec)
    return pd.DataFrame(records)


def smooth(out, span):
    """Exponentially weighted mean of each market's daily weights over time (past days only);
    span 0 leaves them unchanged. Rows of each market must be in date order."""
    if not span:
        return out
    out = out.copy()
    columns = [f'w_{k}' for k in DIMS]
    out[columns] = out.groupby('market')[columns].transform(lambda w: w.ewm(span=span, adjust=False).mean())
    return out


def stability(out):
    """Per market (online days) and on average: how often the style bets change.
    flips_<k>: sign changes per year of dimension k's (nonzero) weight; autocorr21_<k>: the
    weight's correlation with itself 21 days later; dominant_changes: changes per year of the
    largest-|w| dimension or of its sign."""
    records = []
    for market, part in out[out.online].groupby('market'):
        years = len(part) / 252
        rec = {'market': market}
        for k in DIMS:
            w = part[f'w_{k}'].to_numpy()
            signs = np.sign(w[np.abs(w) > 1e-12])
            rec[f'flips_{k}'] = float((signs[1:] != signs[:-1]).sum() / years)
            rec[f'autocorr21_{k}'] = float(pd.Series(w).autocorr(21))
        W = part[[f'w_{k}' for k in DIMS]].to_numpy()
        top = np.abs(W).argmax(axis=1)
        key = top * 2 + (W[np.arange(len(W)), top] > 0)
        rec['dominant_changes'] = float((key[1:] != key[:-1]).sum() / years)
        records.append(rec)
    table = pd.DataFrame(records)
    mean = table.drop(columns='market').mean().to_dict()
    return pd.concat([table, pd.DataFrame([{'market': 'MEAN', **mean}])], ignore_index=True)
