"""Uniform evaluation of keyed final signals, without calling their models."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math

import numpy as np
import pandas as pd

from .execution import average_long_only_portfolios
from .evaluation import daily_ic, portfolio_metrics

KEYS = ['date', 'asset']
FIELDS = ['eligible', 'can_buy', 'can_sell', 'mark_return',
          'benchmark_return', 'stale_mark']


@dataclass(frozen=True)
class ExecutionSettings:
    """Trading and reporting assumptions; no training or search parameters."""
    topk: int
    n_drop: int
    buy_cost_bps: float = 5.
    sell_cost_bps: float = 15.
    investment_fraction: float = 1.
    periods_per_year: int = 252
    risk_free_annual_rate: float = 0.
    execution: str = 'long_only'

    def __post_init__(self):
        if self.execution != 'long_only':
            raise ValueError('This evaluator uses long-only execution')
        if type(self.topk) is not int or type(self.n_drop) is not int or not 0 <= self.n_drop <= self.topk or self.topk < 1:
            raise ValueError('Invalid topk/n_drop')
        for value in [self.buy_cost_bps, self.sell_cost_bps, self.risk_free_annual_rate]:
            if not math.isfinite(value) or value < 0:
                raise ValueError('Costs and risk-free rate must be finite and nonnegative')
        if not math.isfinite(self.investment_fraction) or not 0 <= self.investment_fraction <= 1:
            raise ValueError('Investment fraction must be in [0, 1]')
        if type(self.periods_per_year) is not int or self.periods_per_year < 1:
            raise ValueError('Periods per year must be a positive integer')

    @classmethod
    def from_plan(cls, plan, market):
        topk = math.ceil(plan['markets'][market]['size']*plan['top_fraction'])
        return cls(topk=topk,
            n_drop=max(1, math.ceil(topk*plan['daily_drop_fraction_of_holdings'])),
            buy_cost_bps=plan['buy_cost_bps'], sell_cost_bps=plan['sell_cost_bps'])


@dataclass
class SignalEvaluation:
    daily: pd.DataFrame
    performance: pd.DataFrame
    prediction: pd.DataFrame
    protocol: dict
    signal_daily: pd.DataFrame = field(default_factory=pd.DataFrame)
    signal_performance: pd.DataFrame = field(default_factory=pd.DataFrame)


def _keys(table, name):
    if not table.columns.is_unique or not set(KEYS) <= set(table):
        raise ValueError(f'{name}: unique columns including date/asset are required')
    table = table.copy()
    table['date'] = pd.to_datetime(table.date, errors='raise')
    if table[KEYS].isna().any().any() or table.duplicated(KEYS).any():
        raise ValueError(f'{name}: missing or duplicate date/asset keys')
    if not table.asset.map(lambda value: isinstance(value, str)).all():
        raise ValueError(f'{name}: asset identifiers must be strings')
    return table.sort_values(KEYS).reset_index(drop=True)


def _market_frame(frame):
    frame = _keys(frame, 'Execution data')
    if frame.empty or not set(FIELDS) <= set(frame):
        raise ValueError('Execution data is empty or missing required fields')
    if not frame.groupby('date').size().eq(frame.asset.nunique()).all():
        raise ValueError('Every date must retain the full stock union for valuation')
    for column in ['eligible', 'can_buy', 'can_sell', 'stale_mark']:
        if not frame[column].isin([0, 1, True, False]).all():
            raise ValueError(f'Invalid execution indicator: {column}')
        frame[column] = frame[column].astype(bool)
    returns = frame[['mark_return', 'benchmark_return']].to_numpy(float)
    if not np.isfinite(returns).all() or (returns < -1).any():
        raise ValueError('Execution returns must be finite and at least -100%')
    if not frame.groupby('date').benchmark_return.nunique().eq(1).all():
        raise ValueError('Benchmark return must agree within each date')
    return frame


def _align_signals(frame, signals, name):
    signals = _keys(signals, name)
    columns = [column for column in signals if column not in KEYS]
    if not columns or any(not isinstance(c, str) for c in columns):
        raise ValueError(f'{name}: provide one or more named signal columns')
    index = pd.MultiIndex.from_frame(frame[KEYS])
    scores = signals.set_index(KEYS)
    if not scores.index.isin(index).all():
        raise ValueError(f'{name}: signal keys fall outside the evaluation panel')
    scores = scores.reindex(index)
    # Inactive valuation rows need no prediction. Every eligible stock does,
    # including stocks whose future label is missing or invalid.
    values = scores.to_numpy(dtype=float, copy=True)
    if not np.isfinite(values[frame.eligible.to_numpy()]).all():
        raise ValueError(f'{name}: missing or nonfinite scores for eligible stocks')
    values[~frame.eligible.to_numpy()] = 0.
    return values.T, columns


def evaluate_signals(frame, signals, settings, *, outcomes=None, settled_through=None,
                     prediction_diagnostics=True, include_signal_accounts=False):
    """Trade arbitrary final signal tables under one common evaluation rule.

    ``signals`` maps method names to wide tables: date, asset, and one or more
    score columns. Names and signal counts need not match the original factors.
    No model, training loss, expression, calibration or factor identity is read.
    All methods use the same dates and stock eligibility. Inactive valuation
    rows can omit scores, but cannot be omitted from the market data.

    Labels are optional and used only for prediction diagnostics. A settlement
    cutoff requires outcomes with label_end, and excludes entire unsettled
    dates from execution, rather than deleting individual stock rows.
    """
    if not signals or any(not isinstance(name, str) or not name for name in signals):
        raise ValueError('Provide at least one named method and its signals')
    if settings.execution != 'long_only':
        raise ValueError('Common execution must be long_only')
    frame = _market_frame(frame)
    labels = None
    if outcomes is not None:
        labels = _keys(outcomes, 'Outcomes')
        if not {'target', 'label_valid', 'label_end'} <= set(labels):
            raise ValueError('Outcomes require target, label_valid and label_end')
        labels['label_end'] = pd.to_datetime(labels.label_end, errors='raise')
        if labels.label_end.isna().any() or not (labels.label_end > labels.date).all():
            raise ValueError('Outcome settlement must be after its execution date')
        if not labels.label_valid.isin([0, 1, True, False]).all():
            raise ValueError('Invalid label_valid indicator')
        labels['label_valid'] = labels.label_valid.astype(bool)
        index = pd.MultiIndex.from_frame(frame[KEYS])
        labels = labels.set_index(KEYS).reindex(index)
        if labels[['label_end', 'label_valid']].isna().any().any():
            raise ValueError('Outcome keys do not cover the evaluation panel')
        if not np.isfinite(labels.loc[labels.label_valid, 'target'].to_numpy(float)).all():
            raise ValueError('Valid labels must be finite')
        labels = labels.reset_index()
    if settled_through is not None:
        if labels is None:
            raise ValueError('Settlement cutoff requires explicit outcome end dates')
        settled = (labels.label_end <= pd.Timestamp(settled_through)).groupby(labels.date).all()
        if (settled & (~settled).cummax()).any():
            raise ValueError('Settlement cutoff cannot remove interior valuation dates')
        mask = frame.date.isin(settled[settled].index)
        # Signal tables may include this deliberately excluded tail, but not
        # arbitrary unrelated keys. Check the full panel before slicing.
        full_index = pd.MultiIndex.from_frame(frame[KEYS])
        for name, table in signals.items():
            checked = _keys(table, name)
            if not pd.MultiIndex.from_frame(checked[KEYS]).isin(full_index).all():
                raise ValueError(f'{name}: signal keys fall outside the evaluation panel')
        frame = frame.loc[mask].reset_index(drop=True)
        labels = labels.loc[mask].reset_index(drop=True)
        signals = {name: table[pd.to_datetime(table.date).isin(frame.date.unique())]
                   for name, table in signals.items()}
        if frame.empty:
            raise ValueError('No settled evaluation dates')
    rows, summaries, diagnostics, counts = [], [], [], {}
    signal_rows, signal_summaries = [], []
    quarters = frame.date.dt.to_period('Q')
    for name, table in signals.items():
        values, columns = _align_signals(frame, table, name)
        counts[name] = len(columns)
        state, pieces, individual_pieces = None, [], []
        for quarter in sorted(quarters.unique()):
            mask = (quarters == quarter).to_numpy()
            account = average_long_only_portfolios(
                frame.loc[mask].reset_index(drop=True), values[:, mask], settings,
                initial_states=state, return_terminal_states=True,
                return_individual_accounts=include_signal_accounts)
            state = account.attrs['terminal_states']
            if include_signal_accounts:
                individual = account.attrs['individual_accounts'].reset_index()
                individual['signal'] = individual.account.map(dict(enumerate(columns)))
                individual_pieces.append(individual.drop(columns='account'))
            account.attrs = {}
            pieces.append(account)
        account = pd.concat(pieces).sort_index()
        account['gross_return'] = account.net_return+account.cost
        metrics = portfolio_metrics(account, settings)
        summaries.append(dict(method=name, signals=len(columns), **metrics))
        account['method'] = name
        rows.append(account.reset_index())
        if include_signal_accounts:
            individual = pd.concat(individual_pieces, ignore_index=True)
            individual['gross_return'] = individual.net_return+individual.cost
            for column, sleeve in individual.groupby('signal', sort=False):
                sleeve = sleeve.sort_values('date').set_index('date')
                signal_summaries.append(dict(method=name, signal=column,
                    **portfolio_metrics(sleeve, settings)))
            individual['method'] = name
            signal_rows.append(individual)
        if labels is not None and prediction_diagnostics:
            diagnostic_frame = frame[KEYS+['eligible']].merge(labels, on=KEYS, validate='one_to_one')
            diagnostic_frame['label_valid'] &= diagnostic_frame.eligible
            for column, scores in zip(columns, values):
                ic = daily_ic(diagnostic_frame, scores)
                diagnostics.append(dict(method=name, signal=column,
                    rank_ic=float(ic.mean()), dates=len(ic),
                    valid_labels=int(diagnostic_frame.label_valid.sum())))
    protocol = dict(execution=asdict(settings), start=str(frame.date.min().date()),
        end=str(frame.date.max().date()), settled_through=str(settled_through),
        trading_days=frame.date.nunique(), stock_union=frame.asset.nunique(), signals=counts,
        aggregation='equal-weight mean daily returns of independent signal accounts, then compound; sleeve rebalancing transfers not simulated',
        continuity='holdings and cash persist across chunks; initial cash is one per signal',
        sharpe='annualized excess over configured risk-free rate',
        max_drawdown='positive peak-to-trough loss fraction',
        cost='sum of daily paid cost/NAV; not a cumulative-wealth deduction',
        gross_return='net return plus paid daily cost on the same holdings path; not a zero-cost rerun',
        prediction='optional settled-label diagnostic; never changes execution eligibility')
    protocol['prediction_diagnostics'] = bool(prediction_diagnostics)
    if include_signal_accounts:
        protocol['signal_accounts'] = 'independent accounts with unchanged trading math and continuous quarter states'
    return SignalEvaluation(pd.concat(rows, ignore_index=True), pd.DataFrame(summaries),
                            pd.DataFrame(diagnostics), protocol,
                            pd.concat(signal_rows, ignore_index=True) if signal_rows else pd.DataFrame(),
                            pd.DataFrame(signal_summaries))
