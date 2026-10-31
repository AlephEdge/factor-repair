"""Common research data: observations, settled outcomes and execution records.

The provider does not fit models, orient factors or select experiments. Stored
Alpha158 observations have already been lagged and ranked by the panel builder.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ['date', 'asset']
OUTCOMES = ['target', 'label_end', 'label_valid']
EXECUTION = ['eligible', 'can_buy', 'can_sell', 'mark_return',
             'benchmark_return', 'stale_mark']
FUTURE = set(OUTCOMES + ['mark_return', 'benchmark_return', 'stale_mark'])


def file_record(path, root):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            digest.update(block)
    return {'path': path.relative_to(root).as_posix(), 'sha256': digest.hexdigest()}


@dataclass
class ResearchData:
    market: str
    observations: pd.DataFrame
    outcomes: pd.DataFrame
    execution: pd.DataFrame
    factors: dict[str, str]
    features: dict[str, str]
    provenance: dict

    def supervised(self, cutoff, start=None):
        """Historical labels settled strictly before the given decision time.

        This view is for fitting only. Prediction stock eligibility must never
        be inferred from label_valid, which depends on a future opening print.
        """
        cutoff = pd.Timestamp(cutoff)
        table = self.observations.merge(self.outcomes, on=KEYS, validate='one_to_one')
        mask = (table.date < cutoff) & (table.label_end < cutoff)
        mask &= table.eligible & table.label_valid
        if start is not None:
            mask &= table.date >= pd.Timestamp(start)
        return table.loc[mask].reset_index(drop=True)

    def original_signals(self, factors=None, directions=None):
        """Return keyed native factor values; orientation is always explicit."""
        factors = list(self.factors) if factors is None else list(factors)
        if not factors or not set(factors) <= set(self.factors):
            raise ValueError('Select at least one available factor')
        if directions is not None and any(directions.get(f) not in (-1, 1) for f in factors):
            raise ValueError('Supply an explicit +1/-1 direction for each selected factor')
        table = self.observations[KEYS + factors].copy()
        if directions is not None:
            table[factors] = table[factors].mul(pd.Series(directions).reindex(factors))
        return table


class DataProvider:
    def __init__(self, root=None, plan='configs/unified_benchmark.json',
                 definitions='configs/factor_repair_us.json'):
        self.root = (Path(root) if root else Path(__file__).resolve().parents[2]).resolve()
        self.plan_path = self.root/plan
        self.definitions_path = self.root/definitions
        self.plan = json.loads(self.plan_path.read_text())
        definitions = json.loads(self.definitions_path.read_text())['config']
        self.factors = dict(definitions['factors'])
        self.features = dict(definitions['features'])
        self.data_root = self.root/self.plan['data_root']

    def load(self, market, *, start=None, end=None, factors=None, features=None):
        """Select columns and dates without removing any stock valuation rows.

        All factors and stored auxiliary observations are available by default.
        No direction calibration, internal repair, split or label-based stock
        filtering is performed here.
        """
        if market not in self.plan['markets']:
            raise ValueError(f'Unknown market: {market}')
        factors = list(self.factors) if factors is None else list(factors)
        features = list(self.features) if features is None else list(features)
        if len(set(factors+features)) != len(factors+features):
            raise ValueError('Requested observation columns must be unique')
        if not set(factors) <= set(self.factors) or not set(features) <= set(self.features):
            raise ValueError('Unknown factor or auxiliary observation')
        if set(factors+features) & FUTURE:
            raise ValueError('Future outcomes cannot be prediction observations')
        columns = list(dict.fromkeys(KEYS+['feature_date']+factors+features+OUTCOMES+EXECUTION))
        paths = sorted((self.data_root/'panels'/market).glob('panel-*.parquet'))
        if start is not None:
            paths = [p for p in paths if int(p.stem.split('-')[-1]) >= pd.Timestamp(start).year]
        if end is not None:
            paths = [p for p in paths if int(p.stem.split('-')[-1]) <= pd.Timestamp(end).year]
        if not paths:
            raise FileNotFoundError(f'No prepared panel for {market} in the requested period')
        frame = pd.concat([pd.read_parquet(p, columns=columns) for p in paths], ignore_index=True)
        for name in ['date', 'feature_date', 'label_end']:
            frame[name] = pd.to_datetime(frame[name], errors='raise')
        if start is not None:
            frame = frame[frame.date >= pd.Timestamp(start)]
        if end is not None:
            frame = frame[frame.date <= pd.Timestamp(end)]
        frame = frame.sort_values(KEYS).reset_index(drop=True)
        if frame.empty or frame[KEYS+['feature_date', 'label_end']].isna().any().any():
            raise ValueError('Requested panel is empty or has missing keys/timestamps')
        if frame.duplicated(KEYS).any():
            raise ValueError('Duplicate date/asset observations')
        if not ((frame.feature_date < frame.date) & (frame.date < frame.label_end)).all():
            raise ValueError('Panel violates its declared observation/outcome timing')
        for column in ['eligible', 'label_valid', 'can_buy', 'can_sell', 'stale_mark']:
            if not frame[column].isin([0, 1, True, False]).all():
                raise ValueError(f'Invalid indicator: {column}')
            frame[column] = frame[column].astype(bool)
        numeric = factors+features+['target', 'mark_return', 'benchmark_return']
        if not np.isfinite(frame[numeric].to_numpy(float)).all():
            raise ValueError('Nonfinite stored observations or outcomes')
        provenance = dict(market=market, files=[file_record(p, self.root) for p in paths],
            definitions=file_record(self.definitions_path, self.root),
            plan=file_record(self.plan_path, self.root),
            actual_start=str(frame.date.min().date()), actual_end=str(frame.date.max().date()),
            rows=len(frame), factors=factors, features=features,
            factor_representation='lagged eligible cross-sectional ranks from stored panels',
            orientation='native; no direction applied',
            target='next opening / execution opening - 1; one trading day',
            sources='data/README.md and source records under the common data directory')
        return ResearchData(market,
            frame[KEYS+['feature_date', 'eligible']+factors+features].copy(),
            frame[KEYS+OUTCOMES].copy(), frame[KEYS+EXECUTION].copy(),
            {f: self.factors[f] for f in factors},
            {f: self.features[f] for f in features}, provenance)

    def source_table(self, relative_path, *, columns=None):
        """Read an additional common source table with its file provenance.

        This supplies raw source records, not implicitly lagged model inputs.
        Its publication/availability timing must be handled before prediction.
        """
        source_root = (self.root/'data').resolve()
        path = (source_root/relative_path).resolve()
        if not path.is_relative_to(source_root):
            raise ValueError('Source tables must belong to the common data directory')
        if path.suffix == '.parquet':
            table = pd.read_parquet(path, columns=columns)
        elif path.suffix == '.csv':
            table = pd.read_csv(path, usecols=columns)
        else:
            raise ValueError('Source table must be parquet or CSV')
        return table, file_record(path, self.root)
