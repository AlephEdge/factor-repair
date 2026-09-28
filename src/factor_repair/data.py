from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config


@dataclass
class Panel:
    frame: pd.DataFrame
    splits: dict[str, pd.DataFrame]
    manifest: dict
    provenance: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path, cfg: Config) -> "Panel":
        frame = pd.read_csv(path, dtype={"asset": str})
        return cls.from_frame(frame, cfg, {"file": str(Path(path).resolve())})

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, cfg: Config, provenance: dict | None = None, periods: dict | None = None) -> "Panel":
        derived = {'market_breadth', *[f'recent_ic_{f}' for f in cfg.factors]} if cfg.dynamic_conditions else set()
        required = ["date", "asset", "target", *cfg.factors,
                    *sorted(set(cfg.internal_variant_sources.values())),
                    *[f for f in cfg.features if f not in derived]]
        missing = set(required) - set(frame.columns)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        timing = [c for c in ["feature_date", "label_end"] if c in frame]
        from .research_data import EXECUTION_COLUMNS
        execution_columns = EXECUTION_COLUMNS if cfg.execution == "long_only" else []
        if not set(execution_columns) <= set(frame):
            raise ValueError("Long-only evaluation requires explicit execution columns")
        frame = frame[required + timing + execution_columns].copy()
        frame["date"] = pd.to_datetime(frame["date"], errors="raise")
        for column in timing:
            frame[column] = pd.to_datetime(frame[column], errors="raise")
            if frame[column].isna().any():
                raise ValueError(f"Missing timing metadata: {column}")
        if "feature_date" in frame and not (frame.feature_date < frame.date).all():
            raise ValueError("Features must be available before the execution date")
        if "label_end" in frame and not (frame.label_end > frame.date).all():
            raise ValueError("Targets must end after the execution date")
        if frame[["date", "asset"]].isna().any().any() or frame.duplicated(["date", "asset"]).any():
            raise ValueError("Missing or duplicate date/asset keys")
        numeric = frame[[c for c in required if c not in {'date', 'asset'}]].to_numpy(dtype=float)
        if not np.isfinite(numeric).all():
            raise ValueError("Numeric inputs and targets must be finite; clean missing values upstream")
        if (frame.target < -1).any():
            raise ValueError("Simple asset returns cannot be less than -100%")
        if frame.groupby("date").size().min() < 5:
            raise ValueError("At least five assets per date required")
        if cfg.execution == "long_only":
            for column in ["eligible", "label_valid", "can_buy", "can_sell", "stale_mark"]:
                if not frame[column].isin([True, False, 0, 1]).all():
                    raise ValueError(f"Invalid execution mask: {column}")
                frame[column] = frame[column].astype(bool)
            if not np.isfinite(frame[["mark_return", "benchmark_return"]].to_numpy(float)).all() or (frame.mark_return < -1).any():
                raise ValueError("Invalid execution returns")
            if frame.groupby('date').asset.nunique().ne(frame.asset.nunique()).any():
                raise ValueError("Supply valuation rows for the full historical union, including inactive holdings")
        universe = set(frame.asset)
        if cfg.execution != "long_only" and not all(set(g.asset) == universe for _, g in frame.groupby("date")):
            raise ValueError("This backtest requires a fixed asset universe; dynamic universes need explicit execution handling")
        frame = frame.sort_values(["date", "asset"]).reset_index(drop=True)
        # Rebuild every internal edit from the immutable base factor on the
        # complete causal panel. A previous repair expression is never input.
        grouped = frame.groupby("asset", sort=False)
        internal_columns = {}
        for operator in cfg.internal_repair_operators:
            for factor in cfg.factors:
                if operator.startswith("window"):
                    alias = f"IR_{operator.upper()}_{factor}"
                    source = cfg.internal_variant_sources.get(alias)
                    if source is not None:
                        internal_columns[alias] = frame[source].to_numpy(float)
                    continue
                name = f"IR_{operator.upper()}_{factor}"
                if operator == "lag1":
                    values = grouped[factor].shift(1)
                    internal_columns[name] = values.fillna(frame[factor]).to_numpy(float)
                elif operator == "mean3":
                    values = grouped[factor].transform(
                        lambda part: part.rolling(3, min_periods=1).mean())
                    internal_columns[name] = values.to_numpy(float)
        if internal_columns:
            frame = pd.concat(
                [frame, pd.DataFrame(internal_columns, index=frame.index)], axis=1)
        if cfg.dynamic_conditions:
            from .states import add_condition_states
            frame = add_condition_states(frame, cfg)
        dates = frame.date.unique()
        edges = [0, *[int(len(dates) * x) for x in np.cumsum(cfg.fractions)[:-1]], len(dates)]
        splits, manifest = {}, {}
        if periods is not None:
            allowed_orders = (["train", "explore", "test"],
                              ["train", "explore", "confirm", "test"],
                              ["history", "train", "explore", "test"],
                              ["calibration", "history", "train", "explore", "test"],
                              ["calibration", "history", "train", "explore", "confirm", "test"])
            if list(periods) not in allowed_orders:
                raise ValueError("Invalid explicit research-period order")
            previous_end = None
            for name, (start, end) in periods.items():
                start, end = pd.Timestamp(start), pd.Timestamp(end)
                if start > end or (previous_end is not None and start <= previous_end):
                    raise ValueError("Overlapping or reversed periods")
                part = frame[frame.date.between(start, end)].copy()
                if 'label_end' not in part:
                    raise ValueError("Explicit research periods require label_end")
                # Every scored outcome must finish inside its own declared period.
                part = part[part.label_end <= end].reset_index(drop=True)
                if part.date.nunique() < 10:
                    raise ValueError(f"Insufficient dates in {name}")
                splits[name] = part
                manifest[name] = {"start": str(part.date.min()), "end": str(part.date.max()),
                                  "declared_start": str(start), "declared_end": str(end),
                                  "dates": int(part.date.nunique()), "rows": len(part)}
                previous_end = end
            return cls(frame, splits, manifest, provenance or {})
        for i, name in enumerate(["train", "explore", "confirm", "test"]):
            # Remove boundary labels whose forward horizon can enter the next partition.
            stop = edges[i + 1] - (cfg.horizon if i < 3 else 0)
            selected = dates[edges[i]:stop]
            if len(selected) < 10:
                raise ValueError("Each partition needs at least ten dates after horizon purging")
            part = frame[frame.date.isin(selected)].reset_index(drop=True)
            if i < 3 and "label_end" in part and not (part.label_end < dates[edges[i + 1]]).all():
                raise ValueError("Target horizons cross the next partition; increase purging or correct labels")
            splits[name] = part
            manifest[name] = {"start": str(selected[0]), "end": str(selected[-1]), "dates": len(selected), "rows": len(part)}
        return cls(frame, splits, manifest, provenance or {})


def environment(frame: pd.DataFrame, cfg: Config) -> dict[str, np.ndarray]:
    names = [*cfg.factors, *cfg.features, *sorted(cfg.internal_terminal_names)]
    return {name: frame[name].to_numpy(dtype=float) for name in names}


def make_demo(path: str | Path, seed: int = 7, dates: int = 240, assets: int = 40) -> None:
    """Synthetic conditional effects only; not financial evidence."""
    rng = np.random.default_rng(seed)
    rows = []
    for date in pd.bdate_range("2020-01-01", periods=dates):
        regime = float(rng.choice([-1, 1]))
        momentum, reversal, liquidity = rng.normal(size=(3, assets))
        target = (0.006 * momentum * regime + 0.005 * reversal * (liquidity > 0)
                  + rng.normal(0, 0.018, assets))
        for j in range(assets):
            rows.append((date, f"S{j:03d}", target[j], momentum[j], reversal[j], regime, liquidity[j]))
    pd.DataFrame(rows, columns=["date", "asset", "target", "momentum", "reversal", "regime", "liquidity"]).to_csv(path, index=False)
