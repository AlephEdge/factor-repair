#!/usr/bin/env python3
"""Render the sole main figure from the protected residual-GP replay."""
from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "factor_repair_mpl")
)
os.environ.setdefault(
    "XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "factor_repair_cache")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
INPUT = ROOT / "runs" / "residual_typed_gp" / "daily.csv"
OUTPUT = HERE / "main_result.png"
POLICIES = ("original", "residual_typed_gp")
LABELS = {"china": "中国：CSI300 + CSI500", "us": "美国：S&P 500 + Nasdaq-100"}


def country_daily(frame: pd.DataFrame, country: str) -> pd.DataFrame:
    selected = frame[
        (frame.country == country) & frame.policy.isin(POLICIES)
    ].copy()
    counts = selected.groupby(["date", "policy"]).market.nunique()
    if counts.empty or not counts.eq(2).all():
        raise ValueError(f"{country} does not have two market sleeves every day")
    result = selected.groupby(["date", "policy"], as_index=False).net_return.mean()
    result = result.pivot(index="date", columns="policy", values="net_return")
    if result.isna().any().any():
        raise ValueError(f"{country} daily policy returns are incomplete")
    return result.sort_index()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(
            f"Formal residual-GP output is missing: {args.input}. Run "
            "scripts/analysis/evaluate_residual_typed_gp.py first."
        )
    frame = pd.read_csv(args.input)
    required = {"country", "market", "date", "policy", "net_return"}
    if missing := required.difference(frame.columns):
        raise ValueError(f"daily.csv is missing {sorted(missing)}")
    if set(frame.country) != set(LABELS):
        raise ValueError("Expected exactly China and US results")

    plt.rcParams.update({
        "font.family": "Noto Sans CJK SC",
        "axes.unicode_minus": False,
        "font.size": 10,
    })
    fig, axes = plt.subplots(
        2, 1, figsize=(15, 9), constrained_layout=True,
    )
    colors = {"china": "#1769AA", "us": "#D97904"}

    for ax, country in zip(axes, ("china", "us")):
        daily = country_daily(frame, country)
        dates = pd.to_datetime(daily.index)
        baseline_wealth = np.cumprod(1 + daily.original.to_numpy(float))
        repaired_wealth = np.cumprod(
            1 + daily.residual_typed_gp.to_numpy(float)
        )
        difference_pp = 100 * (repaired_wealth - baseline_wealth)
        final = float(difference_pp[-1])

        ax.axhline(0, color="#333333", linewidth=1.0)
        ax.plot(
            dates, difference_pp, color=colors[country], linewidth=2.1,
            label="受约束 GP 修复 − 原始因子",
        )
        ax.fill_between(
            dates, 0, difference_pp,
            where=difference_pp >= 0,
            color="#3BA272", alpha=0.12,
        )
        ax.fill_between(
            dates, 0, difference_pp,
            where=difference_pp < 0,
            color="#D9534F", alpha=0.10,
        )
        quarter_starts = pd.Series(dates).dt.to_period("Q").drop_duplicates()
        for period in quarter_starts.iloc[1:]:
            ax.axvline(
                period.start_time, color="#D8D8D8", linewidth=0.55,
                alpha=0.8, zorder=0,
            )
        ax.scatter(
            dates[-1], final, color=colors[country], s=34, zorder=3,
        )
        ax.annotate(
            f"期末 {final:+.2f} 个百分点",
            xy=(dates[-1], final), xytext=(-10, 12),
            textcoords="offset points", ha="right", va="bottom",
            color=colors[country], fontweight="bold",
        )
        ax.set_title(LABELS[country], loc="left", fontsize=13)
        ax.set_ylabel("累计净收益差（百分点）")
        ax.grid(axis="y", color="#E2E2E2", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.legend(loc="upper left", frameon=False)

    axes[-1].set_xlabel("交易日期；淡色竖线为季度边界")
    fig.suptitle(
        "受约束 GP 修复相对原始因子的连续账户增量",
        fontsize=16, x=0.08, ha="left",
    )
    fig.text(
        0.08, 0.005,
        "两个指数股票池先按日等权；因子账户跨季度连续持仓；已计交易成本。",
        fontsize=9.5, color="#555555",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
