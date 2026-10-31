#!/usr/bin/env python3
"""Summarise the original and simple-B accounts without rerunning portfolios."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "runs/unified_six_markets"
DEFAULT_OUTPUT = ROOT / "results"
POLICIES = ("original", "market_state")
NAMES = {"sp500": "S&P500", "nasdaq100": "Nasdaq100", "csi300": "沪深300",
         "star50": "科创50", "sse50": "上证50", "csi1000": "中证1000"}
LABELS = {"original": "原始因子 A", "market_state": "简单修复 B"}


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                       "| " + " | ".join(["---"] * len(headers)) + " |",
                       *["| " + " | ".join(map(str, row)) + " |" for row in rows]])


def maintained_accounts(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep A/B only, checking that every reported market contains both."""
    selected = frame.loc[frame.policy.isin(POLICIES)].copy()
    for market in frame.market.unique():
        part = selected.loc[selected.market == market]
        if set(part.policy) != set(POLICIES):
            raise ValueError(f"{market}: original and market_state accounts are both required")
    if selected.empty:
        raise ValueError("No original/market_state accounts")
    return selected


def summarize(source: Path, output: Path) -> list[str]:
    """Build current tables directly from the completed, unchanged A/B returns."""
    source, output = source.resolve(), output.resolve()
    manifest = json.loads((source / "manifest.json").read_text())
    if manifest["missing_markets"]:
        raise ValueError("Finish all requested markets before reporting the full study")
    output.mkdir(parents=True, exist_ok=True)
    performance = maintained_accounts(pd.read_csv(source / "performance.csv"))
    quarterly = maintained_accounts(pd.read_csv(source / "quarterly.csv"))
    factors = maintained_accounts(pd.read_csv(source / "factor_quarterly.csv"))
    rows = []
    for market in NAMES:
        p = performance.loc[performance.market == market].set_index("policy")
        original = p.loc["original"]
        for policy in POLICIES:
            part = p.loc[policy]
            rows.append([NAMES[market], LABELS[policy], f"{part.net_total_return * 100:.2f}%",
                         f"{part.annual_return * 100:.2f}%",
                         f"{(part.annual_return - original.annual_return) * 100:+.2f}pp",
                         f"{part.sharpe:.2f}", f"{part.information_ratio:.2f}",
                         f"{part.max_drawdown * 100:.2f}%"])
    text = ["# 六个股票池的简单 B 修复", "",
            "2020年1月至2026年5月；科创50从2020年7月23日起。每个市场的41个五日基础因子分别建账户，再每日等权。A与B使用相同的股票池、持仓比例和费用。", "",
            "B = A × (1 + 0.5C₀)。C₀从高流动性、低流动性、高波动、低波动四个条件中选一个；各条件是股票层面的0/1指示量。满足条件的股票信号乘1.5，其余保持A。", "",
            "每个市场每季度看最近两个已完成季度，选择平均净收益改善最高且为正的条件；没有正证据则使用A。该市场的41个因子共用本季度条件。公式每季度从A重新构造，持仓和现金连续延续。", "",
            table(["股票池", "方法", "累计净收益", "年化净收益", "年化提升", "Sharpe", "IR", "最大回撤"], rows), "",
            "季度比较只计算完整季度；2026Q2及科创50的2020Q3单独标记，不混入胜率。"]

    comparisons, bootstrap = [], []
    rng = np.random.default_rng(20261008)
    for market in NAMES:
        q = quarterly.loc[(quarterly.market == market) & ~quarterly.partial_quarter &
                          quarterly.policy.eq("market_state")]
        g = q.gain.to_numpy()
        sampled = rng.choice(g, size=(10000, len(g)), replace=True).mean(axis=1)
        low, high = np.quantile(sampled, [.025, .975])
        bootstrap.append({"market": market, "policy": "market_state", "quarters": len(g),
                          "wins": int((g > 0).sum()), "mean_quarter_gain": float(g.mean()),
                          "ci_low": float(low), "ci_high": float(high),
                          "method": "paired quarter bootstrap, exploratory, no multiple-testing correction"})
        comparisons.append([NAMES[market], f"{(g > 0).sum()}/{len(g)}",
                            f"{g.mean() * 100:+.2f}pp", f"[{low * 100:+.2f}, {high * 100:+.2f}]pp"])
    text += ["", table(["股票池", "B赢A的季度", "平均季度收益差", "95%季度bootstrap区间"], comparisons), "",
             "区间按季度抽样，未校正多重比较；不把同一市场的每个因子当成独立样本。"]

    detail, factor_summary, factor_performance = [], [], []
    for market in NAMES:
        f = factors.loc[factors.market == market]
        total = f.groupby(["factor", "policy"])["return"].agg(lambda x: np.prod(1 + x) - 1).unstack("policy")
        total = total.loc[:, list(POLICIES)]
        total["market"] = market
        factor_performance.append(total.reset_index())
        wins = int((total.market_state > total.original).sum())
        detail.append([NAMES[market], len(total), f"{wins}/{len(total)}"])
        factor_summary.append({"market": market, "factors": len(total), "simple_above_original": wins})
    text += ["", table(["股票池", "因子数", "B累计净收益超过A"], detail), "",
             "逐因子比较使用同一段连续账户的累计净收益。修复不保证获利，也不保证胜过原因子或条件信号本身。", "",
             "数据来源与缺口：美国Yahoo及公开Tiingo/FINSABER、Dolt退市股票补充，中国Qlib社区快照；历史成员另有固定来源。仍缺少部分退市历史、结算及完整中国ST/停牌信息。过往开发已查看这些市场，因此本结果是开发期回放。", ""]
    quality_rows = []
    for market in NAMES:
        protocol = json.loads((source / market / "protocol.json").read_text())
        quality = protocol["quality"]
        covered = [x["member_feature_coverage"] for x in quality["annual_coverage"] if x["year"] >= 2020]
        quality_rows.append([NAMES[market], quality["missing_history_count"],
                             f"{min(covered) * 100:.2f}%–{max(covered) * 100:.2f}%",
                             "通过" if protocol["continuous_replay_verified"] else "未通过"])
    text += [table(["股票池", "整只历史缺失数（含预热期）", "年度成员特征覆盖率", "连续回放核对"], quality_rows)]
    pd.DataFrame(bootstrap).to_csv(output / "quarter_robustness.csv", index=False)
    pd.DataFrame(factor_summary).to_csv(output / "factor_summary.csv", index=False)
    pd.concat(factor_performance, ignore_index=True).to_csv(output / "factor_performance.csv", index=False)
    return ["quarter_robustness.csv", "factor_summary.csv", "factor_performance.csv"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    summarize(args.source, args.output)
    print(f"Summarised original/market_state accounts in {args.output}")


if __name__ == "__main__":
    main()
