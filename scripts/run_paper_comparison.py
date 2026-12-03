"""Quarterly paper comparison on the native B/M6_q score and account convention."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from possible_dir.v5_long.raw_features import characteristics, v2raw
from scripts.run_unified_study import configuration
from factor_repair.methods.rolling_payoff import choose
from factor_repair.methods.peer_and_tail import (
    TAUS,
    candidates,
    peer_geometry,
    peer_parts,
)
from possible_dir.v23_rank_quality.research_engine import Account, Ranking

PLAN = json.loads((ROOT / "configs/unified_benchmark.json").read_text())
NAV = ROOT / "possible_dir/补充实验/01_最大修复力度/results/daily_nav.csv"
NAMES = [
    "original",
    "single_gate",
    "multiscale_gate",
    "tail_cap",
    "tail_fold",
    "peer_shrinkage",
]
FIELDS = ["can_buy", "can_sell", "stale_mark", "mark_return", "benchmark_return"]


def select_quarterly_repairs(days, geometry, names, cfg, assets):
    account = Account(18 * len(names), assets, cfg)
    history = []
    for date, ids, a, fields in days:
        scores = np.concatenate([x.T for x in candidates(a, geometry)])
        v, _ = account.step(Ranking(scores, ids, assets, cfg.topk), fields)
        history.append(v[:, 0].reshape(18, len(names)))
    returns = np.array(history)
    thresholds = []
    for start in (1, 6):
        chunks = []
        for j, idx in enumerate([0, *range(start, start + 5)]):
            tab = pd.DataFrame(
                returns[:, idx], columns=names, index=[d[0] for d in days]
            )
            tab.index.name = "date"
            chunks.append(
                tab.reset_index()
                .melt(id_vars="date", var_name="signal", value_name="net_return")
                .assign(method="original" if j == 0 else str(j))
            )
        selected, _, _ = choose(pd.concat(chunks), names)
        thresholds.append(
            np.array(
                [
                    TAUS[int(selected[n])] if selected[n] != "original" else 1.0
                    for n in names
                ]
            )
        )
    wealth = np.log1p(returns[:, [0, *range(11, 18)]]).sum(axis=0)
    masks = np.zeros(len(names), dtype=int)
    for j in range(len(names)):
        if wealth[:, j].max() > wealth[0, j] + 1e-12:
            ties = np.flatnonzero(wealth[:, j] >= wealth[:, j].max() - 1e-12)
            masks[j] = min(ties, key=lambda code: (int(code).bit_count(), code))
    return thresholds[0], thresholds[1], masks


def gating_inputs(market, frame, assets):
    folder = ROOT / "revision_reproducibility/timing" / market
    choices = (
        pd.read_csv(folder / "choices.csv")
        .query("method == 'B_2Q'")
        .set_index("quarter")
        .candidate
    )
    shadows = pd.read_parquet(folder / "complete_shadows.parquet")
    shadows = (
        shadows[shadows.inception.astype(str).eq("2018")]
        .set_index("order_date")
        .sort_index()
    )
    dims = ["liq5", "liq20", "liq60", "vol5", "vol20", "vol60"]
    spread = pd.DataFrame(
        {dim: shadows[dim + "_high"] - shadows[dim + "_low"] for dim in dims}
    )
    crossed = shadows.index.to_period("Q") != pd.DatetimeIndex(
        shadows.settlement_date
    ).to_period("Q")
    spread.loc[crossed] = 0
    mean = spread.fillna(0).rolling(126).mean().shift(2)
    scale = mean.abs().expanding(250).quantile(0.9)
    weights = (mean / scale.where(scale > 0)).clip(-1, 1).fillna(0)
    weights = weights.groupby(weights.index.to_period("Q")).transform("first")
    norm = weights.abs().sum(axis=1)
    check = (
        pd.read_csv(
            ROOT / "revision_reproducibility/mechanisms" / market / "coefficients.csv",
            parse_dates=["date"],
        )
        .query("method == 'M6_dynamic_L1'")
        .set_index("date")
    )
    np.testing.assert_allclose(
        weights.div(norm.replace(0, 1), axis=0).loc[check.index], check[dims], atol=1e-9
    )
    weights = weights.div(norm.clip(lower=1), axis=0)
    dates, _ = v2raw.calendar(PLAN, market)
    eligible = (
        frame.pivot(index="date", columns="asset", values="eligible")
        .reindex(index=dates, columns=assets)
        .eq(True)
    )
    close, amount = v2raw.raw_close_amount(PLAN, market, assets, dates)
    chars = characteristics(close, amount)
    tilt = pd.DataFrame(0.0, index=dates, columns=assets)
    for dim in dims:
        ranked = v2raw.cross_rank(chars.pop(dim), eligible).astype("float32")
        tilt += ranked.mul(weights[dim].reindex(dates).fillna(0), axis=0)
    return choices, tilt.astype("float32")


def run(market, panel_root, output):
    cfg = configuration(PLAN, market)
    names = list(cfg.factors)
    directions = json.loads((ROOT / "results/factor_directions.json").read_text())[
        "directions"
    ]
    signs = np.array([directions[n] for n in names])
    nav = pd.read_csv(NAV, parse_dates=["valuation_open"])
    nav = nav.loc[nav.scope.eq("native_full") & nav.market.eq(market)].set_index(
        "valuation_open"
    )
    dates = nav.index[:-1]
    # The panel already has lagged features. Match Evaluator.env's second ranking
    # among today's eligible names, including its average-rank treatment of ties.
    cols = [
        "date",
        "asset",
        "eligible",
        "liquidity",
        "volatility",
        "label_end",
        "feature_date",
        *FIELDS,
        *names,
    ]
    files = sorted((panel_root / market).glob("panel-*.parquet"))
    if not files:
        raise FileNotFoundError(panel_root / market)
    frame = pd.concat(
        [pd.read_parquet(p, columns=cols) for p in files if int(p.stem[-4:]) >= 2019],
        ignore_index=True,
    )
    frame = frame.sort_values(["date", "asset"])
    assets = pd.Index(sorted(frame.asset.unique()))
    choices, multi = gating_inputs(market, frame, assets)
    gates = {}
    days, ends = {}, {}
    for date, g in frame.groupby("date", sort=False):
        if date > dates[-1]:
            break
        if not (g.feature_date < date).all() or g.label_end.nunique() != 1:
            raise ValueError(f"Invalid timestamps on {date}")
        if not pd.Index(g.asset).equals(assets):
            raise ValueError("Incomplete valuation rows")
        ids = np.flatnonzero(g.eligible)
        ranks = g.iloc[ids][names].rank().to_numpy()
        a = (
            (2 * (ranks - 1) / max(len(ids) - 1, 1) - 1) * signs
            if len(ids) > 1
            else np.zeros_like(ranks)
        )
        fields = {f: g[f].to_numpy() for f in FIELDS[:-1]}
        fields["benchmark_return"] = g.benchmark_return.iloc[0]
        if date in dates:
            choice = choices.loc[str(date.to_period("Q"))]
            single = np.zeros(len(ids))
            if choice != "original":
                feature, side, _ = choice.split("_")
                single = g[feature].to_numpy()[ids] * (1 if side == "high" else -1) > 0
            gates[date] = single, multi.loc[date].to_numpy(dtype=float)[ids]
        days[date] = date, ids, a, fields
        ends[date] = g.label_end.iloc[0]
    del frame
    if not np.array_equal([ends[d] for d in dates], nav.index[1:]):
        raise ValueError("Order/valuation calendar differs from gating archive")
    account = Account(6 * len(names), len(assets), cfg)
    records = []
    for q in dates.to_period("Q").unique():
        cutoff = q.start_time
        lower = cutoff - pd.DateOffset(months=6)
        historical = [d for d in days if lower <= d < cutoff]
        settled = [days[d] for d in historical if ends[d] < cutoff]
        ready = market != "star50" or q >= pd.Period("2021Q2")
        if ready:
            geometry = peer_geometry([days[d][2] for d in historical], names)
            cap, fold, masks = select_quarterly_repairs(
                settled, geometry, names, cfg, len(assets)
            )
        for date in dates[dates.to_period("Q") == q]:
            _, ids, a, fields = days[date]
            scores = [a] * 4
            if ready:
                parts = peer_parts(a, geometry)
                peer = a + sum(parts[k] * ((masks >> k) & 1) for k in range(3))
                scores = [a, np.minimum(a, cap), a - 2 * np.maximum(a - fold, 0), peer]
            single, multiscale = gates[date]
            scores[1:1] = [
                a * (1 + 0.5 * single[:, None]),
                a * (1 + 0.5 * multiscale[:, None]),
            ]
            ranking = Ranking(
                np.concatenate([s.T for s in scores]), ids, len(assets), cfg.topk
            )
            values, _ = account.step(ranking, fields)
            net = values[:, 0].reshape(len(NAMES), len(names)).mean(axis=1)
            records.append([market, date, *net])
        print(market, q, flush=True)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records, columns=["market", "order_date", *NAMES]).to_csv(
        output / f"{market}.csv", index=False
    )


def summarize(output):
    archive = pd.read_csv(NAV, parse_dates=["valuation_open"])
    local = pd.read_csv(ROOT / "results/daily.csv", parse_dates=["date"]).query(
        "policy == 'original'"
    )
    rows, audit, metrics = [], [], []
    for market in PLAN["markets"]:
        daily = pd.read_csv(output / f"{market}.csv", parse_dates=["order_date"])
        if (
            not daily.market.eq(market).all()
            or not np.isfinite(daily[NAMES]).all().all()
        ):
            raise ValueError(f"Invalid daily results for {market}")
        original = local.loc[local.market.eq(market)].set_index("date").net_return
        if not pd.DatetimeIndex(daily.order_date).equals(original.index):
            raise ValueError(f"{market}: original account calendar has changed")
        np.testing.assert_allclose(
            daily.original,
            original,
            atol=2e-11,
            rtol=0,
            err_msg=f"{market}: original daily net return has changed",
        )
        for scope in ("native_full", "paper46"):
            native = archive.loc[archive.scope.eq(scope) & archive.market.eq(market)]
            dates = pd.DatetimeIndex(native.valuation_open.iloc[:-1], name="order_date")
            all_returns = daily.set_index("order_date")[NAMES]
            returns = (
                all_returns
                if scope == "native_full"
                else all_returns.loc[dates[0] : dates[-1]]
            )
            if not returns.index.equals(dates):
                raise ValueError(f"{scope}/{market}: native trading calendar differs")
            wealth = (1 + returns).cumprod()
            # The opening balance of one is a possible peak for maximum drawdown.
            drawdown = 1 - wealth / wealth.cummax().clip(lower=1)
            monthly = (1 + returns).groupby(returns.index.to_period("M")).prod() - 1
            if scope == "native_full":
                monthly = monthly.drop(pd.Period("2026-05", freq="M"))
                if market == "star50":
                    monthly = monthly.drop(pd.Period("2020-07", freq="M"))
            delta = monthly.subtract(monthly.original, axis=0)
            for method in NAMES:
                vol = returns[method].std()
                metrics.append(
                    dict(
                        window=scope,
                        market=market,
                        method=method,
                        sessions=len(returns),
                        cumulative_net_pct=100 * (wealth[method].iloc[-1] - 1),
                        gain_over_original_pp=100
                        * (wealth[method].iloc[-1] - wealth.original.iloc[-1]),
                        annualized_net_pct=100
                        * (wealth[method].iloc[-1] ** (252 / len(returns)) - 1),
                        daily_sharpe=np.sqrt(252) * returns[method].mean() / vol
                        if vol
                        else np.nan,
                        max_drawdown_pct=100 * drawdown[method].max(),
                        paired_complete_months=len(delta),
                        monthly_gain_over_original_pp=100 * delta[method].mean(),
                        monthly_win_pct=100 * (delta[method] > 0).mean()
                        if method != "original"
                        else np.nan,
                    )
                )
            reference = native[["A", "B_0.5", "M6_q_0.5"]].iloc[1:].to_numpy()
            drift = abs(wealth[NAMES[:3]].to_numpy() - reference).max(axis=0)
            audit.append(
                dict(window=scope, market=market, **dict(zip(NAMES[:3], drift)))
            )
            rows.append(
                dict(
                    window=scope,
                    market=market,
                    **((wealth.iloc[-1] - 1) * 100).to_dict(),
                )
            )
    pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(audit).to_csv(output / "archive_nav_difference.csv", index=False)
    table = pd.DataFrame(rows)
    means = (
        table.groupby("window")[NAMES]
        .mean()
        .reset_index()
        .assign(market="equal_market_mean")
    )
    result = pd.concat([table, means], ignore_index=True)
    result.to_csv(output / "summary.csv", index=False)
    print(result.round(2).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=["all", *PLAN["markets"]], default="all")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/paper_comparison"
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Check and summarize the six saved daily ledgers",
    )
    args = parser.parse_args()
    if not args.summary_only:
        for market in PLAN["markets"] if args.market == "all" else [args.market]:
            run(market, ROOT / PLAN["data_root"] / "panels", args.output)
    if args.summary_only or args.market == "all":
        summarize(args.output)
