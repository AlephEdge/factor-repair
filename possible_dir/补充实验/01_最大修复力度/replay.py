"""Replay all 20 score coefficients from native inception with the original account engine."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "possible_dir/v23_rank_quality"))
import study_common as common
from research_engine import Account, Ranking, COLUMNS
from factor_repair.execution import execution_arrays, long_only_portfolio

SPEC = HERE / "protocol.json"
P = json.loads(SPEC.read_text())
MARKETS = P["markets"]
LEVELS = P["levels"]
POLICIES = [("A", 0.)] + [(method, level) for method in ("B", "M6_q") for level in LEVELS]
LABELS = ["A" if m == "A" else f"{m}_{c:.1f}" for m, c in POLICIES]
ARCHIVE = ROOT / "runs/supplemental_experiments/strength_grid"
FIELDS = ["can_buy", "can_sell", "mark_return", "stale_mark", "benchmark_return"]
CHECK = ["net_return", "turnover", "cost"]


def normalized_ranks(scores):
    ranks = rankdata(scores, axis=1, method="average")
    ranks -= ranks.mean(axis=1, keepdims=True)
    norm = np.sqrt(np.einsum("ij,ij->i", ranks, ranks))[:, None]
    return np.divide(ranks, norm, out=np.full_like(ranks, np.nan), where=norm > 0)


def audit_ranking(base, score, asset_ids, topk, rho, overlap):
    """Pandas ranks and sorted name sets for a separate check, including discrete factors."""
    for f in [0, 6, 21, 24, len(base)-1]:
        a, b = pd.Series(base[f], index=asset_ids), pd.Series(score[f], index=asset_ids)
        ra, rb = a.rank(), b.rank()
        expect = ra.corr(rb) if ra.nunique() > 1 and rb.nunique() > 1 else np.nan
        np.testing.assert_allclose(rho[f], expect, atol=2e-12, rtol=0, equal_nan=True)
        if np.isfinite(expect):
            left = a.sort_values(ascending=False, kind="stable").index[:topk]
            right = b.sort_values(ascending=False, kind="stable").index[:topk]
            assert abs(overlap[f] - len(left.intersection(right)) / len(left)) < 1e-12


def replay(market):
    started = time.monotonic()
    cache = common.OUT / "cache" / market
    prior = ROOT / "runs/m6_explained/quarter_models" / market
    dest = ARCHIVE / market
    dest.mkdir(exist_ok=True, parents=True)
    cache_meta = json.loads((cache / "manifest.json").read_text())
    prior_meta = json.loads((prior / "manifest.json").read_text())
    sources = [Path(__file__).resolve(), SPEC, common.HERE / "research_engine.py",
               common.HERE / "study_common.py", ROOT / "src/factor_repair/execution.py",
               ROOT / "configs/unified_benchmark.json", cache / "manifest.json", prior / "manifest.json"]
    for folder, meta, files in [(cache, cache_meta, ["ranks.npy", "tilts.npy", "frame.parquet"]),
                                (prior, prior_meta, ["factor_daily.parquet", "daily.parquet"])]:
        for name in files:
            assert common.sha(folder / name) == meta["outputs"][name], (market, name)
            sources.append(folder / name)
    hashes = {str(path.relative_to(ROOT)): common.sha(path) for path in sources}
    assert cache_meta["sources"]["native_inputs"] == common.v18.fingerprint(common.PLAN, market)
    output, audit_path = dest / "accounts.npz", dest / "audit.json"
    if audit_path.exists() and output.exists():
        old = json.loads(audit_path.read_text())
        if old["sources"] == hashes and old["sha256"] == common.sha(output):
            print(market, "verified cached result", flush=True)
            return
    frame = pd.read_parquet(cache / "frame.parquet")
    assert frame.date.is_monotonic_increasing and (frame.feature_date < frame.date).all()
    cfg = common.v18.study.configuration(common.PLAN, market)
    assert cfg.n_drop == int(np.ceil(.1 * cfg.topk)) and (cfg.buy_cost_bps, cfg.sell_cost_bps) == (5., 15.)
    data = execution_arrays(frame)
    dates = data["dates"]
    marks = frame.groupby("date").label_end.agg(["min", "max"]).loc[dates]
    assert marks["min"].equals(marks["max"])
    assert np.array_equal(dates[1:].to_numpy(), marks["max"].to_numpy()[:-1])
    assert dates[-1] == pd.Timestamp(P["full_order_end"]) and (dates < marks["max"]).all()
    ranks = np.load(cache / "ranks.npy", mmap_mode="r")
    tilts = np.load(cache / "tilts.npy", mmap_mode="r")
    factors = cache_meta["factor_names"]
    nf, nt, ns, na = len(factors), len(dates), len(POLICIES), len(data["assets"])
    assert ranks.shape == (nf, len(frame)) and tilts.shape == (2, len(frame)) and nf == 41
    bounds = np.r_[0, np.flatnonzero(np.diff(data["ti"])) + 1, len(frame)]
    assert len(bounds) == nt + 1
    accounts = [Account(nf, na, cfg) for _ in POLICIES]
    numeric = {k: np.empty((nt, ns, nf)) for k in ("net", "rho", "target_overlap", "held_overlap")}
    turnover = np.empty((nt, ns))
    fees = np.empty_like(turnover)
    checks = {0, nt//2, nt-1}
    cap_excess, max_tilt = 0, np.zeros(2)
    metrics = [COLUMNS.index(x) for x in CHECK]
    for t, date in enumerate(dates):
        lo, hi = bounds[t:t+2]
        ids = np.flatnonzero(data["eligible"][t])
        assert len(ids) >= 2, (market, date)
        loc = np.full(na, -1, dtype=int)
        loc[data["ai"][lo:hi]] = np.arange(hi-lo)
        index = loc[ids]
        assert (index >= 0).all()
        base = np.asarray(ranks[:, lo:hi])[:, index]
        g = tilts[:, lo:hi][:, index]
        assert np.isfinite(base).all() and np.isin(g[0], [0., 1.]).all()
        assert np.isfinite(g[1]).all() and np.abs(g[1]).max() <= 1.
        max_tilt = np.maximum(max_tilt, np.abs(g).max(axis=1))
        z_a = normalized_ranks(base)
        k = min(cfg.topk, len(ids))
        fields = {field: data[field][t] for field in FIELDS}
        for j, ((method, c), account) in enumerate(zip(POLICIES, accounts)):
            score = base if method == "A" else base * (1. + c * g[0 if method == "B" else 1])
            ranking = Ranking(score, ids, na, cfg.topk)
            values, planned = account.step(ranking, fields)
            numeric["net"][t, j] = values[:, metrics[0]]
            turnover[t, j], fees[t, j] = values[:, metrics[1:]].mean(axis=0)
            cap_excess = max(cap_excess, int(planned.max()) - cfg.n_drop)
            held = account.holdings > 1e-12
            if method == "A":
                a_top = ranking.rank < k
                a_valid = ranking.valid
                a_held = held
                z = z_a
            else:
                z = normalized_ranks(score)
            rho = np.einsum("ij,ij->i", z_a, z)
            ideal = np.take_along_axis(a_top, ranking.order[:, :k], axis=1).mean(axis=1)
            ideal[~(a_valid & ranking.valid)] = np.nan
            count = a_held.sum(axis=1) + held.sum(axis=1)
            shared = np.sum(a_held & held, axis=1)
            numeric["rho"][t, j] = rho
            numeric["target_overlap"][t, j] = ideal
            numeric["held_overlap"][t, j] = np.divide(2.*shared, count, out=np.full(nf, np.nan), where=count>0)
            if t in checks:
                audit_ranking(base, score, ids, k, rho, ideal)
        if t % 350 == 0:
            print(market, t, "/", nt, str(date.date()), f"{time.monotonic()-started:.0f}s", flush=True)
    assert cap_excess == 0 and np.isfinite(numeric["net"]).all() and (numeric["net"] > -1).all()
    native = {"A": 0, "B": LABELS.index("B_0.5"), "M6_q": LABELS.index("M6_q_0.5")}
    filters = [("method", "in", list(native))]
    legacy_factors = pd.read_parquet(prior/"factor_daily.parquet", filters=filters)
    legacy_daily = pd.read_parquet(prior/"daily.parquet", columns=["date","method",*CHECK], filters=filters)
    errors = {}
    for name, j in native.items():
        fref = legacy_factors.loc[legacy_factors.method.eq(name)].set_index("date").loc[dates, factors]
        dref = legacy_daily.loc[legacy_daily.method.eq(name)].set_index("date").loc[dates, CHECK]
        own = np.column_stack((numeric["net"][:,j].mean(axis=1), turnover[:,j], fees[:,j]))
        errors[name] = {"factor_daily": float(np.max(abs(numeric["net"][:,j] - fref.to_numpy()))),
                        "daily_net_turnover_cost": float(np.max(abs(own - dref.to_numpy())))}
        assert max(errors[name].values()) < 2e-11, (market, name, errors[name])
    endpoints = {}
    for method, row, factor, c in [("B", 0, 0, .1), ("M6_q", 1, nf-1, 1.)]:
        j = POLICIES.index((method, c))
        independent = long_only_portfolio(frame, ranks[factor] * (1. + c*tilts[row]), cfg)
        assert np.array_equal(independent.index.to_numpy(), dates.to_numpy())
        delta = float(abs(independent.net_return.to_numpy()-numeric["net"][:, j, factor]).max())
        assert delta < 2e-11, (market, method, delta)
        endpoints[LABELS[j]] = {"factor": factors[factor], "max_daily_error": delta}
    np.savez_compressed(output, dates=dates.to_numpy(), marks=marks["max"].to_numpy(), factors=factors,
                        policies=LABELS, turnover=turnover, cost=fees, **numeric)
    audit = {"market": market, "sources": hashes, "sha256": common.sha(output), "sessions": nt,
             "first_open": str(dates[0].date()), "last_order": str(dates[-1].date()),
             "last_mark": str(marks["max"].iloc[-1].date()), "topk": cfg.topk, "exit_cap": cfg.n_drop,
             "max_excess_exits": cap_excess, "original": errors, "independent_endpoint_checks": endpoints,
             "max_abs_tilts": max_tilt.tolist(), "checked_rank_dates": [str(dates[i].date()) for i in sorted(checks)]}
    audit_path.write_text(json.dumps(audit, indent=2) + "\n")
    print(market, "complete", f"{time.monotonic()-started:.0f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--markets", nargs="+", default=MARKETS, choices=MARKETS)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    jobs = sorted(args.markets, key=lambda m:(common.OUT/"cache"/m/"ranks.npy").stat().st_size, reverse=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(replay, jobs))
