"""Aggregate the strength replays and produce the experiment's tables and figures."""
import json

import numpy as np
import pandas as pd

from replay import ARCHIVE, HERE, LABELS, LEVELS, MARKETS, P, POLICIES, ROOT, common
from factor_repair.execution import long_only_portfolio

RESULTS = HERE / "results"
SCOPES = ("paper46", "native_full")
TOL = 1e-10
MARKET_NAMES = dict(zip(MARKETS, ["标普 500", "纳斯达克 100", "沪深 300", "科创 50", "上证 50", "中证 1000"]))
NATIVE = [0 if method == "A" else POLICIES.index((method, .5)) for method, _ in POLICIES]
N_S = len(POLICIES)
NAV_FILE = "daily_nav.csv"
SUMMARY_FILE = "strength_summary.csv"
FACTOR_FILE = "factor_results.csv"
MONTH_FILE = "monthly_net_returns_pct.csv"


def mean_with_count(values):
    n = np.isfinite(values).sum(axis=0)
    sums = np.nansum(values, axis=0)
    return np.divide(sums, n, out=np.full_like(sums, np.nan), where=n>0), n


def summarize_market(market):
    folder = ARCHIVE / market
    audit = json.loads((folder / "audit.json").read_text())
    assert audit["sha256"] == common.sha(folder/"accounts.npz")
    with np.load(folder/"accounts.npz") as archive:
        data = {key:archive[key] for key in archive.files}
    dates = pd.DatetimeIndex(data["dates"]).as_unit("ns")
    marks = pd.DatetimeIndex(data["marks"]).as_unit("ns")
    factors = data["factors"].tolist()
    assert data["policies"].tolist() == LABELS and data["net"].shape == (len(dates), N_S, 41)
    navs, months, factor_frames, rows = {}, {}, [], []
    for scope in SCOPES:
        keep = ((dates >= P["primary_order_start"]) & (dates <= P["primary_order_end"])
                if scope == "paper46" else np.ones(len(dates), dtype=bool))
        orders = dates[keep]
        factor_net = data["net"][keep]
        daily = factor_net.mean(axis=2)
        nav = np.vstack((np.ones(N_S), np.cumprod(1. + daily, axis=0)))
        navs[scope] = pd.DataFrame(nav, index=orders[:1].append(marks[keep]), columns=LABELS)
        month = pd.DataFrame(1. + daily, columns=LABELS).groupby(orders.to_period("M")).prod() - 1.
        month = month.loc[:pd.Period("2026-04", "M")]
        if scope == "native_full" and market == "star50":
            month = month.iloc[1:]  # STAR 50 launched in the middle of July 2020.
        assert len(month) == (46 if scope == "paper46" else 69 if market == "star50" else 76)
        months[scope] = month
        compound = 100. * np.expm1(np.log1p(factor_net).sum(axis=0))
        ref_idx = np.asarray(NATIVE)
        idx = pd.MultiIndex.from_product([LABELS, factors], names=["policy", "factor"])
        fac = pd.DataFrame(index=idx)
        fac["net_return_pct"] = compound.ravel()
        fac["gain_vs_A_pp"] = (compound-compound[0]).ravel()
        fac["gain_vs_0_5_pp"] = (compound-compound[ref_idx]).ravel()
        for key, column, scale in [("rho", "mean_spearman", 1.), ("target_overlap", "target_overlap_pct", 100.),
                                   ("held_overlap", "held_overlap_pct", 100.)]:
            mean, n = mean_with_count(data[key][keep])
            assert np.nanmax(mean) < 1.+1e-12 and np.nanmin(mean) >= (-1. if key=="rho" else 0.)-1e-12
            fac[column] = mean.ravel()*scale
            fac[key+"_days"] = n.ravel()
        fac = fac.reset_index().assign(scope=scope, market=market)
        factor_frames.append(fac)
        identity = fac.groupby("policy", sort=False)[["mean_spearman","target_overlap_pct","held_overlap_pct"]].mean()
        np.testing.assert_allclose(identity.loc["A"], [1.,100.,100.], atol=1e-9, rtol=0)
        result = 100.*(nav[-1]-1.)
        elapsed_days = (navs[scope].index[-1]-orders[0]).days
        annual = 100.*np.expm1(np.log(nav[-1])*365.2425/elapsed_days)
        dd = 100.*(nav/np.maximum.accumulate(nav,axis=0)-1.).min(axis=0)
        cost = 10000.*data["cost"][keep].mean(axis=0)
        turnover = 100.*data["turnover"][keep].mean(axis=0)
        month_array = month.to_numpy()
        for j, (method, strength) in enumerate(POLICIES):
            a_delta = month_array[:,j] - month_array[:,0]
            native_delta = month_array[:,j] - month_array[:,NATIVE[j]]
            rows.append(dict(scope=scope, market=market, method=method, strength=strength, policy=LABELS[j],
                             first_open=orders[0], last_order=orders[-1], last_mark=navs[scope].index[-1],
                             net_return_pct=result[j], cagr_pct=annual[j], gain_vs_A_pp=result[j]-result[0],
                             gain_vs_B_0_5_pp=result[j]-result[POLICIES.index(("B",.5))],
                             gain_vs_M6_0_5_pp=result[j]-result[POLICIES.index(("M6_q",.5))],
                             gain_vs_0_5_pp=result[j]-result[NATIVE[j]], max_drawdown_pct=dd[j],
                             **identity.loc[LABELS[j]].to_dict(), avg_daily_turnover_pct=turnover[j],
                             avg_daily_cost_bp=cost[j], market_months=len(month),
                             wins_vs_A=int((a_delta>TOL).sum()), ties_vs_A=int((abs(a_delta)<=TOL).sum()),
                             wins_vs_0_5=int((native_delta>TOL).sum()), ties_vs_0_5=int((abs(native_delta)<=TOL).sum()),
                             factor_market_count=len(factors), factor_market_wins_vs_A=int((compound[j]-compound[0]>100*TOL).sum())))
    return navs, months, pd.DataFrame(rows), pd.concat(factor_frames, ignore_index=True), audit, factors


def equal_market(main_nav, summaries):
    calendar = pd.DatetimeIndex(sorted(set().union(*(df.index for df in main_nav.values()))))
    assert all(df.index[0] == calendar[0] for df in main_nav.values())
    aligned = [df.reindex(calendar).ffill() for df in main_nav.values()]
    assert all(np.isfinite(df.to_numpy()).all() for df in aligned)
    nav = sum(aligned) / len(aligned)
    dd = (100.*(nav/nav.cummax()-1.)).min()
    group = summaries.loc[summaries.scope.eq("paper46")].groupby("policy", sort=False)
    counts = ["market_months","wins_vs_A","ties_vs_A","wins_vs_0_5","ties_vs_0_5",
              "factor_market_count","factor_market_wins_vs_A"]
    avg = group.mean(numeric_only=True)
    assert group.strength.nunique().eq(1).all()
    avg["strength"] = group.strength.first()
    avg[counts] = group[counts].sum()
    avg["max_drawdown_pct"] = dd
    avg["cagr_pct"] = 100.*np.expm1(np.log(nav.iloc[-1])*365.2425/(calendar[-1]-calendar[0]).days)
    avg["method"] = [POLICIES[LABELS.index(label)][0] for label in avg.index]
    avg["scope"], avg["market"] = "paper46", "equal_universe"
    avg["first_open"], avg["last_mark"] = calendar[0], calendar[-1]
    avg["last_order"] = pd.Timestamp(P["primary_order_end"])
    assert avg.market_months.eq(276).all()
    np.testing.assert_allclose(avg.net_return_pct.loc[LABELS], 100.*(nav.iloc[-1]-1.), rtol=0, atol=1e-10)
    return nav, avg.reset_index()


def independent_grid_check():
    """Independently execute all 20 levels on a discrete factor with frequent ties."""
    market, factor = "nasdaq100", "IMIN5"
    cache = common.OUT/"cache"/market
    frame = pd.read_parquet(cache/"frame.parquet")
    cfg = common.v18.study.configuration(common.PLAN, market)
    with np.load(ARCHIVE/market/"accounts.npz") as d:
        f = list(d["factors"]).index(factor)
        reference = d["net"][:,:,f]
        dates = d["dates"]
    base = np.load(cache/"ranks.npy",mmap_mode="r")[f]
    tilts = np.load(cache/"tilts.npy",mmap_mode="r")
    errors = {}
    for j,(method,c) in enumerate(POLICIES):
        signal = base if method=="A" else base*(1.+c*tilts[0 if method=="B" else 1])
        result = long_only_portfolio(frame,signal,cfg)
        assert np.array_equal(result.index.to_numpy(),dates)
        errors[LABELS[j]] = float(abs(result.net_return.to_numpy()-reference[:,j]).max())
    assert max(errors.values()) < 2e-11
    return {"market":market, "factor":factor, "daily_net_errors":errors}


def main():
    RESULTS.mkdir(exist_ok=True)
    navs, months, summaries, factors, audits = {}, [], [], [], {}
    factor_order = None
    for market in MARKETS:
        nv, mm, ss, ff, audits[market], labels = summarize_market(market)
        if factor_order is not None:
            assert factor_order == labels
        factor_order = labels
        for scope in SCOPES:
            navs[(scope,market)] = nv[scope]
            months.append((100.*mm[scope]).rename_axis("order_month").reset_index().assign(scope=scope, market=market))
        summaries.append(ss)
        factors.append(ff)
    s = pd.concat(summaries, ignore_index=True)
    ft = pd.concat(factors, ignore_index=True)
    navs[("paper46","equal_universe")], eq = equal_market({m:navs[("paper46",m)] for m in MARKETS}, s)
    s = pd.concat([s,eq], ignore_index=True)
    for tag in ("A", "0_5"):
        s[f"month_win_pct_vs_{tag}"] = 100.*s[f"wins_vs_{tag}"]/s.market_months
    assert len(s) == (2*len(MARKETS)+1)*N_S
    assert len(ft) == 2*len(MARKETS)*N_S*41
    assert not ft.duplicated(["scope","market","policy","factor"]).any()
    paper_input = ROOT/"possible_dir/m6_explained/results/mechanism/performance.csv"
    paper = pd.read_csv(paper_input).query("period=='common46' and method in ['A','B','M6_q']")
    base = s[(s.scope=="paper46") & s.market.isin(MARKETS) & s.policy.isin(["A","B_0.5","M6_q_0.5"])]
    linked = base.merge(paper, on=["method","market"], validate="one_to_one")
    paper_error = float(abs(linked.net_return_pct-100.*linked.total_return).max())
    assert len(linked)==18 and paper_error<1e-8, paper_error
    for frame, name in [(s, SUMMARY_FILE), (ft, FACTOR_FILE), (pd.concat(months,ignore_index=True), MONTH_FILE),
                        (pd.concat(navs, names=["scope","market","valuation_open"]).reset_index(), NAV_FILE)]:
        frame.to_csv(RESULTS/name, index=False, float_format="%.12g")
    from figures import make_figures
    make_figures(RESULTS, s, ft, navs, factor_order, MARKET_NAMES)
    outputs = {p.name:common.sha(p) for p in sorted(RESULTS.iterdir()) if p.name != "validation.json" and p.is_file()}
    report = {"levels":LEVELS, "policies":LABELS, "markets":MARKETS, "factor_count":41,
              "native_accounts_checked":18, "paper_max_return_error_pp":paper_error,
              "paper_reference_sha256":common.sha(paper_input),
              "independent_full_grid":independent_grid_check(),
              "source_sha256":{name:common.sha(HERE/name) for name in ("protocol.json","replay.py","report.py","figures.py")},
              "outputs":outputs, "market_audits":audits}
    (RESULTS/"validation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    print(s[(s.market=="equal_universe")][["policy","net_return_pct","mean_spearman","target_overlap_pct",
                                          "held_overlap_pct","month_win_pct_vs_A"]].round(4).to_string(index=False))
    print("Maximum paper baseline error (percentage points):",paper_error)


if __name__ == "__main__":
    main()
