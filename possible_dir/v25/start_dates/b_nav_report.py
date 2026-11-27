"""Build the manuscript's two mean NAV curves from the matched B and M6 accounts."""
from functools import reduce
import json
from pathlib import Path

import numpy as np
import pandas as pd

from b_nav_replay import DRAW_FILE, fixed_starts
from experiment import END, MARKETS, OUT, RESULTS, ROOT, sha


METHODS = ["B", "M6_q"]
POOLED = "equal_universe"


def market_paths(market, starts):
    folder = OUT / market
    source = folder / "b_nav.npz"
    audit_file = folder / "b_nav_audit.json"
    audit = json.loads(audit_file.read_text())
    assert sha(source) == audit["output_sha256"] and audit["cloned_states"] == len(starts)
    with np.load(source) as data:
        orders = pd.DatetimeIndex(data["dates"]).as_unit("ns")
        marks = pd.DatetimeIndex(data["marks"]).as_unit("ns")
        np.testing.assert_array_equal(data["starts"], starts.to_numpy())
        b_net, m6_net = data["b_net"], data["m6_net"]
    live = orders.to_numpy()[:, None] >= starts.to_numpy()[None, :]
    assert orders[0] == starts[0] and orders[-1] == END and marks[-1] == pd.Timestamp("2026-04-01")
    assert orders[1:].equals(marks[:-1]) and (orders < marks).all()
    assert b_net.shape == (*live.shape, 41) and m6_net.shape == (len(orders), 41)
    assert np.isfinite(b_net[live]).all() and np.isnan(b_net[~live]).all() and np.isfinite(m6_net).all()

    # Each start has its own account. Compound daily equal-sleeve returns before averaging NAVs.
    b_daily = np.where(live, b_net.mean(axis=2), 0.)
    m6_daily = np.where(live, m6_net.mean(axis=1)[:, None], 0.)
    returns = np.stack([b_daily, m6_daily], axis=2)
    assert (returns > -1.).all()
    nav = np.concatenate([np.ones((1, len(starts), len(METHODS))), np.cumprod(1. + returns, axis=0)])
    calendar = orders[:1].append(marks)
    columns = pd.MultiIndex.from_product([starts, METHODS], names=["start", "strategy"])
    paths = pd.DataFrame(nav.reshape(len(calendar), -1), index=calendar, columns=columns)
    for start in starts:
        np.testing.assert_array_equal(paths.loc[:start, start].to_numpy(), 1.)
    return paths, audit_file


def plot_pair(mean_nav, pdf, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator, StrMethodFormatter

    with plt.rc_context({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42,
                         "font.size": 11.5, "axes.linewidth": .6}):
        fig, ax = plt.subplots(figsize=(6.5, 3.35))
        fig.subplots_adjust(left=.095, right=.92, top=.96, bottom=.115)
        styles = {"B": ("B", "#535a64", (0, (4, 2)), 1.15),
                  "M6_q": (r"$M_6$ (quarterly)", "#006d82", "-", 1.35)}
        for strategy, (label, color, linestyle, linewidth) in styles.items():
            values = mean_nav[strategy]
            ax.plot(values.index, values, label=label, color=color, ls=linestyle, lw=linewidth)
            ax.annotate(f"{values.iloc[-1]:.3f}", (values.index[-1], values.iloc[-1]),
                        xytext=(5, 0), textcoords="offset points", va="center", color=color)
        first, last = mean_nav.index[[0, -1]]
        ticks = [first, *(first + pd.DateOffset(years=i) for i in range(1, last.year-first.year)), last]
        ax.set_xticks(ticks, [tick.strftime("%b %Y") for tick in ticks])
        ax.set_xlim(first, last)
        ax.set_ylabel("Mean net asset value")
        ax.yaxis.set_major_locator(MultipleLocator(.1))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
        ax.grid(axis="y", color="#d9dde0", linewidth=.55)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#93999e")
        ax.tick_params(length=3, width=.6, color="#93999e")
        ax.legend(frameon=False, loc="upper left", ncol=2, columnspacing=1.4, handlelength=2.1)
        fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(png, dpi=240)
        plt.close(fig)


def main():
    starts = fixed_starts().as_unit("ns")
    reference_file = RESULTS / "continuous_accounts.csv"
    prior = pd.read_csv(reference_file, parse_dates=["start"])
    prior = prior.loc[prior.model.eq("M6_q") & prior.start.isin(starts)].set_index(["market", "start"])
    assert len(prior) == len(MARKETS) * len(starts) and prior.index.is_unique
    inputs = [DRAW_FILE, reference_file, Path(__file__).resolve()]
    local = {}
    for market in MARKETS:
        local[market], audit_file = market_paths(market, starts)
        inputs.append(audit_file)

    calendar = reduce(pd.DatetimeIndex.union, (paths.index for paths in local.values())).sort_values()
    aligned = {market: paths.reindex(calendar).ffill() for market, paths in local.items()}
    assert all(np.isfinite(paths.to_numpy()).all() for paths in aligned.values())
    aligned[POOLED] = sum(aligned.values()) / len(MARKETS)

    curves, terminals = {}, {}
    for market, paths in aligned.items():
        curves[market] = paths.T.groupby(level="strategy", sort=False).mean().T
        terminals[market] = paths.iloc[-1].unstack("strategy")[METHODS].copy()
        end = terminals[market]
        np.testing.assert_allclose(curves[market].iloc[-1], end[METHODS].mean(), rtol=0., atol=1e-13)
        end["gap_pp"] = 100. * (end["M6_q"] - end["B"])
    market_terminals = pd.concat(terminals, names=["market", "start"])
    old_m6_error = (100. * (market_terminals.loc[prior.index, "M6_q"] - 1.) - prior["total_return_pp"]).abs().max()
    assert old_m6_error < 1e-8
    np.testing.assert_allclose(curves[POOLED], sum(curves[m] for m in MARKETS) / len(MARKETS),
                               rtol=0., atol=1e-13)
    np.testing.assert_allclose(terminals[POOLED], sum(terminals[m] for m in MARKETS) / len(MARKETS),
                               rtol=0., atol=1e-12)

    curve_file = RESULTS / "b_m6_mean_nav.csv"
    end_file = RESULTS / "b_m6_terminal.csv"
    pdf, png = RESULTS / "figure_start_dates.pdf", RESULTS / "b_m6_mean_nav.png"
    daily_nav = pd.concat(curves, names=["market", "date"])
    daily_nav.reset_index()[["date", "market", *METHODS]].to_csv(curve_file, index=False, float_format="%.12g")
    market_terminals.reset_index()[["start", "market", *METHODS, "gap_pp"]].to_csv(
        end_file, index=False, float_format="%.12g")
    plot_pair(curves[POOLED], pdf, png)
    stats = {m: {"mean_terminal_nav": t[METHODS].mean().to_dict(), "m6_wins": int(t.gap_pp.gt(0.).sum()),
                 "ties": int(t.gap_pp.eq(0.).sum()), "min_gap_pp": t.gap_pp.min(), "max_gap_pp": t.gap_pp.max()}
             for m, t in terminals.items()}
    audit = {"starts": starts.strftime("%Y-%m-%d").tolist(), "markets": MARKETS,
             "first_open": str(calendar[0].date()), "terminal_open": str(calendar[-1].date()),
             "valuation_dates": len(calendar), "prior_m6_max_terminal_error_pp": old_m6_error,
             "inputs": {str(f.relative_to(ROOT)): sha(f) for f in inputs},
             "outputs": {str(f.relative_to(ROOT)): sha(f) for f in [curve_file, end_file, png, pdf]},
             "summary": stats}
    (RESULTS / "b_nav_validation.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
