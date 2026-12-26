"""Rebuild the paper figures from the saved daily accounts and monthly block bootstrap."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd

from .results import MARKETS, METHODS as LABEL

WIDTH = 122 / 25.4  # original figure width, inches
INK, MUTED, RULE = "#17202B", "#424C58", "#D4D9DE"
BLUE, ORANGE = "#113F70", "#B84D0F"
GATES = ("multiscale_gate", "single_gate")
METHODS = (*GATES, "tail_cap", "tail_fold", "peer_shrinkage")
# Colors, dashes and shapes encode the same method on every panel.
STYLE = {
    "multiscale_gate": dict(
        color=BLUE, ls="-", marker="o", mfc=BLUE, mec="white", mew=0.45
    ),
    "single_gate": dict(
        color=ORANGE, ls=(0, (4, 2)), marker="^", mfc="white", mec=ORANGE, mew=1
    ),
    "original": dict(
        color=INK, ls=(0, (1, 2)), marker="s", mfc=INK, mec="white", mew=0.4
    ),
    "tail_cap": dict(color="#168275", ls=(0, (6, 2, 1, 2)), marker="D", mfc="white"),
    "tail_fold": dict(color="#843F83", ls=(0, (2, 1)), marker="v", mfc="#843F83"),
    "peer_shrinkage": dict(color="#795528", ls=(0, (7, 2)), marker="P", mfc="#795528"),
}
RC = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 9,
    "pdf.fonttype": 42,
    "path.simplify": False,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.55,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "lines.solid_joinstyle": "round",
    "lines.solid_capstyle": "round",
}


def save(fig, folder, name):
    fig.savefig(
        folder / f"{name}.pdf",
        facecolor="white",
        metadata={
            "Title": name.replace("_", " "),
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.close(fig)


def key(fig, y=0.995, full=True):
    names = (
        ("Multiscale Gating", "Single-Condition Gating")
        if full
        else tuple(LABEL[k] for k in GATES)
    )
    handles = [
        Line2D([], [], **STYLE[k], ms=5.1, lw=1.4, label=name)
        for k, name in zip(GATES, names)
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncol=2,
        frameon=False,
        columnspacing=2,
        handlelength=3,
        handletextpad=0.6,
        borderaxespad=0,
        borderpad=0,
        fontsize=9,
    )


def timeline(output):
    fig = plt.figure(figsize=(WIDTH, 72 / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 4), ylim=(0, 1))
    ax.axis("off")
    ax.annotate(
        "",
        (3.99, 0.59),
        (0.01, 0.59),
        arrowprops=dict(arrowstyle="->", lw=0.8, color=MUTED),
    )
    for i, (time, event) in enumerate(
        [
            (r"$t-2$", "Last order in the\n126-day window"),
            (r"$t-1$ close", "Observe stock data\nand index members"),
            (r"$t$ open", "Rank stocks and\nplace orders"),
            (r"$t+1$ open", "Value holdings and\nrecord the return"),
        ]
    ):
        x = i + 0.5
        ax.plot(
            x,
            0.59,
            "o",
            zorder=4,
            ms=5,
            mfc=BLUE if i == 2 else "white",
            mec=BLUE,
            mew=1,
        )
        ax.text(x, 0.81, time, ha="center", va="center", fontsize=10, color=BLUE)
        ax.text(x, 0.462, event, ha="center", va="top", linespacing=1.2)
    save(fig, output, "figure01_information_clock")


def load_results(data_dir):
    data = pd.read_csv(
        data_dir / "comparison_nav.csv",
        parse_dates=["valuation_open"],
        float_precision="round_trip",
    )
    if (
        set(data.market) != set(MARKETS)
        or data.valuation_open.isna().any()
        or data.duplicated(["market", "valuation_open"]).any()
        or not np.isfinite(data[list(LABEL)].to_numpy()).all()
    ):
        raise ValueError(
            "Expected complete daily accounts with unique valuation dates."
        )
    panels = {
        m: rows.sort_values("valuation_open").set_index("valuation_open")[list(LABEL)]
        for m, rows in data.groupby("market")
    }
    diffs = []
    for market in MARKETS:
        nav = panels[market]
        np.testing.assert_allclose(nav.iloc[0], 1, rtol=0, atol=1e-12)
        # Each opening valuation settles the preceding local session's order.
        gross = nav.pct_change().iloc[1:].add(1)
        monthly = gross.groupby(nav.index[:-1].to_period("M")).prod()
        if not monthly.index.equals(pd.period_range("2022-07", "2026-04", freq="M")):
            raise ValueError(f"Unexpected order months for {market}")
        diff = 100 * monthly[list(METHODS)].sub(monthly.original, axis=0)
        diffs.append(diff)
    average = sum(diffs) / len(diffs)
    for k, wins in zip(METHODS, [31, 24, 26, 28, 26]):
        if average[k].gt(1e-8).sum() != wins:
            raise ValueError("Win count differs from the main results.")
    # Axis order: order month, index, rule. Keep the joint month draws
    # identical to those used in the three-contrast supplement.
    cube = np.stack(diffs, axis=1)
    cube = np.concatenate([cube, cube.mean(axis=1, keepdims=True)], axis=1)
    return panels, cube


def bootstrap_means(cube, block):
    """Resample circular blocks synchronously across markets and methods."""
    months, markets, methods = cube.shape
    draws = 50_000
    rng = np.random.default_rng(20261122 + block)
    starts = rng.integers(months, size=(draws, int(np.ceil(months / block))))
    idx = ((starts[:, :, None] + np.arange(block)) % months).reshape(draws, -1)[
        :, :months
    ]
    weights = np.zeros((draws, months))
    np.add.at(weights, (np.arange(draws)[:, None], idx), 1 / months)
    return (weights @ cube.reshape(months, -1)).reshape(draws, markets, methods)


def bounds(samples, family):
    tail = 0.025 / family
    return np.quantile(samples, [tail, 1 - tail], axis=0)


def monthly_summary(cube, data_dir):
    """Adjust all five comparisons with Original, separately for the means."""
    rows = []
    for block in (3, 6):
        samples = bootstrap_means(cube, block)
        for i, name in enumerate([*MARKETS.values(), "Mean"]):
            family = len(METHODS) * (len(MARKETS) if i < len(MARKETS) else 1)
            low, high = bounds(samples[:, i], family)
            for j, method in enumerate(METHODS):
                x = cube[:, i, j]
                rows.append(
                    dict(
                        block_months=block,
                        market=name,
                        method=LABEL[method],
                        mean_pp=x.mean(),
                        low_pp=low[j],
                        high_pp=high[j],
                        months_ahead=int((x > 1e-8).sum()),
                        family_size=family,
                    )
                )
    frame = pd.DataFrame(rows)
    expected = pd.read_csv(data_dir / "monthly_intervals.csv")
    pd.testing.assert_frame_equal(
        frame, expected, check_dtype=False, check_exact=False, atol=1e-9, rtol=0
    )
    return frame[frame.block_months == 3]


def strength(data_dir, output):
    frame = pd.read_csv(data_dir / "strength.csv")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 144 / 72))
    fig.subplots_adjust(left=0.075, right=0.983, bottom=0.225, top=0.737, wspace=0.38)
    key(fig, 0.986)
    for ax, suffix, title, ticks, bounds in zip(
        axes,
        ["return_pct", "rho"],
        ["(a)  Cumulative net return (%)", "(b)  Rank correlation"],
        [[12, 16, 20, 24, 28], [0.94, 0.96, 0.98, 1]],
        [(11, 29), (0.938, 1.003)],
    ):
        ax.grid(axis="y", color=RULE, lw=0.45)
        ax.axvline(0.5, ls=(0, (1.2, 2.1)), color=MUTED, lw=0.75)
        for k in GATES:
            ax.plot(
                frame.strength,
                frame[f"{LABEL[k].lower()}_{suffix}"],
                **STYLE[k],
                ms=4.6,
                lw=1.4,
            )
        ax.set(xlim=(-0.025, 1.025), ylim=bounds, yticks=ticks)
        ax.set_xticks([0, 0.25, 0.50, 0.75, 1], ["0", "0.25", "0.50", "0.75", "1"])
        ax.set_title(title, loc="left", weight="bold", fontsize=9, pad=5)
        ax.tick_params(pad=2)
    axes[1].yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    fig.text(0.515, 0.032, r"Adjustment strength ($\lambda$)", ha="center", fontsize=9)
    save(fig, output, "figure02_strength")


def monthly_intervals(frame, output):
    """One column per method. Aligned zero lines keep the markets comparable."""
    fig, axes = plt.subplots(1, 5, figsize=(WIDTH, 162 / 72), sharey=True)
    fig.subplots_adjust(left=0.166, right=0.986, top=0.831, bottom=0.184, wspace=0.195)
    titles = (
        "Multiscale\nGating",
        "Single-Condition\nGating",
        "Upper-Tail\nCapping",
        "Tail\nFolding",
        "Peer\nShrinkage",
    )
    rows = [*MARKETS.values(), "Mean"]
    y = np.array([6.2, 5.2, 4.2, 3.2, 2.2, 1.2, 0])
    axes[0].set_yticks(y, rows)
    axes[0].get_yticklabels()[-1].set_fontweight("bold")
    for ax, k, title in zip(axes, METHODS, titles):
        data = frame[frame.method == LABEL[k]].set_index("market").loc[rows]
        style = STYLE[k]
        ax.set(xlim=(-1.08, 1.08), ylim=(-0.59, 6.7))
        ax.spines["left"].set_visible(False)
        ax.set_xticks([-1, 0, 1], ["−1", "0", "1"])
        ax.tick_params(axis="x", pad=2, length=2, labelsize=7.5)
        ax.tick_params(axis="y", length=0, pad=4, labelsize=8.2)
        ax.set_title(title, weight="bold", fontsize=7.6, linespacing=1.04, pad=5)
        ax.axvline(0, color=MUTED, ls=(0, (1.6, 1.8)), lw=0.6)
        ax.axhline(0.6, lw=0.55, color="#9DA9B4")
        ax.hlines(y, data.low_pp, data.high_pp, color=style["color"], lw=1.15)
        ax.plot(
            data.mean_pp,
            y,
            ls="none",
            marker="|",
            ms=5.6,
            mew=1.55,
            color=style["color"],
        )
    fig.text(
        0.556,
        0.021,
        "Monthly net return minus Original (percentage points)",
        ha="center",
        fontsize=9,
    )
    save(fig, output, "figure03_paired_monthly")


def coefficients(data_dir, output):
    """Quarterly Multiscale coefficients summed over the three windows, beside the fixed control."""
    data = pd.read_csv(data_dir / "multiscale_coefficients.csv")
    quarters = pd.period_range("2022Q3", "2026Q2", freq="Q").astype(str).tolist()
    edges = np.r_[0, 1, 1.5 + np.arange(17)]  # a narrow gap after the fixed column
    centers = (edges[:-1] + edges[1:]) / 2
    cmap = LinearSegmentedColormap.from_list("tilt", [ORANGE, "#F7F7F7", BLUE])
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 180 / 72), sharex=True)
    fig.subplots_adjust(left=0.143, right=0.855, top=0.918, bottom=0.112, hspace=0.40)
    for ax, (name, title) in zip(
        axes, [("liq", "(a)  Liquidity"), ("vol", "(b)  Volatility")]
    ):
        total = data[[f"{name}{w}" for w in (5, 20, 60)]].sum(axis=1)
        grid = (
            data.assign(total=total)
            .pivot(index="market", columns="period", values="total")
            .loc[list(MARKETS), ["fixed", *quarters]]
            .to_numpy()
        )
        grid = np.ma.masked_invalid(np.insert(grid, 1, np.nan, axis=1))
        mesh = ax.pcolormesh(
            edges,
            np.arange(len(MARKETS) + 1),
            grid,
            cmap=cmap,
            vmin=-1,
            vmax=1,
            edgecolors="white",
            linewidth=0.7,
        )
        ax.set(xlim=(edges[0], edges[-1]), ylim=(len(MARKETS), 0))
        ax.set_yticks(np.arange(len(MARKETS)) + 0.5, list(MARKETS.values()))
        ax.tick_params(length=0, pad=3)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_title(title, loc="left", weight="bold", fontsize=9, pad=4)
    # Column 1 is the gap, so 2022Q3 is column 2.
    years = {
        "2022": (2, 3),
        "2023": (4, 7),
        "2024": (8, 11),
        "2025": (12, 15),
        "2026": (16, 17),
    }
    axes[1].set_xticks(
        [centers[0], *(centers[[a, b]].mean() for a, b in years.values())],
        ["Fixed", *years],
        fontsize=8,
    )
    for ax in axes:
        for a, _ in list(years.values())[1:]:
            ax.axvline(edges[a], color="white", lw=2.2)
    bar = fig.colorbar(
        mesh, ax=axes, fraction=0.035, pad=0.03, aspect=22, ticks=[-1, -0.5, 0, 0.5, 1]
    )
    bar.ax.set_yticklabels(["−1", "−0.5", "0", "0.5", "1"], fontsize=7.5)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2, pad=2)
    bar.ax.text(
        0.5,
        1.035,
        "High",
        transform=bar.ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=8,
    )
    bar.ax.text(
        0.5,
        -0.035,
        "Low",
        transform=bar.ax.transAxes,
        ha="center",
        va="top",
        fontsize=8,
    )
    save(fig, output, "figure05_coefficients")


def nav_panels(panels, output):
    fig, axes = plt.subplots(3, 2, figsize=(WIDTH, 348 / 72), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.105, right=0.98, top=0.902, bottom=0.342, wspace=0.17, hspace=0.56
    )
    key(fig, 0.993)
    start = min(nav.index[0] for nav in panels.values())
    end = max(nav.index[-1] for nav in panels.values())
    terminal = {}
    for i, ((market, name), ax) in enumerate(zip(MARKETS.items(), axes.flat)):
        nav = panels[market]
        gaps = 100 * nav.drop(columns="original").sub(nav.original, axis=0)
        terminal[name] = gaps.iloc[-1]
        ax.set_title(
            f"({chr(97+i)})  {name}", loc="left", fontsize=8.7, weight="bold", pad=3
        )
        ax.set(
            xlim=(mdates.date2num(start) - 10, mdates.date2num(end) + 18),
            ylim=(-10, 31),
            yticks=[0, 10, 20, 30],
        )
        ax.grid(axis="y", lw=0.4, color=RULE)
        ax.axhline(0, color="#747B85", lw=0.6)
        ax.tick_params(length=1.8, pad=2, labelsize=7.5)
        ax.set_xticks(
            [mdates.date2num(pd.Timestamp(f"{yr}-01-01")) for yr in range(2023, 2027)],
            ["2023", "2024", "2025", "2026"],
        )
        for k, offset in zip(GATES, [0.105, 0.20]):
            indices = np.linspace(
                offset, 0.96 if k == GATES[0] else 0.85, 5
            ).tolist() + [1.0]
            marks = [int(j * (len(nav) - 1)) for j in indices]
            ax.plot(
                mdates.date2num(nav.index),
                gaps[k],
                **STYLE[k],
                markevery=marks,
                ms=3.1,
                lw=0.88,
                clip_on=False,
            )
    fig.text(
        0.016,
        0.625,
        "Cumulative gain over Original (pp)",
        rotation=90,
        va="center",
        ha="center",
        fontsize=8.5,
    )
    tab = fig.add_axes([0.018, 0.005, 0.964, 0.275])
    tab.set(xlim=(0, 1), ylim=(-0.6, 7.0))
    tab.axis("off")
    cols = ["single_gate", "multiscale_gate", "tail_cap", "tail_fold", "peer_shrinkage"]
    tab.text(0.008, 6.24, "Final gain (pp)", fontsize=8.5, weight="bold", va="center")
    for x, k in zip([0.35, 0.543, 0.69, 0.82, 0.965], cols):
        tab.text(
            x, 6.24, LABEL[k], ha="right", va="center", fontsize=8.5, weight="bold"
        )
        for i, (name, row) in enumerate(terminal.items()):
            if k == cols[0]:
                tab.text(0.008, 5 - i, name, va="center", fontsize=8.5)
            tab.text(
                x,
                5 - i,
                f"{row[k]:+.1f}".replace("-", "−"),
                ha="right",
                va="center",
                weight="bold" if k == row.idxmax() else "normal",
                fontsize=8.5,
            )
    for y in (6.92, 5.63, -0.56):
        tab.axhline(y, color=MUTED, lw=0.5)
    save(fig, output, "figure04_comparison_nav")


def ranks(data_dir, output):
    data = pd.read_csv(data_dir / "nasdaq_imax5_ranks.csv")
    # The two tail rules coincide exactly on this particular date.
    np.testing.assert_array_equal(data.tail_cap, data.tail_fold)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 119 / 72), sharey=True)
    fig.subplots_adjust(left=0.112, right=0.97, bottom=0.24, top=0.81, wspace=0.24)
    for ax, k, title in zip(
        axes,
        ["tail_cap", "peer_shrinkage"],
        ["(a)  Capping and folding", "(b)  Peer Shrinkage"],
    ):
        pairs = data.groupby(["original", k]).size().reset_index(name="count")
        ax.plot([1, 102], [1, 102], ls=(0, (3, 2)), color="#838D98", lw=0.7)
        ax.scatter(
            pairs.original,
            pairs[k],
            s=np.where(pairs["count"] > 1, 57, 4),
            color=BLUE,
            edgecolor="none",
            zorder=3,
        )
        ax.set(
            xlim=(-3, 106),
            ylim=(-3, 106),
            xticks=[1, 25, 50, 75, 100],
            yticks=[1, 25, 50, 75, 100],
        )
        ax.tick_params(pad=2)
        ax.set_title(title, loc="left", fontsize=9, weight="bold", pad=6)
        ax.text(
            0.045,
            0.91,
            rf"$\rho = {data.original.corr(data[k]):.3f}$",
            transform=ax.transAxes,
            va="top",
            fontsize=8.5,
        )
    axes[0].annotate(
        "100 stocks",
        (52.5, 52.5),
        xytext=(68, 29),
        fontsize=8,
        ha="center",
        arrowprops=dict(arrowstyle="-", lw=0.55, color=MUTED, shrinkB=5),
    )
    axes[1].text(60, 22, "Ranks 3–102", fontsize=8)
    axes[0].set_ylabel("New rank", labelpad=3)
    fig.text(0.54, 0.017, "Original rank", ha="center", fontsize=9)
    save(fig, output, "figure06_rank_example")


def gating_summary(cube, data_dir):
    """Check the paper's separate family of three gating contrasts."""
    labels = ["M6_minus_A", "B_minus_A", "M6_minus_B"]
    delta = np.stack(
        [cube[:, :, 0], cube[:, :, 1], cube[:, :, 0] - cube[:, :, 1]], axis=-1
    )
    rows = []
    for block in (3, 6):
        samples = bootstrap_means(delta, block)
        for i, name in enumerate([*MARKETS, "equal_universe"]):
            family = 18 if i < len(MARKETS) else 3
            low, high = bounds(samples[:, i], family)
            lo, hi = bounds(samples[:, i], 1)
            for j, contrast in enumerate(labels):
                x = delta[:, i, j]
                rows.append(
                    dict(
                        market=name,
                        contrast=contrast,
                        block_months=block,
                        n_months=len(x),
                        mean_pp=x.mean(),
                        win_pct=100 * (x > 1e-8).mean(),
                        point_low=lo[j],
                        point_high=hi[j],
                        family_low=low[j],
                        family_high=high[j],
                        family_size=family,
                        draws=len(samples),
                        seed=20261122 + block,
                    )
                )
    frame = pd.DataFrame(rows)
    expected = pd.read_csv(data_dir / "gating_intervals.csv")
    pd.testing.assert_frame_equal(
        frame, expected, check_dtype=False, check_exact=False, atol=1e-8, rtol=0
    )
    names = {
        "M6_minus_A": "Multiscale - Original",
        "B_minus_A": "Single - Original",
        "M6_minus_B": "Multiscale - Single",
    }
    frame["contrast"] = frame.contrast.map(names)
    frame["market"] = frame.market.replace({"equal_universe": "mean"})
    columns = [
        "market",
        "contrast",
        "mean_pp",
        "point_low",
        "point_high",
        "family_low",
        "family_high",
        "win_pct",
    ]
    return frame.loc[frame.block_months == 3, columns].to_dict("records")


def render(data_dir, output):
    """Write Figures 1–6 and return the three-month contrasts in Table 4."""
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(RC):
        panels, cube = load_results(data_dir)
        summary = monthly_summary(cube, data_dir)
        contrasts = gating_summary(cube, data_dir)
        timeline(output)
        strength(data_dir, output)
        monthly_intervals(summary, output)
        nav_panels(panels, output)
        coefficients(data_dir, output)
        ranks(data_dir, output)
    return contrasts
