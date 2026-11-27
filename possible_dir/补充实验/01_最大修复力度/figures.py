"""Publication figures for the two ten-level sweeps."""
from pathlib import Path
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "quantaleph_strength_mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from replay import LEVELS, MARKETS

PALETTE = ["#98bfd3","#6aa6c2","#3988ab","#196887","#161b20",
           "#e6ab59","#da8939","#c1692d","#a44c23","#80351c"]
METHOD_COLORS = {"B":"#b05d2e","M6_q":"#007787"}
PERIOD = "论文窗口  ·  2022 年 7 月至 2026 年 4 月的 46 个完整交易月"


def configure_fonts():
    known = [
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "C:/Windows/Fonts/msyh.ttc",
    ]
    for path in known:
        if Path(path).is_file():
            font_manager.fontManager.addfont(path)
            return font_manager.FontProperties(fname=path).get_name()
    return "sans-serif"


def heading(fig, title, subtitle):
    fig.text(.065,.963,title,ha="left",va="top",fontsize=17,weight="bold",color="#162a34")
    fig.text(.066,.913,subtitle,ha="left",va="top",fontsize=10,color="#475760")


def grid(ax):
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#b2bbc0")
    ax.tick_params(color="#a8b2b6",labelcolor="#37464d",labelsize=9)
    ax.grid(axis="y",color="#dce2e4",lw=.6)
    ax.set_axisbelow(True)


def nav_lines(ax, data, method):
    for i, c in enumerate(LEVELS):
        y = data[f"{method}_{c:.1f}"]
        ax.plot(y.index,y,color=PALETTE[i],lw=1.5 if c==.5 else .85,
                zorder=4 if c==.5 else 2,alpha=1 if c==.5 else .92)
    ax.plot(data.index,data["A"],color="#65666a",lw=1.2,ls=(0,(4,2)),zorder=3)
    ax.set_xlim(data.index[0], data.index[-1])
    grid(ax)


def nav_legend(fig):
    handles = [Line2D([],[],color="#65666a",ls="--",lw=1.4,label="A 原因子")]
    for c,color in zip(LEVELS,PALETTE):
        handles.append(Line2D([],[],color=color,lw=2.2,label="0.5 原版" if c==.5 else f"{c:.1f}"))
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.012),ncol=6,
               frameon=False,handlelength=2.3,columnspacing=1.7,fontsize=9.5)


def overview(navs):
    fig, axes=plt.subplots(2,5,sharex=True,sharey=True,figsize=(14.1,7.1))
    heading(fig,"同一最大力度下，B 与季度 M6 的六市场平均净值",
            PERIOD+"  ·  各市场起始净值为 1，所有面板共用刻度")
    data=navs[("paper46","equal_universe")]
    for c,ax in zip(LEVELS,axes.flat):
        ax.plot(data.index,data.A,lw=.8,ls="--",color="#85888b",label="A 原因子")
        for method in ("B","M6_q"):
            ax.plot(data.index,data[f"{method}_{c:.1f}"],lw=.95,color=METHOD_COLORS[method],label=method)
        ax.set_title(f"力度 {c:.1f}"+("（原版）" if c==.5 else ""),loc="left",fontsize=10.5,weight="bold")
        ax.set_xlim(data.index[0],data.index[-1])
        ax.xaxis.set_major_locator(mdates.YearLocator(base=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        grid(ax)
    for ax in axes[:,0]:
        ax.set_ylabel("费后净值")
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.015),ncol=3,frameon=False)
    fig.subplots_adjust(left=.063,right=.987,top=.82,bottom=.14,hspace=.35,wspace=.13)
    return fig


def market_page(navs, market_names, method, scope):
    fig,axes=plt.subplots(2,3,figsize=(13,7.8))
    native = scope=="native_full"
    subtitle = ("各市场从原始开盘日起算，最后一个下单日为 2026-05-28，5 月为部分月" if native else PERIOD)
    heading(fig,f"{method} 的十档最大修复力度  ·  分市场净值",subtitle+"  ·  每个面板单独标示净值刻度")
    for market,ax in zip(MARKETS,axes.flat):
        nav_lines(ax,navs[(scope,market)],method)
        ax.set_title(market_names[market],loc="left",fontsize=11,weight="bold")
        ax.xaxis.set_major_locator(mdates.YearLocator(base=2 if native else 1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[0,0].set_ylabel("费后净值")
    axes[1,0].set_ylabel("费后净值")
    fig.subplots_adjust(left=.066,right=.98,top=.82,bottom=.16,hspace=.37,wspace=.20)
    nav_legend(fig)
    return fig


def strength_page(equal):
    fig,axes=plt.subplots(2,2,figsize=(11.8,8.1))
    heading(fig,"提高力度后，收益、排序和选股分别怎样变化？",
            PERIOD+"  ·  0 为 A 对照，竖虚线为原版 0.5")
    a = equal.loc[equal.method.eq("A")].iloc[0]
    specs = [("net_return_pct","期末累计费后收益","%"),
             ("mean_spearman","修复前后横截面秩相关","Spearman ρ"),
             ("target_overlap_pct","与 A 的理想选股名单重合率","%"),
             ("held_overlap_pct","与 A 的实际持仓重合率","%")]
    for ax,(key,title,unit) in zip(axes.flat,specs):
        ax.axvline(.5,color="#80888d",ls="--",lw=.8)
        for method,marker in [("B","o"),("M6_q","s")]:
            df=equal.loc[equal.method.eq(method)].sort_values("strength")
            ax.plot([0.,*df.strength],[a[key],*df[key]],marker=marker,ms=4,lw=1.7,
                    color=METHOD_COLORS[method],label=method)
        ax.set_title(title,loc="left",fontsize=11,weight="bold")
        ax.set_ylabel(unit)
        ax.set_xticks(np.arange(0,1.01,.1),["0",*(f"{c:.1f}" for c in LEVELS)])
        ax.set_xlim(-.025,1.025)
        grid(ax)
    for ax in axes[1]: ax.set_xlabel("最大修复力度")
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=2,frameon=False,bbox_to_anchor=(.5,.005))
    fig.subplots_adjust(left=.085,right=.98,top=.82,bottom=.115,hspace=.40,wspace=.24)
    return fig


def ranks_page(factors, names):
    data=(factors[factors.scope.eq("paper46")]
          .groupby(["factor","policy"]).mean_spearman.mean().unstack("policy").loc[names])
    fig,axes=plt.subplots(1,2,sharey=True,figsize=(10.8,12.7))
    fig.text(.10,.978,"41 个因子的排序保留程度",fontsize=17,va="top",weight="bold",color="#162a34")
    fig.text(.10,.945,"每格为逐日 Spearman 秩相关，按市场等权。两幅图共用色标，黑框标出原版 0.5。",
             fontsize=10,va="top",color="#475760")
    low = max(-1., np.floor(100*data.min().min())/100.)
    for method,ax in zip(("B","M6_q"),axes):
        values=data[[f"{method}_{c:.1f}" for c in LEVELS]]
        im=ax.imshow(values,aspect="auto",interpolation="nearest",vmin=low,vmax=1.,cmap="viridis")
        ax.set_title(method,loc="left",weight="bold")
        ax.set_xticks(np.arange(10),[f"{c:.1f}" for c in LEVELS],fontsize=8)
        ax.set_yticks(range(len(names)),names,fontsize=8)
        ax.set_xlabel("最大修复力度")
        ax.tick_params(length=0,pad=3)
        ax.add_patch(Rectangle((3.5,-.5),1,len(names),fill=False,edgecolor="#18242a",lw=1.4))
    fig.subplots_adjust(left=.105,right=.90,top=.897,bottom=.063,wspace=.085)
    cax=fig.add_axes([.925,.20,.014,.55])
    fig.colorbar(im,cax=cax).set_label("Spearman ρ")
    return fig


def table_page(equal):
    fig=plt.figure(figsize=(12.8,6.75))
    heading(fig,"十档最大修复力度的结果",PERIOD+"  ·  收益为六市场净值的累计费后收益，重合率按股票只数计算")
    ax=fig.add_axes([.058,.15,.89,.69]);ax.axis("off")
    columns=["最大力度","B\n累计收益","M6_q\n累计收益","B\n秩相关","M6_q\n秩相关",
             "B\n目标重合","M6_q\n目标重合","B\n实持重合","M6_q\n实持重合"]
    entries=[]
    for c in LEVELS:
        pair=equal.loc[equal.strength.eq(c)].set_index("method")
        row=["0.5 原版" if c==.5 else f"{c:.1f}"]
        for key in ("net_return_pct","mean_spearman","target_overlap_pct","held_overlap_pct"):
            for method in ("B","M6_q"):
                v=pair.loc[method,key]
                row.append(f"{v:.4f}" if key=="mean_spearman" else f"{v:.2f}%")
        entries.append(row)
    tbl=ax.table(cellText=entries,colLabels=columns,cellLoc="center",bbox=[0,0,1,1])
    tbl.auto_set_font_size(False);tbl.set_fontsize(10.8)
    for (i,j),cell in tbl.get_celld().items():
        cell.set_edgecolor("white")
        if i==0:
            cell.set_facecolor("#234653");cell.set_text_props(color="white",weight="bold");cell.set_height(.135)
        elif i==5:
            cell.set_facecolor("#cee4e5");cell.set_text_props(weight="bold")
        else:
            cell.set_facecolor("#eef2f3" if i%2 else "#f8fafb")
    a=equal.loc[equal.method.eq("A"),"net_return_pct"].iat[0]
    fig.text(.06,.080,f"同窗口 A 的累计费后收益为 {a:.2f}%。各市场的最大回撤、月胜率与费用见 strength_summary.csv。",
             fontsize=10,color="#475760")
    return fig


def market_differences(summary, market_names):
    fig,axes=plt.subplots(2,1,figsize=(11.4,8.4))
    heading(fig,"同一个市场内，改变最大力度多赚或少赚了多少？",
            PERIOD+"  ·  每格为相对本策略 0.5 档的累计费后收益差，单位为百分点")
    sub=summary[summary.scope.eq("paper46") & summary.method.isin(METHOD_COLORS)]
    bound=max(1., float(sub.gain_vs_0_5_pp.abs().max()))
    markets=[*MARKETS,"equal_universe"]
    for ax,method in zip(axes,("B","M6_q")):
        values=sub[sub.method.eq(method)].pivot(index="market",columns="strength",values="gain_vs_0_5_pp").loc[markets,LEVELS]
        ax.imshow(values,aspect="auto",cmap="RdBu",vmin=-bound,vmax=bound,interpolation="nearest")
        ax.set_title(method,loc="left",weight="bold",fontsize=11)
        ax.set_xticks(range(len(LEVELS)),[f"{c:.1f}" for c in LEVELS])
        ax.set_yticks(range(len(markets)),[market_names.get(m,"六市场等权") for m in markets])
        ax.tick_params(length=0,labelsize=9)
        ax.axhline(5.5,color="#6c7175",lw=.7)
        for i, row in enumerate(values.to_numpy()):
            for j,v in enumerate(row):
                label="0.0" if abs(v)<.05 else f"{v:+.1f}"
                ax.text(j,i,label,ha="center",va="center",fontsize=9,
                        color="white" if abs(v)>.63*bound else "#18242a")
    axes[-1].set_xlabel("最大修复力度")
    fig.subplots_adjust(left=.138,right=.97,top=.84,bottom=.08,hspace=.40)
    return fig


def make_figures(output, summary, factors, navs, factor_order, market_names):
    font=configure_fonts()
    equal=summary[summary.market.eq("equal_universe")]
    settings={"font.family":"sans-serif","font.sans-serif":[font,"DejaVu Sans"],"axes.unicode_minus":False,
              "pdf.fonttype":42,"axes.labelsize":10,"xtick.labelsize":9,"ytick.labelsize":9}
    with plt.rc_context(settings), PdfPages(output/"最大修复力度_图表.pdf",metadata={
            "Title":"B 与季度 M6 的最大修复力度", "CreationDate":None, "ModDate":None}) as pdf:
        def save(fig, name):
            fig.savefig(output/(name+".png"),dpi=165,facecolor="white")
            pdf.savefig(fig,facecolor="white")
            plt.close(fig)
        save(table_page(equal),"01_十档结果表")
        save(overview(navs),"02_六市场平均净值")
        save(market_page(navs,market_names,"B","paper46"),"03_B_分市场净值")
        save(market_page(navs,market_names,"M6_q","paper46"),"04_M6q_分市场净值")
        save(strength_page(equal),"05_力度与收益排序持仓")
        save(ranks_page(factors,factor_order),"06_逐因子秩相关")
        save(market_page(navs,market_names,"B","native_full"),"07_B_全历史净值")
        save(market_page(navs,market_names,"M6_q","native_full"),"08_M6q_全历史净值")
        save(market_differences(summary,market_names),"09_分市场相对原版收益")
