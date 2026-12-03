# QuantAleph：因子修复研究

论文比较三种修复思路，共五个方法。每种方法都从同一组原始因子出发，原评分 A 始终作为独立对照。

| 修复思路 | 实现 | 每季度决定什么 |
|---|---|---|
| 条件门控 | 单条件门控 B | 用前两个完整季度选择一个流动性或波动性条件，允许沿用原评分 |
| 条件门控 | 多尺度门控 M6_q | 根据历史模拟账户的表现，给 5、20、60 日的流动性和波动性条件分配权重 |
| 高分修复 | 高分封顶 | 每个因子选择阈值，将阈值以上的分数降到阈值 |
| 高分修复 | 高分折返 | 每个因子选择阈值，将超过阈值的部分按相同距离折回 |
| 共有成分修复 | 相关成分收缩 | 估计最多三个相关因子的共有贡献，逐因子选择哪些贡献减半 |

**论文复现**　安装本项目后，使用 `python scripts/run_paper_comparison.py --summary-only` 从六份已发布的逐日扣费收益重新生成结果。完整回放需要[数据说明](data/README.md)中的本地面板、原始行情和中国市场行情包。运行 `python scripts/run_paper_comparison.py` 可依次回放六个市场，也可通过 `--market sp500` 单独选择市场。[统一回测代码](scripts/run_paper_comparison.py) · [六市场结果](results/paper_comparison/summary.csv)

六个账户方案（原始 A 加五种修复）共享交易日、可交易股票、41 个因子的方向与排名、交易限制和费用。每天先等权汇总 41 个独立因子账户的扣费收益，再逐日复利。门控沿用已归档的季度选择和历史模拟账户证据，另外三种方法在当前面板上以过去六个月已结算的收益重新选参。所有方法均在同一执行器上从现金起步，持仓跨季度连续。全期和论文的 46 个月窗口分别汇总，后者按区间起点重新归一化。[门控原始研究](possible_dir/README.md)

## 数据、方法和评测

- `src/factor_repair/data_provider.py` 提供观测、日期、股票池、成交与估值记录、已结算标签及其他来源数据。原始因子属于数据。
- 方法自行选择目标和所需输入，输出带 `date`、`asset` 键的一列或多列信号。
- `src/factor_repair/signal_evaluation.py` 按相同交易设置测量收益、风险、费用、换手及可选预测指标，不参与方法选择。

同一方法的多因子信号按独立账户每日收益等权后复利。比较时对齐股票池、时间、原始因子范围与执行口径。训练只能使用决策时已知且已结算的信息；置换等后检验使用冻结的方法，与普通收益测量分开组织。

当前实验优先比较扣除交易费用后的复利收益，再报告回撤、Sharpe与换手。D1、D0及其差值只作诊断，不参与选参，也不作为修复成功的门槛。

现有股票池为 S&P500、Nasdaq100、沪深300、科创50、上证50和中证1000。基础因子及数据来源见[数据说明](data/README.md)和[资料目录](bib/README.md)。实际实验范围、参数与来源以各次 JSON 记录为准。

## 历史开发实验输出

默认保存数值结果、参数、来源、模型与日志，分析在对话中汇报；不自动新增详细 Markdown 报告或幻灯片，需要时再明确创建。

只维护一组主图：[results/main_result.pdf](results/main_result.pdf)。在同一文件持续更新，不按实验新建图表文件夹，不额外保存 PNG 或 SVG。结果数据见[结果目录](results/README.md)。

## 历史开发实验的运行方式

需要 Python 3.10 或更高版本：

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[research,dev]'
.venv/bin/python scripts/reproduce.py --check
```

复现实验，或使用已有结果刷新主图：

```bash
.venv/bin/python scripts/reproduce.py --all
.venv/bin/python scripts/reproduce.py --artifacts
```

单独评测已有信号：

```bash
.venv/bin/python scripts/evaluate_signals.py --market nasdaq100 \
  --start 2024-01-01 --end 2026-05-31 \
  --signals original=原始信号.parquet --signals experiment=实验信号.parquet
```

当前比较配置为 `configs/profit_refinement.json`，新旧收益对照见 `results/profit_comparison.csv`。其他实验入口与设置保留在 `scripts/`、`configs/`，本地完整记录在 `runs/`。它们是已有尝试，不是下一次实验必须沿用的方案。

仅使用因子自身的容量比较与近期滚动校准可分别运行：

```bash
.venv/bin/python scripts/run_own_factor_capacity.py --phase all
.venv/bin/python scripts/run_rolling_payoff.py
```

两项实验分别写入 `runs/own_factor_capacity/` 和 `runs/rolling_payoff/`，不自动替换五方法主图。滚动校准在最近3或6个月内同时拟合曲线、选择修改幅度，随后固定用于下一季度，没有额外的内部验证期。

```bash
.venv/bin/python -m pytest -q
.venv/bin/python scripts/check_public_tree.py
```

## 目录

| 目录 | 内容 |
|---|---|
| `src/factor_repair/` | 数据、方法、交易执行和评测 |
| `gp_repair/` | 已有搜索与修复实现 |
| `scripts/` | 数据准备、实验、统计与导出 |
| `configs/` | 实验配置及因子定义 |
| `data/` | 数据来源说明与本地数据 |
| `runs/` | 本地实验记录 |
| `results/` | 数值结果、来源记录和唯一主图 |
| `plots/` | 出图代码 |
| `bib/` | 文献和因子来源 |

本地旧探索脚本归档在 `runs/local_archive/`，不随 Git 上传。行情、模型、完整实验记录、凭据和缓存同样不进入仓库。

## 许可

项目尚未添加开源许可证。第三方数据、因子库和论文遵循各自条款；原始行情和论文 PDF 不随仓库分发。
