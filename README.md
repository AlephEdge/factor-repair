# QuantAleph：因子修复研究

给出一组基础因子 A，通过方法得到最终信号，再统一测量修复前后的表现。方法允许零调整；已有实验不预设后续方法。

季度修复论文的六市场结果、M6 实现、附录图表和复现代码见[论文实验目录](possible_dir/README.md)。

```text
数据提供者（行情、时间、原始因子、辅助数据）→ 方法产生信号 → 统一评测 → 更新主图
```

## 数据、方法和评测

- `src/factor_repair/data_provider.py` 提供观测、日期、股票池、成交与估值记录、已结算标签及其他来源数据。原始因子属于数据。
- 方法自行选择目标和所需输入，输出带 `date`、`asset` 键的一列或多列信号。
- `src/factor_repair/signal_evaluation.py` 按相同交易设置测量收益、风险、费用、换手及可选预测指标，不参与方法选择。

同一方法的多因子信号按独立账户每日收益等权后复利。比较时对齐股票池、时间、原始因子范围与执行口径。训练只能使用决策时已知且已结算的信息；置换等后检验使用冻结的方法，与普通收益测量分开组织。

当前实验优先比较扣除交易费用后的复利收益，再报告回撤、Sharpe与换手。D1、D0及其差值只作诊断，不参与选参，也不作为修复成功的门槛。

现有股票池为 S&P500、Nasdaq100、沪深300、科创50、上证50和中证1000。基础因子及数据来源见[数据说明](data/README.md)和[资料目录](bib/README.md)。实际实验范围、参数与来源以各次 JSON 记录为准。

## 实验输出

默认保存数值结果、参数、来源、模型与日志，分析在对话中汇报；不自动新增详细 Markdown 报告或幻灯片，需要时再明确创建。

只维护一组主图：[results/main_result.pdf](results/main_result.pdf)。在同一文件持续更新，不按实验新建图表文件夹，不额外保存 PNG 或 SVG。结果数据见[结果目录](results/README.md)。

## 运行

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
