# 实验结果

当前论文五个方法的[统一回测表](paper_comparison/summary.csv)记录全期和 46 个月两种窗口下的累计扣费收益（%）。同目录六份市场文件按下单日记录日收益（小数）。[门控存档对账](paper_comparison/archive_nav_difference.csv)报告当前面板与历史门控存档在各窗口最大的净值绝对差，初始净值为 1。

[分市场指标](paper_comparison/metrics.csv)包括净累计收益、相对 A 的收益差、按 252 日折算的年化净收益、零无风险利率的日收益年化 Sharpe、最大回撤和完整月份胜率。月胜率按同市场同月份的净收益严格高于 A 计数，平局计入分母。全期收益包含最后一个不完整月，月胜率仅取完整月份。

以下为早期开发实验。其主图为 [main_result.pdf](main_result.pdf)，由 `plots/current_validation/plot_unified.py` 更新。当前图的数据来自 `method_` 文件；实验时间、方法、模型与执行口径见 `method_protocol.json`。

每条路线按六市场平均净年化收益保留一个版本，所有市场使用同一版本。主PDF为一张加长图，从上到下依次为收益、置换诊断、最终信号与原始A的秩相关；相关性衡量排序保留程度。

| 文件 | 内容 |
|---|---|
| `method_daily.csv` | 当前比较的逐日账户 |
| `method_performance.csv` | 收益、风险、换手、费用与现金 |
| `method_comparison.csv` | 真实与置换修复收益差及配对差 |
| `method_prediction.csv` | 逐因子预测表现 |
| `method_protocol.json` | 输入、时间、方法、模型、环境及来源 |
| `profit_comparison.csv` | 收益优先实验的新旧累计净收益、年化净收益、Sharpe及最大回撤 |
| `method_preservation.csv`、`factor_preservation.csv` | 各市场及逐因子的F与A秩相关和有效覆盖 |
| `preservation_protocol.json` | 保留程度指标的定义、模型、数据来源与校验值 |
| `factor_repair_*.csv` | 逐因子、分组和季度统计 |
| `factor_statistics_protocol.json` | 统计口径和来源 |
| `coarse_tuning_*.csv`、`coarse_tuning_protocol.json` | 已有参数搜索及执行频率比较 |
| `measurement_noise_*.csv`、`measurement_noise_protocol.json` | 去噪、训练长度与依赖诊断 |
| `measurement_repair_*.csv`、`measurement_repair_protocol.json` | 去噪版本搜索与六市场评测 |
| `manifest.json` | 结果文件大小和校验值 |

其他 CSV、JSON 保留历史实验数据。完整模型、训练损失和逐日中间记录保存在本地 `runs/`。默认不生成详细 Markdown 实验报告。

收益提升与配对置换指标分别记录。既有市场和年份已用于开发；单路径置换不是显著性或因果证明。统计口径以相应 JSON 为准。
