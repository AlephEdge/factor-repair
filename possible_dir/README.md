# 季度因子修复论文实验

《Factor Repair with Quarterly Style Selection and Momentum》（2026 年 11 月 24 日修订）比较原始因子 A、季度条件选择 B 和季度六维动量修复 M6_q。主窗口覆盖 2022 年 7 月至 2026 年 4 月的 46 个完整下单月，共六个市场、41 个因子。

| 论文位置 | 实验与结果 |
| --- | --- |
| 第 2 节，B 和 M6_q 如何计算 | [B 的统一回测入口](../scripts/run_unified_study.py) · [M6_q 原始实现](v5_long/) · [5 日与 20 日风格数据及影子账户](b_ml_v2/) |
| 第 4.1、4.2 和 4.5 节，收益与排序 | [原始结果与中文图表](m6_explained/results/) · [修订稿配对检验及样本敏感性](../revision_reproducibility/statistics/) |
| 第 4.3 节及附录 D，M6 的收益来自哪里 | [20 日、5 日与 60 日的分解及共同起点实验](m6_explained/results/mechanism/) · [固定力度、动态与静态方向的对照](../revision_reproducibility/mechanisms/) |
| 正文图 2、附录 B 及图 4，最大修复力度 | [十档力度、净值、秩相关和持仓重合率](补充实验/01_最大修复力度/) · [正文图 2 的六市场净值](../revision_reproducibility/figure_data/figure_native_nav.png) |
| 附录 A 及图 3，起始日期 | [2022 年 3 月的十个随机起点](v25/start_dates/) · [B 和 M6_q 的平均净值原图](v25/start_dates/results/figure_start_dates.pdf) |
| 第 4.6 节及附录 C，观察窗口与更新频率 | [早期持续性研究](persistence/) · [修订稿的共同起点、季度更新与结算日检验](../revision_reproducibility/timing/) |
| 第 4.4 节及附录 D，风险、费用和执行 | [费用、风险和基准暴露](../revision_reproducibility/statistics/) · [交易容量与估值压力测试](../revision_reproducibility/execution/) · [共用账户回放引擎](v23_rank_quality/research_engine.py) |

在仓库根目录运行 `python revision_reproducibility/manuscript/build_revision_tables.py`，可用已发布的结果表重建论文的统计表。重新回测需要原始行情快照和 `runs/` 下的历史账户。本目录的 M6 资料包含论文主结果、机制分解，以及改变影子账户比较基准的对照实验。

文件清单记录发布副本的 SHA256。少量脚本、文档和核验记录使用可移植路径，原始运行记录中的校验值对应当时的版本。路径对照表同时给出两个版本的校验值。[发布文件清单](paper_files.sha256) · [路径对照表](publication_paths.csv) · [正文及附录的历史来源记录](../revision_reproducibility/historical_evidence/)
