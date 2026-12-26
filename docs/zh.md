# 因子修复

**根据流动性与波动率调整股票排名**

[阅读英文论文（PDF，22 页）](../paper/factor-repair.pdf) · [引用格式](../paper/citation.bib) · [English](../README.md)

Hao Zhang、Tairan Wang、Jiahe Xing、Fred Sun，AlephEdge，2026 年 12 月。

原始因子和多尺度门控的每日排名相关系数平均达到 0.976，目标股票名单重合 84%，实际持仓却只重合 51%。以纳斯达克 100 为例，第 20 名和第 21 名互换就会改变买入名单。每天主动卖出的股票数量有限，短暂的排名变化因而可能长期影响持仓。

## 复算论文结果

在仓库根目录使用 Python 3.10 或更新版本。下面两条命令只需要 Python 标准库和随仓库提供的账户记录。

```bash
python scripts/reproduce.py
python scripts/reproduce.py --output build/tables
```

第一条命令打印并校验主要结果。第二条额外导出七张 CSV 表。[数据说明](../results/README.md)列出了每张表的字段和计算口径。

| 修复方法 | 月均净收益相对原始因子的变化 | 领先月数（共 46 个月） |
|:--|--:|--:|
| 单条件门控 | +0.093 个百分点 | 24 |
| 多尺度门控 | +0.262 个百分点 | 31 |
| 高分封顶 | +0.064 个百分点 | 26 |
| 高分折返 | +0.093 个百分点 | 28 |
| 相关成分收缩 | +0.053 个百分点 | 26 |

2022 年 7 月至 2026 年 4 月，先在每个指数内计算扣费后的月收益差，再对标普 500、纳斯达克 100、沪深 300、科创 50、上证 50 和中证 1000 等权平均。标普 500 和科创 50 的多尺度门控改善接近零。研究在开发时已经使用过这些月份，独立前瞻验证仍待完成。

[全期累计净收益表](../results/full_period_table.csv)覆盖 2020 年至 2026 年 5 月，科创 50 从 2020 年 7 月 24 日起算。全期与 46 个月的结果来自两套账户存档。两者在重合日期的差异见导出的 `archive_difference.csv`。

## 运行代码

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install ".[figures,replay,test]"
python scripts/demo.py
python scripts/replay.py --check-inputs
python scripts/figures.py
python -m pytest -q
```

- [合成数据示例](../scripts/demo.py)用 30 只模拟股票、41 个因子和已归档的纳斯达克 100 门控参数，展示五种修复怎样影响选股。
- [因子计算](factors.md)说明原始行情、股票池、前一日信息和因子方向的处理。
- [图表脚本](../scripts/figures.py)在 `build/figures/` 生成六幅论文插图，并核对两组区间估计。
- [统一回测](replay.md)需要自备逐股行情和研究面板。该实现用于后续统一回放，数值可能与论文存档有差异。

原创论文与代码保留所有权利。详见[权利声明](../LICENSE)及[第三方许可](../THIRD_PARTY_NOTICES.md)。如需转载或复用，请联系[通讯作者 Fred Sun](mailto:fred@alephedge.com)。
