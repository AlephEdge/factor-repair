# 数据准备

`data/` 中的行情、研究面板和缓存不提交到 Git。仓库只保留这份来源和构建说明。

实验通过 `factor_repair.data_provider.DataProvider` 统一取数，包含原始因子和辅助数据。`load()` 按市场、日期、因子及辅助列选择，返回分开的可见观测、结果标签和交易估值数据。已有面板因子已滞后一日并做截面排名，不等同于未经处理的原始行情；数据提供者不再自动修改或校准因子方向。

额外 CSV/parquet 来源通过 `source_table()` 按相对 `data/` 的路径读取，返回数据及来源哈希。原始行情另在 bars/vendor 等位置，不能因统一存放就将尚未发生的行情或事后修订值当作决策时可见输入。

## 已准备的数据

股票池为 S&P500、Nasdaq100、沪深300、科创50、上证50和中证1000。评估区间为2020年1月至2026年5月；科创50从2020年7月23日发布后开始。2026年第二季度只报告已发生的部分，不计入完整季度胜率。

日期和股票池记录在 `configs/unified_benchmark.json`。已有实验使用41个可观测的 Alpha158 五日因子；这些是目前准备好的数据与实验设置，不限制后续修复方法。

来源分别保留：

| 数据 | 来源 |
|---|---|
| 中国股票日线 | [Qlib社区2026-06-09快照](https://github.com/chenditc/investment_data/releases/download/2026-06-09/qlib_bin.tar.gz)，底层Tushare |
| 美国股票日线 | Yahoo Finance；缺失历史补充[公开Yahoo/Tiingo快照](https://github.com/Johnbrick123/sp500-data/releases/tag/snapshot-2026-10)、[FINSABER作者数据](https://huggingface.co/datasets/finsaber-team/FINSABER-reproduce)和[Dolt公开日线](https://www.dolthub.com/repositories/post-no-preference/stocks) |
| S&P500／Nasdaq100历史成员 | [index-constitution](https://github.com/unliftedq/index-constitution)，固定提交 `dd1604c5176176f6cf6418c2a4bab0277b51d4ff` |
| 沪深300／中证1000历史成员 | 上述固定Qlib快照的成员区间 |
| 上证50历史成员 | BaoStock历史查询；每周检查，发生变化的区间逐日补查 |
| 科创50历史成员 | 上交所初始名单及逐季度调整公告，重建后检查每期50只 |
| 中国指数基准 | BaoStock；科创50使用上交所公开日线接口 |

Qlib是统一格式，不代表所有市场来自同一家供应商。美股仍存在少量缺失历史和退市结算缺口；中国公开快照没有完整ST和停牌状态。每个面板的 `quality.json` 与回放的 `protocol.json` 保留这些限制，不能把回放完成写成数据已严格审计。

已有数据面板后，检查数据或复现已有条件修复实验：

```bash
.venv/bin/python scripts/run_b_study.py --check
.venv/bin/python scripts/run_b_study.py --resume
```

结果集中保存在 `runs/unified_six_markets/`，包含逐市场和汇总的每日账户、季度收益差、逐因子季度结果、选择记录和输入指纹。

## 从原始来源构建

中国社区压缩包放在 `data/vendor/qlib-cn-community-20260609/qlib_bin.tar.gz`，SHA256为 `3b1f6af8c73bf0ea30aee9c1d15ec5caf88e377f6201f53cd5d2fc7eba002afd`；解压后的 `features/`、`calendars/`、`instruments/` 放在同目录的 `extracted/` 中。

```bash
mkdir -p data/vendor/qlib-cn-community-20260609/extracted
curl -L 'https://github.com/chenditc/investment_data/releases/download/2026-06-09/qlib_bin.tar.gz' -o data/vendor/qlib-cn-community-20260609/qlib_bin.tar.gz
shasum -a 256 data/vendor/qlib-cn-community-20260609/qlib_bin.tar.gz
tar -xzf data/vendor/qlib-cn-community-20260609/qlib_bin.tar.gz -C data/vendor/qlib-cn-community-20260609/extracted
```

如果压缩包带有额外顶层目录，需要将其内部的数据目录移到上述 `extracted/`。

美国成员仓库固定到提交后构建共同成员格式；上证50和科创50单独恢复历史成员：

```bash
git clone https://github.com/unliftedq/index-constitution.git /tmp/quantaleph-constituents
git -C /tmp/quantaleph-constituents checkout dd1604c5176176f6cf6418c2a4bab0277b51d4ff
python scripts/prepare_unified_membership.py --us-repo /tmp/quantaleph-constituents
python scripts/fetch_sse50_membership.py
python scripts/fetch_sse_announcements.py
python scripts/build_star50_membership.py
python scripts/fetch_unified_data.py --markets sp500 nasdaq100
python scripts/fetch_unified_cn_benchmarks.py
```

美国公开补充文件保存为 `data/vendor/public_us_202610/prices.parquet` 和 `data/vendor/finsaber/price_only.csv`，分别从上表公开快照和 FINSABER 作者数据获取。来源与原始文件哈希保存在 `results/data_sources.json`；数据不随代码分发。补充后再构建面板：

```bash
python scripts/supplement_unified_us.py --snapshot data/vendor/public_us_202610/prices.parquet --finsaber data/vendor/finsaber/price_only.csv
python scripts/fetch_unified_us_dolt.py
python scripts/build_unified_panels.py
python scripts/reproduce.py --check
python scripts/reproduce.py --all
```

外部接口和修订可能变化，重新下载不保证字节完全相同。当前固定文件与成员版本见公开来源记录；新数据生成新指纹，必须重新回放。Dolt恢复检查请求前后提交一致，当前提交为 `61cu8ui3g7ashmr3873bsngosu7al4sg`。
