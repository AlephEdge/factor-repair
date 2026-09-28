# 数据准备

`data/` 中的行情、研究面板和缓存不提交到 Git。仓库只保留这份来源和构建说明。

## 中国：QuantaAlpha 作者快照

- 来源：[QuantaAlpha/qlib_csi300](https://huggingface.co/datasets/QuantaAlpha/qlib_csi300)
- 固定 revision：`d63bf5ba30d1d169023110377cbbe93a90a74e07`
- 文件：`cn_data.zip`
- SHA256：`233485a9035d5d0092736d336605f38474129f5c2673b8a00d046cc6e4e88542`
- 数据集卡标注许可：Apache-2.0

下载固定快照并核对哈希：

```bash
mkdir -p data/vendor/quantaalpha
curl -L \
  'https://huggingface.co/datasets/QuantaAlpha/qlib_csi300/resolve/d63bf5ba30d1d169023110377cbbe93a90a74e07/cn_data.zip' \
  -o data/vendor/quantaalpha/cn_data.zip
shasum -a 256 data/vendor/quantaalpha/cn_data.zip
```

构建 CSI300、CSI500 的研究面板：

```bash
.venv/bin/python scripts/build_research_data.py \
  --archive data/vendor/quantaalpha/cn_data.zip \
  --output data/research_cn_alpha158_3d5d10d_v3 \
  --start 2015-10-01 \
  --end 2025-12-31
```

中国实验使用 42 个 Alpha158 五日因子。构建器也保存 3 日和 10 日内部变体，当前正式修复仍以五日基础因子为起点。

这个快照是作者公开发布的数据，不是独立审计的交易所数据源。

## 美国：Qlib 公开日频快照

- 来源：[Qlib US example snapshot](https://github.com/SunsetWolf/qlib_dataset/releases/download/v2/qlib_data_us_1d_latest.zip)
- 文件：`qlib_data_us_1d_latest.zip`
- SHA256：`20e3283009784843dcfe690488bf3aa739e64159f1da51a9ec33dd3fb647187f`
- 快照日历：1999-12-31 至 2020-11-10
- 底层日线来源：Yahoo Finance

下载并核对哈希：

```bash
mkdir -p data/vendor/qlib-us-v2
curl -L \
  'https://github.com/SunsetWolf/qlib_dataset/releases/download/v2/qlib_data_us_1d_latest.zip' \
  -o data/vendor/qlib-us-v2/qlib_data_us_1d_latest.zip
shasum -a 256 data/vendor/qlib-us-v2/qlib_data_us_1d_latest.zip
```

构建 S&P 500 与 Nasdaq-100 研究面板：

```bash
.venv/bin/python scripts/build_qlib_us_data.py \
  --archive data/vendor/qlib-us-v2/qlib_data_us_1d_latest.zip \
  --output data/research_us_alpha158_common41_v1 \
  --markets sp500 nasdaq100 \
  --start 2000-01-01 \
  --end 2020-11-09
```

Yahoo 日线没有真实 VWAP，因此美国面板删除 `VWAP0`，使用 41 个中美共同可观察的 OHLCV 因子。公开快照缺少部分历史退市证券，且存在已记录的价格坏点；它只用于开发期跨市场压力测试。正式确认应换用 CRSP/WRDS 或其他包含完整历史成分和退市证券的数据。

## 检查

构建完成后执行：

```bash
.venv/bin/python scripts/reproduce.py --check
```

检查器会核对依赖和两套研究面板，并报告正式回放是否已经存在；它不会启动搜索。
