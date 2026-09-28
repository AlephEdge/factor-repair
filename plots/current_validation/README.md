# 当前主图

公开主图 [`results/main_result.png`](../../results/main_result.png) 比较完整受约束 GP 修复因子 `F` 与原始因子 `A`：

- 中国合并 CSI300 与 CSI500；美国合并 S&P 500 与 Nasdaq-100；
- 每个国家内部的两个股票池先按日等权；
- 账户跨季度连续持仓，净收益已经包含交易成本；
- 零线表示与原始因子相同，向上表示修复后累计收益更高；
- 淡色竖线只标出季度边界。

用已导出的公开逐日结果重新画图：

```bash
.venv/bin/python plots/current_validation/plot.py \
  --input results/daily.csv \
  --output results/main_result.png
```

这张图来自参与方法开发的回放，不能当作独立样本外确认。
