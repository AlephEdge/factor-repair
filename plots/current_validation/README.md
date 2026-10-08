# 当前主图

唯一维护的一组主图是[六市场累计净收益对比](../../results/main_result.png)。灰色虚线是原始因子，青色实线是完整修复；纵轴用收益百分比，填色表示两者的差距。标题标明最终改善多少个百分点，正文表格保留简单修复与 GP 的消融。

各面板使用自己的百分比刻度，不直接按线高比较不同市场。曲线是连续账户每日复利后取季度末值，2026Q2只到五月。科创50从发布日起。

```bash
python plots/current_validation/plot_unified.py
```

默认读取 `results/daily.csv`，生成 `results/main_result.png` 和同名 SVG。
