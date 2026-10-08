# 当前主图

唯一维护的一组主图是[六市场季度收益差](../../results/main_result.png)。六个面板分别报告各股票池；零线是原因子，曲线是简单修复和完整 GP 修复相对原因子的当季净收益差。2026Q2只到五月。

```bash
python plots/current_validation/plot_unified.py
```

默认读取 `results/quarterly.csv`，生成 `results/main_result.png` 和同名 SVG。
