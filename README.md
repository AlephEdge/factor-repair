# Factor Repair

<a href="paper/factor-repair.pdf"><img align="right" width="188" src="paper/preview.png" alt="Open the Factor Repair paper"></a>

**Reweighting Stock Rankings by Liquidity and Volatility**

Hao Zhang · Tairan Wang · Jiahe Xing · Fred Sun<br>
AlephEdge · December 2026

**[Read the paper](paper/factor-repair.pdf)** · [BibTeX](paper/citation.bib) · [Replication guide](code/README.md)

We compare five ways to adjust 41 stock rankings across six US and Chinese equity indices. With Multiscale Gating, the original and adjusted rankings had a mean Spearman correlation of **0.976**. Their target lists shared **84%** of names, yet the portfolios held only **51%** in common.

<br clear="right">

## Reproduce the results

Run these commands from the repository root with Python 3.11.

```sh
python -m pip install -r code/requirements.txt
python code/reproduce.py
```

The script writes Tables 2–22 and Figures 1–6 to `code/output/` using the included research records. Table 1 defines the [five rules](code/factor_repair/replay.py). Table 17 uses archived order-size statistics. The [replication guide](code/README.md) explains how to rerun the strategies with your own market data.

[All rights reserved](code/LICENSE) · [Third-party notices](code/THIRD_PARTY_NOTICES.md)
