#!/bin/sh
# v5_long batch (six-dimension momentum rule, no machine learning): 60-day ranks and levels,
# the liq60/vol60 shadow accounts (checked against b_ml_v2), the two weight versions (m6_q
# quarterly, m6_s smoothed daily), four replays and two reports.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
DIR=possible_dir/v5_long

[ -f runs/v5_long/raw/csi1000_level.parquet ] || $PY $DIR/raw_features.py
$PY $DIR/shadow.py --check
[ -f runs/v5_long/shadow/csi1000.parquet ] || $PY $DIR/shadow.py
for tag in m6_q m6_s m2_q; do
    $PY $DIR/train.py --tag $tag
done
for tag in m6_q m6_s combo_m6_q combo_m6_s m2_q; do
    $PY $DIR/replay.py --tag $tag --resume
done
$PY $DIR/replay.py --report m6_q m6_s --name m6
$PY $DIR/replay.py --report combo_m6_q combo_m6_s --name m6_combo
$PY $DIR/replay.py --report m2_q m6_q --name m2_vs_m6
echo V5_MOMENTUM_DONE
