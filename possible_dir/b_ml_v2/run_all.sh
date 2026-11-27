#!/bin/sh
# Full B_ml v2 batch: raw short-term features, shadow accounts, the two style models, the
# model choice for the combination, three replays and the comparison with B.
# Rerunnable: raw/shadow are built once and replays skip markets whose inputs are unchanged.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
DIR=possible_dir/b_ml_v2

[ -f runs/b_ml_v2/raw/csi1000_market.parquet ] || $PY $DIR/raw_features.py
[ -f runs/b_ml_v2/shadow/csi1000.parquet ] || $PY $DIR/shadow.py
$PY $DIR/train.py --model s0
$PY $DIR/train.py --model s1 --choose
for tag in s0 s1 combo; do
    $PY $DIR/replay.py --tag $tag --resume
done
$PY $DIR/replay.py --report s0 s1 combo
