#!/usr/bin/env bash
# Train all baselines on METR-LA for comparison.
# Usage: bash run_baselines.sh [cuda_device]
DEVICE=${1:-cuda:0}
SAVE=./experiment
DATA=data/METR-LA
ADJ=data/METR-LA/adj.npy

for MODEL in stid gwnet mtgnn agcrn stgcn dcrnn megacrn stmamba pdformer; do
    echo "=== Training $MODEL ==="
    python train.py --model $MODEL --data $DATA --dataset metrla \
        --adjdata $ADJ --device $DEVICE --save $SAVE --epochs 100 --patience 15
done
