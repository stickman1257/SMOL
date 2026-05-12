#!/usr/bin/env bash
# Quick training recipes for all four benchmarks.
# Usage: bash run.sh [cuda_device]
DEVICE=${1:-cuda:0}
SAVE=./experiment

# ── METR-LA ──────────────────────────────────────────────────────────────────
python train.py --model smol --data data/METR-LA --dataset metrla \
    --adjdata data/METR-LA/adj.npy --adjtype doubletransition \
    --device $DEVICE --save $SAVE --epochs 100 --patience 15

# ── PEMS-BAY ─────────────────────────────────────────────────────────────────
python train.py --model smol --data data/PEMS-BAY --dataset pemsbay \
    --adjdata data/PEMS-BAY/adj.npy --adjtype doubletransition \
    --device $DEVICE --save $SAVE --epochs 100 --patience 15

# ── PEMS04 ───────────────────────────────────────────────────────────────────
python train.py --model smol --data data/PEMS04 --dataset pems04 \
    --adjdata data/PEMS04/adj.npy --adjtype row_norm \
    --device $DEVICE --save $SAVE --epochs 100 --patience 15

# ── PEMS08 ───────────────────────────────────────────────────────────────────
python train.py --model smol --data data/PEMS08 --dataset pems08 \
    --adjdata data/PEMS08/adj.npy --adjtype row_norm \
    --device $DEVICE --save $SAVE --epochs 100 --patience 15
