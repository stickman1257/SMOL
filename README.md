# SMOL: Spatio-temporal Multi-graph Over Light

Official PyTorch implementation of **SMOL** — a traffic forecasting model that combines
**Residual Innovation Propagation Graph (RIPG)** and **context-adaptive spatial prior routing**
for accurate and efficient spatio-temporal prediction.

---

## Architecture Overview

```
Input [B, T, N, C]
    │
    ▼
PatchEmbedding  →  [B, P, N, D]
    │
    ▼  (×L blocks, shared MultiGraphBuilder called per block)
EncoderBlock
  ├─ TemporalExpert       Mamba SSM  +  NodeAdaptiveLowRank
  ├─ GraphPriorRouter     sparsemax routing [B, P, N, 4]
  ├─ MixHopDiffusion      K-hop per candidate, evidence-calibrated late fusion
  └─ ResidualShockProp    RIPG: shock graph on innovation ε = H − Ĥ
    │
    ▼
HorizonAwareDecoder  →  Prediction [B, H, N, C_out]
```

**Key design choices:**
- `MultiGraphBuilder` (shared) produces 4 candidates: `{A_fix, A_dyn, A_delay, A_sim}`
- Each `EncoderBlock` owns an independent `GraphPriorRouter` — routing evolves with depth
- RIPG builds a sparse shock graph from *innovations* only, not raw hidden states
- Topology gate `σ((τ−ρ)·s)` suppresses fixed-graph contribution on dense networks (τ=0.02)
- Training: `L = L_masked_MAE + λ_bal · KL(ū ‖ u) − λ_ent · H(w)`
- TTA: updates only `temperature + prior_bias` per block (stage 1)

---

## Installation

```bash
pip install -r requirements.txt
```

> `mamba-ssm` requires CUDA 11.6+ and a compatible GPU driver.

---

## Data Preparation

Place preprocessed files under `data/`:

```
data/
├── METR-LA/    train.npz  val.npz  test.npz  adj.npy
├── PEMS-BAY/   train.npz  val.npz  test.npz  adj.npy
├── PEMS04/     train.npz  val.npz  test.npz  adj.npy
└── PEMS08/     train.npz  val.npz  test.npz  adj.npy
```

Each `.npz` contains keys `x` `[samples, T, N, C]` and `y` `[samples, H, N, C]`.
`adj.npy` is a raw `[N, N]` float adjacency matrix (unnormalised).

---

## Training

```bash
# SMOL — all four benchmarks
bash run.sh cuda:0

# Single dataset
python train.py --model smol --data data/METR-LA --dataset metrla \
    --adjdata data/METR-LA/adj.npy --adjtype doubletransition

# Baselines
bash run_baselines.sh cuda:0
```

**Key arguments:**

| Argument | Default | Description |
|---|---|---|
| `--model` | — | `smol` or baseline name |
| `--adjtype` | `doubletransition` | `doubletransition` (METR-LA, PEMS-BAY) / `row_norm` (PEMS04, PEMS08) |
| `--d_model` | 32 | Hidden dimension |
| `--n_layers` | 3 | Number of encoder blocks |
| `--topk` | 20 | Top-K sparsification for learned graphs |
| `--d_state` | 64 | Mamba SSM state dimension |

---

## Datasets

| Dataset | Nodes | Adj density | Adj type |
|---|---|---|---|
| METR-LA | 207 | 0.054 | doubletransition |
| PEMS-BAY | 325 | 0.240 | doubletransition |
| PEMS04 | 307 | 0.002 | row_norm |
| PEMS08 | 170 | 0.005 | row_norm |

---

## Repository Structure

```
SMOL_v3/
├── models/
│   ├── smol.py          # SMOL — main model (RIPG + GraphPriorRouter)
│   ├── agcrn.py         # Baselines
│   ├── dcrnn.py
│   ├── gwnet.py
│   ├── megacrn.py
│   ├── mtgnn.py
│   ├── pdformer.py
│   ├── stgcn.py
│   ├── stid.py
│   └── stmamba.py
├── engine/
│   └── trainer.py       # Unified trainer for SMOL and baselines
├── data/
│   ├── dataloader.py
│   ├── adjacency.py
│   └── preprocess.py
├── utils/
│   └── metrics.py       # masked_mae, masked_mape, masked_rmse
├── config.py            # SMOLConfig dataclass
├── train.py             # Training entry point
├── run.sh               # Train SMOL on all four datasets
└── run_baselines.sh     # Train all baselines on METR-LA
```
