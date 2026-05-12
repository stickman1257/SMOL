"""SMOL model configuration (v3 / final)."""

from dataclasses import dataclass, field
from typing import List


@dataclass
class SMOLConfig:
    # ── Data ──────────────────────────────────────────────────────────────────
    c_in:      int = 2
    c_out:     int = 1
    num_nodes: int = 207
    seq_len:   int = 12
    horizon:   int = 12

    # ── Model size ────────────────────────────────────────────────────────────
    d_model:  int   = 32
    n_layers: int   = 3
    dropout:  float = 0.0

    # ── Mamba SSM ─────────────────────────────────────────────────────────────
    d_state: int = 64
    d_conv:  int = 4
    expand:  int = 2

    # ── Graph candidates ──────────────────────────────────────────────────────
    topk:         int   = 20
    mixhop_K:     int   = 3
    mixhop_alpha: float = 0.05
    mixhop_bidir: bool  = True
    graph_delay:  int   = 3

    # ── RIPG (Residual Shock Propagation) ─────────────────────────────────────
    shock_topk:              int   = 20
    shock_topology_tau:      float = 0.02   # density threshold for topology gate
    shock_topology_sharpness: float = 120.0
    shock_scale_init:        float = 0.08
    shock_memory_slots:      int   = 24
    shock_memory_scale_init: float = 0.05

    # ── Evidence-calibrated routing ───────────────────────────────────────────
    evidence_prior_strength:  float = 1.0
    evidence_beta_init:       float = 0.10
    dense_graph_prior_init:   List[float] = field(
        default_factory=lambda: [1.5, 0.6, 0.4, 1.8]
    )

    # ── Patch embedding ───────────────────────────────────────────────────────
    patch_len: int = 4
    stride:    int = 2

    # ── Node-adaptive low-rank adapter ────────────────────────────────────────
    adapter_rank:   int   = 4
    path_step_init: List[float] = field(default_factory=lambda: [1.0, 1.0])

    # ── Training regularisation ───────────────────────────────────────────────
    balance_weight:       float = 0.01   # KL load-balance loss weight
    train_entropy_weight: float = 0.005  # entropy maximisation during training

    def __post_init__(self):
        self.topk       = min(self.topk,       self.num_nodes - 1)
        self.shock_topk = min(self.shock_topk, self.num_nodes - 1)
