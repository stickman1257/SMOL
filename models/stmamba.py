"""
ST-Mamba: Spatial-Temporal Mamba baseline.
Temporal SSM (Mamba) + adaptive GCN stacked in alternating blocks.
Falls back to a pure SSM (no mamba_ssm installed) with a causal Conv1d approximation.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Mamba block (real or fallback) ────────────────────────────────────────────

class _DeviceAdaptiveMamba(nn.Module):
    """
    Uses real Mamba (CUDA) when input is on GPU, falls back to CausalSSMProxy on CPU.
    This allows CPU testing while preserving GPU performance at training time.
    """
    def __init__(self, d_model: int, d_state: int, d_conv: int, expand: int):
        super().__init__()
        self.proxy = _CausalSSMProxy(d_model, d_conv)
        self._mamba = None
        try:
            from mamba_ssm.modules.mamba_simple import Mamba
            self._mamba = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        except ImportError:
            pass  # proxy only

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._mamba is not None and x.is_cuda:
            return self._mamba(x)
        return self.proxy(x)


def _try_mamba(d_model, d_state=16, d_conv=4, expand=2):
    return _DeviceAdaptiveMamba(d_model, d_state, d_conv, expand)


class _CausalSSMProxy(nn.Module):
    """Lightweight causal conv approximation when mamba_ssm is unavailable."""
    def __init__(self, d_model: int, kernel: int = 4):
        super().__init__()
        self.dw = nn.Conv1d(d_model, d_model, kernel, padding=kernel - 1, groups=d_model)
        self.gate = nn.Linear(d_model, d_model * 2)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        res = x
        h = x.permute(0, 2, 1)             # [B, D, T]
        h = self.dw(h)[..., :x.size(1)]    # causal crop
        h = h.permute(0, 2, 1)             # [B, T, D]
        g, v = self.gate(h).chunk(2, dim=-1)
        return self.proj(torch.sigmoid(g) * v) + res


# ── Adaptive spatial graph conv ───────────────────────────────────────────────

class AdaptiveGraphConv(nn.Module):
    def __init__(self, d_model: int, num_nodes: int, emb_dim: int = 10, K: int = 2):
        super().__init__()
        self.K = K
        self.e1 = nn.Parameter(torch.randn(num_nodes, emb_dim))
        self.e2 = nn.Parameter(torch.randn(emb_dim, num_nodes))
        self.proj = nn.Linear((K + 1) * d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, adj=None) -> torch.Tensor:
        # x: [B, N, D]
        A = F.softmax(F.relu(self.e1 @ self.e2), dim=-1)   # [N, N]
        if adj is not None:
            A = 0.5 * A + 0.5 * adj

        outs = [x]
        h = x
        for _ in range(self.K):
            h = torch.einsum("ij,bjd->bid", A, h)
            outs.append(h)

        return self.norm(self.proj(torch.cat(outs, dim=-1)) + x)


# ── ST-Mamba Block ─────────────────────────────────────────────────────────────

class STMambaBlock(nn.Module):
    """
    [B, T, N, D] -> temporal Mamba (across T) -> spatial GCN (across N) -> [B, T, N, D]
    """
    def __init__(self, d_model: int, num_nodes: int, d_state: int, d_conv: int,
                 expand: int, emb_dim: int, dropout: float):
        super().__init__()
        self.t_norm = nn.LayerNorm(d_model)
        self.s_norm = nn.LayerNorm(d_model)
        self.mamba  = _try_mamba(d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.gcn    = AdaptiveGraphConv(d_model, num_nodes, emb_dim=emb_dim)
        self.drop   = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj=None) -> torch.Tensor:
        # x: [B, T, N, D]
        B, T, N, D = x.shape

        # ── temporal: process each node independently ──────────────────
        xt = self.t_norm(x).reshape(B * N, T, D)
        xt = self.mamba(xt).reshape(B, T, N, D)
        x  = x + self.drop(xt)

        # ── spatial: process each time step independently ──────────────
        xs = self.s_norm(x).reshape(B * T, N, D)
        adj_bt = adj  # [N, N] shared across batch/time
        xs = self.gcn(xs, adj_bt).reshape(B, T, N, D)
        x  = x + self.drop(xs)

        return x


# ── Full Model ─────────────────────────────────────────────────────────────────

class STMamba(nn.Module):
    """
    ST-Mamba:
      PatchEmbedding -> stack of STMambaBlock -> flat decoder
    """

    def __init__(
        self,
        num_nodes: int,
        in_dim: int,
        out_dim: int,
        horizon: int,
        seq_len: int = 12,
        d_model: int = 64,
        n_layers: int = 3,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        patch_len: int = 4,
        stride: int = 2,
        emb_dim: int = 10,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.horizon  = horizon
        self.out_dim  = out_dim

        # patch projection
        self.patch_proj = nn.Conv1d(in_dim, d_model, kernel_size=patch_len, stride=stride)
        num_patches = (seq_len - patch_len) // stride + 1
        self.num_patches = num_patches

        self.node_emb = nn.Parameter(torch.randn(num_nodes, d_model) * 0.02)
        self.pos_emb  = nn.Parameter(torch.randn(num_patches, d_model) * 0.02)
        self.in_norm  = nn.LayerNorm(d_model)

        self.blocks = nn.ModuleList([
            STMambaBlock(d_model, num_nodes, d_state, d_conv, expand, emb_dim, dropout)
            for _ in range(n_layers)
        ])

        in_dec = num_patches * d_model
        self.decoder = nn.Sequential(
            nn.LayerNorm(in_dec),
            nn.Linear(in_dec, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, horizon * out_dim),
        )

    def forward(self, x: torch.Tensor, adj=None, **kwargs) -> torch.Tensor:
        # x: [B, T, N, C]
        B, T, N, C = x.shape

        # patch embedding: process each node's time series
        xr = x.permute(0, 2, 3, 1).reshape(B * N, C, T)    # [B*N, C, T]
        h  = self.patch_proj(xr)                             # [B*N, D, P]
        P  = h.size(-1)
        h  = h.reshape(B, N, -1, P).permute(0, 3, 1, 2)     # [B, P, N, D]

        h = h + self.node_emb.unsqueeze(0).unsqueeze(0)
        h = h + self.pos_emb[:P].unsqueeze(0).unsqueeze(2)
        h = self.in_norm(h)                                  # [B, P, N, D]

        for blk in self.blocks:
            h = blk(h, adj)                                  # [B, P, N, D]

        # decode: flatten patches per node
        z = h.permute(0, 2, 1, 3).reshape(B, N, P * h.size(-1))  # [B, N, P*D]
        out = self.decoder(z)                                       # [B, N, H*C_out]
        return out.view(B, N, self.horizon, self.out_dim).permute(0, 2, 1, 3)
