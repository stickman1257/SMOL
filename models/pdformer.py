"""
PDFormer: Propagation Delay-aware Dynamic Long-range Transformer (AAAI 2023).
Paper: "PDFormer: Propagation Delay-aware Dynamic Long-range Transformer
        for Traffic Flow Prediction"

Key innovations:
  1. Local Spatial Attention (LSA): delay-aware bias from k-hop adjacency
     - nodes k hops away receive a learnable attention bias, modelling the
       fact that traffic signals propagate with a delay proportional to distance
  2. Global Spatial Attention (GSA): standard all-to-all attention for
     long-range spatial dependencies not captured by the graph topology
  3. Temporal Self-Attention (TSA): transformer attention along the time axis

Interface matches every other baseline in this repo:
  forward(x, adj=None) -> [B, H, N, C_out]
  x: [B, T, N, C]
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Utility: k-hop distance matrix ────────────────────────────────────────────

def _compute_hop_dist(adj: torch.Tensor, k_hop: int) -> torch.Tensor:
    """
    Compute the shortest-path hop-distance matrix (BFS / matrix power).

    Args:
        adj   : [N, N] adjacency (binary or weighted; thresholded at 0)
        k_hop : maximum hops to track (distances > k_hop are capped)

    Returns:
        hop_dist [N, N] with integer distances 0..k_hop+1
    """
    N = adj.size(0)
    device = adj.device

    hop_dist = torch.full((N, N), k_hop + 1, dtype=torch.float, device=device)
    hop_dist.fill_diagonal_(0.0)

    A = (adj > 0).float()
    A_k = A.clone()
    for k in range(1, k_hop + 1):
        new = (A_k > 0) & (hop_dist == k_hop + 1)
        hop_dist[new] = float(k)
        if k < k_hop:
            A_k = torch.mm(A_k, A).clamp_(max=1.0)

    return hop_dist  # [N, N]


# ── Local Spatial Attention (delay-aware) ─────────────────────────────────────

class LocalSpatialAttention(nn.Module):
    """
    Multi-head spatial attention with learnable hop-distance bias.
    Each integer hop distance d ∈ {0, 1, …, k_hop+1} maps to a scalar bias
    parameter; the bias is added to the raw attention logits before softmax.
    This encourages the model to discount temporally-delayed signals from
    distant nodes.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float, k_hop: int):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.d_head  = d_model // n_heads
        self.scale   = self.d_head ** -0.5
        self.k_hop   = k_hop

        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

        # Learnable bias for each hop distance 0 … k_hop+1  (k_hop+2 values)
        self.hop_bias = nn.Parameter(torch.zeros(k_hop + 2))

    def forward(self, x: torch.Tensor, hop_dist: torch.Tensor | None) -> torch.Tensor:
        """
        x        : [B, N, d]
        hop_dist : [N, N] integer distances (optional)
        """
        B, N, d = x.shape

        Q = self.q(x).view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        K = self.k(x).view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        V = self.v(x).view(B, N, self.n_heads, self.d_head).transpose(1, 2)

        attn = (Q @ K.transpose(-2, -1)) * self.scale  # [B, H, N, N]

        if hop_dist is not None:
            # Map integer distances to learnable scalars
            idx  = hop_dist.long().clamp(0, self.k_hop + 1)   # [N, N]
            bias = self.hop_bias[idx]                          # [N, N]
            attn = attn + bias.unsqueeze(0).unsqueeze(0)       # broadcast over B, H

        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ V).transpose(1, 2).contiguous().view(B, N, d)
        return self.out_proj(out)


# ── Global Spatial Attention ───────────────────────────────────────────────────

class GlobalSpatialAttention(nn.Module):
    """Standard multi-head self-attention across the node dimension."""

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head  = d_model // n_heads
        self.scale   = self.d_head ** -0.5

        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.out_proj  = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, N, d]"""
        B, N, d = x.shape
        Q = self.q(x).view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        K = self.k(x).view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        V = self.v(x).view(B, N, self.n_heads, self.d_head).transpose(1, 2)

        attn = F.softmax((Q @ K.transpose(-2, -1)) * self.scale, dim=-1)
        attn = self.attn_drop(attn)
        out  = (attn @ V).transpose(1, 2).contiguous().view(B, N, d)
        return self.out_proj(out)


# ── Temporal Self-Attention ────────────────────────────────────────────────────

class TemporalAttention(nn.Module):
    """Standard multi-head self-attention along the temporal dimension."""

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head  = d_model // n_heads
        self.scale   = self.d_head ** -0.5

        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.out_proj  = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, d]"""
        B, T, d = x.shape
        Q = self.q(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        K = self.k(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        V = self.v(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        attn = F.softmax((Q @ K.transpose(-2, -1)) * self.scale, dim=-1)
        attn = self.attn_drop(attn)
        out  = (attn @ V).transpose(1, 2).contiguous().view(B, T, d)
        return self.out_proj(out)


# ── PDFormer Encoder Layer ─────────────────────────────────────────────────────

class PDFormerLayer(nn.Module):
    """
    One PDFormer encoder layer:
        x -> LSA (delay-aware) + GSA (global) -> fuse -> TSA -> FFN
    Each sub-layer uses Pre-LN + residual connection.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int,
                 dropout: float, k_hop: int):
        super().__init__()

        self.lsa = LocalSpatialAttention(d_model, n_heads, dropout, k_hop)
        self.gsa = GlobalSpatialAttention(d_model, n_heads, dropout)
        self.tsa = TemporalAttention(d_model, n_heads, dropout)

        # Learnable gate to fuse local and global spatial outputs
        self.spatial_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid(),
        )
        self.spatial_proj = nn.Linear(d_model * 2, d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

        self.norm_lsa = nn.LayerNorm(d_model)
        self.norm_gsa = nn.LayerNorm(d_model)
        self.norm_tsa = nn.LayerNorm(d_model)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor,
                hop_dist: torch.Tensor | None) -> torch.Tensor:
        """x: [B, T, N, d]"""
        B, T, N, d = x.shape

        # ── Spatial sub-layer (applied per timestep) ──────────────────
        x_s = x.reshape(B * T, N, d)

        lsa_out = self.lsa(self.norm_lsa(x_s), hop_dist)   # [BT, N, d]
        gsa_out = self.gsa(self.norm_gsa(x_s))              # [BT, N, d]

        # Gated fusion: gate ∈ (0,1) interpolates between local and global
        cat   = torch.cat([lsa_out, gsa_out], dim=-1)       # [BT, N, 2d]
        gate  = self.spatial_gate(cat)                      # [BT, N, d]
        fused = gate * lsa_out + (1 - gate) * gsa_out       # [BT, N, d]

        x = x + self.drop(fused).reshape(B, T, N, d)

        # ── Temporal sub-layer (applied per node) ─────────────────────
        x_t = x.permute(0, 2, 1, 3).reshape(B * N, T, d)
        x_t = x_t + self.drop(self.tsa(self.norm_tsa(x_t)))
        x   = x_t.reshape(B, N, T, d).permute(0, 2, 1, 3)  # [B, T, N, d]

        # ── Feed-forward sub-layer ────────────────────────────────────
        x = x + self.drop(self.ffn(self.norm_ffn(x)))

        return x


# ── Full PDFormer Model ────────────────────────────────────────────────────────

class PDFormer(nn.Module):
    """
    PDFormer: Propagation Delay-aware Dynamic Long-range Transformer.

    Paper default hyper-parameters (METR-LA / PEMS-BAY):
        d_model=64, n_heads=4, n_layers=3, d_ff=256, k_hop=3

    Args:
        num_nodes : number of graph nodes N
        in_dim    : input feature channels C
        out_dim   : output channels (1 for speed/flow)
        seq_len   : input sequence length T
        horizon   : prediction horizon H
        d_model   : hidden dimension
        n_heads   : attention heads
        n_layers  : number of encoder layers
        d_ff      : feed-forward intermediate dimension
        dropout   : dropout probability
        k_hop     : maximum hop distance for delay-aware bias (≥1)
    """

    def __init__(
        self,
        num_nodes: int,
        in_dim: int,
        out_dim: int,
        seq_len: int,
        horizon: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        d_ff: int = 256,
        dropout: float = 0.1,
        k_hop: int = 3,
    ):
        super().__init__()
        self.horizon  = horizon
        self.out_dim  = out_dim
        self.k_hop    = k_hop
        self.seq_len  = seq_len

        # Input projection
        self.input_proj = nn.Linear(in_dim, d_model)

        # Learnable temporal positional embedding
        self.pos_emb = nn.Parameter(torch.zeros(1, seq_len, 1, d_model))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

        # Encoder
        self.layers = nn.ModuleList([
            PDFormerLayer(d_model, n_heads, d_ff, dropout, k_hop)
            for _ in range(n_layers)
        ])
        self.out_norm = nn.LayerNorm(d_model)

        # Output head: flatten temporal dimension then project
        self.output_proj = nn.Sequential(
            nn.Linear(seq_len * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, horizon * out_dim),
        )

        # Cache for hop-distance matrix (recomputed only when adj changes)
        self._hop_dist: torch.Tensor | None = None
        self._adj_id: int | None = None

    # ------------------------------------------------------------------
    def _get_hop_dist(self, adj: torch.Tensor | None) -> torch.Tensor | None:
        """Lazy-compute and cache the hop-distance matrix."""
        if adj is None:
            return None
        adj_id = id(adj)
        if self._hop_dist is None or self._adj_id != adj_id:
            self._hop_dist = _compute_hop_dist(adj.detach(), self.k_hop)
            self._adj_id   = adj_id
        return self._hop_dist

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor, adj=None, **kwargs) -> torch.Tensor:
        """
        x   : [B, T, N, C]
        adj : [N, N] adjacency (optional)
        Returns [B, H, N, C_out]
        """
        B, T, N, C = x.shape

        hop_dist = self._get_hop_dist(adj)

        # Embed + positional encoding
        h = self.input_proj(x) + self.pos_emb  # [B, T, N, d]

        # Transformer encoder
        for layer in self.layers:
            h = layer(h, hop_dist)
        h = self.out_norm(h)                    # [B, T, N, d]

        # Decode: flatten time × d_model per node
        h = h.permute(0, 2, 1, 3).reshape(B, N, T * h.size(-1))  # [B, N, T*d]
        out = self.output_proj(h)                                   # [B, N, H*C_out]
        out = out.view(B, N, self.horizon, self.out_dim)
        return out.permute(0, 2, 1, 3)          # [B, H, N, C_out]
