"""
AGCRN: Adaptive Graph Convolutional Recurrent Network (NeurIPS 2020).
Node Adaptive Parameter Learning + GRU with adaptive graph conv.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class AVWGCN(nn.Module):
    """Adaptive View-Weighted Graph Convolution."""
    def __init__(self, dim_in: int, dim_out: int, cheb_k: int, embed_dim: int):
        super().__init__()
        self.cheb_k = cheb_k
        # node-adaptive weight matrices: E @ theta -> [N, dim_in*cheb_k, dim_out]
        self.weights_pool = nn.Parameter(torch.FloatTensor(embed_dim, cheb_k * dim_in, dim_out))
        self.bias_pool    = nn.Parameter(torch.FloatTensor(embed_dim, dim_out))
        nn.init.xavier_uniform_(self.weights_pool)
        nn.init.zeros_(self.bias_pool)

    def forward(self, x: torch.Tensor, node_emb: torch.Tensor) -> torch.Tensor:
        # x: [B, N, dim_in]   node_emb: [N, embed_dim]
        N = node_emb.size(0)
        # build adaptive adj
        support = F.softmax(F.relu(node_emb @ node_emb.T), dim=-1)  # [N, N]

        # Chebyshev supports
        support_set = [torch.eye(N, device=x.device), support]
        for _ in range(2, self.cheb_k):
            support_set.append(2 * support @ support_set[-1] - support_set[-2])

        # node-specific weights
        weights = torch.einsum("nd,dkm->nkm", node_emb, self.weights_pool)  # [N, cheb_k*dim_in, dim_out]
        bias    = torch.einsum("nd,dm->nm", node_emb, self.bias_pool)        # [N, dim_out]

        x_g = torch.cat(
            [torch.einsum("ij,bjk->bik", sup, x) for sup in support_set], dim=-1
        )  # [B, N, cheb_k*dim_in]

        x_gconv = torch.einsum("bni,nio->bno", x_g, weights) + bias
        return x_gconv  # [B, N, dim_out]


class AGCRNCell(nn.Module):
    def __init__(self, num_nodes: int, in_dim: int, hid_dim: int, cheb_k: int, embed_dim: int):
        super().__init__()
        self.hid_dim = hid_dim
        self.gate = AVWGCN(in_dim + hid_dim, 2 * hid_dim, cheb_k, embed_dim)
        self.update = AVWGCN(in_dim + hid_dim, hid_dim, cheb_k, embed_dim)

    def forward(self, x: torch.Tensor, h: torch.Tensor, node_emb: torch.Tensor) -> torch.Tensor:
        # x: [B, N, in_dim]  h: [B, N, hid_dim]
        xh = torch.cat([x, h], dim=-1)
        zr = torch.sigmoid(self.gate(xh, node_emb))   # [B, N, 2*hid_dim]
        z, r = zh = zr.chunk(2, dim=-1)
        hc = torch.tanh(self.update(torch.cat([x, r * h], dim=-1), node_emb))
        return z * h + (1 - z) * hc


class AGCRN(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        in_dim: int,
        out_dim: int,
        horizon: int,
        hid_dim: int = 64,
        n_layers: int = 2,
        cheb_k: int = 2,
        embed_dim: int = 10,
    ):
        super().__init__()
        self.horizon = horizon
        self.out_dim = out_dim
        self.n_layers = n_layers
        self.hid_dim = hid_dim

        self.node_emb = nn.Parameter(torch.randn(num_nodes, embed_dim))

        self.encoder = nn.ModuleList([
            AGCRNCell(num_nodes, in_dim if i == 0 else hid_dim, hid_dim, cheb_k, embed_dim)
            for i in range(n_layers)
        ])

        self.head = nn.Linear(hid_dim, horizon * out_dim)

    def forward(self, x: torch.Tensor, adj=None, **kwargs) -> torch.Tensor:
        # x: [B, T, N, C]
        B, T, N, C = x.shape
        h = [torch.zeros(B, N, self.hid_dim, device=x.device) for _ in range(self.n_layers)]

        for t in range(T):
            inp = x[:, t, :, :]  # [B, N, C]
            for i, cell in enumerate(self.encoder):
                h[i] = cell(inp if i == 0 else h[i - 1], h[i], self.node_emb)

        out = self.head(h[-1])                          # [B, N, H*C_out]
        out = out.view(B, N, self.horizon, self.out_dim)
        return out.permute(0, 2, 1, 3)                  # [B, H, N, C_out]
