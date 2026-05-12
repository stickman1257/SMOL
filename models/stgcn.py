"""
STGCN: Spatio-Temporal Graph Convolutional Networks (IJCAI 2018).
Sandwich: [temporal gated conv → graph conv → temporal gated conv] × n + output.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalGatedConv(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel_size: int, dropout: float = 0.0):
        super().__init__()
        # gated: output = tanh(W_1 x) * sigmoid(W_2 x)
        self.conv = nn.Conv2d(c_in, 2 * c_out, (1, kernel_size))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C_in, N, T]
        h = self.drop(self.conv(x))           # [B, 2*C_out, N, T']
        h1, h2 = h.chunk(2, dim=1)
        return torch.tanh(h1) * torch.sigmoid(h2)


class ChebGCN(nn.Module):
    """Chebyshev polynomial graph convolution (K=3)."""
    def __init__(self, c_in: int, c_out: int, K: int = 3):
        super().__init__()
        self.K = K
        self.lin = nn.Linear(K * c_in, c_out)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: [B, N, C]   adj: [N, N]
        N = adj.size(0)
        # normalized laplacian
        D = adj.sum(dim=-1)
        D_inv_sqrt = D.pow(-0.5)
        D_inv_sqrt[D_inv_sqrt == float("inf")] = 0.0
        L = torch.eye(N, device=adj.device) - D_inv_sqrt.unsqueeze(-1) * adj * D_inv_sqrt.unsqueeze(-2)
        lambda_max = 2.0
        L_tilde = 2 * L / lambda_max - torch.eye(N, device=adj.device)

        Tx0 = x
        Tx1 = torch.einsum("ij,bjc->bic", L_tilde, x)
        out = [Tx0, Tx1]
        for _ in range(2, self.K):
            Tx2 = 2 * torch.einsum("ij,bjc->bic", L_tilde, Tx1) - Tx0
            out.append(Tx2)
            Tx0, Tx1 = Tx1, Tx2

        out = torch.cat(out[:self.K], dim=-1)  # [B, N, K*C]
        return torch.relu(self.lin(out))        # [B, N, C_out]


class STBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel_size: int, K: int, dropout: float):
        super().__init__()
        self.tconv1 = TemporalGatedConv(c_in, c_out, kernel_size, dropout)
        self.sgcn    = ChebGCN(c_out, c_out, K)
        self.tconv2  = TemporalGatedConv(c_out, c_out, kernel_size, dropout)
        self.norm    = nn.LayerNorm(c_out)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: [B, C_in, N, T]
        h = self.tconv1(x)                             # [B, C_out, N, T']
        B, C, N, T = h.shape
        h = h.permute(0, 3, 2, 1).reshape(B * T, N, C)
        h = self.sgcn(h, adj)                          # [B*T, N, C_out]
        h = h.reshape(B, T, N, C).permute(0, 3, 2, 1) # [B, C_out, N, T']
        h = self.tconv2(h)                             # [B, C_out, N, T'']
        h = self.norm(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return h


class STGCN(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        in_dim: int,
        out_dim: int,
        seq_len: int,
        horizon: int,
        d_model: int = 64,
        n_blocks: int = 2,
        kernel_size: int = 3,
        K: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.horizon = horizon
        self.out_dim = out_dim

        self.start_conv = nn.Conv2d(in_dim, d_model, (1, 1))
        self.blocks = nn.ModuleList([
            STBlock(d_model, d_model, kernel_size, K, dropout)
            for _ in range(n_blocks)
        ])
        # output block: temporal conv -> linear
        shrink = kernel_size - 1
        out_T = seq_len - n_blocks * 2 * shrink
        if out_T < 1:
            out_T = 1
        self.out_T = out_T
        self.head = nn.Sequential(
            TemporalGatedConv(d_model, d_model, 1),
            nn.Flatten(start_dim=2),
        )
        self.fc = nn.Linear(d_model * out_T if out_T > 1 else d_model, horizon * out_dim)

    def forward(self, x: torch.Tensor, adj=None, **kwargs) -> torch.Tensor:
        B, T, N, C = x.shape
        if adj is None:
            adj = torch.eye(N, device=x.device)

        x = x.permute(0, 3, 2, 1)       # [B, C, N, T]
        x = self.start_conv(x)          # [B, d_model, N, T]

        for blk in self.blocks:
            if x.size(-1) < 3:
                break
            x = blk(x, adj)

        x = x.permute(0, 2, 3, 1)       # [B, N, T, d]
        x = x.reshape(B, N, -1)         # [B, N, T*d]
        out = self.fc(x)                 # [B, N, H*C_out]
        return out.view(B, N, self.horizon, self.out_dim).permute(0, 2, 1, 3)
