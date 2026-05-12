"""
DCRNN: Diffusion Convolutional Recurrent Neural Network (ICLR 2018).
Bidirectional diffusion graph conv + GRU encoder-decoder.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiffusionConv(nn.Module):
    """Bidirectional K-hop diffusion convolution."""
    def __init__(self, c_in: int, c_out: int, K: int = 2):
        super().__init__()
        self.K = K
        n_supports = 2 * K + 1  # 2 directions x K hops + identity
        self.weight = nn.Parameter(torch.randn(n_supports * c_in, c_out) * 0.02)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: [B, N, c_in]  adj: [N, N]
        # P_fwd = D_O^{-1} A  (out-degree row normalise)
        # P_bwd = D_I^{-1} A^T  (in-degree = row sum of A^T)
        N = adj.size(0)
        P_fwd = adj / adj.sum(-1).clamp(min=1e-8).unsqueeze(-1)
        adj_t = adj.t().contiguous()
        P_bwd = adj_t / adj_t.sum(-1).clamp(min=1e-8).unsqueeze(-1)

        outs = [x]
        for P in [P_fwd, P_bwd]:
            Pk = x
            for _ in range(self.K):
                Pk = torch.einsum("ij,bjc->bic", P, Pk)
                outs.append(Pk)

        h = torch.cat(outs, dim=-1)          # [B, N, (2K+1)*c_in]
        return torch.einsum("bni,io->bno", h, self.weight)


class DCGRUCell(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int, K: int):
        super().__init__()
        self.hid_dim = hid_dim
        self.gate_conv   = DiffusionConv(in_dim + hid_dim, 2 * hid_dim, K)
        self.update_conv = DiffusionConv(in_dim + hid_dim, hid_dim, K)

    def forward(self, x: torch.Tensor, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        xh = torch.cat([x, h], dim=-1)
        zr = torch.sigmoid(self.gate_conv(xh, adj))
        z, r = zr.chunk(2, dim=-1)
        hc = torch.tanh(self.update_conv(torch.cat([x, r * h], dim=-1), adj))
        return z * h + (1 - z) * hc


class DCRNN(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        in_dim: int,
        out_dim: int,
        horizon: int,
        hid_dim: int = 64,
        n_layers: int = 2,
        K: int = 2,
        teacher_forcing_ratio: float = 0.5,
    ):
        super().__init__()
        self.horizon = horizon
        self.out_dim = out_dim
        self.n_layers = n_layers
        self.hid_dim = hid_dim
        self.teacher_forcing_ratio = teacher_forcing_ratio

        self.encoder = nn.ModuleList([
            DCGRUCell(in_dim if i == 0 else hid_dim, hid_dim, K)
            for i in range(n_layers)
        ])
        self.decoder = nn.ModuleList([
            DCGRUCell(out_dim if i == 0 else hid_dim, hid_dim, K)
            for i in range(n_layers)
        ])
        self.out_proj = nn.Linear(hid_dim, out_dim)
        self._identity_adj = None

    def _get_adj(self, adj, N, device):
        if adj is not None:
            return adj
        if self._identity_adj is None or self._identity_adj.size(0) != N:
            self._identity_adj = torch.eye(N, device=device)
        return self._identity_adj

    def forward(self, x: torch.Tensor, adj=None, y: torch.Tensor = None, **kwargs) -> torch.Tensor:
        # x: [B, T, N, C]  y (optional for teacher forcing): [B, H, N, C_out]
        B, T, N, C = x.shape
        adj = self._get_adj(adj, N, x.device)

        # encode
        h = [torch.zeros(B, N, self.hid_dim, device=x.device) for _ in range(self.n_layers)]
        for t in range(T):
            inp = x[:, t, :, :]
            for i, cell in enumerate(self.encoder):
                h[i] = cell(inp if i == 0 else h[i - 1], h[i], adj)

        # decode
        outputs = []
        dec_in = torch.zeros(B, N, self.out_dim, device=x.device)
        use_tf = self.training and y is not None and self.teacher_forcing_ratio > 0

        for t in range(self.horizon):
            for i, cell in enumerate(self.decoder):
                h[i] = cell(dec_in if i == 0 else h[i - 1], h[i], adj)
            out = self.out_proj(h[-1])   # [B, N, C_out]
            outputs.append(out)

            if use_tf and torch.rand(1).item() < self.teacher_forcing_ratio:
                dec_in = y[:, t, :, :]
            else:
                dec_in = out.detach()

        out = torch.stack(outputs, dim=1)   # [B, H, N, C_out]
        return out
