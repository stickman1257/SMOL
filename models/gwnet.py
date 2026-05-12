"""
Graph WaveNet (IJCAI 2019) - faithful compact implementation.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class GCN(nn.Module):
    """2-hop graph convolution."""
    def __init__(self, c_in: int, c_out: int, dropout: float, support_len: int = 3, order: int = 2):
        super().__init__()
        self.order = order
        c_in_total = (order * support_len + 1) * c_in
        self.lin = nn.Linear(c_in_total, c_out, bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, support: list[torch.Tensor]) -> torch.Tensor:
        # x: [B, C, N, T_seq]
        out = [x]
        for a in support:
            # a: [N, N]
            x1 = torch.einsum("ij,bcjt->bcit", a, x)
            out.append(x1)
            for _ in range(self.order - 1):
                x1 = torch.einsum("ij,bcjt->bcit", a, x1)
                out.append(x1)
        h = torch.cat(out, dim=1)   # [B, (1+K*support_len)*C, N, T_seq]
        h = self.lin(h.permute(0, 3, 2, 1))  # [B, T, N, c_out]
        return self.dropout(h).permute(0, 3, 2, 1)  # [B, c_out, N, T]


class WaveNetLayer(nn.Module):
    def __init__(self, residual_channels: int, dilation_channels: int, skip_channels: int,
                 gcn_depth: int, dropout: float, support_len: int, dilation: int = 1, kernel_size: int = 2):
        super().__init__()
        self.filter_conv = nn.Conv2d(residual_channels, dilation_channels, (1, kernel_size), dilation=(1, dilation))
        self.gate_conv   = nn.Conv2d(residual_channels, dilation_channels, (1, kernel_size), dilation=(1, dilation))
        self.gcn = GCN(dilation_channels, residual_channels, dropout, support_len=support_len, order=gcn_depth)
        self.skip_conv = nn.Conv2d(dilation_channels, skip_channels, (1, 1))
        self.residual_conv = nn.Conv2d(residual_channels, residual_channels, (1, 1))
        self.bn = nn.BatchNorm2d(residual_channels)
        self.receptive_field = dilation * (kernel_size - 1)

    def forward(self, x: torch.Tensor, support: list[torch.Tensor]):
        # x: [B, C, N, T]
        residual = x
        f = torch.tanh(self.filter_conv(x))
        g = torch.sigmoid(self.gate_conv(x))
        h = f * g  # [B, dilation_channels, N, T']

        skip = self.skip_conv(h)
        h = self.gcn(h, support)      # [B, residual_channels, N, T']
        h = h + self.residual_conv(residual[:, :, :, -h.size(-1):])
        h = self.bn(h)
        return h, skip


class GraphWaveNet(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        in_dim: int,
        out_dim: int,
        horizon: int,
        residual_channels: int = 32,
        dilation_channels: int = 32,
        skip_channels: int = 256,
        end_channels: int = 512,
        dropout: float = 0.3,
        gcn_depth: int = 2,
        layers: int = 8,
        blocks: int = 1,
        kernel_size: int = 2,
        adaptive_adj: bool = True,
        emb_dim: int = 10,
    ):
        super().__init__()
        self.horizon = horizon
        self.out_dim = out_dim
        self.adaptive_adj = adaptive_adj

        self.start_conv = nn.Conv2d(in_dim, residual_channels, (1, 1))

        if adaptive_adj:
            self.nodevec1 = nn.Parameter(torch.randn(num_nodes, emb_dim))
            self.nodevec2 = nn.Parameter(torch.randn(emb_dim, num_nodes))

        self.layers_list = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        dilations = [2 ** i for i in range(layers)] * blocks
        support_len = 2 + (1 if adaptive_adj else 0)  # fwd + bwd + adaptive

        # receptive field = sum of all dilation*(kernel-1) across layers
        # original GWN pads input to this size so T never goes below 1
        self.receptive_field = sum(d * (kernel_size - 1) for d in dilations) + 1

        for d in dilations:
            self.layers_list.append(
                WaveNetLayer(residual_channels, dilation_channels, skip_channels,
                             gcn_depth, dropout, support_len, dilation=d, kernel_size=kernel_size)
            )

        self.end = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(skip_channels, end_channels, (1, 1)),
            nn.ReLU(),
            nn.Conv2d(end_channels, horizon * out_dim, (1, 1)),
        )

    def _get_support(self, adj):
        support = []
        if adj is not None:
            support.append(adj)
            support.append(adj.t())
        else:
            pass  # no fixed adj
        if self.adaptive_adj:
            adp = F.softmax(F.relu(self.nodevec1 @ self.nodevec2), dim=-1)
            support.append(adp)
        return support

    def forward(self, x: torch.Tensor, adj=None, **kwargs) -> torch.Tensor:
        # x: [B, T, N, C] -> [B, C, N, T]
        B, T, N, C = x.shape
        x = x.permute(0, 3, 2, 1)   # [B, C, N, T]

        # left-pad so temporal dim >= receptive_field (original GWN trick)
        if x.size(-1) < self.receptive_field:
            x = F.pad(x, (self.receptive_field - x.size(-1), 0))

        support = self._get_support(adj)
        x = self.start_conv(x)   # [B, residual_channels, N, T_padded]

        skip_sum = 0
        for layer in self.layers_list:
            x, skip = layer(x, support)
            skip_sum = skip_sum + skip[:, :, :, -1:]

        out = self.end(skip_sum)     # [B, H*C_out, N, 1]
        out = out.squeeze(-1)        # [B, H*C_out, N]
        out = out.permute(0, 2, 1)   # [B, N, H*C_out]
        return out.view(B, N, self.horizon, self.out_dim).permute(0, 2, 1, 3)
