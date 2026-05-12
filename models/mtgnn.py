"""
MTGNN (KDD 2020) - Multi-scale Temporal Graph Neural Network.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphLearner(nn.Module):
    """Uni-directed graph learning layer."""
    def __init__(self, num_nodes: int, d: int = 10, alpha: float = 3.0):
        super().__init__()
        self.alpha = alpha
        self.e1 = nn.Parameter(torch.randn(num_nodes, d))
        self.e2 = nn.Parameter(torch.randn(d, num_nodes))

    def forward(self) -> torch.Tensor:
        # [N, N]
        A = torch.mm(self.e1, self.e2)
        A = torch.relu(torch.tanh(self.alpha * A))
        return A


class MixHopPropagation(nn.Module):
    def __init__(self, c_in: int, c_out: int, depth: int = 2, alpha: float = 0.05):
        super().__init__()
        self.depth = depth
        self.alpha = alpha
        self.projs = nn.ModuleList([nn.Linear(c_in, c_out) for _ in range(depth + 1)])

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: [B, N, C_in]
        outs = [self.projs[0](x)]
        h = x
        for k in range(1, self.depth + 1):
            h = (1 - self.alpha) * torch.einsum("ij,bjc->bic", adj, h) + self.alpha * x
            outs.append(self.projs[k](h))
        return torch.stack(outs, dim=0).sum(dim=0)  # [B, N, C_out]


class InceptionTCN(nn.Module):
    """
    Dilated inception temporal convolution (MTGNN KDD 2020).
    Four parallel branches with different dilation factors, outputs summed.
    Each branch uses causal padding so output length = 1 (last timestep).
    """
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        # kernel=2, dilations 1/2/4 + 1x1 shortcut — matches paper's inception block
        self.b1 = nn.Conv2d(c_in, c_out, (1, 2), dilation=(1, 1))   # receptive=2
        self.b2 = nn.Conv2d(c_in, c_out, (1, 2), dilation=(1, 2))   # receptive=3
        self.b3 = nn.Conv2d(c_in, c_out, (1, 2), dilation=(1, 4))   # receptive=5
        self.b4 = nn.Conv2d(c_in, c_out, (1, 1))                    # 1×1 shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, N, T]  →  [B, C_out, N, 1]
        # causal left-pad each branch so output T-dim = 1
        o1 = self.b1(F.pad(x, (1, 0)))       # pad 1 left
        o2 = self.b2(F.pad(x, (2, 0)))       # pad 2 left
        o3 = self.b3(F.pad(x, (4, 0)))       # pad 4 left
        o4 = self.b4(x[..., -1:])            # last step only
        return torch.relu(o1[..., -1:] + o2[..., -1:] + o3[..., -1:] + o4)


class MTGNNBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, num_nodes: int, depth: int, alpha: float, dropout: float):
        super().__init__()
        self.tcn1 = InceptionTCN(c_in, c_out)
        self.mixhop = MixHopPropagation(c_out, c_out, depth=depth, alpha=alpha)
        self.tcn2 = InceptionTCN(c_out, c_out)
        self.norm = nn.BatchNorm2d(c_out)
        self.dropout = nn.Dropout(dropout)
        self.residual = nn.Conv2d(c_in, c_out, (1, 1)) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        # x: [B, C_in, N, T]
        res = self.residual(x[..., -1:])
        h = self.tcn1(x)                          # [B, C_out, N, 1]
        h = h.squeeze(-1).permute(0, 2, 1)        # [B, N, C_out]
        h = self.mixhop(h, A)                     # [B, N, C_out]
        h = h.permute(0, 2, 1).unsqueeze(-1)      # [B, C_out, N, 1]
        h = self.tcn2(h)                          # [B, C_out, N, 1]
        h = self.dropout(h) + res
        return self.norm(h)


class MTGNN(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        in_dim: int,
        out_dim: int,
        horizon: int,
        d_model: int = 32,
        n_layers: int = 3,
        graph_depth: int = 2,
        graph_alpha: float = 0.05,
        dropout: float = 0.3,
        emb_dim: int = 10,
        graph_alpha_learn: float = 3.0,
    ):
        super().__init__()
        self.horizon = horizon
        self.out_dim = out_dim

        self.graph_learner = GraphLearner(num_nodes, emb_dim, graph_alpha_learn)
        self.start_conv = nn.Conv2d(in_dim, d_model, (1, 1))

        self.blocks = nn.ModuleList([
            MTGNNBlock(
                c_in=d_model if i > 0 else d_model,
                c_out=d_model,
                num_nodes=num_nodes,
                depth=graph_depth,
                alpha=graph_alpha,
                dropout=dropout,
            )
            for i in range(n_layers)
        ])

        self.head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(d_model, horizon * out_dim),
        )

    def forward(self, x: torch.Tensor, adj=None, **kwargs) -> torch.Tensor:
        # x: [B, T, N, C]
        B, T, N, C = x.shape
        A = self.graph_learner()
        if adj is not None:
            A = A + adj

        x = x.permute(0, 3, 2, 1)           # [B, C, N, T]
        x = self.start_conv(x)              # [B, d_model, N, T]

        for blk in self.blocks:
            x = blk(x, A)                   # [B, d_model, N, 1]

        x = x.squeeze(-1).permute(0, 2, 1)  # [B, N, d_model]
        out = self.head(x.reshape(B * N, -1)).reshape(B, N, self.horizon, self.out_dim)
        return out.permute(0, 2, 1, 3)      # [B, H, N, C_out]
