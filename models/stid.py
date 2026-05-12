"""
STID: Spatial-Temporal Identity (IJCAI 2022)
Key idea: node ID + time-of-day + day-of-week embeddings concatenated with input,
           fed into stacked MLP.
"""

from __future__ import annotations
import torch
import torch.nn as nn


class STID(nn.Module):
    """
    Args:
        num_nodes: N
        in_dim: C_in
        out_dim: C_out
        seq_len: T (input length)
        horizon: H (output length)
        d_model: embedding dimension
        n_layers: number of MLP layers
        tod_size: number of time-of-day slots (48 for 30-min, 288 for 5-min)
        dow_size: 7 (days of week)
        use_tod: whether to use time-of-day embedding (requires x[:,:,:,1])
        use_dow: whether to use day-of-week embedding (requires x[:,:,:,2])
        dropout: dropout rate
    """

    def __init__(
        self,
        num_nodes: int,
        in_dim: int,
        out_dim: int,
        seq_len: int,
        horizon: int,
        d_model: int = 64,
        n_layers: int = 4,
        tod_size: int = 288,
        dow_size: int = 7,
        use_tod: bool = True,
        use_dow: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.seq_len = seq_len
        self.horizon = horizon
        self.out_dim = out_dim
        self.use_tod = use_tod
        self.use_dow = use_dow
        self.tod_size = tod_size

        # embeddings
        self.node_emb = nn.Embedding(num_nodes, d_model)

        if use_tod:
            self.tod_emb = nn.Embedding(tod_size, d_model)
        if use_dow:
            self.dow_emb = nn.Embedding(dow_size, d_model)

        # count concatenated embedding channels
        n_emb = 1  # node
        if use_tod: n_emb += 1
        if use_dow: n_emb += 1

        # input projection: [seq_len * in_dim + n_emb * d_model] -> d_model
        self.input_proj = nn.Linear(seq_len * in_dim + n_emb * d_model, d_model)

        layers = []
        for _ in range(n_layers - 1):
            layers += [nn.Linear(d_model, d_model), nn.ReLU(), nn.Dropout(dropout)]
        self.mlp = nn.Sequential(*layers)

        self.output_proj = nn.Linear(d_model, horizon * out_dim)

        node_ids = torch.arange(num_nodes)
        self.register_buffer("node_ids", node_ids)

    def forward(self, x: torch.Tensor, adj=None, **kwargs) -> torch.Tensor:
        # x: [B, T, N, C]
        B, T, N, C = x.shape

        # flatten time×channels
        x_flat = x.permute(0, 2, 1, 3).reshape(B, N, T * C)  # [B, N, T*C]

        # node embedding
        node_e = self.node_emb(self.node_ids).unsqueeze(0).expand(B, -1, -1)  # [B, N, d]
        emb_list = [x_flat, node_e]

        if self.use_tod and C > 1:
            # x[:, -1, :, 1] is last step time-of-day (normalized 0-1)
            tod_idx = (x[:, -1, :, 1] * self.tod_size).long().clamp(0, self.tod_size - 1)  # [B, N]
            tod_e = self.tod_emb(tod_idx)  # [B, N, d]
            emb_list.append(tod_e)

        if self.use_dow and C > 2:
            dow_idx = (x[:, -1, :, 2] * 7).long().clamp(0, 6)  # [B, N]
            dow_e = self.dow_emb(dow_idx)  # [B, N, d]
            emb_list.append(dow_e)

        h = torch.cat(emb_list, dim=-1)       # [B, N, T*C + n_emb*d]
        h = torch.relu(self.input_proj(h))    # [B, N, d]
        h = self.mlp(h)                       # [B, N, d]

        out = self.output_proj(h)             # [B, N, H*C_out]
        out = out.view(B, N, self.horizon, self.out_dim)
        return out.permute(0, 2, 1, 3)        # [B, H, N, C_out]
