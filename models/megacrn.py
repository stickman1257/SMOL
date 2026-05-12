"""
MegaCRN: Memory-Enhanced Graph Convolutional Recurrent Network (AAAI 2023).
Paper: "Spatio-Temporal Meta-Graph Learning for Traffic Forecasting"

NOTE (faithfulness):
  The original paper constructs a *meta-graph* from memory slots (each slot
  represents a spatial pattern), then uses this meta-graph inside a MGCGRU cell.
  This implementation simplifies that: memory is read via soft attention and
  injected directly into GRU gates (additive), without the meta-graph construction.
  The memory separation loss is preserved.
  For exact reproduction use the official repo:
    https://github.com/deepkashiwa20/MegaCRN
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class MemoryBank(nn.Module):
    """External memory bank with soft read."""
    def __init__(self, num_slots: int, slot_dim: int):
        super().__init__()
        self.memory = nn.Parameter(torch.randn(num_slots, slot_dim) * 0.01)

    def read(self, query: torch.Tensor) -> torch.Tensor:
        # query: [B, N, d]
        M = F.normalize(self.memory, dim=-1)       # [Nm, d]
        q = F.normalize(query, dim=-1)             # [B, N, d]
        attn = torch.einsum("bnd,md->bnm", q, M)  # [B, N, Nm]
        attn = torch.softmax(attn, dim=-1)
        return torch.einsum("bnm,md->bnd", attn, self.memory)  # [B, N, d]

    def loss(self, query: torch.Tensor) -> torch.Tensor:
        """Separation loss: push memory slots apart."""
        M = F.normalize(self.memory, dim=-1)
        sim = M @ M.T                              # [Nm, Nm]
        Nm = M.size(0)
        mask = ~torch.eye(Nm, dtype=torch.bool, device=M.device)
        return sim[mask].mean()


class AdaptiveGCN(nn.Module):
    """Simple self-attention-based graph conv."""
    def __init__(self, c_in: int, c_out: int, num_nodes: int, emb_dim: int):
        super().__init__()
        self.node_emb = nn.Parameter(torch.randn(num_nodes, emb_dim))
        self.lin = nn.Linear(c_in, c_out)

    def forward(self, x: torch.Tensor, adj=None) -> torch.Tensor:
        # x: [B, N, c_in]
        A = torch.softmax(self.node_emb @ self.node_emb.T, dim=-1)
        if adj is not None:
            A = 0.5 * A + 0.5 * adj
        h = torch.einsum("ij,bjc->bic", A, x)
        return torch.relu(self.lin(h))


class MegaCRNCell(nn.Module):
    def __init__(self, num_nodes: int, in_dim: int, hid_dim: int, mem_slots: int, emb_dim: int):
        super().__init__()
        self.hid_dim = hid_dim
        self.memory = MemoryBank(mem_slots, hid_dim)
        self.gcn = AdaptiveGCN(in_dim + hid_dim, hid_dim, num_nodes, emb_dim)
        # gate reads memory
        self.gate_r = nn.Linear(in_dim + hid_dim + hid_dim, hid_dim)
        self.gate_z = nn.Linear(in_dim + hid_dim + hid_dim, hid_dim)
        self.gate_n = nn.Linear(in_dim + hid_dim + hid_dim, hid_dim)

    def forward(self, x: torch.Tensor, h: torch.Tensor, adj=None):
        # x: [B, N, in_dim]  h: [B, N, hid_dim]
        mem = self.memory.read(h)                          # [B, N, hid_dim]
        gcn_out = self.gcn(torch.cat([x, h], dim=-1), adj) # [B, N, hid_dim]
        cat = torch.cat([x, h, mem], dim=-1)
        r = torch.sigmoid(self.gate_r(cat))
        z = torch.sigmoid(self.gate_z(cat))
        cat_r = torch.cat([x, r * h, mem], dim=-1)
        n = torch.tanh(self.gate_n(cat_r))
        h_new = (1 - z) * h + z * n + 0.1 * gcn_out
        return h_new, self.memory.loss(h)


class MegaCRN(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        in_dim: int,
        out_dim: int,
        horizon: int,
        hid_dim: int = 64,
        n_layers: int = 1,
        mem_slots: int = 20,
        emb_dim: int = 10,
        mem_loss_weight: float = 0.01,
    ):
        super().__init__()
        self.horizon = horizon
        self.out_dim = out_dim
        self.n_layers = n_layers
        self.hid_dim = hid_dim
        self.mem_loss_weight = mem_loss_weight

        self.cells = nn.ModuleList([
            MegaCRNCell(num_nodes, in_dim if i == 0 else hid_dim, hid_dim, mem_slots, emb_dim)
            for i in range(n_layers)
        ])
        self.head = nn.Linear(hid_dim, horizon * out_dim)

    def forward(self, x: torch.Tensor, adj=None, return_mem_loss: bool = False, **kwargs):
        B, T, N, C = x.shape
        h = [torch.zeros(B, N, self.hid_dim, device=x.device) for _ in range(self.n_layers)]
        total_mem_loss = 0.0

        for t in range(T):
            inp = x[:, t, :, :]
            for i, cell in enumerate(self.cells):
                inp_i = inp if i == 0 else h[i - 1]
                h[i], ml = cell(inp_i, h[i], adj)
                total_mem_loss = total_mem_loss + ml

        out = self.head(h[-1]).view(B, N, self.horizon, self.out_dim)
        out = out.permute(0, 2, 1, 3)   # [B, H, N, C_out]

        if return_mem_loss:
            return out, total_mem_loss * self.mem_loss_weight
        return out
