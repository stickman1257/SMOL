"""
SMOL: Spatio-temporal Multi-graph Over Light
============================================

Architecture:
  - Shared MultiGraphBuilder builds 4 spatial prior candidates
    {A_fix, A_dyn, A_delay, A_sim} from the current hidden state.
  - Each EncoderBlock owns an independent GraphPriorRouter that
    selects and merges those candidates via block/patch/node-wise
    sparsemax routing. Routing decisions evolve with depth.
  - ResidualShockPropagation (RIPG) operates on innovation signals
    ε = H - H_hat, not raw hidden states, making graph reasoning
    event-selective rather than always-on.
  - Training: masked MAE + KL balance loss + entropy maximization.
  - TTA: updates only router.temperature + router.prior_bias (stage 1)
    or adds router.lin2.bias + router.node_emb (stage 2).
"""

from __future__ import annotations
from typing import Optional, Dict, Any, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm.modules.mamba_simple import Mamba


# =========================================================
# Utils
# =========================================================

def row_norm(A: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    A = A.clamp_min(0.0)
    return A / (A.sum(dim=-1, keepdim=True) + eps)


def masked_topk_softmax(score: torch.Tensor, topk: int, eps: float = 1e-9) -> torch.Tensor:
    B, N, _ = score.shape
    k = min(topk, N)
    idx = score.topk(k, dim=-1).indices
    mask = torch.zeros_like(score)
    mask.scatter_(-1, idx, 1.0)
    neg_inf = torch.finfo(score.dtype).min
    s = score.masked_fill(mask <= 0, neg_inf)
    a = torch.softmax(s, dim=-1) * mask
    return a / (a.sum(dim=-1, keepdim=True) + eps)


def sparsemax(z: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    Projects onto the probability simplex, producing exactly-zero weights
    for low-scoring entries (Martins & Astudillo, ICML 2016).
    """
    z_sorted, _ = torch.sort(z, dim=dim, descending=True)
    n = z.size(dim)
    cumsum = torch.cumsum(z_sorted, dim=dim)
    shape = [1] * z.dim()
    shape[dim] = n
    k = torch.arange(1, n + 1, device=z.device, dtype=z.dtype).view(shape)
    support = z_sorted * k > (cumsum - 1)
    k_z = support.sum(dim=dim, keepdim=True).clamp(min=1).float()
    tau = (cumsum.gather(dim, (k_z.long() - 1).clamp(min=0)) - 1) / k_z
    return (z - tau).clamp(min=0)


def fixed_graph_sparse_gate(
    fixed_adj: Optional[torch.Tensor],
    dtype: torch.dtype,
    device: torch.device,
    tau: float = 0.02,
    sharpness: float = 120.0,
) -> torch.Tensor:
    """
    Topology gate: σ((τ - ρ) · sharpness).
    Suppresses fixed-graph contribution on dense networks (ρ > τ),
    activates it on sparse ones (ρ < τ). τ = 0.02 separates the
    four benchmark datasets cleanly: METR-LA (0.054) and PEMS-BAY (0.240)
    are dense; PEMS04 (0.002) and PEMS08 (0.005) are sparse.
    """
    if fixed_adj is None:
        return torch.ones((), device=device, dtype=dtype)
    A = fixed_adj.to(device=device, dtype=dtype)
    A0 = A[0] if A.dim() == 3 else A
    N = A0.size(-1)
    eye = torch.eye(N, device=A0.device, dtype=torch.bool)
    density = ((A0 > 1e-8) & (~eye)).float().mean()
    return torch.sigmoid((tau - density) * sharpness).to(dtype=dtype)


# =========================================================
# Input Embedding
# =========================================================

class PatchEmbedding(nn.Module):
    """[B, T, N, C] -> [B, P, N, D]"""

    def __init__(self, c_in: int, d_model: int, patch_len: int, stride: int):
        super().__init__()
        self.proj = nn.Conv1d(c_in, d_model, kernel_size=patch_len, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, N, C = x.shape
        x = x.permute(0, 2, 3, 1).reshape(B * N, C, T)
        h = self.proj(x)
        P = h.size(-1)
        return h.reshape(B, N, -1, P).permute(0, 3, 1, 2).contiguous()


class InputEmbedding(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.patch_len   = getattr(cfg, "patch_len", 4)
        self.stride      = getattr(cfg, "stride", 2)
        self.patch       = PatchEmbedding(cfg.c_in, cfg.d_model, self.patch_len, self.stride)
        self.num_patches = (cfg.seq_len - self.patch_len) // self.stride + 1
        self.node_emb    = nn.Parameter(torch.randn(cfg.num_nodes, cfg.d_model) * 0.02)
        self.pos_emb     = nn.Parameter(torch.randn(self.num_patches, cfg.d_model) * 0.02)
        self.norm        = nn.LayerNorm(cfg.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.patch(x)
        P = h.size(1)
        h = h + self.node_emb.unsqueeze(0).unsqueeze(0)
        h = h + self.pos_emb[:P].unsqueeze(0).unsqueeze(2)
        return self.norm(h)


# =========================================================
# Delay Mixer
# =========================================================

class TimeDelayMixer(nn.Module):
    def __init__(self, d_model: int, max_delay: int = 3):
        super().__init__()
        self.max_delay = max_delay
        self.conv = nn.Conv1d(d_model, d_model,
                              kernel_size=max_delay + 1, padding=0, groups=d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, T, N, D = h.shape
        x = h.permute(0, 2, 3, 1).reshape(B * N, D, T)
        x = F.pad(x, (self.max_delay, 0))
        x = self.conv(x).reshape(B, N, D, T).permute(0, 3, 1, 2)
        return F.gelu(self.proj(h + x))


# =========================================================
# Graph Constructors
# =========================================================

class DynamicGraphConstructor(nn.Module):
    """A_dyn: instantaneous coupling from current state + time context."""

    def __init__(self, d_model: int, topk: int):
        super().__init__()
        self.topk = topk
        hidden = 64
        self.lin1      = nn.Linear(d_model, hidden)
        self.lin2      = nn.Linear(hidden, hidden)
        self.lin3      = nn.Linear(hidden, hidden)
        self.time_proj = nn.Linear(d_model, hidden)

    def forward(self, node_now: torch.Tensor,
                time_ctx: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = F.gelu(self.lin1(node_now))
        h = F.gelu(self.lin2(h))
        if time_ctx is not None:
            h = h + F.gelu(self.time_proj(time_ctx))
        h = self.lin3(h)
        score = F.relu(torch.tanh(torch.matmul(h, h.transpose(-1, -2))))
        return masked_topk_softmax(score, self.topk)


class DelayGraphConstructor(nn.Module):
    """A_delay: propagation-delay pattern from the full temporal sequence."""

    def __init__(self, d_model: int, topk: int, max_delay: int = 3):
        super().__init__()
        self.topk        = topk
        self.delay_mixer = TimeDelayMixer(d_model, max_delay=max_delay)
        self.proj        = nn.Linear(d_model, d_model)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        hd    = self.delay_mixer(h).mean(dim=1)
        hd    = self.proj(hd)
        score = F.relu(torch.tanh(torch.matmul(hd, hd.transpose(-1, -2))))
        return masked_topk_softmax(score, self.topk)


class SimilarityGraphConstructor(nn.Module):
    """A_sim: average-behaviour similarity (temporal mean, semi-static)."""

    def __init__(self, d_model: int, topk: int):
        super().__init__()
        self.topk = topk
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, node_mean: torch.Tensor) -> torch.Tensor:
        h     = F.normalize(self.proj(node_mean), dim=-1)
        score = F.relu(torch.matmul(h, h.transpose(-1, -2)))
        return masked_topk_softmax(score, self.topk)


# =========================================================
# Multi-Graph Builder  (SHARED across all encoder blocks)
# =========================================================

class MultiGraphBuilder(nn.Module):
    """
    Builds 4 graph candidates {A_fix, A_dyn, A_delay, A_sim}.
    Shared at the SMOL level; called once per encoder block with the
    block's current hidden state. Returns a candidates dict — NO global
    fusion weight. Routing is fully delegated to each block's router.
    """

    def __init__(self, cfg):
        super().__init__()
        self.dynamic_graph = DynamicGraphConstructor(cfg.d_model, cfg.topk)
        self.delay_graph   = DelayGraphConstructor(
            d_model=cfg.d_model, topk=cfg.topk,
            max_delay=getattr(cfg, "graph_delay", 3),
        )
        self.sim_graph     = SimilarityGraphConstructor(cfg.d_model, cfg.topk)

    def forward(
        self,
        h: torch.Tensor,
        fixed_adj_row: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        B, P, N, D = h.shape

        node_mean = h.mean(dim=1)
        node_now  = h[:, -1, :, :]
        time_ctx  = h.mean(dim=2)[:, -1, :].unsqueeze(1).expand(-1, N, -1)

        A_dyn   = self.dynamic_graph(node_now, time_ctx=time_ctx)
        A_delay = self.delay_graph(h)
        A_sim   = self.sim_graph(node_mean)

        if fixed_adj_row is None:
            A_fix = torch.eye(N, device=h.device, dtype=h.dtype).unsqueeze(0).expand(B, -1, -1)
        else:
            A_fix = row_norm(
                fixed_adj_row.to(h.device, h.dtype).unsqueeze(0).expand(B, -1, -1)
            )

        candidates = {"fix": A_fix, "dyn": A_dyn, "delay": A_delay, "sim": A_sim}
        aux = {
            "adj_fixed":      A_fix.detach(),
            "adj_dynamic":    A_dyn.detach(),
            "adj_delay":      A_delay.detach(),
            "adj_similarity": A_sim.detach(),
        }
        return candidates, aux


# =========================================================
# Graph Prior Router  (block-specific, TTA-adaptable)
# =========================================================

class GraphPriorRouter(nn.Module):
    """
    Block/patch/node-wise sparsemax router  [B, P, N, 4].

    node_emb gives every node its own routing preference.
    sparsemax produces exactly-zero weights for irrelevant graph priors.

    TTA-adaptable:
        stage 1: temperature, prior_bias
        stage 2: + lin2.bias, node_emb
    """

    def __init__(self, d_model: int, n_graphs: int = 4, num_nodes: int = 207):
        super().__init__()
        self.norm      = nn.LayerNorm(d_model)
        self.lin1      = nn.Linear(d_model, d_model // 2)
        self.lin2      = nn.Linear(d_model // 2, n_graphs)
        self.node_emb  = nn.Parameter(torch.randn(num_nodes, d_model) * 0.02)
        self.temperature = nn.Parameter(torch.ones(1))
        self.prior_bias  = nn.Parameter(torch.zeros(n_graphs))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        node_bias = self.node_emb.unsqueeze(0).unsqueeze(0)
        x      = F.gelu(self.lin1(self.norm(h + node_bias)))
        logits = self.lin2(x)
        tau    = self.temperature.clamp(min=0.1)
        return sparsemax(logits / tau + self.prior_bias, dim=-1)


# =========================================================
# Node-Adaptive Low-Rank
# =========================================================

class NodeAdaptiveLowRank(nn.Module):
    def __init__(self, num_nodes: int, d_model: int, rank: int = 4,
                 scale_init: float = 1e-2):
        super().__init__()
        self.A     = nn.Parameter(torch.randn(num_nodes, rank) * 0.02)
        self.B     = nn.Parameter(torch.randn(rank, d_model) * 0.02)
        self.scale = nn.Parameter(torch.tensor(scale_init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        adapt = torch.matmul(self.A, self.B)
        if x.dim() != 4:
            raise ValueError("NodeAdaptiveLowRank expects a 4-D tensor")
        if x.size(1) == adapt.size(0):
            return x + self.scale * adapt.unsqueeze(0).unsqueeze(2)
        if x.size(2) == adapt.size(0):
            return x + self.scale * adapt.unsqueeze(0).unsqueeze(0)
        raise ValueError("Cannot align node axis in NodeAdaptiveLowRank")


# =========================================================
# Temporal Expert
# =========================================================

class TemporalExpert(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm         = nn.LayerNorm(cfg.d_model)
        self.mamba        = Mamba(d_model=cfg.d_model, d_state=cfg.d_state,
                                  d_conv=cfg.d_conv, expand=cfg.expand)
        self.drop         = nn.Dropout(cfg.dropout)
        self.node_adapter = NodeAdaptiveLowRank(cfg.num_nodes, cfg.d_model,
                                                rank=getattr(cfg, "adapter_rank", 4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, T, D = x.shape
        xn = self.norm(x).reshape(B * N, T, D)
        y  = self.mamba(xn).reshape(B, N, T, D)
        return self.node_adapter(x + self.drop(y))


# =========================================================
# MixHop Diffusion  (late fusion with evidence rescoring)
# =========================================================

class MixHopDiffusion(nn.Module):
    """
    K-hop diffusion per graph candidate, merged via evidence-calibrated routing.

    Prior weights from the router are Bayesian-corrected by an evidence scorer
    that measures how useful each graph's actual diffusion message is for the
    current hidden state. This avoids committing to a prior before observing
    the message quality.

    Final weight: w̃ = sparsemax(evidence + λ · log(prior))
    """

    def __init__(self, cfg):
        super().__init__()
        self.K         = cfg.mixhop_K
        self.alpha     = cfg.mixhop_alpha
        self.use_bidir = getattr(cfg, "mixhop_bidir", False)

        mult      = 2 if self.use_bidir else 1
        self.proj = nn.Linear((self.K + 1) * cfg.d_model * mult, cfg.d_model)
        self.gate = nn.Linear(cfg.d_model, cfg.d_model)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.node_adapter = NodeAdaptiveLowRank(cfg.num_nodes, cfg.d_model,
                                                rank=getattr(cfg, "adapter_rank", 4))
        self.evidence_score = nn.Sequential(
            nn.LayerNorm(cfg.d_model * 3),
            nn.Linear(cfg.d_model * 3, cfg.d_model // 2),
            nn.GELU(),
            nn.Linear(cfg.d_model // 2, 1),
        )
        self.prior_strength = float(getattr(cfg, "evidence_prior_strength", 1.0))
        beta_init = float(getattr(cfg, "evidence_beta_init", 0.10))
        beta_init = min(max(beta_init, 1e-4), 1.0 - 1e-4)
        self.evidence_beta_logit = nn.Parameter(
            torch.logit(torch.tensor(beta_init, dtype=torch.float32))
        )
        dense_prior_init = torch.tensor(
            getattr(cfg, "dense_graph_prior_init", [1.5, 0.6, 0.4, 1.8]),
            dtype=torch.float32,
        )
        self.dense_prior_logits = nn.Parameter(dense_prior_init)
        self.topology_tau       = float(getattr(cfg, "shock_topology_tau", 0.02))
        self.topology_sharpness = float(getattr(cfg, "shock_topology_sharpness", 120.0))

    def _diffuse(self, adj: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bij,btjd->btid", adj, x)

    def _multihop_raw(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        def pack(z):
            if not self.use_bidir:
                return z
            return torch.cat([z, self._diffuse(adj.transpose(-1, -2), z)], dim=-1)

        outs = [pack(x)]
        xk   = x
        for _ in range(self.K):
            xk = (1.0 - self.alpha) * self._diffuse(adj, xk) + self.alpha * x
            outs.append(pack(xk))
        return torch.cat(outs, dim=-1)

    def forward_multi_graph(
        self,
        x: torch.Tensor,
        graph_candidates: Dict[str, torch.Tensor],
        router_weights: torch.Tensor,
        fixed_adj: Optional[torch.Tensor] = None,
        return_weights: bool = False,
    ):
        keys     = ["fix", "dyn", "delay", "sim"]
        messages = []
        evidence_logits = []
        for key in keys:
            raw = self._multihop_raw(x, graph_candidates[key])
            msg = self.proj(raw)
            msg = msg * torch.sigmoid(self.gate(msg))
            messages.append(msg)
            evidence_logits.append(self.evidence_score(torch.cat([x, msg, msg - x], dim=-1)))

        msg_stack       = torch.stack(messages, dim=-2)
        evidence_logits = torch.cat(evidence_logits, dim=-1)
        prior_logits    = torch.log(router_weights.clamp_min(1e-6))
        posterior_w     = sparsemax(evidence_logits + self.prior_strength * prior_logits, dim=-1)

        beta        = torch.sigmoid(self.evidence_beta_logit)
        sparse_gate = fixed_graph_sparse_gate(fixed_adj, dtype=x.dtype, device=x.device,
                                              tau=self.topology_tau,
                                              sharpness=self.topology_sharpness)
        routed_w  = (1.0 - beta) * router_weights + beta * posterior_w
        dense_w   = torch.softmax(self.dense_prior_logits.to(x.device, x.dtype), dim=0)
        dense_w   = dense_w.view(1, 1, 1, -1)
        final_w   = (1.0 - sparse_gate) * dense_w + sparse_gate * routed_w
        h = (msg_stack * final_w.unsqueeze(-1)).sum(dim=-2)
        h = self.norm(x + self.drop(h))
        h = self.node_adapter(h)
        if return_weights:
            return h, final_w
        return h


# =========================================================
# Residual Innovation Propagation Graph (RIPG)
# =========================================================

class ResidualShockPropagation(nn.Module):
    """
    Graph reasoning over temporal innovations, not raw hidden states.

    Computes innovation ε_p = H_p - LocalPred(H_{p-1}) via a lightweight
    node-wise local predictor. Only ε is used to build a sparse shock graph
    (A_shock) and propagate messages. A topology gate further suppresses RIPG
    on dense networks where the fixed-graph signal is already abundant.
    """

    def __init__(self, cfg):
        super().__init__()
        d_model = cfg.d_model
        self.topk               = int(getattr(cfg, "shock_topk", cfg.topk))
        self.topology_tau       = float(getattr(cfg, "shock_topology_tau", 0.02))
        self.topology_sharpness = float(getattr(cfg, "shock_topology_sharpness", 120.0))
        self.norm       = nn.LayerNorm(d_model)
        self.local_pred = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.q_proj   = nn.Linear(d_model, d_model)
        self.k_proj   = nn.Linear(d_model, d_model)
        self.msg_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d_model, d_model),
        )
        mem_slots = int(getattr(cfg, "shock_memory_slots", 24))
        self.memory_key  = nn.Parameter(torch.randn(mem_slots, d_model) * 0.02)
        self.memory_val  = nn.Parameter(torch.randn(mem_slots, d_model) * 0.02)
        self.memory_proj = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.gate = nn.Sequential(
            nn.LayerNorm(d_model * 4),
            nn.Linear(d_model * 4, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.Sigmoid(),
        )
        self.out_norm = nn.LayerNorm(d_model)
        scale_init = float(getattr(cfg, "shock_scale_init", 0.08))
        scale_init = min(max(scale_init, 1e-4), 1.0 - 1e-4)
        self.scale_logit = nn.Parameter(torch.logit(torch.tensor(scale_init)))
        mem_scale_init = float(getattr(cfg, "shock_memory_scale_init", 0.05))
        mem_scale_init = min(max(mem_scale_init, 1e-4), 1.0 - 1e-4)
        self.memory_scale_logit = nn.Parameter(torch.logit(torch.tensor(mem_scale_init)))

    def _innovation(self, h: torch.Tensor) -> torch.Tensor:
        pred     = self.local_pred(h)
        residual = torch.zeros_like(h)
        residual[:, 1:] = h[:, 1:] - pred[:, :-1]
        residual[:, 0]  = h[:, 0] - h[:, 0].mean(dim=1, keepdim=True)
        return residual

    def forward(
        self,
        x: torch.Tensor,
        fixed_adj: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        h        = x.permute(0, 2, 1, 3).contiguous()
        residual = self._innovation(self.norm(h))

        shock_state = residual.mean(dim=1)
        q = F.normalize(self.q_proj(shock_state), dim=-1)
        k = F.normalize(self.k_proj(shock_state), dim=-1)
        A_shock = masked_topk_softmax(
            F.relu(torch.matmul(q, k.transpose(-1, -2))), self.topk
        )

        msg      = self.msg_proj(torch.einsum("bij,bpjd->bpid", A_shock, residual))
        mem_attn = torch.softmax(
            torch.einsum("bnd,md->bnm", F.normalize(shock_state, dim=-1),
                         F.normalize(self.memory_key, dim=-1)), dim=-1
        )
        mem = self.memory_proj(
            torch.cat([shock_state,
                       torch.einsum("bnm,md->bnd", mem_attn, self.memory_val)], dim=-1)
        ).unsqueeze(1).expand(-1, h.size(1), -1, -1)

        topology_gate = fixed_graph_sparse_gate(fixed_adj, dtype=h.dtype, device=h.device,
                                                tau=self.topology_tau,
                                                sharpness=self.topology_sharpness)
        scale     = torch.sigmoid(self.scale_logit) * topology_gate
        mem_scale = torch.sigmoid(self.memory_scale_logit)
        gate      = self.gate(torch.cat([h, residual, msg, mem], dim=-1))
        out       = self.out_norm(h + scale * gate * (msg + mem_scale * mem))
        out       = out.permute(0, 2, 1, 3).contiguous()

        if return_aux:
            return out, {
                "adj_shock":           A_shock.detach(),
                "shock_energy":        residual.pow(2).mean(dim=-1).detach(),
                "shock_scale":         scale.detach(),
                "shock_topology_gate": topology_gate.detach(),
            }
        return out


# =========================================================
# Encoder Block
# =========================================================

class EncoderBlock(nn.Module):
    """
    Receives pre-built graph candidates from the shared MultiGraphBuilder.
    Owns its own GraphPriorRouter — routing decisions evolve with block depth.
    """

    def __init__(self, cfg):
        super().__init__()
        self.temporal = TemporalExpert(cfg)
        self.router   = GraphPriorRouter(cfg.d_model, num_nodes=cfg.num_nodes)
        self.graph    = MixHopDiffusion(cfg)
        self.shock    = ResidualShockPropagation(cfg)

        init = getattr(cfg, "path_step_init", [1.0, 1.0])[:2]
        self.path_scale_logits = nn.Parameter(torch.tensor(init, dtype=torch.float32))
        self.final_norm = nn.LayerNorm(cfg.d_model)

    def forward(
        self,
        x: torch.Tensor,
        graph_candidates: Dict[str, torch.Tensor],
        return_aux: bool = False,
    ):
        x0       = x
        xt       = self.temporal(x0)
        h_bpnd   = x0.permute(0, 2, 1, 3).contiguous()
        router_w = self.router(h_bpnd)

        if return_aux:
            xg, evidence_w = self.graph.forward_multi_graph(
                h_bpnd, graph_candidates, router_w,
                fixed_adj=graph_candidates.get("fix"), return_weights=True,
            )
        else:
            xg         = self.graph.forward_multi_graph(
                h_bpnd, graph_candidates, router_w,
                fixed_adj=graph_candidates.get("fix"),
            )
            evidence_w = None

        xg  = xg.permute(0, 2, 1, 3).contiguous()
        s   = torch.sigmoid(self.path_scale_logits)
        out = self.final_norm(x0 + s[0] * (xt - x0) + s[1] * (xg - x0))

        if return_aux:
            out, shock_aux = self.shock(out, fixed_adj=graph_candidates.get("fix"),
                                        return_aux=True)
            return out, {"router_weights": router_w, "evidence_weights": evidence_w,
                         **shock_aux}
        return self.shock(out, fixed_adj=graph_candidates.get("fix"), return_aux=False)


# =========================================================
# Encoder Stack
# =========================================================

class EncoderStack(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.blocks = nn.ModuleList([EncoderBlock(cfg) for _ in range(cfg.n_layers)])

    def forward(
        self,
        x: torch.Tensor,
        graph_builder: MultiGraphBuilder,
        fixed_adj_row: Optional[torch.Tensor],
        return_aux: bool = False,
    ):
        aux_last: Dict = {}
        for i, blk in enumerate(self.blocks):
            h_bpnd     = x.permute(0, 2, 1, 3).contiguous()
            candidates, graph_aux = graph_builder(h_bpnd, fixed_adj_row)
            is_last    = (i == len(self.blocks) - 1)
            if return_aux and is_last:
                x, blk_aux = blk(x, candidates, return_aux=True)
                aux_last   = {**graph_aux, **blk_aux}
            else:
                x = blk(x, candidates, return_aux=False)

        if return_aux:
            return x, aux_last
        return x


# =========================================================
# Decoder
# =========================================================

class HorizonAwareDecoder(nn.Module):
    def __init__(self, cfg, num_patches: int):
        super().__init__()
        self.horizon = cfg.horizon
        self.c_out   = cfg.c_out
        in_dim       = num_patches * cfg.d_model
        hidden_dim   = getattr(cfg, "decoder_hidden", in_dim)

        self.shared = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.h_emb             = nn.Parameter(torch.randn(cfg.horizon, hidden_dim) * 0.02)
        self.out_proj          = nn.Linear(hidden_dim, cfg.c_out)
        self.node_head_adapter = NodeAdaptiveLowRank(
            cfg.num_nodes, hidden_dim, rank=getattr(cfg, "adapter_rank", 4)
        )
        self.trend_head = nn.Linear(cfg.d_model, cfg.horizon * cfg.c_out)
        self.h_scale    = nn.Parameter(torch.ones(1, cfg.horizon, 1, cfg.c_out))
        self.h_bias     = nn.Parameter(torch.zeros(1, cfg.horizon, 1, cfg.c_out))

    def forward(self, enc: torch.Tensor) -> torch.Tensor:
        B, P, N, D = enc.shape
        x = enc.permute(0, 2, 1, 3).reshape(B, N, P * D)
        z = self.shared(x)
        z = self.node_head_adapter(z.unsqueeze(1)).squeeze(1)
        z = z.unsqueeze(1) + self.h_emb.unsqueeze(0).unsqueeze(2)
        y = self.out_proj(z) * self.h_scale + self.h_bias
        trend = (self.trend_head(enc[:, -1, :, :])
                 .view(B, N, self.horizon, self.c_out)
                 .permute(0, 2, 1, 3))
        return y + trend


# =========================================================
# SMOL  —  main model
# =========================================================

class SMOL(nn.Module):
    """
    SMOL: Spatio-temporal Multi-graph Over Light.

    Instantiate:
        from models.smol import SMOL
        from config import SMOLConfig
        cfg   = SMOLConfig(num_nodes=207, ...)
        model = SMOL(cfg)
        model.set_adj(adj)   # pass physical adjacency [N, N] or None

    Forward (training):
        pred, aux_loss = model(x)          # aux_loss includes balance + entropy
        loss = masked_mae(pred, y) + aux_loss

    Forward (inference):
        model.eval()
        pred = model(x)

    TTA:
        pred = model.tta_adapt(x, n_steps=3, lr=1e-3)
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg                   = cfg
        self.fixed_adj_row: Optional[torch.Tensor] = None
        self.balance_weight:       float = getattr(cfg, "balance_weight", 0.01)
        self.train_entropy_weight: float = getattr(cfg, "train_entropy_weight", 0.005)

        self.graph_builder = MultiGraphBuilder(cfg)
        self.embed         = InputEmbedding(cfg)
        self.encoder       = EncoderStack(cfg)
        self.decoder       = HorizonAwareDecoder(cfg, self.embed.num_patches)
        self.recon_head    = nn.Sequential(
            nn.LayerNorm(cfg.d_model),
            nn.Linear(cfg.d_model, cfg.d_model),
        )

    def set_adj(self, adj: Optional[torch.Tensor]) -> None:
        """Register the physical adjacency matrix (row-normalised [N, N])."""
        self.fixed_adj_row = adj

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _encode(self, x: torch.Tensor, return_aux: bool = False):
        h   = self.embed(x)
        z   = h.permute(0, 2, 1, 3).contiguous()
        if return_aux:
            z, aux = self.encoder(z, self.graph_builder, self.fixed_adj_row, return_aux=True)
        else:
            z   = self.encoder(z, self.graph_builder, self.fixed_adj_row, return_aux=False)
            aux = {}
        enc = z.permute(0, 2, 1, 3).contiguous()
        return (enc, aux) if return_aux else enc

    def _balance_loss(self, router_weights: torch.Tensor) -> torch.Tensor:
        """KL(mean_usage ‖ uniform) — prevents single-graph collapse at dataset level."""
        u = router_weights.mean(dim=(0, 1, 2))
        n = u.size(0)
        return (u * torch.log(u * n + 1e-8)).sum()

    def _entropy_loss(self, router_weights: torch.Tensor) -> torch.Tensor:
        """Shannon entropy of per-position router distribution."""
        return -(router_weights * torch.log(router_weights + 1e-8)).sum(dim=-1).mean()

    def _recon_loss(self, x: torch.Tensor) -> torch.Tensor:
        enc  = self._encode(x, return_aux=False)
        pred = self.recon_head(enc[:, :-1])
        return F.mse_loss(pred, enc[:, 1:].detach())

    def _consistency_loss(self, x: torch.Tensor, noise_std: float = 0.05) -> torch.Tensor:
        with torch.no_grad():
            enc_clean = self._encode(x, return_aux=False)
        enc_noisy = self._encode(x + noise_std * torch.randn_like(x), return_aux=False)
        return F.mse_loss(enc_noisy, enc_clean.detach())

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor, return_aux: bool = False, **kwargs: Any):
        enc, aux = self._encode(x, return_aux=True)
        pred     = self.decoder(enc)

        if return_aux:
            return pred, aux

        if self.training and (self.balance_weight > 0 or self.train_entropy_weight > 0):
            rw = aux.get("router_weights")
            if rw is not None:
                aux_loss = torch.zeros((), device=x.device, dtype=x.dtype)
                if self.balance_weight > 0:
                    aux_loss = aux_loss + self._balance_loss(rw) * self.balance_weight
                if self.train_entropy_weight > 0:
                    aux_loss = aux_loss - self.train_entropy_weight * self._entropy_loss(rw)
                ew = aux.get("evidence_weights")
                if ew is not None:
                    aux_loss = aux_loss + self._balance_loss(ew) * self.balance_weight
                return pred, aux_loss

        return pred

    # ------------------------------------------------------------------
    # TTA
    # ------------------------------------------------------------------

    def tta_adapt(
        self,
        x: torch.Tensor,
        n_steps: int = 3,
        lr: float = 1e-3,
        consistency_weight: float = 0.5,
        entropy_weight: float = 1.0,
        stage: int = 1,
    ) -> torch.Tensor:
        """
        Test-time adaptation (graph routing only).

        Stage 1: temperature + prior_bias per block.
        Stage 2: + lin2.bias + node_emb per block.
        Loss: L_recon + consistency_weight * L_consistency + entropy_weight * H.
        """
        tta_params: List[nn.Parameter] = []
        for blk in self.encoder.blocks:
            tta_params.extend([blk.router.temperature, blk.router.prior_bias])
            if stage >= 2:
                tta_params.extend([blk.router.lin2.bias, blk.router.node_emb])

        saved_grad = {id(p): p.requires_grad for p in self.parameters()}
        for p in self.parameters():
            p.requires_grad_(False)
        for p in tta_params:
            p.requires_grad_(True)

        opt = torch.optim.Adam(tta_params, lr=lr)
        self.eval()
        for _ in range(n_steps):
            opt.zero_grad()
            loss = self._recon_loss(x) + consistency_weight * self._consistency_loss(x)
            if entropy_weight > 0:
                _, aux = self._encode(x, return_aux=True)
                rw = aux.get("router_weights")
                if rw is not None:
                    loss = loss + entropy_weight * self._entropy_loss(rw)
            loss.backward()
            opt.step()

        for p in self.parameters():
            p.requires_grad_(saved_grad[id(p)])

        with torch.no_grad():
            return self.forward(x)
