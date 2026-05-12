"""
Unified Trainer for all baseline models.
Handles: training loop, validation, per-horizon evaluation, efficiency stats.
"""

from __future__ import annotations
import time
import torch
import torch.nn as nn
import torch.optim as optim

from utils.metrics import masked_mae, masked_mape, masked_rmse


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        scaler,
        device: torch.device,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        clip: float = 5.0,
        target_channel: int = 0,
    ):
        self.model = model.to(device)
        self.scaler = scaler
        self.device = device
        self.clip = clip
        self.target_channel = target_channel

        # Separate graph constructor params from the rest:
        # graph constructors rely on gradient signal from loss to develop useful
        # structure; applying weight_decay collapses their weights to zero when
        # their marginal contribution is small.  All other params keep decay.
        _GRAPH_MODULE_NAMES = {
            "graph_builder",
            "dynamic_graph",
            "delay_graph",
            "sim_graph",
            "router",
            "shock",
        }
        graph_param_ids: set = set()
        for name, module in model.named_modules():
            parts = set(name.split("."))
            if parts & _GRAPH_MODULE_NAMES:
                for p in module.parameters(recurse=False):
                    graph_param_ids.add(id(p))
        graph_params = [p for p in model.parameters() if id(p) in graph_param_ids]
        other_params = [p for p in model.parameters() if id(p) not in graph_param_ids]

        if graph_params:
            self.optimizer = optim.Adam([
                {"params": other_params, "weight_decay": weight_decay},
                {"params": graph_params, "weight_decay": 0.0},
            ], lr=lr)
        else:
            self.optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6
        )

    def _forward(self, x: torch.Tensor, y: torch.Tensor, adj, train: bool):
        """Run model forward and compute loss. Returns (loss, pred_denorm, real_denorm)."""
        if train:
            kwargs = {}
            # DCRNN teacher forcing
            if hasattr(self.model, "teacher_forcing_ratio") and self.model.teacher_forcing_ratio > 0:
                kwargs["y"] = y[..., self.target_channel:self.target_channel+1]
            pred = self.model(x, adj=adj, **kwargs)
        else:
            with torch.no_grad():
                pred = self.model(x, adj=adj)

        # handle MegaCRN auxiliary memory loss
        mem_loss = 0.0
        if isinstance(pred, tuple):
            pred, mem_loss = pred

        # take target channel
        pred = pred[..., self.target_channel:self.target_channel+1]  # [B, H, N, 1]
        real = y[..., self.target_channel:self.target_channel+1]

        pred_denorm = self.scaler.inverse_transform(pred)
        real_denorm = real  # ground truth is NOT normalized

        loss = masked_mae(pred_denorm, real_denorm)
        if isinstance(mem_loss, torch.Tensor):
            loss = loss + mem_loss

        return loss, pred_denorm, real_denorm

    def train_epoch(self, loader, adj, epoch: int) -> dict:
        self.model.train()
        losses, maes, mapes, rmses = [], [], [], []

        for x, y in loader:
            x = x.to(self.device)
            y = y.to(self.device)

            self.optimizer.zero_grad()
            loss, pred, real = self._forward(x, y, adj, train=True)
            loss.backward()

            if self.clip:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)

            self.optimizer.step()

            with torch.no_grad():
                losses.append(loss.item())
                maes.append(masked_mae(pred, real).item())
                mapes.append(masked_mape(pred, real).item())
                rmses.append(masked_rmse(pred, real).item())

        return {
            "loss": sum(losses) / len(losses),
            "mae":  sum(maes)   / len(maes),
            "mape": sum(mapes)  / len(mapes),
            "rmse": sum(rmses)  / len(rmses),
        }

    @torch.no_grad()
    def eval_epoch(self, loader, adj) -> dict:
        self.model.eval()
        losses, maes, mapes, rmses = [], [], [], []

        for x, y in loader:
            x = x.to(self.device)
            y = y.to(self.device)
            loss, pred, real = self._forward(x, y, adj, train=False)
            losses.append(loss.item())
            maes.append(masked_mae(pred, real).item())
            mapes.append(masked_mape(pred, real).item())
            rmses.append(masked_rmse(pred, real).item())

        return {
            "loss": sum(losses) / len(losses),
            "mae":  sum(maes)   / len(maes),
            "mape": sum(mapes)  / len(mapes),
            "rmse": sum(rmses)  / len(rmses),
        }

    @torch.no_grad()
    def evaluate_per_horizon(self, loader, adj, horizons=(3, 6, 9, 12)) -> dict:
        """Evaluate metrics at specific prediction horizons."""
        self.model.eval()
        all_preds, all_reals = [], []

        for x, y in loader:
            x = x.to(self.device)
            y = y.to(self.device)
            _, pred, real = self._forward(x, y, adj, train=False)
            all_preds.append(pred.cpu())
            all_reals.append(real.cpu())

        preds = torch.cat(all_preds, dim=0)  # [B_total, H, N, 1]
        reals = torch.cat(all_reals, dim=0)

        H = preds.size(1)
        results = {}
        for h in horizons:
            if h > H:
                continue
            p = preds[:, h - 1, :, :]
            r = reals[:, h - 1, :, :]
            results[f"h{h:02d}"] = {
                "mae":  masked_mae(p, r).item(),
                "mape": masked_mape(p, r).item(),
                "rmse": masked_rmse(p, r).item(),
            }

        # overall average
        results["avg"] = {
            "mae":  masked_mae(preds, reals).item(),
            "mape": masked_mape(preds, reals).item(),
            "rmse": masked_rmse(preds, reals).item(),
        }
        return results

    @torch.no_grad()
    def measure_efficiency(self, loader, adj, n_batches: int = 20) -> dict:
        """
        Measure full efficiency profile for lightweight comparison:
          - Parameters (M)
          - Model size on disk (MB)
          - GFLOPs per forward pass
          - Inference latency (ms/batch, ms/sample)
          - Throughput (samples/sec)
          - Peak GPU memory (MB)
        """
        self.model.eval()

        # ── 1. Parameters ──────────────────────────────────────────────
        num_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        # model size: fp32 bytes -> MB
        param_size_mb = sum(
            p.numel() * p.element_size() for p in self.model.parameters()
        ) / 1e6

        # ── 2. GFLOPs via torch.profiler ───────────────────────────────
        x_sample, _ = next(iter(loader))
        x_sample = x_sample[:1].to(self.device)   # single sample for FLOPs

        gflops = 0.0
        try:
            from torch.profiler import profile, ProfilerActivity
            with profile(
                activities=[ProfilerActivity.CPU],
                with_flops=True,
                record_shapes=True,
            ) as prof:
                _ = self.model(x_sample, adj=adj)
            total_flops = sum(e.flops for e in prof.key_averages() if e.flops > 0)
            gflops = total_flops / 1e9
        except Exception:
            gflops = -1.0   # profiler unavailable or model not supported

        # ── 3. Warm-up ─────────────────────────────────────────────────
        x_warm, _ = next(iter(loader))
        x_warm = x_warm.to(self.device)
        for _ in range(3):
            _ = self.model(x_warm, adj=adj)
        if self.device.type == "cuda":
            torch.cuda.synchronize()

        # ── 4. Latency & Throughput ────────────────────────────────────
        times = []
        total_samples = 0
        for i, (x, _) in enumerate(loader):
            if i >= n_batches:
                break
            x = x.to(self.device)
            B = x.size(0)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = self.model(x, adj=adj)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            total_samples += B

        avg_batch_ms  = sum(times) / len(times) * 1000
        avg_sample_ms = avg_batch_ms / (total_samples / len(times))
        throughput    = total_samples / sum(times)           # samples/sec

        # ── 5. Peak GPU Memory ─────────────────────────────────────────
        peak_gpu_mb = 0.0
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            x_mem, _ = next(iter(loader))
            x_mem = x_mem.to(self.device)
            _ = self.model(x_mem, adj=adj)
            torch.cuda.synchronize()
            peak_gpu_mb = torch.cuda.max_memory_allocated(self.device) / 1e6

        return {
            "num_params":        num_params,
            "params_M":          round(num_params / 1e6, 4),
            "param_size_mb":     round(param_size_mb, 3),
            "gflops":            round(gflops, 4),
            "avg_batch_ms":      round(avg_batch_ms, 3),
            "avg_sample_ms":     round(avg_sample_ms, 4),
            "throughput_sps":    round(throughput, 1),
            "peak_gpu_mb":       round(peak_gpu_mb, 1),
        }

    def step_scheduler(self, val_loss: float):
        self.scheduler.step(val_loss)

    def save(self, path: str):
        torch.save(self.model.state_dict(), path)

    def load(self, path: str):
        self.model.load_state_dict(torch.load(path, map_location=self.device))
