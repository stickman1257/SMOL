"""
Train baseline models for comparison experiments.
(Local use only — not included in public release)

Example:
    python train_baselines.py --model gwnet --data data/METR-LA --dataset metrla
    python train_baselines.py --model stid  --data data/PEMS04  --dataset pems04
"""

from __future__ import annotations
import os
import argparse
import json
import time
import numpy as np
import torch

from data import load_dataset, get_adj
from models import build_model, MODEL_REGISTRY
from engine import Trainer


DATASET_DEFAULTS = {
    "metrla":  {"num_nodes": 207, "tod_size": 288},
    "pemsbay": {"num_nodes": 325, "tod_size": 288},
    "pems04":  {"num_nodes": 307, "tod_size": 288},
    "pems08":  {"num_nodes": 170, "tod_size": 288},
}

MODEL_DEFAULTS = {
    "stid":     {"d_model": 64,  "n_layers": 4},
    "gwnet":    {"residual_channels": 32, "dilation_channels": 32, "layers": 8},
    "mtgnn":    {"d_model": 32,  "n_layers": 3},
    "agcrn":    {"hid_dim": 64,  "n_layers": 2},
    "stgcn":    {"d_model": 64,  "n_blocks": 2},
    "dcrnn":    {"hid_dim": 64,  "n_layers": 2, "teacher_forcing_ratio": 0.5},
    "megacrn":  {"hid_dim": 64,  "n_layers": 1, "mem_slots": 20},
    "stmamba":  {"d_model": 64,  "n_layers": 3, "d_state": 16},
    "pdformer": {"d_model": 64,  "n_layers": 3, "n_heads": 4, "d_ff": 256, "k_hop": 3},
}

BASELINE_CHOICES = [m for m in MODEL_REGISTRY if m != "smol"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",    type=str, required=True, choices=BASELINE_CHOICES)
    p.add_argument("--data",     type=str, required=True)
    p.add_argument("--dataset",  type=str, default="metrla", choices=list(DATASET_DEFAULTS))
    p.add_argument("--adjdata",  type=str, default=None)
    p.add_argument("--adjtype",  type=str, default="doubletransition")
    p.add_argument("--device",   type=str, default="cuda:0")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs",   type=int, default=100)
    p.add_argument("--lr",       type=float, default=1e-3)
    p.add_argument("--dropout",  type=float, default=0.3)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--save",     type=str, default="./experiment")
    p.add_argument("--seed",     type=int, default=42)
    p.add_argument("--eval_horizons", type=str, default="3,6,9,12")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.save, exist_ok=True)

    dl        = load_dataset(args.data, args.batch_size)
    scaler    = dl["scaler"]
    seq_len   = dl["x_train"].shape[1]
    horizon   = dl["y_train"].shape[1]
    in_dim    = dl["x_train"].shape[-1]
    ds_cfg    = DATASET_DEFAULTS[args.dataset]
    num_nodes = ds_cfg["num_nodes"]

    adj = get_adj(args.adjdata, num_nodes, args.adjtype, device) if args.adjdata else None

    model_kwargs = dict(num_nodes=num_nodes, in_dim=in_dim, out_dim=1,
                        horizon=horizon, dropout=args.dropout)
    model_kwargs.update(MODEL_DEFAULTS.get(args.model, {}))
    if args.model == "stid":
        model_kwargs["seq_len"] = seq_len
        model_kwargs["tod_size"] = ds_cfg["tod_size"]
    elif args.model in ("stgcn", "stmamba", "pdformer"):
        model_kwargs["seq_len"] = seq_len

    model = build_model(args.model, **model_kwargs)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] {args.model} | params: {n_params / 1e6:.3f}M")

    trainer       = Trainer(model, scaler, device, lr=args.lr)
    eval_horizons = [int(h) for h in args.eval_horizons.split(",")]
    save_prefix   = os.path.join(args.save, f"{args.model}_{args.dataset}")

    best_val_mae, wait = float("inf"), 0
    history, epoch_times = [], []

    for epoch in range(1, args.epochs + 1):
        t0      = time.perf_counter()
        train_m = trainer.train_epoch(dl["train_loader"], adj, epoch)
        epoch_times.append(time.perf_counter() - t0)

        val_m = trainer.eval_epoch(dl["val_loader"], adj)
        trainer.step_scheduler(val_m["mae"])
        history.append({"epoch": epoch, "train": train_m, "val": val_m,
                         "train_sec": round(epoch_times[-1], 2)})

        print(f"Epoch {epoch:03d} ({epoch_times[-1]:.1f}s) | "
              f"Train MAE={train_m['mae']:.4f} | Val MAE={val_m['mae']:.4f}", flush=True)

        if val_m["mae"] < best_val_mae:
            best_val_mae = val_m["mae"]
            wait = 0
            trainer.save(f"{save_prefix}_best.pth")
        else:
            wait += 1
            if wait >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

    trainer.load(f"{save_prefix}_best.pth")
    test_results = trainer.evaluate_per_horizon(dl["test_loader"], adj, horizons=eval_horizons)
    efficiency   = trainer.measure_efficiency(dl["test_loader"], adj)
    efficiency["avg_epoch_train_sec"] = round(sum(epoch_times) / len(epoch_times), 2)

    print("\n===== TEST RESULTS =====")
    for k, v in test_results.items():
        print(f"  {k}: MAE={v['mae']:.4f} MAPE={v['mape']:.4f} RMSE={v['rmse']:.4f}")

    with open(f"{save_prefix}_results.json", "w") as f:
        json.dump({"model": args.model, "dataset": args.dataset,
                   "test": test_results, "efficiency": efficiency,
                   "best_val_mae": best_val_mae, "history": history}, f, indent=2)
    print(f"\nResults saved to {save_prefix}_results.json")


if __name__ == "__main__":
    main()
