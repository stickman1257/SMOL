"""
Train SMOL or a baseline model on a traffic forecasting benchmark.

Examples:
    # SMOL on METR-LA
    python train.py --model smol --data data/METR-LA --dataset metrla \
        --adjdata data/METR-LA/adj.npy

    # SMOL on PEMS-BAY
    python train.py --model smol --data data/PEMS-BAY --dataset pemsbay \
        --adjdata data/PEMS-BAY/adj.npy --adjtype doubletransition

    # SMOL on PEMS04 (sparse; no fixed adj needed)
    python train.py --model smol --data data/PEMS04 --dataset pems04 \
        --adjdata data/PEMS04/adj.npy --adjtype row_norm

    # Baseline
    python train.py --model agcrn --data data/METR-LA --dataset metrla
"""

from __future__ import annotations
import os
import argparse
import json
import time
import numpy as np
import torch

from data import load_dataset, get_adj
from models import build_model, SMOL
from engine import Trainer
from config import SMOLConfig


DATASET_DEFAULTS = {
    "metrla":  {"num_nodes": 207, "tod_size": 288},
    "pemsbay": {"num_nodes": 325, "tod_size": 288},
    "pems04":  {"num_nodes": 307, "tod_size": 288},
    "pems08":  {"num_nodes": 170, "tod_size": 288},
}

BASELINE_DEFAULTS = {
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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",   type=str, required=True,
                   choices=["smol"] + list(BASELINE_DEFAULTS))
    p.add_argument("--data",    type=str, required=True,
                   help="path to data directory")
    p.add_argument("--dataset", type=str, default="metrla",
                   choices=list(DATASET_DEFAULTS))
    p.add_argument("--adjdata", type=str, default=None,
                   help="path to adjacency file (.pkl/.csv/.npy)")
    p.add_argument("--adjtype", type=str, default="doubletransition",
                   choices=["doubletransition", "row_norm", "identity"])
    p.add_argument("--device",     type=str,  default="cuda:0")
    p.add_argument("--batch_size", type=int,  default=64)
    p.add_argument("--epochs",     type=int,  default=100)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--dropout",    type=float, default=0.0)
    p.add_argument("--patience",   type=int,  default=15)
    p.add_argument("--in_dim",     type=int,  default=2)
    p.add_argument("--out_dim",    type=int,  default=1)
    p.add_argument("--save",       type=str,  default="./experiment")
    p.add_argument("--seed",       type=int,  default=42)
    p.add_argument("--eval_horizons", type=str, default="3,6,9,12")
    # SMOL-specific
    p.add_argument("--d_model",  type=int,  default=32)
    p.add_argument("--n_layers", type=int,  default=3)
    p.add_argument("--topk",     type=int,  default=20)
    p.add_argument("--d_state",  type=int,  default=64)
    return p.parse_args()


def build_smol(args, num_nodes, seq_len, horizon, in_dim) -> SMOL:
    cfg = SMOLConfig(
        c_in=in_dim,
        c_out=args.out_dim,
        num_nodes=num_nodes,
        seq_len=seq_len,
        horizon=horizon,
        d_model=args.d_model,
        n_layers=args.n_layers,
        topk=args.topk,
        d_state=args.d_state,
        dropout=args.dropout,
    )
    return SMOL(cfg)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.save, exist_ok=True)

    print(f"[Data] Loading from {args.data} ...")
    dl     = load_dataset(args.data, args.batch_size)
    scaler = dl["scaler"]

    seq_len   = dl["x_train"].shape[1]
    horizon   = dl["y_train"].shape[1]
    in_dim    = dl["x_train"].shape[-1]
    ds_cfg    = DATASET_DEFAULTS.get(args.dataset, {"num_nodes": None, "tod_size": 288})
    num_nodes = ds_cfg["num_nodes"] or dl["x_train"].shape[2]
    tod_size  = ds_cfg["tod_size"]
    print(f"[Data] seq_len={seq_len}, horizon={horizon}, num_nodes={num_nodes}, in_dim={in_dim}")

    adj = None
    if args.adjdata:
        adj = get_adj(args.adjdata, num_nodes, args.adjtype, device)
        print(f"[Adj] {args.adjdata}  shape={adj.shape}")

    # ── Build model ──────────────────────────────────────────────────────────
    if args.model == "smol":
        model = build_smol(args, num_nodes, seq_len, horizon, in_dim)
        if adj is not None:
            model.set_adj(adj)
    else:
        kwargs = dict(num_nodes=num_nodes, in_dim=in_dim, out_dim=args.out_dim,
                      horizon=horizon, dropout=args.dropout)
        kwargs.update(BASELINE_DEFAULTS.get(args.model, {}))
        if args.model == "stid":
            kwargs.update(seq_len=seq_len, tod_size=tod_size)
        elif args.model in ("stgcn", "stmamba", "pdformer"):
            kwargs["seq_len"] = seq_len
        model = build_model(args.model, **kwargs)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] {args.model} | params: {n_params / 1e6:.3f}M")

    trainer       = Trainer(model, scaler, device, lr=args.lr)
    eval_horizons = [int(h) for h in args.eval_horizons.split(",")]
    save_prefix   = os.path.join(args.save, f"{args.model}_{args.dataset}")

    # ── Training loop ────────────────────────────────────────────────────────
    best_val_mae = float("inf")
    wait = 0
    history = []
    epoch_train_times = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_metrics = trainer.train_epoch(dl["train_loader"], adj, epoch)
        epoch_sec     = time.perf_counter() - t0
        epoch_train_times.append(epoch_sec)

        val_metrics = trainer.eval_epoch(dl["val_loader"], adj)
        trainer.step_scheduler(val_metrics["mae"])
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics,
                        "train_sec": round(epoch_sec, 2)})

        print(
            f"Epoch {epoch:03d} ({epoch_sec:.1f}s) | "
            f"Train MAE={train_metrics['mae']:.4f} MAPE={train_metrics['mape']:.4f} "
            f"RMSE={train_metrics['rmse']:.4f} | "
            f"Val MAE={val_metrics['mae']:.4f} MAPE={val_metrics['mape']:.4f} "
            f"RMSE={val_metrics['rmse']:.4f}",
            flush=True,
        )

        if val_metrics["mae"] < best_val_mae:
            best_val_mae = val_metrics["mae"]
            wait = 0
            trainer.save(f"{save_prefix}_best.pth")
        else:
            wait += 1
        if wait >= args.patience:
            print(f"Early stopping at epoch {epoch}")
            break

    # ── Test evaluation ──────────────────────────────────────────────────────
    trainer.load(f"{save_prefix}_best.pth")
    test_results = trainer.evaluate_per_horizon(
        dl["test_loader"], adj, horizons=eval_horizons
    )
    efficiency = trainer.measure_efficiency(dl["test_loader"], adj)

    print("\n===== TEST RESULTS =====")
    for k, v in test_results.items():
        print(f"  {k}: MAE={v['mae']:.4f} MAPE={v['mape']:.4f} RMSE={v['rmse']:.4f}")

    avg_epoch_sec = sum(epoch_train_times) / len(epoch_train_times)
    efficiency["avg_epoch_train_sec"] = round(avg_epoch_sec, 2)
    efficiency["total_epochs"] = len(epoch_train_times)

    print("\n===== EFFICIENCY =====")
    for k, v in efficiency.items():
        print(f"  {k}: {v}")

    results = {"model": args.model, "dataset": args.dataset, "test": test_results,
               "efficiency": efficiency, "best_val_mae": best_val_mae, "history": history}
    with open(f"{save_prefix}_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {save_prefix}_results.json")


if __name__ == "__main__":
    main()
