import torch
import numpy as np


def masked_mae(pred: torch.Tensor, real: torch.Tensor, null_val: float = 0.0) -> torch.Tensor:
    if np.isnan(null_val):
        mask = ~torch.isnan(real)
    else:
        mask = real.abs() > 1e-4
    mask = mask.float()
    mask /= mask.mean().clamp(min=1e-8)
    mask = torch.nan_to_num(mask, nan=0.0)
    return (torch.abs(pred - real) * mask).mean()


def masked_mape(pred: torch.Tensor, real: torch.Tensor, null_val: float = 0.0) -> torch.Tensor:
    if np.isnan(null_val):
        mask = ~torch.isnan(real)
    else:
        mask = real.abs() > 1e-4
    mask = mask.float()
    mask /= mask.mean().clamp(min=1e-8)
    mask = torch.nan_to_num(mask, nan=0.0)
    return (torch.abs((pred - real) / real.abs().clamp(min=1e-8)) * mask).mean()


def masked_rmse(pred: torch.Tensor, real: torch.Tensor, null_val: float = 0.0) -> torch.Tensor:
    if np.isnan(null_val):
        mask = ~torch.isnan(real)
    else:
        mask = real.abs() > 1e-4
    mask = mask.float()
    mask /= mask.mean().clamp(min=1e-8)
    mask = torch.nan_to_num(mask, nan=0.0)
    return torch.sqrt(((pred - real) ** 2 * mask).mean())


def compute_metrics(pred: torch.Tensor, real: torch.Tensor) -> dict:
    return {
        "mae": masked_mae(pred, real).item(),
        "mape": masked_mape(pred, real).item(),
        "rmse": masked_rmse(pred, real).item(),
    }
