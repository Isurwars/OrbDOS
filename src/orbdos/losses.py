"""Multi-task physical and electronic structure loss functions for OrbDOS."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def compute_r2(pred: torch.Tensor, true: torch.Tensor) -> float:
    """Compute variance-normalized R² coefficient of determination."""
    with torch.no_grad():
        pred_flat = pred.detach().reshape(-1).to(dtype=torch.float64)
        true_flat = true.detach().reshape(-1).to(dtype=torch.float64)
        if true_flat.numel() == 0:
            return 0.0
        var_true = torch.var(true_flat, unbiased=False)
        if var_true < 1e-8:
            return 0.0
        mse = torch.mean((pred_flat - true_flat) ** 2)
        return float((1.0 - mse / var_true).item())


def compute_force_loss(
    pred_forces: torch.Tensor,
    true_forces: torch.Tensor,
    target_variance: float | torch.Tensor | None = None,
    loss_type: str = "mse",
    huber_delta: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute force loss (MSE or Huber) and physical diagnostics in eV/Å.

    Args:
        pred_forces: Predicted atomic forces ``[N_nodes, 3]``.
        true_forces: Reference atomic forces ``[N_nodes, 3]``.
        target_variance: Optional empirical force variance for normalization.
        loss_type: ``"mse"`` or ``"huber"`` (recommended for liquid/amorphous outliers).
        huber_delta: Huber transition threshold in eV/Å.

    Returns:
        Tuple of ``(loss_tensor, diagnostics_dict)``.
    """
    true_forces = true_forces.to(device=pred_forces.device, dtype=pred_forces.dtype)
    if loss_type == "huber":
        raw_loss = F.huber_loss(pred_forces, true_forces, delta=huber_delta)
    elif loss_type == "mse":
        raw_loss = F.mse_loss(pred_forces, true_forces)
    else:
        raise ValueError(f"Unsupported force loss_type: {loss_type!r}")

    loss = (
        raw_loss / float(target_variance)
        if (target_variance is not None and float(target_variance) > 1e-8)
        else raw_loss
    )

    with torch.no_grad():
        errors = pred_forces.detach() - true_forces
        mae = float(errors.abs().mean().item())
        rmse = float(errors.pow(2).mean().sqrt().item())
        max_err = float(errors.abs().max().item()) if errors.numel() > 0 else 0.0
        r2 = compute_r2(pred_forces, true_forces)

    return loss, {
        "force_mae": mae,
        "force_rmse": rmse,
        "force_max_err": max_err,
        "force_loss": float(raw_loss.detach().item()),
        "force_r2": r2,
    }


def compute_energy_loss(
    pred_energy: torch.Tensor,
    true_energy: torch.Tensor,
    target_variance: float | torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute MSE loss and diagnostics for per-atom energies (eV/atom)."""
    true_energy = true_energy.to(device=pred_energy.device, dtype=pred_energy.dtype)
    raw_mse = F.mse_loss(pred_energy, true_energy)
    loss = (
        raw_mse / float(target_variance)
        if (target_variance is not None and float(target_variance) > 1e-8)
        else raw_mse
    )

    with torch.no_grad():
        errors = pred_energy.detach() - true_energy
        mae = float(errors.abs().mean().item())
        rmse = float(errors.pow(2).mean().sqrt().item())
        r2 = compute_r2(pred_energy, true_energy)

    return loss, {
        "energy_mae": mae,
        "energy_rmse": rmse,
        "energy_mse": float(raw_mse.detach().item()),
        "energy_r2": r2,
    }


def compute_stress_loss(
    pred_stress: torch.Tensor,
    true_stress: torch.Tensor,
    target_variance: float | torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute MSE loss and diagnostics for stress tensors, masking non-finite rows."""
    true_stress = true_stress.to(device=pred_stress.device, dtype=pred_stress.dtype)
    if true_stress.ndim == 2:
        valid_mask = torch.isfinite(true_stress).all(dim=-1)
        if not bool(valid_mask.any()):
            return torch.tensor(0.0, device=pred_stress.device, dtype=pred_stress.dtype), {}
        pred_valid = pred_stress[valid_mask]
        true_valid = true_stress[valid_mask]
    else:
        if not bool(torch.isfinite(true_stress).all()):
            return torch.tensor(0.0, device=pred_stress.device, dtype=pred_stress.dtype), {}
        pred_valid = pred_stress
        true_valid = true_stress

    raw_mse = F.mse_loss(pred_valid, true_valid)
    loss = (
        raw_mse / float(target_variance)
        if (target_variance is not None and float(target_variance) > 1e-8)
        else raw_mse
    )

    with torch.no_grad():
        errors = pred_valid.detach() - true_valid
        mae = float(errors.abs().mean().item())
        rmse = float(errors.pow(2).mean().sqrt().item())
        r2 = compute_r2(pred_valid, true_valid)

    return loss, {
        "stress_mae": mae,
        "stress_rmse": rmse,
        "stress_mse": float(raw_mse.detach().item()),
        "stress_r2": r2,
    }


def compute_ldos_loss(
    pred_ldos: torch.Tensor,
    true_ldos: torch.Tensor,
    delta_e: float,
    integral_weight: float = 0.1,
    smooth_l1_beta: float = 0.01,
    target_variance: float | torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Smooth L1 curve loss plus electron-count integral conservation loss.

    Args:
        pred_ldos: Predicted atomic LDOS ``[N_nodes, num_bins]`` (>= 0).
        true_ldos: Reference atomic LDOS ``[N_nodes, num_bins]`` (>= 0).
        delta_e: Energy grid spacing ``(e_max - e_min) / (num_bins - 1)`` in eV.
        integral_weight: Weight on the valence-electron integral MSE term.
        smooth_l1_beta: Smooth L1 beta transition parameter.
        target_variance: Optional empirical LDOS variance scaling.

    Returns:
        Tuple of ``(total_loss, diagnostics_dict)``.
    """
    true_ldos = true_ldos.to(device=pred_ldos.device, dtype=pred_ldos.dtype)
    shape_loss = F.smooth_l1_loss(pred_ldos, true_ldos, beta=smooth_l1_beta)
    if target_variance is not None and float(target_variance) > 1e-8:
        shape_loss = shape_loss / float(target_variance)

    if integral_weight > 0.0:
        pred_int = pred_ldos.sum(dim=-1) * delta_e
        true_int = true_ldos.sum(dim=-1) * delta_e
        int_loss = F.mse_loss(pred_int, true_int)
        total_loss = shape_loss + integral_weight * int_loss
    else:
        total_loss = shape_loss

    with torch.no_grad():
        errors = pred_ldos.detach() - true_ldos
        mae = float(errors.abs().mean().item())
        rmse = float(errors.pow(2).mean().sqrt().item())
        r2 = compute_r2(pred_ldos, true_ldos)
        pred_int_val = pred_ldos.detach().sum(dim=-1) * delta_e
        true_int_val = true_ldos.sum(dim=-1) * delta_e
        int_mae = float((pred_int_val - true_int_val).abs().mean().item())

    return total_loss, {
        "ldos_mae": mae,
        "ldos_rmse": rmse,
        "ldos_r2": r2,
        "ldos_loss": float(shape_loss.detach().item()),
        "ldos_integral_mae": int_mae,
    }
