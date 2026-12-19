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


def compute_spin_ldos_loss(
    pred_ldos: torch.Tensor,
    true_ldos: torch.Tensor,
    e_min: float,
    e_max: float,
    delta_e: float,
    integral_weight: float = 0.1,
    smooth_l1_beta: float = 0.01,
    spin_diff_weight: float = 1.0,
    fermi_window_ev: float = 1.0,
    fermi_weight: float = 3.0,
    mag_sum_rule_weight: float = 0.5,
    true_magmoms: torch.Tensor | None = None,
    target_variance: float | torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute spin-resolved LDOS loss on ``[N_nodes, 2, num_bins]`` in ``(N_tot, delta_N)`` basis.

    Combines:
      1. Smooth L1 + electron-count integral conservation on ``N_tot(E)``.
      2. Fermi-window weighted Smooth L1 on ``delta_N(E)`` (upweighting
         ``|E| <= fermi_window_ev`` around ``E_F = 0 eV``).
      3. Integrated-moment sum-rule loss ``L_mag = mean((m_i^DFT - int_{E_min}^0 delta_N_i(E) dE)^2)``.

    Args:
        pred_ldos: Predicted spin-resolved LDOS ``[N_nodes, 2, num_bins]``.
        true_ldos: Reference spin-resolved LDOS ``[N_nodes, 2, num_bins]`` (or ``[N_nodes, num_bins]``
            for non-magnetic frames, which is promoted with zero ``delta_N``).
        e_min: Minimum energy grid bound in eV (relative to ``E_F = 0``).
        e_max: Maximum energy grid bound in eV (relative to ``E_F = 0``).
        delta_e: Grid spacing in eV.
        integral_weight: Weight on the valence-electron integral MSE term.
        smooth_l1_beta: Smooth L1 beta transition parameter.
        spin_diff_weight: Weight on the ``delta_N(E)`` spectral loss.
        fermi_window_ev: Half-width of the Fermi window around ``E_F = 0`` in eV.
        fermi_weight: Multiplicative weight for bins inside ``[-fermi_window_ev, +fermi_window_ev]``.
        mag_sum_rule_weight: Weight on the integrated magnetic-moment sum-rule MSE.
        true_magmoms: Optional DFT reference per-atom magnetic moments ``[N_nodes]`` in Bohr magnetons.
        target_variance: Optional empirical LDOS variance scaling.

    Returns:
        Tuple of ``(total_loss, diagnostics_dict)``.
    """
    true_ldos = true_ldos.to(device=pred_ldos.device, dtype=pred_ldos.dtype)
    if true_ldos.ndim == 2:
        true_ldos = torch.stack([true_ldos, torch.zeros_like(true_ldos)], dim=1)
    if pred_ldos.ndim != 3 or pred_ldos.size(1) != 2 or true_ldos.shape != pred_ldos.shape:
        raise ValueError(
            f"Expected spin LDOS tensors of shape [N, 2, M], got pred={pred_ldos.shape}, true={true_ldos.shape}"
        )

    pred_tot = pred_ldos[:, 0, :]
    pred_diff = pred_ldos[:, 1, :]
    true_tot = true_ldos[:, 0, :]
    true_diff = true_ldos[:, 1, :]

    tot_loss, tot_diag = compute_ldos_loss(
        pred_tot,
        true_tot,
        delta_e=delta_e,
        integral_weight=integral_weight,
        smooth_l1_beta=smooth_l1_beta,
        target_variance=target_variance,
    )

    num_bins = pred_ldos.size(-1)
    energy_grid = torch.linspace(e_min, e_max, num_bins, device=pred_ldos.device, dtype=pred_ldos.dtype)
    fermi_mask = energy_grid.abs() <= fermi_window_ev
    bin_weights = torch.where(
        fermi_mask,
        torch.full_like(energy_grid, float(fermi_weight)),
        torch.ones_like(energy_grid),
    )
    bin_weights = bin_weights / bin_weights.mean().clamp(min=1e-8)

    diff_elem = F.smooth_l1_loss(pred_diff, true_diff, beta=smooth_l1_beta, reduction="none")
    diff_loss = (diff_elem * bin_weights.unsqueeze(0)).mean()
    if target_variance is not None and float(target_variance) > 1e-8:
        diff_loss = diff_loss / float(target_variance)

    total_loss = tot_loss + spin_diff_weight * diff_loss

    occupied_mask = (energy_grid <= 0.0).to(dtype=pred_ldos.dtype)
    pred_mag_int = (pred_diff * occupied_mask.unsqueeze(0)).sum(dim=-1) * delta_e

    mag_sum_mae = 0.0
    if true_magmoms is not None and mag_sum_rule_weight > 0.0:
        m_true = true_magmoms.to(device=pred_ldos.device, dtype=pred_ldos.dtype).reshape(-1)
        mag_sum_loss = F.mse_loss(pred_mag_int, m_true)
        total_loss = total_loss + mag_sum_rule_weight * mag_sum_loss
        with torch.no_grad():
            mag_sum_mae = float((pred_mag_int.detach() - m_true).abs().mean().item())

    with torch.no_grad():
        diff_err = pred_diff.detach() - true_diff
        diff_mae = float(diff_err.abs().mean().item())
        fermi_diff_mae = (
            float(diff_err[:, fermi_mask].abs().mean().item()) if bool(fermi_mask.any()) else diff_mae
        )
        all_err = pred_ldos.detach() - true_ldos
        all_mae = float(all_err.abs().mean().item())
        all_rmse = float(all_err.pow(2).mean().sqrt().item())
        all_r2 = compute_r2(pred_ldos, true_ldos)

    diag = {
        "ldos_mae": all_mae,
        "ldos_rmse": all_rmse,
        "ldos_r2": all_r2,
        "ldos_tot_mae": tot_diag["ldos_mae"],
        "ldos_diff_mae": diff_mae,
        "ldos_diff_fermi_mae": fermi_diff_mae,
        "ldos_loss": float((tot_loss + spin_diff_weight * diff_loss).detach().item()),
        "ldos_integral_mae": tot_diag["ldos_integral_mae"],
        "ldos_mag_sum_rule_mae": mag_sum_mae,
    }
    return total_loss, diag


def compute_magmom_loss(
    pred_magmoms: torch.Tensor,
    true_magmoms: torch.Tensor,
    target_variance: float | torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute MSE loss and diagnostics for per-atom scalar magnetic moments (Bohr magnetons)."""
    m_true = true_magmoms.to(device=pred_magmoms.device, dtype=pred_magmoms.dtype).reshape(-1)
    m_pred = pred_magmoms.reshape(-1)
    raw_mse = F.mse_loss(m_pred, m_true)
    loss = (
        raw_mse / float(target_variance)
        if (target_variance is not None and float(target_variance) > 1e-8)
        else raw_mse
    )
    with torch.no_grad():
        err = m_pred.detach() - m_true
        mae = float(err.abs().mean().item())
        rmse = float(err.pow(2).mean().sqrt().item())
        r2 = compute_r2(m_pred, m_true)

    return loss, {
        "magmom_mae": mae,
        "magmom_rmse": rmse,
        "magmom_mse": float(raw_mse.detach().item()),
        "magmom_r2": r2,
    }
