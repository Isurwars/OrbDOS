"""PyTorch training, evaluation, streaming metrics, and atomic checkpointing for OrbDOS."""

from __future__ import annotations

import logging
import math
import os
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import tqdm
from orb_models.common.atoms.abstract_atoms_adapter import AbstractAtomsAdapter
from orb_models.common.models.base import ModelMixin
from orb_models.common.training.metrics import ScalarMetricTracker
from torch.utils.data import DataLoader, Subset

from orbdos.config import OrbDOSConfig
from orbdos.losses import (
    compute_energy_loss,
    compute_force_loss,
    compute_ldos_loss,
    compute_magmom_loss,
    compute_spin_ldos_loss,
    compute_stress_loss,
)
from orbdos.models import LDOSHead, MagmomHead, SpinConditioningAdapter

logger = logging.getLogger(__name__)


def build_loss_weights(cfg: OrbDOSConfig) -> dict[str, float]:
    """Translate ``OrbDOSConfig`` loss weights into the ORB backbone weight dictionary."""
    is_conservative = "conservative" in cfg.model.base_model
    loss_weights: dict[str, float] = {
        "energy": cfg.loss.energy_weight,
        "grad_forces" if is_conservative else "forces": cfg.loss.forces_weight,
    }
    if cfg.loss.stress_weight > 0.0:
        loss_weights["grad_stress" if is_conservative else "stress"] = cfg.loss.stress_weight
    return loss_weights


def build_optimizer(
    model: ModelMixin,
    ldos_head: LDOSHead | None,
    cfg: OrbDOSConfig,
    spin_adapter: SpinConditioningAdapter | None = None,
    magmom_head: MagmomHead | None = None,
) -> torch.optim.Optimizer:
    """Build AdamW optimizer with separate reference, backbone, and head parameter groups.

    Uses ``weight_decay=1e-4`` on 2D+ ``LDOSHead`` weight matrices and ``0.0`` on
    biases, LayerNorms, backbone weights, and reference energies. Keeps
    ``backbone_lr`` as the scheduler base LR even when the backbone starts frozen
    (gating is controlled via ``param.requires_grad``).
    """
    params: list[dict[str, Any]] = []
    ref_params: list[torch.nn.Parameter] = []

    if cfg.model.trainable_reference_energies and hasattr(model, "heads") and "energy" in model.heads:
        ref_params = list(model.heads["energy"].reference.parameters())
        params.append({"params": ref_params, "lr": 0.05, "weight_decay": 0.0, "name": "reference_energies"})

    ref_param_set = set(ref_params)
    ldos_decay_params: list[torch.nn.Parameter] = []
    ldos_no_decay_params: list[torch.nn.Parameter] = []
    if ldos_head is not None:
        for p in ldos_head.parameters():
            if p.ndim >= 2:
                ldos_decay_params.append(p)
            else:
                ldos_no_decay_params.append(p)
    for extra_mod in (spin_adapter, magmom_head):
        if extra_mod is not None:
            for p in extra_mod.parameters():
                if p.ndim >= 2:
                    ldos_decay_params.append(p)
                else:
                    ldos_no_decay_params.append(p)

    has_physics = (
        cfg.loss.energy_weight > 0.0 or cfg.loss.forces_weight > 0.0 or cfg.loss.stress_weight > 0.0
    )
    orb_head_params: list[torch.nn.Parameter] = []
    if hasattr(model, "heads"):
        for head_name, head in model.heads.items():
            if not has_physics:
                for p in head.parameters():
                    p.requires_grad = False
                continue
            if head_name == "energy" and ref_param_set:
                orb_head_params.extend([p for p in head.parameters() if p not in ref_param_set])
            else:
                orb_head_params.extend(list(head.parameters()))

    head_param_set = set(ldos_decay_params).union(ldos_no_decay_params, orb_head_params, ref_param_set)

    include_backbone = (not cfg.model.freeze_backbone) or (cfg.model.unfreeze_epoch is not None)
    if include_backbone:
        backbone_params = [p for p in model.parameters() if p not in head_param_set]
        if backbone_params:
            if cfg.model.freeze_backbone:
                for p in backbone_params:
                    p.requires_grad = False
            params.append(
                {
                    "params": backbone_params,
                    "lr": cfg.training.backbone_lr,
                    "weight_decay": 0.0,
                    "name": "backbone",
                }
            )
    elif cfg.model.freeze_backbone:
        for p in model.parameters():
            if p not in head_param_set:
                p.requires_grad = False

    freeze_orb_heads_initially = (
        cfg.model.freeze_backbone
        and cfg.model.unfreeze_epoch is not None
        and cfg.model.unfreeze_epoch > 0
    )
    if orb_head_params:
        if freeze_orb_heads_initially:
            for p in orb_head_params:
                p.requires_grad = False
        params.append({"params": orb_head_params, "lr": cfg.training.lr, "weight_decay": 0.0, "name": "orb_heads"})
    if ldos_decay_params:
        params.append(
            {"params": ldos_decay_params, "lr": cfg.training.lr, "weight_decay": 1e-4, "name": "ldos_head_decay"}
        )
    if ldos_no_decay_params:
        params.append(
            {"params": ldos_no_decay_params, "lr": cfg.training.lr, "weight_decay": 0.0, "name": "ldos_head_no_decay"}
        )

    return torch.optim.AdamW(params)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: OrbDOSConfig,
    total_epochs: int | None = None,
    unfreeze_offset: int | None = None,
) -> tuple[Any | None, int]:
    """Instantiate learning rate scheduler from ``OrbDOSConfig``."""
    sched_type = cfg.training.scheduler
    if sched_type == "none":
        return None, 0

    max_epochs = total_epochs if total_epochs is not None else cfg.training.max_epochs
    warmup_epochs = cfg.training.warmup_epochs
    min_lr = cfg.training.min_lr

    if sched_type == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=max(1, cfg.training.early_stopping_patience // 3),
            min_lr=min_lr,
        )
        return scheduler, 0

    if sched_type == "flat_cosine":
        flat_epochs = (
            (cfg.model.unfreeze_epoch or 0) if unfreeze_offset is None else unfreeze_offset
        )
        cosine_epochs = max(1, max_epochs - flat_epochs)
        schedulers: list[Any] = []
        milestones: list[int] = []
        if flat_epochs > 0:
            schedulers.append(torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=flat_epochs))
            milestones.append(flat_epochs)
        schedulers.append(torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cosine_epochs, eta_min=min_lr))
        if len(schedulers) == 1:
            return schedulers[0], flat_epochs
        return torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=schedulers, milestones=milestones), flat_epochs

    schedulers = []
    milestones = []
    if warmup_epochs > 0:
        start_factor = max(1e-6, min(1.0, min_lr / max(cfg.training.lr, 1e-12)))
        schedulers.append(
            torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=start_factor, end_factor=1.0, total_iters=warmup_epochs
            )
        )
        milestones.append(warmup_epochs)

    cosine_epochs = max(1, max_epochs - warmup_epochs)
    schedulers.append(torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cosine_epochs, eta_min=min_lr))
    if len(schedulers) == 1:
        return schedulers[0], 0
    return torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=schedulers, milestones=milestones), warmup_epochs


class EarlyStopping:
    """Early stopping monitor with NaN/Inf protection."""

    def __init__(self, patience: int = 15, min_delta: float = 1e-4, mode: str = "min") -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score: float | None = None
        self.early_stop = False
        self.best_epoch = -1

    def step(self, score: float, epoch: int) -> bool:
        """Update early stopping state and return ``True`` if a new best score is reached."""
        if self.patience <= 0 or math.isnan(score) or math.isinf(score):
            return False

        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            return True

        improved = (
            score < (self.best_score - self.min_delta)
            if self.mode == "min"
            else score > (self.best_score + self.min_delta)
        )
        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
            return True

        self.counter += 1
        if self.counter >= self.patience:
            self.early_stop = True
        return False


def save_checkpoint(
    path: str,
    epoch: int,
    model: torch.nn.Module,
    ldos_head: LDOSHead | None,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Any | None,
    config: dict[str, Any] | None = None,
    filename: str | None = None,
    spin_adapter: SpinConditioningAdapter | None = None,
    magmom_head: MagmomHead | None = None,
) -> str:
    """Atomically save a training checkpoint to disk."""
    os.makedirs(path, exist_ok=True)
    payload = {
        "epoch": epoch,
        "state_dict": model.state_dict(),
        "ldos_head_state": ldos_head.state_dict() if ldos_head is not None else None,
        "spin_adapter_state": spin_adapter.state_dict() if spin_adapter is not None else None,
        "magmom_head_state": magmom_head.state_dict() if magmom_head is not None else None,
        "optimizer": optimizer.state_dict(),
        "lr_scheduler": lr_scheduler.state_dict() if lr_scheduler is not None else None,
        "config": config or {},
    }
    filepath = os.path.join(path, filename or f"checkpoint_epoch{epoch}.ckpt")
    tmp_path = f"{filepath}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, filepath)
    logger.info("Saved checkpoint to %s", filepath)
    return filepath


def resume_checkpoint(
    checkpoint_path: str,
    model: torch.nn.Module,
    ldos_head: LDOSHead | None,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Any | None,
    device: torch.device | str,
    unfreeze_epoch: int | None = None,
    spin_adapter: SpinConditioningAdapter | None = None,
    magmom_head: MagmomHead | None = None,
) -> int:
    """Restore model, optional LDOS/spin heads, optimizer, and scheduler from a checkpoint."""
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])

    if ldos_head is not None and checkpoint.get("ldos_head_state") is not None:
        ldos_head.load_state_dict(checkpoint["ldos_head_state"])
    if spin_adapter is not None and checkpoint.get("spin_adapter_state") is not None:
        spin_adapter.load_state_dict(checkpoint["spin_adapter_state"])
    if magmom_head is not None and checkpoint.get("magmom_head_state") is not None:
        magmom_head.load_state_dict(checkpoint["magmom_head_state"])

    try:
        optimizer.load_state_dict(checkpoint["optimizer"])
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)
    except Exception as exc:
        logger.warning("Skipping incompatible optimizer state: %s", exc)

    start_epoch = int(checkpoint.get("epoch", -1)) + 1
    if unfreeze_epoch is not None and start_epoch >= unfreeze_epoch:
        for param in model.parameters():
            param.requires_grad = True

    if lr_scheduler is not None and checkpoint.get("lr_scheduler") is not None:
        try:
            lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
        except Exception as exc:
            logger.warning("Skipping incompatible scheduler state: %s", exc)

    return start_epoch


class StreamingMetric:
    """Online O(1)-memory computation of MAE, RMSE, and R²."""

    def __init__(self) -> None:
        self.n: int = 0
        self.sum_abs_err: float = 0.0
        self.sum_sq_err: float = 0.0
        self.sum_y: float = 0.0
        self.sum_y2: float = 0.0

    def update(self, y_true: np.ndarray | torch.Tensor | float, y_pred: np.ndarray | torch.Tensor | float) -> None:
        if isinstance(y_true, torch.Tensor) and isinstance(y_pred, torch.Tensor):
            t = y_true.detach().reshape(-1).to(dtype=torch.float64)
            p = y_pred.detach().reshape(-1).to(dtype=torch.float64)
            if t.numel() == 0:
                return
            err = p - t
            self.n += int(t.numel())
            self.sum_abs_err += float(torch.sum(torch.abs(err)).item())
            self.sum_sq_err += float(torch.sum(err**2).item())
            self.sum_y += float(torch.sum(t).item())
            self.sum_y2 += float(torch.sum(t**2).item())
            return

        t_np = np.asarray(y_true, dtype=np.float64).reshape(-1)
        p_np = np.asarray(y_pred, dtype=np.float64).reshape(-1)
        if t_np.size == 0:
            return
        err_np = p_np - t_np
        self.n += int(t_np.size)
        self.sum_abs_err += float(np.sum(np.abs(err_np)))
        self.sum_sq_err += float(np.sum(err_np**2))
        self.sum_y += float(np.sum(t_np))
        self.sum_y2 += float(np.sum(t_np**2))

    @property
    def mae(self) -> float:
        return self.sum_abs_err / self.n if self.n > 0 else float("nan")

    @property
    def rmse(self) -> float:
        return (self.sum_sq_err / self.n) ** 0.5 if self.n > 0 else float("nan")

    @property
    def r2(self) -> float:
        if self.n == 0:
            return float("nan")
        mean_y = self.sum_y / self.n
        ss_tot = self.sum_y2 - self.n * (mean_y**2)
        if ss_tot < 1e-12:
            return 0.0
        return 1.0 - (self.sum_sq_err / ss_tot)


class ReservoirSampler:
    """Bounded-memory reservoir sampler for parity plots."""

    def __init__(self, max_samples: int = 10000, rng_seed: int = 42) -> None:
        self.max_samples = max_samples
        self.rng = np.random.RandomState(rng_seed)
        self.x_samples: list[float] = []
        self.y_samples: list[float] = []
        self.total_seen: int = 0

    def update(self, x: np.ndarray | float, y: np.ndarray | float) -> None:
        x_flat = np.asarray(x, dtype=np.float32).reshape(-1)
        y_flat = np.asarray(y, dtype=np.float32).reshape(-1)
        for xi, yi in zip(x_flat, y_flat, strict=False):
            self.total_seen += 1
            if len(self.x_samples) < self.max_samples:
                self.x_samples.append(float(xi))
                self.y_samples.append(float(yi))
            else:
                idx = int(self.rng.randint(0, self.total_seen))
                if idx < self.max_samples:
                    self.x_samples[idx] = float(xi)
                    self.y_samples[idx] = float(yi)

    def get_arrays(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        if not self.x_samples:
            return None, None
        return np.asarray(self.x_samples, dtype=np.float32), np.asarray(self.y_samples, dtype=np.float32)


def _segment_sum_by_graph(values: torch.Tensor, n_node: torch.Tensor) -> torch.Tensor:
    """Sum per-node scalars ``[N_nodes]`` into per-graph totals ``[N_graphs]``."""
    n_graphs = int(n_node.numel())
    graph_idx = torch.repeat_interleave(
        torch.arange(n_graphs, device=values.device, dtype=torch.long),
        n_node.to(device=values.device, dtype=torch.long),
    )
    out = values.new_zeros((n_graphs,))
    out.index_add_(0, graph_idx, values)
    return out


def train_one_epoch(
    model: ModelMixin,
    ldos_head: LDOSHead | None,
    optimizer: torch.optim.Optimizer,
    dataloader: DataLoader,
    cfg: OrbDOSConfig,
    device: torch.device | str = "cpu",
    epoch: int = 0,
    num_steps: int | None = None,
    target_variances: dict[str, float] | None = None,
    spin_adapter: SpinConditioningAdapter | None = None,
    magmom_head: MagmomHead | None = None,
) -> dict[str, float]:
    """Execute one training epoch across Energy, Forces, Stress, optional LDOS, and spin heads."""
    in_frozen_warmup = cfg.model.freeze_backbone and (
        cfg.model.unfreeze_epoch is None or epoch < cfg.model.unfreeze_epoch
    )
    model.train()
    if ldos_head is not None:
        ldos_head.train()
    if spin_adapter is not None:
        spin_adapter.train()
    if magmom_head is not None:
        magmom_head.train()
    if in_frozen_warmup and hasattr(model, "model"):
        model.model.eval()

    is_conservative = "conservative" in cfg.model.base_model
    vars_dict = target_variances or {}
    window_metrics = ScalarMetricTracker()
    epoch_metrics = ScalarMetricTracker()

    optimizer.zero_grad(set_to_none=True)
    accum = max(1, cfg.training.accumulation_steps)
    valid_accum_count = 0
    total_batches = num_steps if num_steps is not None else (len(dataloader) if hasattr(dataloader, "__len__") else None)

    for i, batch in enumerate(tqdm.tqdm(dataloader, desc=f"Epoch {epoch}", total=total_batches)):
        if num_steps is not None and i >= num_steps:
            break

        batch = batch.to(device)
        step_metrics: dict[str, float] = {}
        with torch.autocast("cuda", enabled=False):
            has_physics = (
                cfg.loss.energy_weight > 0.0 or cfg.loss.forces_weight > 0.0 or cfg.loss.stress_weight > 0.0
            )
            active_physics = has_physics and not in_frozen_warmup
            if active_physics:
                if is_conservative:
                    with torch.set_grad_enabled(True):
                        batch.positions.requires_grad_(True)
                        out = model(batch)
                        pred_energy = out["energy"]
                        pred_forces = out["grad_forces"]
                        pred_stress = out.get("grad_stress")
                else:
                    out = model(batch)
                    pred_energy = out["energy"]
                    pred_forces = out["forces"]
                    pred_stress = out.get("stress")
                node_features = out["node_features"]
            else:
                if in_frozen_warmup:
                    with torch.no_grad():
                        node_features = model.model(batch)["node_features"].detach()
                else:
                    node_features = model.model(batch)["node_features"]
                pred_energy = pred_forces = pred_stress = None

            # 0. Optional spin conditioning adapter
            magmoms_in = batch.node_targets.get("magmoms") if hasattr(batch, "node_targets") else None
            if spin_adapter is not None:
                edge_vecs = batch.edge_features.get("vectors") if hasattr(batch, "edge_features") else None
                edge_dists = torch.linalg.norm(edge_vecs, dim=-1) if edge_vecs is not None else None
                h_even, h_odd, delta_e_mag = spin_adapter(
                    node_features,
                    magmoms=magmoms_in,
                    senders=getattr(batch, "senders", None),
                    receivers=getattr(batch, "receivers", None),
                    edge_distances=edge_dists,
                )
            else:
                h_even = node_features
                h_odd = None
                delta_e_mag = None

            # 1. Optional Atomic LDOS loss
            if cfg.ldos.enabled and cfg.loss.ldos_weight > 0.0 and ldos_head is not None and "ldos" in batch.node_targets:
                atomic_nums = getattr(batch, "atomic_numbers", None)
                pred_ldos = ldos_head(h_even, atomic_numbers=atomic_nums, spin_features=h_odd)
                if cfg.ldos.spin_polarized:
                    ldos_loss, ldos_diag = compute_spin_ldos_loss(
                        pred_ldos,
                        batch.node_targets["ldos"],
                        e_min=cfg.ldos.e_min,
                        e_max=cfg.ldos.e_max,
                        delta_e=cfg.ldos.delta_e,
                        integral_weight=cfg.ldos.integral_weight,
                        smooth_l1_beta=cfg.ldos.smooth_l1_beta,
                        spin_diff_weight=cfg.ldos.spin_diff_weight,
                        fermi_window_ev=cfg.ldos.fermi_window_ev,
                        fermi_weight=cfg.ldos.fermi_weight,
                        mag_sum_rule_weight=cfg.ldos.mag_sum_rule_weight,
                        true_magmoms=magmoms_in,
                        target_variance=vars_dict.get("ldos"),
                    )
                else:
                    ldos_loss, ldos_diag = compute_ldos_loss(
                        pred_ldos,
                        batch.node_targets["ldos"],
                        delta_e=cfg.ldos.delta_e,
                        integral_weight=cfg.ldos.integral_weight,
                        smooth_l1_beta=cfg.ldos.smooth_l1_beta,
                        target_variance=vars_dict.get("ldos"),
                    )
                step_metrics.update(ldos_diag)
            else:
                ldos_loss = torch.tensor(0.0, device=device)

            # 1b. Optional site magnetic moment head loss
            if (
                magmom_head is not None
                and h_odd is not None
                and cfg.loss.magmom_weight > 0.0
                and magmoms_in is not None
            ):
                atomic_nums = getattr(batch, "atomic_numbers", None)
                pred_magmoms = magmom_head(h_odd, h_even, atomic_numbers=atomic_nums)
                magmom_loss, magmom_diag = compute_magmom_loss(pred_magmoms, magmoms_in)
                step_metrics.update(magmom_diag)
            else:
                magmom_loss = torch.tensor(0.0, device=device)

            # 2. Forces loss
            if cfg.loss.forces_weight > 0.0 and pred_forces is not None and "forces" in batch.node_targets:
                forces_loss, force_diag = compute_force_loss(
                    pred_forces,
                    batch.node_targets["forces"],
                    target_variance=vars_dict.get("forces"),
                    loss_type=cfg.loss.force_loss_type,
                    huber_delta=cfg.loss.huber_delta,
                )
                step_metrics.update(force_diag)
            else:
                forces_loss = torch.tensor(0.0, device=device)

            # 3. Energy per atom loss
            if cfg.loss.energy_weight > 0.0 and pred_energy is not None and "energy" in batch.system_targets:
                abs_energy = model.heads["energy"].absolute_energy(pred_energy, batch, fp64=False)
                if delta_e_mag is not None:
                    abs_energy = abs_energy + _segment_sum_by_graph(delta_e_mag, batch.n_node)
                energy_loss, energy_diag = compute_energy_loss(
                    abs_energy / batch.n_node,
                    batch.system_targets["energy"] / batch.n_node,
                    target_variance=vars_dict.get("energy"),
                )
                step_metrics.update(energy_diag)
            else:
                energy_loss = torch.tensor(0.0, device=device)

            # 4. Optional Stress loss
            if (
                cfg.loss.stress_weight > 0.0
                and pred_stress is not None
                and "stress" in batch.system_targets
            ):
                stress_loss, stress_diag = compute_stress_loss(
                    pred_stress,
                    batch.system_targets["stress"],
                    target_variance=vars_dict.get("stress"),
                )
                step_metrics.update(stress_diag)
            else:
                stress_loss = torch.tensor(0.0, device=device)

            total_loss = (
                cfg.loss.energy_weight * energy_loss
                + cfg.loss.forces_weight * forces_loss
                + cfg.loss.stress_weight * stress_loss
                + (cfg.loss.ldos_weight * ldos_loss if cfg.ldos.enabled else 0.0)
                + cfg.loss.magmom_weight * magmom_loss
            )
            scaled_loss = total_loss / accum

            batch_outputs: dict[str, torch.Tensor] = {
                "loss/total": total_loss.detach(),
                "loss/energy": energy_loss.detach(),
                "loss/forces": forces_loss.detach(),
            }
            if cfg.loss.stress_weight > 0.0:
                batch_outputs["loss/stress"] = stress_loss.detach()
            if cfg.ldos.enabled and ldos_head is not None:
                batch_outputs["loss/ldos"] = ldos_loss.detach()
            if cfg.loss.magmom_weight > 0.0 and magmom_head is not None:
                batch_outputs["loss/magmom"] = magmom_loss.detach()

        scaled_loss.backward()
        valid_accum_count += 1

        if valid_accum_count % accum == 0 or (total_batches is not None and i + 1 == total_batches):
            if cfg.training.clip_grad > 0.0:
                all_params = list(model.parameters())
                if ldos_head is not None:
                    all_params.extend(list(ldos_head.parameters()))
                if spin_adapter is not None:
                    all_params.extend(list(spin_adapter.parameters()))
                if magmom_head is not None:
                    all_params.extend(list(magmom_head.parameters()))
                torch.nn.utils.clip_grad_norm_(all_params, cfg.training.clip_grad)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        window_metrics.update(batch_outputs)
        epoch_metrics.update(batch_outputs)
        if step_metrics:
            window_metrics.update(step_metrics)
            epoch_metrics.update(step_metrics)

        if cfg.training.log_freq > 0 and (i + 1) % cfg.training.log_freq == 0:
            avg = window_metrics.get_metrics()
            msg = (
                f"Epoch {epoch} [{i + 1}/{total_batches or '?'}] — "
                f"Total: {avg.get('loss/total', 0.0):.4f} | "
                f"E: {avg.get('loss/energy', 0.0):.4f} | F: {avg.get('loss/forces', 0.0):.4f}"
            )
            if "loss/ldos" in avg:
                msg += f" | LDOS: {avg['loss/ldos']:.4f}"
            logger.info(msg)
            window_metrics.reset()

    if valid_accum_count % accum != 0:
        if cfg.training.clip_grad > 0.0:
            all_params = list(model.parameters())
            if ldos_head is not None:
                all_params.extend(list(ldos_head.parameters()))
            torch.nn.utils.clip_grad_norm_(all_params, cfg.training.clip_grad)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    return epoch_metrics.get_metrics()


def _save_parity_plots(
    plot_path: str,
    material_name: str,
    energy_sampler: ReservoirSampler | None,
    forces_sampler: ReservoirSampler | None,
    ldos_sampler: ReservoirSampler | None,
    metrics: dict[str, float],
) -> None:
    panels: list[tuple[str, ReservoirSampler, str, str]] = []
    if energy_sampler is not None and energy_sampler.total_seen > 0:
        panels.append(("Energy (eV/atom)", energy_sampler, "energy_mae", "energy_r2"))
    if forces_sampler is not None and forces_sampler.total_seen > 0:
        panels.append(("Forces (eV/Å)", forces_sampler, "forces_mae", "forces_r2"))
    if ldos_sampler is not None and ldos_sampler.total_seen > 0:
        panels.append(("Atomic LDOS (states/eV)", ldos_sampler, "ldos_mae", "ldos_r2"))
    if not panels:
        return

    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.5), squeeze=False)
    for ax, (title, sampler, mae_k, r2_k) in zip(axes[0], panels, strict=True):
        x, y = sampler.get_arrays()
        if x is None or y is None:
            continue
        ax.scatter(x, y, s=4, alpha=0.35)
        lo, hi = float(min(x.min(), y.min())), float(max(x.max(), y.max()))
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.0)
        ax.set_title(f"{material_name} {title}\nMAE={metrics.get(mae_k, float('nan')):.4f}, R²={metrics.get(r2_k, float('nan')):.4f}")
        ax.set_xlabel("DFT Reference")
        ax.set_ylabel("OrbDOS Prediction")
    fig.tight_layout()
    os.makedirs(os.path.dirname(plot_path) or ".", exist_ok=True)
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def evaluate_model(
    model: ModelMixin,
    ldos_head: LDOSHead | None,
    atoms_adapter: AbstractAtomsAdapter,
    eval_source: DataLoader | Any,
    device: torch.device | str = "cpu",
    is_conservative_model: bool = False,
    plot_path: str | None = None,
    material_name: str = "material",
    max_eval_samples: int | None = None,
    eval_batch_size: int = 16,
    num_workers: int = 2,
    ldos_only: bool = False,
    spin_adapter: SpinConditioningAdapter | None = None,
    magmom_head: MagmomHead | None = None,
) -> dict[str, float]:
    """Evaluate model across validation frames and return streaming metrics."""
    model.eval()
    if ldos_head is not None:
        ldos_head.eval()
    if spin_adapter is not None:
        spin_adapter.eval()
    if magmom_head is not None:
        magmom_head.eval()

    energy_metric = StreamingMetric()
    forces_metric = StreamingMetric()
    stress_metric = StreamingMetric()
    ldos_metric = StreamingMetric()
    magmom_metric = StreamingMetric()

    record_plots = plot_path is not None
    energy_sampler = ReservoirSampler(max_samples=10000) if record_plots else None
    forces_sampler = ReservoirSampler(max_samples=15000) if record_plots else None
    ldos_sampler = ReservoirSampler(max_samples=15000) if record_plots else None

    if isinstance(eval_source, DataLoader):
        eval_loader = eval_source
    else:
        ds = eval_source
        if max_eval_samples is not None and max_eval_samples > 0 and len(ds) > max_eval_samples:
            ds = Subset(ds, list(range(max_eval_samples)))
        eval_loader = DataLoader(
            ds,
            batch_size=eval_batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=atoms_adapter.batch,
            drop_last=False,
        )

    processed = 0
    for batch in eval_loader:
        if max_eval_samples is not None and processed >= max_eval_samples:
            break
        batch = batch.to(device)
        if ldos_only:
            with torch.no_grad():
                node_features = model.model(batch)["node_features"]
                pred_energy = pred_forces = pred_stress = None
        elif is_conservative_model:
            with torch.set_grad_enabled(True):
                batch.positions.requires_grad_(True)
                out = model(batch)
                pred_energy = out["energy"].detach()
                pred_forces = out["grad_forces"].detach()
                pred_stress = out.get("grad_stress")
                if pred_stress is not None:
                    pred_stress = pred_stress.detach()
                node_features = out["node_features"].detach()
        else:
            with torch.no_grad():
                out = model(batch)
                pred_energy = out["energy"]
                pred_forces = out.get("forces")
                pred_stress = out.get("stress")
                node_features = out["node_features"]

        with torch.no_grad():
            magmoms_in = batch.node_targets.get("magmoms") if hasattr(batch, "node_targets") else None
            if spin_adapter is not None:
                edge_vecs = batch.edge_features.get("vectors") if hasattr(batch, "edge_features") else None
                edge_dists = torch.linalg.norm(edge_vecs, dim=-1) if edge_vecs is not None else None
                h_even, h_odd, delta_e_mag = spin_adapter(
                    node_features,
                    magmoms=magmoms_in,
                    senders=getattr(batch, "senders", None),
                    receivers=getattr(batch, "receivers", None),
                    edge_distances=edge_dists,
                )
            else:
                h_even = node_features
                h_odd = None
                delta_e_mag = None

            if pred_energy is not None and "energy" in batch.system_targets:
                abs_e = model.heads["energy"].absolute_energy(pred_energy, batch, fp64=False)
                if delta_e_mag is not None:
                    abs_e = abs_e + _segment_sum_by_graph(delta_e_mag, batch.n_node)
                pred_e_pa = abs_e / batch.n_node
                true_e_pa = batch.system_targets["energy"] / batch.n_node
                energy_metric.update(true_e_pa, pred_e_pa)
                if energy_sampler is not None:
                    energy_sampler.update(true_e_pa.cpu().numpy(), pred_e_pa.cpu().numpy())

            if pred_forces is not None and "forces" in batch.node_targets:
                true_f = batch.node_targets["forces"]
                forces_metric.update(true_f, pred_forces)
                if forces_sampler is not None:
                    forces_sampler.update(true_f.cpu().numpy(), pred_forces.cpu().numpy())

            if pred_stress is not None and "stress" in batch.system_targets:
                true_s = batch.system_targets["stress"].to(device=pred_stress.device, dtype=pred_stress.dtype)
                if true_s.ndim == 2:
                    valid_s = torch.isfinite(true_s).all(dim=-1)
                    if bool(valid_s.any()):
                        stress_metric.update(true_s[valid_s], pred_stress[valid_s])
                elif bool(torch.isfinite(true_s).all()):
                    stress_metric.update(true_s, pred_stress)

            if ldos_head is not None and "ldos" in batch.node_targets:
                atomic_nums = getattr(batch, "atomic_numbers", None)
                pred_ldos = ldos_head(h_even, atomic_numbers=atomic_nums, spin_features=h_odd)
                true_ldos = batch.node_targets["ldos"]
                if pred_ldos.ndim == 3 and true_ldos.ndim == 2:
                    true_ldos = torch.stack([true_ldos, torch.zeros_like(true_ldos)], dim=1)
                ldos_metric.update(true_ldos, pred_ldos)
                if ldos_sampler is not None:
                    ldos_sampler.update(true_ldos.cpu().numpy(), pred_ldos.cpu().numpy())

            if magmom_head is not None and h_odd is not None and magmoms_in is not None:
                atomic_nums = getattr(batch, "atomic_numbers", None)
                pred_m = magmom_head(h_odd, h_even, atomic_numbers=atomic_nums)
                magmom_metric.update(magmoms_in, pred_m)

        processed += int(len(batch.n_node))

    metrics: dict[str, float] = {
        "energy_mae": energy_metric.mae,
        "energy_rmse": energy_metric.rmse,
        "energy_r2": energy_metric.r2,
        "forces_mae": forces_metric.mae,
        "forces_rmse": forces_metric.rmse,
        "forces_r2": forces_metric.r2,
    }
    if stress_metric.n > 0:
        metrics["stress_mae"] = stress_metric.mae
        metrics["stress_rmse"] = stress_metric.rmse
        metrics["stress_r2"] = stress_metric.r2
    if ldos_metric.n > 0:
        metrics["ldos_mae"] = ldos_metric.mae
        metrics["ldos_rmse"] = ldos_metric.rmse
        metrics["ldos_r2"] = ldos_metric.r2
    if magmom_metric.n > 0:
        metrics["magmom_mae"] = magmom_metric.mae
        metrics["magmom_rmse"] = magmom_metric.rmse
        metrics["magmom_r2"] = magmom_metric.r2

    if plot_path is not None:
        _save_parity_plots(plot_path, material_name, energy_sampler, forces_sampler, ldos_sampler, metrics)

    return metrics
