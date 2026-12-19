"""Training CLI entrypoint for OrbDOS (``orbdos-train``)."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime
from typing import Any

import ase.data
import ase.db
import numpy as np
import torch
from orb_models.common.training.util import init_device
from orb_models.common.utils import seed_everything
from orb_models.forcefield import pretrained

from orbdos.config import OrbDOSConfig, load_config, save_config
from orbdos.data import (
    build_eval_loader,
    build_train_loader,
    compute_target_variances,
    get_phase_labels,
    load_custom_reference_energies,
    reference_dict_to_tensor,
    register_ldos_property,
)
from orbdos.engine import (
    EarlyStopping,
    build_loss_weights,
    build_optimizer,
    build_scheduler,
    evaluate_model,
    resume_checkpoint,
    save_checkpoint,
    train_one_epoch,
)
from orbdos.ingest import fit_reference_energies
from orbdos.models import build_heads, build_spin_modules
from orbdos.utils import (
    create_k_folds,
    split_train_val,
    stratified_k_folds,
    stratified_train_val_split,
)

LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
logger = logging.getLogger(__name__)


class FsyncFileHandler(logging.FileHandler):
    """FileHandler that fsyncs every emitted record for HPC crash durability."""

    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        self.flush()
        try:
            os.fsync(self.stream.fileno())
        except OSError:
            pass


def setup_logging(log_dir: str) -> str:
    """Configure console + timestamped log/error file handlers."""
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"training_{ts}.log")
    err_path = os.path.join(log_dir, f"training_{ts}.err")

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()

    fmt = logging.Formatter(LOG_FORMAT)
    for handler in (
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_path, mode="w"),
    ):
        handler.setLevel(logging.INFO)
        handler.setFormatter(fmt)
        root.addHandler(handler)

    err_handler = FsyncFileHandler(err_path, mode="w")
    err_handler.setLevel(logging.WARNING)
    err_handler.setFormatter(fmt)
    root.addHandler(err_handler)
    return log_path


def _configure_reference_energies(
    model: Any,
    cfg: OrbDOSConfig,
    device: torch.device,
) -> torch.Tensor | None:
    """Load or auto-fit atomic reference energies and apply to the ORB energy head."""
    if not hasattr(model, "heads") or "energy" not in model.heads:
        return None

    ref_weight = model.heads["energy"].reference.linear.weight
    num_elements = int(ref_weight.shape[0])
    custom_refs: torch.Tensor | None = None

    if cfg.material.reference_energies_path and os.path.isfile(cfg.material.reference_energies_path):
        custom_refs = load_custom_reference_energies(
            cfg.material.reference_energies_path, num_elements=num_elements
        )
    elif cfg.material.auto_fit_reference_energies:
        fitted = fit_reference_energies(cfg.material.data_path)
        custom_refs = reference_dict_to_tensor(fitted, num_elements=num_elements)

    if custom_refs is not None:
        custom_refs = custom_refs.to(device=device, dtype=ref_weight.dtype)
        ref_weight.data.copy_(custom_refs)
        ref_weight.requires_grad = cfg.model.trainable_reference_energies
        nonzero = torch.nonzero(custom_refs.abs() > 1e-8, as_tuple=False).flatten().tolist()
        for z in nonzero:
            sym = ase.data.chemical_symbols[z] if z < len(ase.data.chemical_symbols) else f"Z{z}"
            logger.info("Reference energy %s (Z=%d): %.4f eV", sym, z, custom_refs[z].item())
    return custom_refs


def run_training(cfg: OrbDOSConfig) -> dict[str, float]:
    """Execute full OrbDOS training loop from a validated ``OrbDOSConfig``."""
    cfg.validate()
    setup_logging(cfg.training.checkpoint_path)
    save_config(cfg, os.path.join(cfg.training.checkpoint_path, "resolved_config.yaml"))

    register_ldos_property(cfg.ldos)
    device = init_device(device_id=cfg.training.device_id)
    seed_everything(cfg.training.random_seed)

    loss_weights = build_loss_weights(cfg)
    model_factory = getattr(pretrained, cfg.model.base_model.replace("-", "_"))
    model, atoms_adapter = model_factory(
        device=device,
        precision=cfg.model.precision,
        train=True,
        train_reference_energies=cfg.model.trainable_reference_energies,
        loss_weights=loss_weights,
    )

    custom_refs = _configure_reference_energies(model, cfg, device)

    if cfg.loss.stress_weight > 0.0 and hasattr(model, "enable_stress"):
        model.enable_stress()
    elif cfg.loss.stress_weight <= 0.0 and getattr(model, "has_stress", False):
        model.disable_stress()

    ldos_head = build_heads(
        latent_dim=cfg.model.latent_dim,
        device=device,
        ldos_cfg=cfg.ldos,
    )
    spin_adapter, magmom_head = build_spin_modules(
        latent_dim=cfg.model.latent_dim,
        device=device,
        ldos_cfg=cfg.ldos,
    )

    optimizer = build_optimizer(model, ldos_head, cfg, spin_adapter=spin_adapter, magmom_head=magmom_head)
    lr_scheduler, _ = build_scheduler(optimizer, cfg)

    start_epoch = 0
    if cfg.training.resume_from_checkpoint:
        start_epoch = resume_checkpoint(
            cfg.training.resume_from_checkpoint,
            model,
            ldos_head,
            optimizer,
            lr_scheduler,
            device=device,
            unfreeze_epoch=cfg.model.unfreeze_epoch,
            spin_adapter=spin_adapter,
            magmom_head=magmom_head,
        )

    # Dataset indexing & phase-stratified splitting
    db = ase.db.connect(cfg.material.data_path)
    total_count = db.count()
    all_indices = list(range(total_count))
    if cfg.data.data_fraction < 1.0:
        n_sample = max(2, int(total_count * cfg.data.data_fraction))
        rng = np.random.RandomState(cfg.training.random_seed)
        all_indices = sorted(rng.choice(all_indices, size=n_sample, replace=False).tolist())

    phase_labels = get_phase_labels(cfg.material.data_path, all_indices) if cfg.data.stratify_by_phase else None

    if cfg.data.num_folds > 1:
        if phase_labels is not None:
            folds = stratified_k_folds(all_indices, phase_labels, cfg.data.num_folds, cfg.training.random_seed)
        else:
            folds = create_k_folds(all_indices, cfg.data.num_folds, cfg.training.random_seed)
        val_indices = folds[cfg.data.fold_index]
        train_indices = sorted(idx for f_i, fold in enumerate(folds) if f_i != cfg.data.fold_index for idx in fold)
    elif phase_labels is not None:
        train_indices, val_indices = stratified_train_val_split(
            all_indices, phase_labels, cfg.data.val_fraction, cfg.training.random_seed
        )
    else:
        tr_rel, va_rel = split_train_val(len(all_indices), cfg.data.val_fraction, cfg.training.random_seed)
        train_indices = [all_indices[i] for i in tr_rel]
        val_indices = [all_indices[i] for i in va_rel]

    has_physics = (
        cfg.loss.energy_weight > 0.0 or cfg.loss.forces_weight > 0.0 or cfg.loss.stress_weight > 0.0
    )
    node_targets: list[str] = []
    if cfg.loss.forces_weight > 0.0:
        node_targets.append("forces")
    if cfg.ldos.enabled:
        node_targets.append("ldos")
    if cfg.ldos.spin_polarized or cfg.ldos.magmom_head or cfg.loss.magmom_weight > 0.0:
        node_targets.append("magmoms")
    graph_targets: list[str] = []
    if cfg.loss.energy_weight > 0.0:
        graph_targets.append("energy")
    if cfg.loss.stress_weight > 0.0:
        graph_targets.append("stress")
    target_config = {"node": node_targets, "graph": graph_targets}

    sample_weights: list[float] | None = None
    if cfg.data.balance_by_phase:
        train_phases = get_phase_labels(cfg.material.data_path, train_indices)
        phase_counts: dict[str, int] = {}
        for p in train_phases:
            phase_counts[p] = phase_counts.get(p, 0) + 1
        sample_weights = [1.0 / phase_counts[p] for p in train_phases]
        logger.info("Phase-balanced sampling enabled over train set: %s", phase_counts)

    train_loader = build_train_loader(
        dataset_name=cfg.material.name,
        dataset_path=cfg.material.data_path,
        num_workers=cfg.data.num_workers,
        batch_size=cfg.data.batch_size,
        atoms_adapter=atoms_adapter,
        augmentation=cfg.data.augmentation,
        target_config=target_config,
        train_indices=train_indices,
        use_local_graphs=cfg.data.use_local_graphs,
        local_cutoff=cfg.data.local_cutoff,
        ref_energies=custom_refs.cpu() if custom_refs is not None else None,
        local_pbc=cfg.data.local_pbc,
        sample_weights=sample_weights,
        spin_flip_augmentation=cfg.data.spin_flip_augmentation,
    )
    eval_loader = build_eval_loader(
        dataset_name=cfg.material.name,
        dataset_path=cfg.material.data_path,
        num_workers=cfg.data.num_workers,
        batch_size=cfg.data.eval_batch_size,
        atoms_adapter=atoms_adapter,
        target_config=target_config,
        val_indices=val_indices,
        use_local_graphs=cfg.data.use_local_graphs,
        local_cutoff=cfg.data.local_cutoff,
        ref_energies=custom_refs.cpu() if custom_refs is not None else None,
        local_pbc=cfg.data.local_pbc,
        max_samples=cfg.data.max_eval_samples,
    )

    target_variances = compute_target_variances(train_loader) if cfg.loss.use_variance_scaling else None
    early_stopping = EarlyStopping(
        patience=cfg.training.early_stopping_patience,
        min_delta=cfg.training.early_stopping_min_delta,
        mode="min",
    )
    is_conservative = "conservative" in cfg.model.base_model
    last_eval: dict[str, float] = {}

    for epoch in range(start_epoch, cfg.training.max_epochs):
        if cfg.model.unfreeze_epoch is not None and epoch == cfg.model.unfreeze_epoch:
            logger.info(
                "Epoch %d: Unfreezing GNN backbone and E/F/S heads (backbone_lr=%.2e, heads_lr=%.2e)",
                epoch,
                cfg.training.backbone_lr,
                cfg.training.lr,
            )
            for param in model.parameters():
                param.requires_grad = True
            if hasattr(model, "heads") and "energy" in model.heads and not cfg.model.trainable_reference_energies:
                model.heads["energy"].reference.linear.weight.requires_grad = False
            early_stopping = EarlyStopping(
                patience=cfg.training.early_stopping_patience,
                min_delta=cfg.training.early_stopping_min_delta,
                mode="min",
            )

        train_metrics = train_one_epoch(
            model=model,
            ldos_head=ldos_head,
            optimizer=optimizer,
            dataloader=train_loader,
            cfg=cfg,
            device=device,
            epoch=epoch,
            target_variances=target_variances,
            spin_adapter=spin_adapter,
            magmom_head=magmom_head,
        )
        logger.info("Epoch %d train loss/total=%.5f", epoch, train_metrics.get("loss/total", float("nan")))

        in_frozen_warmup = cfg.model.freeze_backbone and (
            cfg.model.unfreeze_epoch is not None and epoch < cfg.model.unfreeze_epoch
        )
        if (epoch + 1) % max(1, cfg.training.eval_every) == 0 or epoch == cfg.training.max_epochs - 1:
            plot_path = os.path.join(cfg.training.checkpoint_path, f"parity_epoch{epoch}.png")
            eval_ldos_only = (not has_physics) or in_frozen_warmup
            last_eval = evaluate_model(
                model=model,
                ldos_head=ldos_head,
                atoms_adapter=atoms_adapter,
                eval_source=eval_loader,
                device=device,
                is_conservative_model=is_conservative,
                plot_path=plot_path,
                material_name=cfg.material.name,
                ldos_only=eval_ldos_only,
                spin_adapter=spin_adapter,
                magmom_head=magmom_head,
            )
            if eval_ldos_only:
                score = cfg.loss.ldos_weight * last_eval.get("ldos_mae", 0.0) if cfg.ldos.enabled else 0.0
            else:
                score = (
                    (cfg.loss.energy_weight * last_eval.get("energy_mae", 0.0) if cfg.loss.energy_weight > 0.0 else 0.0)
                    + (cfg.loss.forces_weight * last_eval.get("forces_mae", 0.0) if cfg.loss.forces_weight > 0.0 else 0.0)
                    + (cfg.loss.stress_weight * last_eval.get("stress_mae", 0.0) if cfg.loss.stress_weight > 0.0 else 0.0)
                    + (cfg.loss.ldos_weight * last_eval.get("ldos_mae", 0.0) if cfg.ldos.enabled else 0.0)
                )
            logger.info("Epoch %d eval: %s (composite=%.5f)", epoch, last_eval, score)

            if early_stopping.step(score, epoch):
                save_checkpoint(
                    cfg.training.checkpoint_path,
                    epoch,
                    model,
                    ldos_head,
                    optimizer,
                    lr_scheduler,
                    config=cfg.to_dict(),
                    filename="best_model.ckpt",
                    spin_adapter=spin_adapter,
                    magmom_head=magmom_head,
                )
            if lr_scheduler is not None:
                if isinstance(lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    lr_scheduler.step(score)
                else:
                    lr_scheduler.step()
            if early_stopping.early_stop:
                logger.info("Early stopping triggered at epoch %d.", epoch)
                break
        elif lr_scheduler is not None and not isinstance(lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            lr_scheduler.step()

        if cfg.training.save_every > 0 and (epoch + 1) % cfg.training.save_every == 0:
            save_checkpoint(
                cfg.training.checkpoint_path,
                epoch,
                model,
                ldos_head,
                optimizer,
                lr_scheduler,
                config=cfg.to_dict(),
                spin_adapter=spin_adapter,
                magmom_head=magmom_head,
            )

    return last_eval


def main() -> None:
    """CLI entrypoint for ``orbdos-train``."""
    parser = argparse.ArgumentParser(description="Train an OrbDOS multi-material MLIP + LDOS model.")
    parser.add_argument("--config", required=True, help="Path to material YAML config (e.g. configs/bismuth.yaml)")
    parser.add_argument("--data-path", default=None, help="Override material.data_path")
    parser.add_argument("--checkpoint-path", default=None, help="Override training.checkpoint_path")
    parser.add_argument("--max-epochs", type=int, default=None, help="Override training.max_epochs")
    parser.add_argument("--fold-index", type=int, default=None, help="Override data.fold_index")
    parser.add_argument("--no-ldos", action="store_true", help="Disable LDOS head (pure E/F/S MLIP mode)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.data_path is not None:
        cfg.material.data_path = args.data_path
    if args.checkpoint_path is not None:
        cfg.training.checkpoint_path = args.checkpoint_path
    if args.max_epochs is not None:
        cfg.training.max_epochs = args.max_epochs
    if args.fold_index is not None:
        cfg.data.fold_index = args.fold_index
    if args.no_ldos:
        cfg.ldos.enabled = False
    cfg.validate()

    run_training(cfg)


if __name__ == "__main__":
    main()
