"""Typed YAML configuration schema and loader for OrbDOS."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class MaterialConfig:
    """Material-level metadata and chemical identity."""

    name: str = "generic"
    elements: list[str] = field(default_factory=list)
    phases: list[str] = field(default_factory=list)
    data_path: str = "data/dataset.db"
    reference_energies_path: str | None = None
    auto_fit_reference_energies: bool = False


@dataclass
class LDOSConfig:
    """Per-material electronic LDOS/PDOS grid and head configuration."""

    enabled: bool = True
    e_min: float = -30.0
    e_max: float = 15.0
    num_bins: int = 256
    sigma: float = 0.2
    hidden_dim: int = 1024
    dropout: float = 0.0
    beta: float = 2.0
    integral_weight: float = 0.1
    smooth_l1_beta: float = 0.01
    eig_min_valid: float = -100.0
    eig_max_valid: float = 40.0
    element_embed_dim: int = 0
    spin_polarized: bool = False
    spin_basis: str = "total_diff"  # "total_diff" | "up_down"
    spin_hidden_dim: int = 512
    spin_adapter_dim: int = 128
    magmom_head: bool = False
    spin_diff_weight: float = 1.0
    fermi_window_ev: float = 1.0
    fermi_weight: float = 3.0
    mag_sum_rule_weight: float = 0.5

    @property
    def delta_e(self) -> float:
        """Grid spacing in eV."""
        if self.num_bins <= 1:
            raise ValueError(f"ldos.num_bins must be > 1, got {self.num_bins}")
        return (self.e_max - self.e_min) / float(self.num_bins - 1)


@dataclass
class ModelConfig:
    """ORB backbone and target head configuration."""

    base_model: str = "orb_v3_direct_inf_omat"
    precision: str = "float32-high"
    latent_dim: int = 256
    trainable_reference_energies: bool = False
    freeze_backbone: bool = False
    unfreeze_epoch: int | None = None


@dataclass
class LossConfig:
    """Multi-task loss weights and robustness parameters."""

    energy_weight: float = 1.0
    forces_weight: float = 10.0
    stress_weight: float = 0.0
    ldos_weight: float = 1.0
    magmom_weight: float = 0.0
    force_loss_type: str = "mse"  # "mse" | "huber"
    huber_delta: float = 0.5
    use_variance_scaling: bool = False


@dataclass
class DataConfig:
    """Dataset splitting, batching, and local-subgraph options."""

    batch_size: int = 8
    eval_batch_size: int = 16
    num_workers: int = 2
    val_fraction: float = 0.1
    num_folds: int = 1
    fold_index: int = 0
    stratify_by_phase: bool = True
    balance_by_phase: bool = False
    data_fraction: float = 1.0
    augmentation: bool = True
    spin_flip_augmentation: bool = False
    use_local_graphs: bool = False
    local_cutoff: float = 6.0
    local_pbc: bool = True
    max_eval_samples: int | None = None


@dataclass
class TrainingConfig:
    """Optimizer, scheduler, checkpointing, and early-stopping parameters."""

    checkpoint_path: str = "ckpts/default"
    resume_from_checkpoint: str | None = None
    max_epochs: int = 100
    lr: float = 3e-4
    backbone_lr: float = 5e-5
    min_lr: float = 1e-6
    scheduler: str = "cosine"  # "cosine" | "flat_cosine" | "plateau" | "none"
    warmup_epochs: int = 3
    clip_grad: float = 1.0
    accumulation_steps: int = 1
    early_stopping_patience: int = 15
    early_stopping_min_delta: float = 1e-4
    eval_every: int = 1
    save_every: int = 10
    log_freq: int = 10
    random_seed: int = 42
    device_id: int = 0


@dataclass
class OrbDOSConfig:
    """Top-level configuration container for an OrbDOS material experiment."""

    material: MaterialConfig = field(default_factory=MaterialConfig)
    ldos: LDOSConfig = field(default_factory=LDOSConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def validate(self) -> None:
        """Validate cross-field invariants and raise ValueError on misconfiguration."""
        if self.ldos.enabled:
            if self.ldos.e_max <= self.ldos.e_min:
                raise ValueError(f"ldos.e_max ({self.ldos.e_max}) must exceed ldos.e_min ({self.ldos.e_min})")
            if self.ldos.num_bins < 2:
                raise ValueError(f"ldos.num_bins must be >= 2, got {self.ldos.num_bins}")
            if self.ldos.sigma <= 0.0:
                raise ValueError(f"ldos.sigma must be > 0, got {self.ldos.sigma}")
            if self.ldos.element_embed_dim < 0:
                raise ValueError(f"ldos.element_embed_dim must be >= 0, got {self.ldos.element_embed_dim}")
            if self.ldos.spin_basis not in ("total_diff", "up_down"):
                raise ValueError(
                    f"ldos.spin_basis must be 'total_diff' or 'up_down', got {self.ldos.spin_basis!r}"
                )
            if self.ldos.fermi_window_ev <= 0.0:
                raise ValueError(f"ldos.fermi_window_ev must be > 0, got {self.ldos.fermi_window_ev}")
            if self.ldos.fermi_weight < 1.0:
                raise ValueError(f"ldos.fermi_weight must be >= 1.0, got {self.ldos.fermi_weight}")
            if self.ldos.mag_sum_rule_weight < 0.0:
                raise ValueError(f"ldos.mag_sum_rule_weight must be >= 0, got {self.ldos.mag_sum_rule_weight}")
        if self.loss.magmom_weight < 0.0:
            raise ValueError(f"loss.magmom_weight must be >= 0, got {self.loss.magmom_weight}")
        if self.loss.force_loss_type not in ("mse", "huber"):
            raise ValueError(f"loss.force_loss_type must be 'mse' or 'huber', got {self.loss.force_loss_type!r}")
        if self.loss.huber_delta <= 0.0:
            raise ValueError(f"loss.huber_delta must be > 0, got {self.loss.huber_delta}")
        if not (0.0 < self.data.val_fraction < 1.0):
            raise ValueError(f"data.val_fraction must be in (0, 1), got {self.data.val_fraction}")
        if self.data.num_folds < 1:
            raise ValueError(f"data.num_folds must be >= 1, got {self.data.num_folds}")
        if not (0 <= self.data.fold_index < self.data.num_folds):
            raise ValueError(
                f"data.fold_index ({self.data.fold_index}) must be in [0, {self.data.num_folds - 1}]"
            )
        if self.training.scheduler not in ("cosine", "flat_cosine", "plateau", "none"):
            raise ValueError(f"Unsupported scheduler: {self.training.scheduler!r}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain nested dictionary."""
        return asdict(self)


def _merge_dataclass(cls: type, data: dict[str, Any] | None) -> Any:
    if not data:
        return cls()
    valid_fields = set(cls.__dataclass_fields__.keys())
    unknown = set(data.keys()) - valid_fields
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**data)


def load_config(path: str | Path) -> OrbDOSConfig:
    """Load and validate an OrbDOSConfig from a YAML file.

    Args:
        path: Path to the YAML configuration file.

    Returns:
        OrbDOSConfig: Validated configuration object.
    """
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    allowed_sections = {"material", "ldos", "model", "loss", "data", "training"}
    unknown_sections = set(raw.keys()) - allowed_sections
    if unknown_sections:
        raise ValueError(f"Unknown top-level config sections: {sorted(unknown_sections)}")

    cfg = OrbDOSConfig(
        material=_merge_dataclass(MaterialConfig, raw.get("material")),
        ldos=_merge_dataclass(LDOSConfig, raw.get("ldos")),
        model=_merge_dataclass(ModelConfig, raw.get("model")),
        loss=_merge_dataclass(LossConfig, raw.get("loss")),
        data=_merge_dataclass(DataConfig, raw.get("data")),
        training=_merge_dataclass(TrainingConfig, raw.get("training")),
    )
    cfg.validate()
    return cfg


def save_config(cfg: OrbDOSConfig, path: str | Path) -> None:
    """Write an OrbDOSConfig to disk as YAML."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
