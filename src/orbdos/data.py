"""Dataset loading, dynamic LDOS Gaussian broadening, and target statistics for OrbDOS."""

from __future__ import annotations

import copy
import json
import logging
from collections.abc import Callable
from typing import Any

import ase
import ase.data
import ase.db
import numpy as np
import torch
from orb_models.common.atoms.abstract_atoms_adapter import AbstractAtomsAdapter
from orb_models.common.dataset import augmentations, property_definitions
from orb_models.common.dataset.ase_sqlite_dataset import AseSqliteDataset
from orb_models.common.dataset.loaders import worker_init_fn
from orb_models.common.dataset.property_definitions import PROPERTIES, PropertyDefinition
from torch.utils.data import (
    BatchSampler,
    DataLoader,
    RandomSampler,
    Subset,
    SubsetRandomSampler,
    WeightedRandomSampler,
)

from orbdos.config import LDOSConfig

logger = logging.getLogger(__name__)

_ACTIVE_LDOS_CONFIG: LDOSConfig = LDOSConfig()


def compute_gaussian_broadening(
    eigenvalues: np.ndarray | torch.Tensor,
    weights: np.ndarray | torch.Tensor,
    e_min: float = -30.0,
    e_max: float = 15.0,
    num_bins: int = 256,
    sigma: float = 0.2,
    eig_min_valid: float = -100.0,
    eig_max_valid: float = 40.0,
) -> np.ndarray:
    """Broaden discrete per-atom band weights onto a continuous 1D energy grid.

    Args:
        eigenvalues: Kohn-Sham eigenvalues in eV of shape ``[N_bands]``.
        weights: Per-atom orbital weights of shape ``[N_atoms, N_bands]`` (physical or logit).
        e_min: Minimum grid energy in eV.
        e_max: Maximum grid energy in eV.
        num_bins: Number of grid points ``M``.
        sigma: Gaussian broadening width in eV.
        eig_min_valid: Lower filter bound for valid eigenvalues.
        eig_max_valid: Upper filter bound for valid eigenvalues.

    Returns:
        Continuous atomic LDOS array of shape ``[N_atoms, num_bins]`` (states/eV, float32).
    """
    if isinstance(eigenvalues, torch.Tensor):
        eigenvalues = eigenvalues.detach().cpu().numpy()
    if isinstance(weights, torch.Tensor):
        weights = weights.detach().cpu().numpy()

    eigs_np = np.asarray(eigenvalues, dtype=np.float32)
    w_np = np.asarray(weights, dtype=np.float32)

    if w_np.size == 0 or eigs_np.size == 0:
        return np.zeros((w_np.shape[0] if w_np.ndim >= 1 else 0, num_bins), dtype=np.float32)

    # Convert logit space to physical [0, 1] if detected
    if float(w_np.min()) < -0.1 or float(w_np.max()) > 1.1:
        clipped = np.clip(w_np, -40.0, 40.0)
        weights_phys = 1.0 / (1.0 + np.exp(-clipped))
    else:
        weights_phys = w_np

    valid_mask = (eigs_np <= eig_max_valid) & (eigs_np >= eig_min_valid) & ~np.isnan(eigs_np)
    eigs = eigs_np[valid_mask]
    w = weights_phys[:, valid_mask]

    if eigs.size == 0:
        return np.zeros((w_np.shape[0], num_bins), dtype=np.float32)

    grid = np.linspace(e_min, e_max, num_bins, dtype=np.float32)
    inv_norm = float(1.0 / (sigma * np.sqrt(2.0 * np.pi)))
    diff = grid[None, :] - eigs[:, None]  # [N_valid_bands, num_bins]
    kernel = inv_norm * np.exp(-0.5 * (diff / sigma) ** 2)
    ldos_grid = w @ kernel  # [N_atoms, num_bins]
    return ldos_grid.astype(np.float32)


def extract_ldos(row: Any, dataset: str | None = None) -> torch.Tensor:
    """Extract or broaden per-atom LDOS using the active ``LDOSConfig``.

    Returns:
        ``[N_atoms, num_bins]`` when ``spin_polarized=False``, or
        ``[N_atoms, 2, num_bins]`` in ``(N_tot, delta_N)`` basis when ``spin_polarized=True``.
    """
    cfg = _ACTIVE_LDOS_CONFIG
    row_data = getattr(row, "data", None) or {}

    if cfg.spin_polarized:
        if "ldos" in row_data:
            arr = np.asarray(row_data["ldos"], dtype=np.float32)
            if arr.shape[-1] != cfg.num_bins:
                raise ValueError(f"Precomputed row ldos has {arr.shape[-1]} bins, expected {cfg.num_bins}")
            if arr.ndim == 3 and arr.shape[1] == 2:
                return torch.tensor(arr, dtype=torch.float32)
            if arr.ndim == 2:
                zeros = np.zeros_like(arr)
                return torch.tensor(np.stack([arr, zeros], axis=1), dtype=torch.float32)
            raise ValueError(f"Unexpected precomputed spin ldos shape: {arr.shape}")

        if "ldos_up" in row_data and "ldos_down" in row_data:
            up = np.asarray(row_data["ldos_up"], dtype=np.float32)
            dn = np.asarray(row_data["ldos_down"], dtype=np.float32)
            if up.shape[-1] != cfg.num_bins or dn.shape != up.shape:
                raise ValueError(f"Mismatched ldos_up/ldos_down shapes: {up.shape} vs {dn.shape}")
            return torch.tensor(np.stack([up + dn, up - dn], axis=1), dtype=torch.float32)

        if "eigenvalues_up" in row_data and "eigenvalues_down" in row_data:
            up = compute_gaussian_broadening(
                np.asarray(row_data["eigenvalues_up"], dtype=np.float32),
                np.asarray(row_data["weights_up"], dtype=np.float32),
                e_min=cfg.e_min,
                e_max=cfg.e_max,
                num_bins=cfg.num_bins,
                sigma=cfg.sigma,
                eig_min_valid=cfg.eig_min_valid,
                eig_max_valid=cfg.eig_max_valid,
            )
            dn = compute_gaussian_broadening(
                np.asarray(row_data["eigenvalues_down"], dtype=np.float32),
                np.asarray(row_data["weights_down"], dtype=np.float32),
                e_min=cfg.e_min,
                e_max=cfg.e_max,
                num_bins=cfg.num_bins,
                sigma=cfg.sigma,
                eig_min_valid=cfg.eig_min_valid,
                eig_max_valid=cfg.eig_max_valid,
            )
            return torch.tensor(np.stack([up + dn, up - dn], axis=1), dtype=torch.float32)

        eigs = np.asarray(row_data["eigenvalues"], dtype=np.float32)
        w = np.asarray(row_data["weights"], dtype=np.float32)
        n_tot = compute_gaussian_broadening(
            eigs,
            w,
            e_min=cfg.e_min,
            e_max=cfg.e_max,
            num_bins=cfg.num_bins,
            sigma=cfg.sigma,
            eig_min_valid=cfg.eig_min_valid,
            eig_max_valid=cfg.eig_max_valid,
        )
        return torch.tensor(np.stack([n_tot, np.zeros_like(n_tot)], axis=1), dtype=torch.float32)

    if "ldos" in row_data:
        arr = np.asarray(row_data["ldos"], dtype=np.float32)
        if arr.shape[-1] != cfg.num_bins:
            raise ValueError(f"Precomputed row ldos has {arr.shape[-1]} bins, expected {cfg.num_bins}")
        if arr.ndim == 3 and arr.shape[1] == 2:
            arr = arr[:, 0, :]
        return torch.tensor(arr, dtype=torch.float32)

    eigs = np.asarray(row_data["eigenvalues"], dtype=np.float32)
    w = np.asarray(row_data["weights"], dtype=np.float32)
    grid_ldos = compute_gaussian_broadening(
        eigs,
        w,
        e_min=cfg.e_min,
        e_max=cfg.e_max,
        num_bins=cfg.num_bins,
        sigma=cfg.sigma,
        eig_min_valid=cfg.eig_min_valid,
        eig_max_valid=cfg.eig_max_valid,
    )
    return torch.tensor(grid_ldos, dtype=torch.float32)


def extract_magmoms(row: Any, dataset: str | None = None) -> torch.Tensor:
    """Extract per-atom collinear magnetic moments ``[N_atoms]`` in Bohr magnetons (zeros if non-magnetic)."""
    row_data = getattr(row, "data", None) or {}
    if "magmoms" in row_data and row_data["magmoms"] is not None:
        return torch.as_tensor(np.asarray(row_data["magmoms"], dtype=np.float32).reshape(-1), dtype=torch.float32)
    if hasattr(row, "magmoms") and row.magmoms is not None:
        return torch.as_tensor(np.asarray(row.magmoms, dtype=np.float32).reshape(-1), dtype=torch.float32)
    if hasattr(row, "initial_magmoms") and row.initial_magmoms is not None:
        return torch.as_tensor(np.asarray(row.initial_magmoms, dtype=np.float32).reshape(-1), dtype=torch.float32)
    n_atoms = int(row.natoms) if hasattr(row, "natoms") else len(row.numbers)
    return torch.zeros((n_atoms,), dtype=torch.float32)


def random_spin_flip_augmentation(atoms: ase.Atoms) -> None:
    """Apply random global spin-inversion ``(m -> -m, delta_N -> -delta_N)`` with p=0.5."""
    if np.random.rand() >= 0.5:
        return
    if "node_targets" in atoms.info:
        nt = atoms.info["node_targets"]
        if "magmoms" in nt:
            nt["magmoms"] = -nt["magmoms"]
        for ldos_k in ("ldos", "pdos", "pdos_grid"):
            if ldos_k in nt:
                t = nt[ldos_k]
                if isinstance(t, torch.Tensor) and t.ndim == 3 and t.size(1) == 2:
                    flipped = t.clone()
                    flipped[:, 1, :] = -flipped[:, 1, :]
                    nt[ldos_k] = flipped
    if "node_features" in atoms.info and "magmoms" in atoms.info["node_features"]:
        atoms.info["node_features"]["magmoms"] = -atoms.info["node_features"]["magmoms"]


def extract_optional_stress(row: Any, dataset: str | None = None) -> torch.Tensor:
    """Extract 6-component Voigt stress tensor, or NaNs when absent on a frame."""
    if hasattr(row, "stress") and row.stress is not None:
        return torch.as_tensor(row.stress, dtype=torch.float32).reshape(6)
    return torch.full((6,), float("nan"), dtype=torch.float32)


def register_ldos_property(ldos_cfg: LDOSConfig) -> None:
    """Register or update ``ldos``/``pdos``/``pdos_grid`` and NaN-safe ``stress`` in ORB registry."""
    global _ACTIVE_LDOS_CONFIG
    _ACTIVE_LDOS_CONFIG = copy.deepcopy(ldos_cfg)
    for prop_name in ("ldos", "pdos", "pdos_grid"):
        PROPERTIES[prop_name] = PropertyDefinition(
            name=prop_name,
            dim=ldos_cfg.num_bins,
            domain="node",
            row_to_property_fn=extract_ldos,
        )
    PROPERTIES["stress"] = PropertyDefinition(
        name="stress",
        dim=6,
        domain="real",
        row_to_property_fn=extract_optional_stress,
    )
    PROPERTIES["magmoms"] = PropertyDefinition(
        name="magmoms",
        dim=1,
        domain="node",
        row_to_property_fn=extract_magmoms,
    )


# Default registration at import time
register_ldos_property(_ACTIVE_LDOS_CONFIG)


def load_custom_reference_energies(
    filepath: str,
    num_elements: int = 118,
) -> torch.Tensor:
    """Load custom per-element reference energies from JSON or whitespace-delimited text.

    Args:
        filepath: Path to JSON (``{"Bi": -123.4}`` or ``{"83": -123.4}``) or text file.
        num_elements: Output tensor length matching the ORB energy head reference table.

    Returns:
        1D float32 tensor of shape ``[num_elements]``.
    """
    atomic_numbers: dict[str, int] = ase.data.atomic_numbers  # type: ignore[assignment]
    ref_energies = torch.zeros(num_elements, dtype=torch.float32)

    def _set_ref(key: str, value: float) -> None:
        try:
            z = int(key)
        except ValueError:
            z = atomic_numbers.get(key, 0)
        if 1 <= z < num_elements:
            ref_energies[z] = float(value)
        else:
            logger.warning("Skipping out-of-range or unknown element key: %r (Z=%d)", key, z)

    try:
        with open(filepath, encoding="utf-8") as f:
            raw = json.load(f)
        for key, value in raw.items():
            _set_ref(str(key), float(value))
        logger.info("Loaded reference energies from JSON: %s", filepath)
    except json.JSONDecodeError:
        with open(filepath, encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                parts = stripped.split()
                if len(parts) != 2:
                    logger.warning("Skipping invalid reference line: %s", stripped)
                    continue
                _set_ref(parts[0], float(parts[1]))
        logger.info("Loaded reference energies from text file: %s", filepath)

    return ref_energies


def reference_dict_to_tensor(refs: dict[str, float], num_elements: int = 118) -> torch.Tensor:
    """Convert a ``{symbol_or_Z: energy}`` dict into an ORB reference tensor."""
    atomic_numbers: dict[str, int] = ase.data.atomic_numbers  # type: ignore[assignment]
    tensor = torch.zeros(num_elements, dtype=torch.float32)
    for key, val in refs.items():
        try:
            z = int(key)
        except ValueError:
            z = atomic_numbers.get(key, 0)
        if 1 <= z < num_elements:
            tensor[z] = float(val)
    return tensor


def get_phase_labels(db_path: str, indices: list[int] | None = None) -> list[str]:
    """Read ``phase`` metadata labels for rows in an ASE SQLite database."""
    db = ase.db.connect(db_path)
    all_labels = [str(row.get("phase", "default")) for row in db.select()]
    if indices is None:
        return all_labels
    return [all_labels[i] for i in indices]


class LocalSubgraphsDataset(torch.utils.data.Dataset):
    """Extract atom-centered local neighbor subgraphs from an ``AseSqliteDataset``."""

    def __init__(
        self,
        base_dataset: AseSqliteDataset,
        cutoff: float = 6.0,
        ref_energies: torch.Tensor | None = None,
        local_pbc: bool = True,
        indices: list[int] | None = None,
    ) -> None:
        self.base_dataset = base_dataset
        self.cutoff = cutoff
        self.ref_energies = ref_energies
        self.local_pbc = local_pbc
        self.name = base_dataset.name + "_local"
        self.dtype = base_dataset.dtype
        self.db = base_dataset.db

        self.mapping: list[tuple[int, int]] = []
        target_indices = indices if indices is not None else range(len(self.base_dataset))
        for frame_idx in target_indices:
            row = self.base_dataset.db.get(frame_idx + 1)
            num_atoms = len(row.toatoms())
            for atom_idx in range(num_atoms):
                self.mapping.append((frame_idx, atom_idx))

    def __len__(self) -> int:
        return len(self.mapping)

    def __getitem__(self, idx: int) -> Any:
        frame_idx, center_atom_idx = self.mapping[idx]
        row = self.base_dataset.db.get(frame_idx + 1)
        parent_atoms = row.toatoms()

        parent_atoms.info = {}
        parent_atoms.info.update(
            self.base_dataset.feature_config.extract(row, self.base_dataset.name, "features")
        )
        parent_atoms.info.update(
            self.base_dataset.target_config.extract(row, self.base_dataset.name, "targets")
        )

        vecs = parent_atoms.get_distances(center_atom_idx, indices=None, mic=True, vector=True)
        dists = np.linalg.norm(vecs, axis=1)
        neighbor_indices = np.where(dists <= self.cutoff)[0]
        center_pos = np.where(neighbor_indices == center_atom_idx)[0][0]
        neighbor_indices = np.concatenate([[center_atom_idx], np.delete(neighbor_indices, center_pos)])

        sub_symbols = [parent_atoms.symbols[j] for j in neighbor_indices]
        if self.local_pbc:
            sub_atoms = ase.Atoms(
                symbols=sub_symbols,
                positions=parent_atoms.positions[neighbor_indices],
                cell=parent_atoms.cell,
                pbc=parent_atoms.pbc,
            )
        else:
            sub_atoms = ase.Atoms(
                symbols=sub_symbols,
                positions=vecs[neighbor_indices],
                pbc=False,
            )

        node_targets: dict[str, torch.Tensor] = {}
        graph_targets: dict[str, torch.Tensor] = {}

        if "node_targets" in parent_atoms.info and "forces" in parent_atoms.info["node_targets"]:
            parent_forces = parent_atoms.info["node_targets"]["forces"]
            if isinstance(parent_forces, torch.Tensor):
                parent_forces = parent_forces.cpu().numpy()
            node_targets["forces"] = torch.tensor(parent_forces[neighbor_indices], dtype=torch.float32)

        for ldos_k in ("ldos", "pdos", "pdos_grid"):
            if "node_targets" in parent_atoms.info and ldos_k in parent_atoms.info["node_targets"]:
                p_ldos = parent_atoms.info["node_targets"][ldos_k]
                p_ldos_np = p_ldos.cpu().numpy() if isinstance(p_ldos, torch.Tensor) else p_ldos
                t_ldos = torch.tensor(p_ldos_np[neighbor_indices], dtype=torch.float32)
                node_targets["ldos"] = t_ldos
                node_targets[ldos_k] = t_ldos

        if "graph_targets" in parent_atoms.info and "energy" in parent_atoms.info["graph_targets"]:
            parent_energy = parent_atoms.info["graph_targets"]["energy"]
            if isinstance(parent_energy, torch.Tensor):
                parent_energy = float(parent_energy.item())

            def _ref_sum(numbers: np.ndarray) -> float:
                if self.ref_energies is None:
                    return 0.0
                return float(sum(self.ref_energies[int(z)].item() for z in numbers))

            e_ref_parent = _ref_sum(parent_atoms.numbers)
            e_ref_sub = _ref_sum(sub_atoms.numbers)
            e_avg_excess = (parent_energy - e_ref_parent) / len(parent_atoms)
            sub_energy = e_avg_excess * len(sub_atoms) + e_ref_sub
            graph_targets["energy"] = torch.tensor([sub_energy], dtype=torch.float32)
            graph_targets["energy_per_atom"] = torch.tensor([e_avg_excess], dtype=torch.float32)

        sub_atoms.info = {
            "graph_features": copy.deepcopy(parent_atoms.info.get("graph_features", {})),
            "edge_features": copy.deepcopy(parent_atoms.info.get("edge_features", {})),
            "node_features": {},
            "node_targets": node_targets,
            "edge_targets": copy.deepcopy(parent_atoms.info.get("edge_targets", {})),
            "graph_targets": graph_targets,
        }

        for augmentation in self.base_dataset.augmentations:
            augmentation(sub_atoms)

        return self.base_dataset._from_ase_atoms(
            atoms=sub_atoms,
            device=torch.device("cpu"),
            output_dtype=self.base_dataset.dtype,
            system_id=idx,
            edge_method="knn_alchemi",
            half_supercell=False,
            graph_construction_dtype=self.base_dataset.dtype,
        )


def build_train_loader(
    dataset_name: str,
    dataset_path: str,
    num_workers: int,
    batch_size: int,
    atoms_adapter: AbstractAtomsAdapter,
    augmentation: bool = True,
    target_config: dict[str, list[str]] | None = None,
    train_indices: list[int] | None = None,
    use_local_graphs: bool = False,
    local_cutoff: float = 6.0,
    ref_energies: torch.Tensor | None = None,
    local_pbc: bool = True,
    sample_weights: list[float] | None = None,
    spin_flip_augmentation: bool = False,
    **kwargs: Any,
) -> DataLoader:
    """Build the training ``DataLoader`` from an ASE SQLite database."""
    aug: list[Callable[[ase.Atoms], None]] = [augmentations.rotate_randomly] if augmentation else []
    if spin_flip_augmentation:
        aug.append(random_spin_flip_augmentation)
    target_property_config = property_definitions.instantiate_property_config(target_config)
    dataset: Any = AseSqliteDataset(
        dataset_name,
        dataset_path,
        atoms_adapter=atoms_adapter,
        target_config=target_property_config,
        augmentations=aug,
        **kwargs,
    )

    if use_local_graphs:
        dataset = LocalSubgraphsDataset(
            dataset,
            cutoff=local_cutoff,
            ref_energies=ref_energies,
            local_pbc=local_pbc,
            indices=train_indices,
        )
        sampler: Any = RandomSampler(dataset)
    elif sample_weights is not None:
        if train_indices is not None:
            dataset = Subset(dataset, train_indices)
        weights_tensor = torch.as_tensor(sample_weights, dtype=torch.double)
        sampler = WeightedRandomSampler(weights_tensor, num_samples=len(weights_tensor), replacement=True)
    else:
        sampler = SubsetRandomSampler(train_indices) if train_indices is not None else RandomSampler(dataset)

    batch_sampler = BatchSampler(sampler, batch_size=batch_size, drop_last=False)
    return DataLoader(
        dataset,
        num_workers=num_workers,
        worker_init_fn=worker_init_fn,
        collate_fn=atoms_adapter.batch,
        batch_sampler=batch_sampler,
        timeout=10 * 60 if num_workers > 0 else 0,
    )


def build_eval_loader(
    dataset_name: str,
    dataset_path: str,
    num_workers: int,
    batch_size: int,
    atoms_adapter: AbstractAtomsAdapter,
    target_config: dict[str, list[str]] | None = None,
    val_indices: list[int] | None = None,
    use_local_graphs: bool = False,
    local_cutoff: float = 6.0,
    ref_energies: torch.Tensor | None = None,
    local_pbc: bool = True,
    max_samples: int | None = None,
    **kwargs: Any,
) -> DataLoader:
    """Build the evaluation ``DataLoader`` from an ASE SQLite database."""
    target_property_config = property_definitions.instantiate_property_config(target_config)
    dataset: Any = AseSqliteDataset(
        dataset_name,
        dataset_path,
        atoms_adapter=atoms_adapter,
        target_config=target_property_config,
        augmentations=[],
        **kwargs,
    )

    if use_local_graphs:
        dataset = LocalSubgraphsDataset(
            dataset,
            cutoff=local_cutoff,
            ref_energies=ref_energies,
            local_pbc=local_pbc,
            indices=val_indices,
        )
    elif val_indices is not None:
        dataset = Subset(dataset, val_indices)

    if max_samples is not None and max_samples > 0 and len(dataset) > max_samples:
        dataset = Subset(dataset, list(range(max_samples)))

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        worker_init_fn=worker_init_fn,
        collate_fn=atoms_adapter.batch,
        timeout=10 * 60 if num_workers > 0 else 0,
        drop_last=False,
    )


def compute_target_variances(
    dataloader: DataLoader,
    max_batches: int = 50,
) -> dict[str, float]:
    """Compute empirical target variances for energy/atom, forces, stress, and LDOS."""
    energies_per_atom: list[float] = []
    forces_list: list[torch.Tensor] = []
    stress_list: list[torch.Tensor] = []
    ldos_list: list[torch.Tensor] = []

    for i, batch in enumerate(dataloader):
        if max_batches is not None and i >= max_batches:
            break
        if hasattr(batch, "system_targets"):
            if "energy" in batch.system_targets:
                e_pa = batch.system_targets["energy"] / batch.n_node
                energies_per_atom.extend(e_pa.detach().cpu().tolist())
            if "stress" in batch.system_targets:
                stress_list.append(batch.system_targets["stress"].detach().cpu())
        if hasattr(batch, "node_targets"):
            if "forces" in batch.node_targets:
                forces_list.append(batch.node_targets["forces"].detach().cpu())
            if "ldos" in batch.node_targets:
                ldos_list.append(batch.node_targets["ldos"].detach().cpu())

    var_energy = float(torch.tensor(energies_per_atom).var(unbiased=False).item()) if energies_per_atom else 1.0
    var_forces = float(torch.cat(forces_list).var(unbiased=False).item()) if forces_list else 1.0
    var_stress = float(torch.cat(stress_list).var(unbiased=False).item()) if stress_list else 1.0
    var_ldos = float(torch.cat(ldos_list).var(unbiased=False).item()) if ldos_list else 1.0

    return {
        "energy": max(var_energy, 1e-4),
        "forces": max(var_forces, 1e-4),
        "stress": max(var_stress, 1e-4),
        "ldos": max(var_ldos, 1e-4),
    }
