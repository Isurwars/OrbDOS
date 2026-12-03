"""Graph scatter utilities and phase-stratified dataset splitting for OrbDOS."""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)


def scatter_sum(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = 0,
    dim_size: int | None = None,
) -> torch.Tensor:
    """Compute the sum of elements in ``src`` grouped by ``index``.

    Args:
        src: Input tensor of shape ``[N_nodes, D]``.
        index: Group indices of shape ``[N_nodes]``.
        dim: Dimension along which to scatter.
        dim_size: Optional output size along ``dim``.

    Returns:
        Aggregated tensor of shape ``[dim_size, D]``.
    """
    if dim_size is None:
        dim_size = int(index.max().item()) + 1
    out = src.new_zeros((dim_size, src.size(1)))
    out.index_add_(dim, index, src)
    return out


def scatter_mean(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = 0,
    dim_size: int | None = None,
) -> torch.Tensor:
    """Compute the mean of elements in ``src`` grouped by ``index`` using integer counts.

    Args:
        src: Input tensor of shape ``[N_nodes, D]``.
        index: Group indices of shape ``[N_nodes]``.
        dim: Dimension along which to scatter.
        dim_size: Optional output size along ``dim``.

    Returns:
        Mean-pooled tensor of shape ``[dim_size, D]``.
    """
    if dim_size is None:
        dim_size = int(index.max().item()) + 1
    out = src.new_zeros((dim_size, src.size(1)))
    out.index_add_(dim, index, src)
    count = torch.zeros(dim_size, dtype=torch.long, device=src.device)
    count.scatter_add_(0, index, torch.ones_like(index, dtype=torch.long))
    return out / count.unsqueeze(1).clamp(min=1).to(out.dtype)


def prefix_keys(dict_to_prefix: dict[str, Any], prefix: str, sep: str = "/") -> dict[str, Any]:
    """Prefix all dictionary keys with ``prefix + sep``."""
    return {f"{prefix}{sep}{k}": v for k, v in dict_to_prefix.items()}


def build_graph_index(n_node: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Build per-node graph indices from per-graph node counts.

    Example: ``[2, 3] -> [0, 0, 1, 1, 1]``.
    """
    return torch.repeat_interleave(torch.arange(len(n_node), device=device), n_node)


def split_train_val(
    total_size: int,
    val_fraction: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Generate a deterministic random train/val index split."""
    rng = np.random.RandomState(seed)
    indices = list(range(total_size))
    rng.shuffle(indices)

    if total_size <= 1:
        return indices, list(indices)

    n_val = max(1, int(round(total_size * val_fraction)))
    if n_val >= total_size:
        n_val = total_size - 1
    val_indices = sorted(indices[:n_val])
    train_indices = sorted(indices[n_val:])

    logger.info(
        "Random train/val split: %d train, %d val (%.1f%% val, seed=%d)",
        len(train_indices),
        len(val_indices),
        100.0 * len(val_indices) / total_size,
        seed,
    )
    return train_indices, val_indices


def stratified_train_val_split(
    indices: list[int],
    labels: list[str],
    val_fraction: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Partition dataset indices into train/val preserving phase label proportions.

    Args:
        indices: Sample indices to partition.
        labels: Phase/group label for each index (same length as ``indices``).
        val_fraction: Target validation fraction in ``(0, 1)``.
        seed: Deterministic random seed.

    Returns:
        Tuple of sorted ``(train_indices, val_indices)``.
    """
    if len(indices) != len(labels):
        raise ValueError(f"indices ({len(indices)}) and labels ({len(labels)}) length mismatch")
    if len(indices) <= 1:
        return list(indices), list(indices)

    rng = np.random.RandomState(seed)
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, label in zip(indices, labels, strict=True):
        groups[str(label)].append(idx)

    train_out: list[int] = []
    val_out: list[int] = []
    for phase in sorted(groups.keys()):
        group_idx = list(groups[phase])
        rng.shuffle(group_idx)
        if len(group_idx) == 1:
            train_out.extend(group_idx)
            continue
        n_val = max(1, int(round(len(group_idx) * val_fraction)))
        if n_val >= len(group_idx):
            n_val = len(group_idx) - 1
        val_out.extend(group_idx[:n_val])
        train_out.extend(group_idx[n_val:])

    if not val_out:
        val_out.append(train_out.pop())

    train_out.sort()
    val_out.sort()
    logger.info(
        "Stratified train/val split across %d phases: %d train, %d val",
        len(groups),
        len(train_out),
        len(val_out),
    )
    return train_out, val_out


def create_k_folds(
    indices: list[int],
    num_folds: int,
    seed: int,
) -> list[list[int]]:
    """Partition sample indices into ``K`` deterministic balanced folds."""
    if num_folds <= 1:
        return [list(indices)]

    rng = np.random.RandomState(seed)
    shuffled = list(indices)
    rng.shuffle(shuffled)

    folds: list[list[int]] = [[] for _ in range(num_folds)]
    for i, idx in enumerate(shuffled):
        folds[i % num_folds].append(idx)
    return folds


def stratified_k_folds(
    indices: list[int],
    labels: list[str],
    num_folds: int,
    seed: int,
) -> list[list[int]]:
    """Partition sample indices into ``K`` deterministic phase-stratified folds.

    Args:
        indices: Sample indices to partition.
        labels: Phase label for each index.
        num_folds: Number of folds (``K >= 1``).
        seed: Random seed.

    Returns:
        List of ``K`` disjoint sorted index lists.
    """
    if len(indices) != len(labels):
        raise ValueError(f"indices ({len(indices)}) and labels ({len(labels)}) length mismatch")
    if num_folds <= 1:
        return [sorted(indices)]

    rng = np.random.RandomState(seed)
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, label in zip(indices, labels, strict=True):
        groups[str(label)].append(idx)

    folds: list[list[int]] = [[] for _ in range(num_folds)]
    cursor = 0
    for phase in sorted(groups.keys()):
        group_idx = list(groups[phase])
        rng.shuffle(group_idx)
        for idx in group_idx:
            folds[cursor % num_folds].append(idx)
            cursor += 1

    for fold in folds:
        fold.sort()
    return folds
