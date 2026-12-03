"""Unit tests for phase-stratified train/val and K-fold splitting."""

from collections import Counter

from orbdos.utils import stratified_k_folds, stratified_train_val_split


def test_stratified_train_val_preserves_all_phases() -> None:
    labels = ["crystalline"] * 30 + ["amorphous"] * 20 + ["liquid"] * 10
    indices = list(range(len(labels)))

    train_idx, val_idx = stratified_train_val_split(indices, labels, val_fraction=0.2, seed=42)
    assert set(train_idx).isdisjoint(set(val_idx))
    assert sorted(train_idx + val_idx) == indices

    val_counts = Counter(labels[i] for i in val_idx)
    assert val_counts["crystalline"] == 6
    assert val_counts["amorphous"] == 4
    assert val_counts["liquid"] == 2


def test_stratified_k_folds_disjoint_and_balanced() -> None:
    labels = ["crystalline"] * 25 + ["amorphous"] * 15 + ["liquid"] * 10
    indices = list(range(len(labels)))

    folds = stratified_k_folds(indices, labels, num_folds=5, seed=7)
    assert len(folds) == 5

    all_seen = [idx for fold in folds for idx in fold]
    assert sorted(all_seen) == indices

    for fold in folds:
        counts = Counter(labels[i] for i in fold)
        assert counts["crystalline"] == 5
        assert counts["amorphous"] == 3
        assert counts["liquid"] == 2
