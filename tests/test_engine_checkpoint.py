"""Unit tests for EarlyStopping, StreamingMetric, checkpointing, and OrbDOSFullModel."""

from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from orbdos.engine import EarlyStopping, ReservoirSampler, StreamingMetric, resume_checkpoint, save_checkpoint
from orbdos.export import OrbDOSFullModel
from orbdos.models import LDOSHead


class _DummyBackbone(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.proj = nn.Linear(3, dim)
        self.force_head = nn.Linear(dim, 3)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        h = self.proj(batch["positions"])
        return {
            "energy": h.sum().unsqueeze(0),
            "forces": self.force_head(h),
            "node_features": h,
        }


def test_early_stopping_patience_and_nan_guard() -> None:
    es = EarlyStopping(patience=2, min_delta=0.01, mode="min")
    assert es.step(1.0, epoch=0) is True
    assert es.step(float("nan"), epoch=1) is False
    assert es.counter == 0
    assert es.step(1.005, epoch=2) is False
    assert es.early_stop is False
    assert es.step(1.005, epoch=3) is False
    assert es.early_stop is True


def test_streaming_metric_and_reservoir() -> None:
    m = StreamingMetric()
    t = torch.tensor([1.0, 2.0, 3.0, 4.0])
    p = torch.tensor([1.0, 2.5, 2.5, 4.0])
    m.update(t, p)
    assert m.mae == pytest.approx(0.25)
    assert m.r2 > 0.8

    rs = ReservoirSampler(max_samples=5, rng_seed=0)
    rs.update(t.numpy(), p.numpy())
    x, y = rs.get_arrays()
    assert x is not None and y is not None and len(x) == 4


@pytest.mark.parametrize("with_ldos", [True, False])
def test_checkpoint_roundtrip_with_and_without_ldos(tmp_path: Path, with_ldos: bool) -> None:
    model = _DummyBackbone(dim=16)
    ldos_head = LDOSHead(latent_dim=16, num_bins=32, hidden_dim=32) if with_ldos else None
    params = list(model.parameters()) + (list(ldos_head.parameters()) if ldos_head else [])
    opt = torch.optim.Adam(params, lr=1e-3)

    ckpt_path = save_checkpoint(
        str(tmp_path),
        epoch=4,
        model=model,
        ldos_head=ldos_head,
        optimizer=opt,
        lr_scheduler=None,
        config={"material": {"name": "bismuth"}},
    )

    model2 = _DummyBackbone(dim=16)
    ldos_head2 = LDOSHead(latent_dim=16, num_bins=32, hidden_dim=32) if with_ldos else None
    params2 = list(model2.parameters()) + (list(ldos_head2.parameters()) if ldos_head2 else [])
    opt2 = torch.optim.Adam(params2, lr=1e-3)

    next_epoch = resume_checkpoint(ckpt_path, model2, ldos_head2, opt2, None, device="cpu")
    assert next_epoch == 5

    full = OrbDOSFullModel(model2, ldos_head2)
    batch: dict[str, Any] = {"positions": torch.randn(5, 3)}
    out = full(batch)
    assert out["forces"].shape == (5, 3)
    if with_ldos:
        assert "ldos" in out and out["ldos"].shape == (5, 32)
    else:
        assert "ldos" not in out
