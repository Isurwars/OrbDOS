"""Unit tests for LDOSHead, dynamic Gaussian broadening, and loss functions."""

import numpy as np
import pytest
import torch

from orbdos.config import LDOSConfig
from orbdos.data import compute_gaussian_broadening
from orbdos.losses import compute_energy_loss, compute_force_loss, compute_ldos_loss, compute_stress_loss
from orbdos.models import LDOSHead, build_heads


def test_ldos_head_forward_and_non_negativity() -> None:
    cfg = LDOSConfig(enabled=True, e_min=-15.0, e_max=10.0, num_bins=128, hidden_dim=64)
    head = build_heads(latent_dim=32, device="cpu", ldos_cfg=cfg)
    assert isinstance(head, LDOSHead)

    x = torch.randn(10, 32)
    y = head(x)
    assert y.shape == (10, 128)
    assert torch.all(y >= 0.0)


def test_ldos_head_element_conditioning() -> None:
    cfg = LDOSConfig(enabled=True, e_min=-30.0, e_max=15.0, num_bins=64, hidden_dim=32, element_embed_dim=16)
    head = build_heads(latent_dim=32, device="cpu", ldos_cfg=cfg)
    assert isinstance(head, LDOSHead)
    assert head.element_embed is not None

    x = torch.zeros(2, 32)
    z = torch.tensor([1, 83], dtype=torch.long)  # H vs Bi
    y = head(x, atomic_numbers=z)
    assert y.shape == (2, 64)
    assert torch.all(y >= 0.0)
    assert not torch.allclose(y[0], y[1])

    with pytest.raises(ValueError, match="atomic_numbers"):
        head(x)


def test_build_heads_disabled_returns_none() -> None:
    cfg = LDOSConfig(enabled=False)
    assert build_heads(latent_dim=32, device="cpu", ldos_cfg=cfg) is None


def test_gaussian_broadening_integral_conservation() -> None:
    # Single band at E=0 eV with weight 1.0 on atom 0 -> integral over grid ~= 1.0
    eigs = np.array([0.0], dtype=np.float32)
    weights = np.array([[1.0], [0.5]], dtype=np.float32)
    ldos = compute_gaussian_broadening(eigs, weights, e_min=-15.0, e_max=10.0, num_bins=256, sigma=0.2)
    assert ldos.shape == (2, 256)
    delta_e = (10.0 - (-15.0)) / 255.0
    integrals = ldos.sum(axis=-1) * delta_e
    assert integrals[0] == pytest.approx(1.0, abs=1e-2)
    assert integrals[1] == pytest.approx(0.5, abs=1e-2)


def test_force_loss_mse_and_huber() -> None:
    pred = torch.zeros(4, 3, requires_grad=True)
    true = torch.tensor([[0.1, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.1], [10.0, 0.0, 0.0]])

    mse_loss, mse_diag = compute_force_loss(pred, true, loss_type="mse")
    huber_loss, huber_diag = compute_force_loss(pred, true, loss_type="huber", huber_delta=0.5)

    assert mse_loss.item() > huber_loss.item()
    assert mse_diag["force_max_err"] == pytest.approx(10.0)
    assert huber_diag["force_mae"] == pytest.approx(mse_diag["force_mae"])


def test_ldos_energy_stress_losses_backward() -> None:
    pred_ldos = torch.rand(6, 128, requires_grad=True)
    true_ldos = torch.rand(6, 128)
    delta_e = 25.0 / 127.0
    l_ldos, diag = compute_ldos_loss(pred_ldos, true_ldos, delta_e=delta_e, integral_weight=0.1)
    l_ldos.backward()
    assert pred_ldos.grad is not None
    assert "ldos_integral_mae" in diag

    e_loss, _ = compute_energy_loss(torch.tensor([1.0, 2.0]), torch.tensor([1.1, 1.9]))
    s_loss, _ = compute_stress_loss(torch.zeros(2, 6), torch.ones(2, 6))
    assert e_loss.item() > 0.0
    assert s_loss.item() == pytest.approx(1.0)
