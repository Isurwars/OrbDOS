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

    # NaN-masked stress: all-NaN returns 0 loss without NaN; partial-NaN averages only finite rows
    nan_stress = torch.full((2, 6), float("nan"))
    s_zero, s_diag_empty = compute_stress_loss(torch.zeros(2, 6), nan_stress)
    assert s_zero.item() == 0.0 and s_diag_empty == {}
    mixed_stress = torch.stack([torch.full((6,), float("nan")), torch.full((6,), 2.0)])
    s_mix, s_diag_mix = compute_stress_loss(torch.zeros(2, 6), mixed_stress)
    assert s_mix.item() == pytest.approx(4.0)
    assert s_diag_mix["stress_mae"] == pytest.approx(2.0)


def test_pack_corrorb3_v2_header_and_layout() -> None:
    from orbdos.export import CORRORB3_V2_HEADER, FLAG_FERMI_REFERENCED, pack_corrorb3_v2

    d, h, hh, lh, stacks, rbf, lmax, bins, e_dim = 16, 32, 16, 32, 2, 8, 3, 64, 8
    edge_in = rbf * ((lmax + 1) ** 2)
    sd: dict[str, torch.Tensor] = {"model.atom_emb.embeddings.weight": torch.zeros(119, d)}

    def add_mlp(prefix: str, in_d: int) -> None:
        sd[f"{prefix}.mlp.NN-0.weight"] = torch.zeros(h, in_d)
        sd[f"{prefix}.mlp.NN-0.bias"] = torch.zeros(h)
        sd[f"{prefix}.mlp.NN-1.weight"] = torch.zeros(h, h)
        sd[f"{prefix}.mlp.NN-1.bias"] = torch.zeros(h)
        sd[f"{prefix}.mlp.NN-2.weight"] = torch.zeros(d, h)
        sd[f"{prefix}.mlp.NN-2.bias"] = torch.zeros(d)
        sd[f"{prefix}.layer_norm.weight"] = torch.ones(d)

    add_mlp("model._encoder._node_fn", d)
    add_mlp("model._encoder._edge_fn", edge_in)
    for i in range(stacks):
        add_mlp(f"model.gnn_stacks.{i}._edge_mlp", d * 3)
        add_mlp(f"model.gnn_stacks.{i}._node_mlp", d * 3)
        sd[f"model.gnn_stacks.{i}._receive_attn.weight"] = torch.zeros(1, d)
        sd[f"model.gnn_stacks.{i}._receive_attn.bias"] = torch.zeros(1)
        sd[f"model.gnn_stacks.{i}._send_attn.weight"] = torch.zeros(1, d)
        sd[f"model.gnn_stacks.{i}._send_attn.bias"] = torch.zeros(1)

    sd["heads.energy.normalizer.bn.running_mean"] = torch.zeros(1)
    sd["heads.energy.normalizer.bn.running_var"] = torch.ones(1)
    sd["heads.energy.mlp.NN-0.weight"] = torch.zeros(hh, d)
    sd["heads.energy.mlp.NN-0.bias"] = torch.zeros(hh)
    sd["heads.energy.mlp.NN-1.weight"] = torch.zeros(1, hh)
    sd["heads.energy.mlp.NN-1.bias"] = torch.zeros(1)
    sd["heads.energy.reference.linear.weight"] = torch.zeros(118)

    cfg = LDOSConfig(e_min=-30.0, e_max=15.0, num_bins=bins, sigma=0.15, hidden_dim=lh, element_embed_dim=e_dim)
    head = LDOSHead(latent_dim=d, num_bins=bins, hidden_dim=lh, element_embed_dim=e_dim)
    blob = pack_corrorb3_v2(sd, head.state_dict(), cfg, max_neighbors=20, r_max=6.0, fermi_referenced=True)

    hdr = CORRORB3_V2_HEADER.unpack(blob[: CORRORB3_V2_HEADER.size])
    assert hdr[0] == b"CORRORB3"
    assert hdr[1] == 2
    assert hdr[2] == d and hdr[9] == bins and hdr[10] == 20
    assert hdr[15] == e_dim
    assert hdr[16] == FLAG_FERMI_REFERENCED
    assert (len(blob) - CORRORB3_V2_HEADER.size) % 4 == 0
