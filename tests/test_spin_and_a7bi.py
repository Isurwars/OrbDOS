"""Unit tests for spin-polarized OrbDOS modules, CORRORB3 v2 flags, and crystalline A7 Bi prep."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from orbdos.config import LDOSConfig, load_config
from orbdos.data import extract_ldos, extract_magmoms, register_ldos_property
from orbdos.export import (
    CORRORB3_MAGIC,
    CORRORB3_V2_HEADER,
    CORRORB3_VERSION,
    FLAG_FERMI_REFERENCED,
    FLAG_MAGMOM_HEAD,
    FLAG_SPIN_POLARIZED,
    pack_corrorb3_v2,
)
from orbdos.losses import compute_magmom_loss, compute_spin_ldos_loss
from orbdos.models import LDOSHead, MagmomHead, SpinConditioningAdapter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import prepare_a7_bi_castep as a7bi  # noqa: E402


def _make_dummy_graph() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(7)
    node_features = torch.randn(4, 32)
    z = torch.tensor([26, 26, 8, 8], dtype=torch.long)
    senders = torch.tensor([0, 1, 2, 3, 0, 2], dtype=torch.long)
    receivers = torch.tensor([1, 0, 3, 2, 2, 0], dtype=torch.long)
    dists = torch.tensor([2.5, 2.5, 2.5, 2.5, 2.1, 2.1], dtype=torch.float32)
    return node_features, z, senders, receivers, dists


def test_spin_adapter_fallback_symmetry_and_fm_afm_discrimination() -> None:
    """Verify exact m=0 fallback, exact m->-m parity, and FM vs AFM discrimination."""
    node_features, _, senders, receivers, dists = _make_dummy_graph()
    adapter = SpinConditioningAdapter(latent_dim=32, hidden_dim=16)

    # Randomize zero-initialized outputs to verify structural (not just init-time) guarantees
    with torch.no_grad():
        adapter.even_out.weight.normal_(0.0, 0.2)
        adapter.even_energy_head.weight.normal_(0.0, 0.2)

    # 1. Exact non-magnetic fallback (m == 0)
    m_zero = torch.zeros(4)
    h_even_0, h_odd_0, de_0 = adapter(node_features, m_zero, senders, receivers, dists)
    assert torch.allclose(h_even_0, node_features, atol=1e-6)
    assert torch.allclose(h_odd_0, torch.zeros_like(node_features), atol=1e-6)
    assert torch.allclose(de_0, torch.zeros(4), atol=1e-6)

    # 2. Exact time-reversal symmetry (m -> -m)
    m_fm = torch.tensor([2.2, 2.2, 0.0, 0.0])
    h_even_p, h_odd_p, de_p = adapter(node_features, m_fm, senders, receivers, dists)
    h_even_n, h_odd_n, de_n = adapter(node_features, -m_fm, senders, receivers, dists)
    assert torch.allclose(h_even_p, h_even_n, atol=1e-6)
    assert torch.allclose(de_p, de_n, atol=1e-6)
    assert torch.allclose(h_odd_p, -h_odd_n, atol=1e-6)

    # 3. FM vs AFM discrimination on identical geometry
    m_afm = torch.tensor([2.2, -2.2, 0.0, 0.0])
    h_even_afm, _, de_afm = adapter(node_features, m_afm, senders, receivers, dists)
    assert not torch.allclose(h_even_p, h_even_afm, atol=1e-5)
    assert not torch.allclose(de_p.sum(), de_afm.sum(), atol=1e-5)


def test_spin_ldos_head_and_magmom_head_positivity_and_parity() -> None:
    """Verify N_up >= 0, N_dn >= 0, |delta_N| <= N_tot, m=0 fallback, and odd time-reversal parity."""
    node_features, z, senders, receivers, dists = _make_dummy_graph()
    adapter = SpinConditioningAdapter(latent_dim=32, hidden_dim=16)
    head = LDOSHead(
        latent_dim=32,
        num_bins=64,
        hidden_dim=64,
        element_embed_dim=8,
        spin_polarized=True,
        spin_hidden_dim=32,
    )
    mag_head = MagmomHead(latent_dim=32, hidden_dim=16, element_embed_dim=8)

    m_pos = torch.tensor([2.2, -2.2, 0.1, -0.1])
    he_p, ho_p, _ = adapter(node_features, m_pos, senders, receivers, dists)
    he_n, ho_n, _ = adapter(node_features, -m_pos, senders, receivers, dists)
    he_0, ho_0, _ = adapter(node_features, torch.zeros(4), senders, receivers, dists)

    ldos_p = head(he_p, z, spin_features=ho_p)
    ldos_n = head(he_n, z, spin_features=ho_n)
    ldos_0 = head(he_0, z, spin_features=ho_0)

    assert ldos_p.shape == (4, 2, 64)
    n_up, n_dn = LDOSHead.total_diff_to_up_down(ldos_p)
    assert bool((n_up >= 0.0).all())
    assert bool((n_dn >= 0.0).all())
    assert bool((ldos_p[:, 1, :].abs() <= ldos_p[:, 0, :] + 1e-6).all())

    # Exact m=0 fallback => delta_N == 0 and m_pred == 0
    assert torch.allclose(ldos_0[:, 1, :], torch.zeros_like(ldos_0[:, 1, :]), atol=1e-6)
    assert torch.allclose(mag_head(ho_0, he_0, z), torch.zeros(4), atol=1e-6)

    # Exact time-reversal symmetry
    assert torch.allclose(ldos_p[:, 0, :], ldos_n[:, 0, :], atol=1e-5)
    assert torch.allclose(ldos_p[:, 1, :], -ldos_n[:, 1, :], atol=1e-5)
    assert torch.allclose(mag_head(ho_p, he_p, z), -mag_head(ho_n, he_n, z), atol=1e-5)


def test_spin_ldos_loss_fermi_weighting_and_sum_rule() -> None:
    """Verify Fermi-window upweighting and integrated magnetic moment sum-rule loss."""
    e_min, e_max, n_bins = -10.0, 5.0, 151
    delta_e = (e_max - e_min) / (n_bins - 1)
    grid = torch.linspace(e_min, e_max, n_bins)

    true_tot = torch.full((2, n_bins), 0.5)
    true_diff = torch.where(grid <= 0.0, torch.full_like(grid, 0.2), torch.zeros_like(grid)).unsqueeze(0).repeat(2, 1)
    true_ldos = torch.stack([true_tot, true_diff], dim=1)
    true_m = (true_diff * (grid <= 0.0).float().unsqueeze(0)).sum(dim=-1) * delta_e

    loss_exact, diag_exact = compute_spin_ldos_loss(
        true_ldos, true_ldos, e_min=e_min, e_max=e_max, delta_e=delta_e, true_magmoms=true_m
    )
    assert float(loss_exact.item()) < 1e-8
    assert diag_exact["ldos_mag_sum_rule_mae"] < 1e-6

    # Perturb 1 bin inside Fermi window vs 1 bin outside Fermi window
    pred_in = true_ldos.clone()
    pred_out = true_ldos.clone()
    ef_idx = int(torch.argmin(grid.abs()).item())
    far_idx = int(torch.argmin((grid - (-8.0)).abs()).item())
    pred_in[:, 1, ef_idx] += 0.5
    pred_out[:, 1, far_idx] += 0.5

    loss_in, _ = compute_spin_ldos_loss(
        pred_in, true_ldos, e_min=e_min, e_max=e_max, delta_e=delta_e, fermi_weight=4.0, mag_sum_rule_weight=0.0
    )
    loss_out, _ = compute_spin_ldos_loss(
        pred_out, true_ldos, e_min=e_min, e_max=e_max, delta_e=delta_e, fermi_weight=4.0, mag_sum_rule_weight=0.0
    )
    assert float(loss_in.item()) > float(loss_out.item())

    # Direct magmom MSE
    m_loss, m_diag = compute_magmom_loss(true_m + 0.1, true_m)
    assert abs(float(m_loss.item()) - 0.01) < 1e-5
    assert abs(m_diag["magmom_mae"] - 0.1) < 1e-5


def test_spin_configs_and_data_extraction() -> None:
    """Verify new YAML configs validate and extract_ldos/extract_magmoms handle spin & non-magnetic rows."""
    cfg_a7 = load_config(REPO_ROOT / "configs" / "joint_a7bi_retrain.yaml")
    assert cfg_a7.ldos.sigma <= 0.15
    assert not cfg_a7.ldos.spin_polarized

    cfg_spin = load_config(REPO_ROOT / "configs" / "spin_polarized_universal.yaml")
    assert cfg_spin.ldos.spin_polarized is True
    assert cfg_spin.ldos.spin_basis == "total_diff"
    assert cfg_spin.ldos.magmom_head is True
    assert cfg_spin.data.spin_flip_augmentation is True

    register_ldos_property(LDOSConfig(num_bins=16, spin_polarized=True))
    try:
        # Spin-resolved row (ldos_up / ldos_down)
        up = np.full((3, 16), 0.6, dtype=np.float32)
        dn = np.full((3, 16), 0.2, dtype=np.float32)
        row_spin = SimpleNamespace(data={"ldos_up": up, "ldos_down": dn, "magmoms": [2.0, -2.0, 0.0]}, natoms=3)
        td = extract_ldos(row_spin)
        assert td.shape == (3, 2, 16)
        assert torch.allclose(td[:, 0, :], torch.full((3, 16), 0.8), atol=1e-6)
        assert torch.allclose(td[:, 1, :], torch.full((3, 16), 0.4), atol=1e-6)
        assert torch.allclose(extract_magmoms(row_spin), torch.tensor([2.0, -2.0, 0.0]))

        # Non-magnetic control row (2D ldos -> promoted with zero delta_N)
        row_nm = SimpleNamespace(data={"ldos": np.full((2, 16), 0.5, dtype=np.float32)}, natoms=2)
        td_nm = extract_ldos(row_nm)
        assert td_nm.shape == (2, 2, 16)
        assert torch.allclose(td_nm[:, 1, :], torch.zeros((2, 16)))
        assert torch.allclose(extract_magmoms(row_nm), torch.zeros(2))
    finally:
        register_ldos_property(LDOSConfig())


def test_corrorb3_v2_spin_and_magmom_flags() -> None:
    """Verify CORRORB3 v2 72-byte header preserves layout and sets bits 3 & 4 for spin + magmom."""
    d, h, hh, ldos_h, bins, elem_d = 16, 32, 16, 32, 16, 8
    edge_in = 16 * 4  # num_rbf=4, l_max=3 => 4*16=64
    sd: dict[str, torch.Tensor] = {
        "model.atom_emb.embeddings.weight": torch.zeros((119, d)),
        "model._encoder._node_fn.mlp.NN-0.weight": torch.zeros((h, d)),
        "model._encoder._node_fn.mlp.NN-0.bias": torch.zeros((h,)),
        "model._encoder._node_fn.mlp.NN-1.weight": torch.zeros((h, h)),
        "model._encoder._node_fn.mlp.NN-1.bias": torch.zeros((h,)),
        "model._encoder._node_fn.mlp.NN-2.weight": torch.zeros((d, h)),
        "model._encoder._node_fn.mlp.NN-2.bias": torch.zeros((d,)),
        "model._encoder._node_fn.layer_norm.weight": torch.ones((d,)),
        "model._encoder._edge_fn.mlp.NN-0.weight": torch.zeros((h, edge_in)),
        "model._encoder._edge_fn.mlp.NN-0.bias": torch.zeros((h,)),
        "model._encoder._edge_fn.mlp.NN-1.weight": torch.zeros((h, h)),
        "model._encoder._edge_fn.mlp.NN-1.bias": torch.zeros((h,)),
        "model._encoder._edge_fn.mlp.NN-2.weight": torch.zeros((d, h)),
        "model._encoder._edge_fn.mlp.NN-2.bias": torch.zeros((d,)),
        "model._encoder._edge_fn.layer_norm.weight": torch.ones((d,)),
        "heads.energy.normalizer.bn.running_mean": torch.zeros((1,)),
        "heads.energy.normalizer.bn.running_var": torch.ones((1,)),
        "heads.energy.mlp.NN-0.weight": torch.zeros((hh, d)),
        "heads.energy.mlp.NN-0.bias": torch.zeros((hh,)),
        "heads.energy.mlp.NN-1.weight": torch.zeros((1, hh)),
        "heads.energy.mlp.NN-1.bias": torch.zeros((1,)),
        "heads.energy.reference.linear.weight": torch.zeros((118,)),
    }

    cfg_unpol = LDOSConfig(num_bins=bins, hidden_dim=ldos_h, element_embed_dim=elem_d, spin_polarized=False)
    head_unpol = LDOSHead(latent_dim=d, num_bins=bins, hidden_dim=ldos_h, element_embed_dim=elem_d)
    blob_unpol = pack_corrorb3_v2(sd, head_unpol.state_dict(), cfg_unpol)
    hdr_unpol = CORRORB3_V2_HEADER.unpack_from(blob_unpol, 0)
    assert hdr_unpol[0] == CORRORB3_MAGIC
    assert hdr_unpol[1] == CORRORB3_VERSION
    assert hdr_unpol[-1] == FLAG_FERMI_REFERENCED

    cfg_spin = LDOSConfig(num_bins=bins, hidden_dim=ldos_h, element_embed_dim=elem_d, spin_polarized=True)
    head_spin = LDOSHead(
        latent_dim=d, num_bins=bins, hidden_dim=ldos_h, element_embed_dim=elem_d, spin_polarized=True, spin_hidden_dim=24
    )
    adapter = SpinConditioningAdapter(latent_dim=d, hidden_dim=12)
    mag_head = MagmomHead(latent_dim=d, hidden_dim=12, element_embed_dim=elem_d)
    blob_spin = pack_corrorb3_v2(
        sd,
        head_spin.state_dict(),
        cfg_spin,
        spin_adapter_sd=adapter.state_dict(),
        magmom_head_sd=mag_head.state_dict(),
    )
    hdr_spin = CORRORB3_V2_HEADER.unpack_from(blob_spin, 0)
    assert hdr_spin[0] == CORRORB3_MAGIC
    assert hdr_spin[1] == CORRORB3_VERSION
    assert hdr_spin[-1] == (FLAG_FERMI_REFERENCED | FLAG_SPIN_POLARIZED | FLAG_MAGMOM_HEAD)
    assert len(blob_spin) > len(blob_unpol)


def test_a7_bismuth_geometry_and_castep_prep(tmp_path: Path) -> None:
    """Verify hexagonal A7 Bi cell yields 3x 3.074 A + 3x 3.526 A bonds and generates dense-k jobs."""
    atoms = a7bi.build_a7_bismuth_hex_cell()
    assert len(atoms) == 6
    # Check nearest-neighbor shell distances using a 3x3x3 supercell
    sc = atoms.repeat((3, 3, 3))
    center_idx = len(sc) // 2
    dists = np.sort(sc.get_distances(center_idx, range(len(sc)), mic=True))[1:7]
    assert np.allclose(dists[:3], 3.074, atol=0.01)
    assert np.allclose(dists[3:6], 3.526, atol=0.01)

    manifest = a7bi.prepare_a7_bi_jobs(tmp_path / "a7_bi")
    assert manifest.is_file()
    assert (tmp_path / "a7_bi" / "template.param").is_file()
    seeds = (tmp_path / "a7_bi" / "a7_bi_seeds.txt").read_text(encoding="utf-8").strip().splitlines()
    assert "a7_bi_eq_1x1x1" in seeds
    assert len(seeds) >= 30
    eq_cell_text = (tmp_path / "a7_bi" / "frames" / "a7_bi_eq_1x1x1.cell").read_text(encoding="utf-8")
    assert "kpoint_mp_grid" in eq_cell_text
    assert "spectral_kpoint_mp_grid" in eq_cell_text
