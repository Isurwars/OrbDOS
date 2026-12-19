"""Model export, ASE calculator, and LAMMPS/C++ LibTorch packaging for OrbDOS."""

from __future__ import annotations

import argparse
import json
import logging
import os
import struct
import sys
from pathlib import Path
from typing import Any, ClassVar

import ase
import ase.data
import numpy as np
import torch
import torch.nn.functional as F
from ase.calculators.calculator import Calculator, all_changes
from ase.io import read
from orb_models.common.atoms.batch.graph_batch import AtomGraphs
from orb_models.forcefield import pretrained
from torch import nn

from orbdos.config import LDOSConfig
from orbdos.models import LDOSHead, MagmomHead, SpinConditioningAdapter, build_heads, build_spin_modules

logger = logging.getLogger(__name__)

CORRORB3_MAGIC = b"CORRORB3"
CORRORB3_VERSION = 2
CORRORB3_V2_HEADER = struct.Struct("<8s10I4f2I")  # 72 bytes (first 64 bytes identical to v1)
FLAG_HAS_DIRECT_FORCES = 1 << 0
FLAG_HAS_DIRECT_STRESS = 1 << 1
FLAG_FERMI_REFERENCED = 1 << 2
FLAG_SPIN_POLARIZED = 1 << 3
FLAG_MAGMOM_HEAD = 1 << 4


class OrbDOSFullModel(nn.Module):
    """Unified PyTorch module bundling ORB backbone, physical heads, optional LDOSHead, and spin modules."""

    def __init__(
        self,
        model: nn.Module,
        ldos_head: LDOSHead | None = None,
        spin_adapter: SpinConditioningAdapter | None = None,
        magmom_head: MagmomHead | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.ldos_head = ldos_head
        self.spin_adapter = spin_adapter
        self.magmom_head = magmom_head

    def forward(
        self,
        batch: Any,
        magmoms: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute absolute energy, forces, optional stress, optional LDOS, magmoms, and node features."""
        out = self.model(batch)
        raw_energy = out["energy"]
        if "energy" in getattr(self.model, "heads", {}):
            abs_energy = self.model.heads["energy"].absolute_energy(raw_energy, batch, fp64=False)
        else:
            abs_energy = raw_energy

        forces = out.get("forces", out.get("grad_forces"))
        stress = out.get("stress", out.get("grad_stress"))
        node_features = out["node_features"]

        if self.spin_adapter is not None:
            edge_vecs = batch.edge_features.get("vectors") if hasattr(batch, "edge_features") else None
            edge_dists = torch.linalg.norm(edge_vecs, dim=-1) if edge_vecs is not None else None
            h_even, h_odd, delta_e_mag = self.spin_adapter(
                node_features,
                magmoms=magmoms,
                senders=getattr(batch, "senders", None),
                receivers=getattr(batch, "receivers", None),
                edge_distances=edge_dists,
            )
            abs_energy = abs_energy + delta_e_mag.sum()
        else:
            h_even = node_features
            h_odd = None

        results: dict[str, torch.Tensor] = {
            "energy": abs_energy,
            "forces": forces,
            "node_features": h_even,
        }
        if stress is not None:
            results["stress"] = stress
        if self.ldos_head is not None:
            atomic_nums = getattr(batch, "atomic_numbers", None)
            results["ldos"] = self.ldos_head(h_even, atomic_numbers=atomic_nums, spin_features=h_odd)
        if self.magmom_head is not None and h_odd is not None:
            atomic_nums = getattr(batch, "atomic_numbers", None)
            results["magmoms"] = self.magmom_head(h_odd, h_even, atomic_numbers=atomic_nums)
        return results


class LammpsOrbWrapper(nn.Module):
    """Wrapper exposing standard potential energy, force, and stress evaluation."""

    def __init__(self, model: nn.Module, atoms_adapter: Any) -> None:
        super().__init__()
        self.model = model
        self.atoms_adapter = atoms_adapter

    def forward_batch(self, batch: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        out = self.model(batch)
        raw_energy = out["energy"]
        if "energy" in getattr(self.model, "heads", {}):
            abs_energy = self.model.heads["energy"].absolute_energy(raw_energy, batch, fp64=True)
        else:
            abs_energy = raw_energy
        forces = out.get("forces", out.get("grad_forces"))
        stress = out.get("stress", out.get("grad_stress"))
        return abs_energy, forces, stress

    def calculate_atoms(
        self,
        atoms: ase.Atoms,
        device: torch.device | str = "cpu",
    ) -> tuple[float, torch.Tensor, torch.Tensor | None]:
        batch = self.atoms_adapter.from_ase_atoms(atoms).to(device)
        with torch.no_grad():
            energy_t, forces_t, stress_t = self.forward_batch(batch)
        return float(energy_t.item()), forces_t.detach(), (stress_t.detach() if stress_t is not None else None)


def _extract_ldos_kwargs(config: dict[str, Any]) -> tuple[int, LDOSConfig]:
    model_cfg = config.get("model", {})
    ldos_dict = config.get("ldos", {})
    latent_dim = int(model_cfg.get("latent_dim", config.get("latent_dim", 256)))
    ldos_cfg = LDOSConfig(
        enabled=True,
        e_min=float(ldos_dict.get("e_min", -30.0)),
        e_max=float(ldos_dict.get("e_max", 15.0)),
        num_bins=int(ldos_dict.get("num_bins", config.get("ldos_bins", 256))),
        sigma=float(ldos_dict.get("sigma", 0.2)),
        hidden_dim=int(ldos_dict.get("hidden_dim", 1024)),
        dropout=0.0,
        beta=float(ldos_dict.get("beta", 2.0)),
        element_embed_dim=int(ldos_dict.get("element_embed_dim", 0)),
        spin_polarized=bool(ldos_dict.get("spin_polarized", False)),
        spin_basis=str(ldos_dict.get("spin_basis", "total_diff")),
        spin_hidden_dim=int(ldos_dict.get("spin_hidden_dim", 512)),
        spin_adapter_dim=int(ldos_dict.get("spin_adapter_dim", 128)),
        magmom_head=bool(ldos_dict.get("magmom_head", False)),
    )
    return latent_dim, ldos_cfg


class ASEOrbDOSCalculator(Calculator):
    """Material-agnostic ASE Calculator returning energy, forces, stress, node_features, and LDOS."""

    implemented_properties: ClassVar[list[str]] = [
        "energy",
        "free_energy",
        "forces",
        "stress",
        "node_features",
        "ldos",
        "magmoms",
    ]

    def __init__(
        self,
        weights_path: str,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        precision: str = "float32-high",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.device = device
        self.precision = precision
        checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
        config = checkpoint.get("config", {})
        base_model_name = checkpoint.get(
            "base_model", config.get("model", {}).get("base_model", "orb_v3_direct_inf_omat")
        )
        self.is_conservative = "conservative" in base_model_name

        model_factory = getattr(pretrained, base_model_name.replace("-", "_"))
        self.model, self.atoms_adapter = model_factory(device=device, precision=precision, compile=False)
        self.model.load_state_dict(checkpoint["state_dict"], strict=False)
        self.model.eval()

        self.ldos_head: LDOSHead | None = None
        self.spin_adapter: SpinConditioningAdapter | None = None
        self.magmom_head: MagmomHead | None = None
        if checkpoint.get("ldos_head_state") is not None:
            latent_dim, ldos_cfg = _extract_ldos_kwargs(config)
            self.ldos_head = build_heads(latent_dim=latent_dim, device=device, ldos_cfg=ldos_cfg)
            assert self.ldos_head is not None
            self.ldos_head.load_state_dict(checkpoint["ldos_head_state"])
            self.ldos_head.eval()
            if ldos_cfg.spin_polarized or checkpoint.get("spin_adapter_state") is not None:
                self.spin_adapter, self.magmom_head = build_spin_modules(
                    latent_dim=latent_dim, device=device, ldos_cfg=ldos_cfg
                )
                if self.spin_adapter is not None and checkpoint.get("spin_adapter_state") is not None:
                    self.spin_adapter.load_state_dict(checkpoint["spin_adapter_state"])
                    self.spin_adapter.eval()
                if self.magmom_head is not None and checkpoint.get("magmom_head_state") is not None:
                    self.magmom_head.load_state_dict(checkpoint["magmom_head_state"])
                    self.magmom_head.eval()

        self.full_model = OrbDOSFullModel(
            self.model,
            self.ldos_head,
            spin_adapter=self.spin_adapter,
            magmom_head=self.magmom_head,
        )

    def calculate(
        self,
        atoms: ase.Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ) -> dict[str, Any]:
        if properties is None:
            properties = ["energy"]
        if atoms is not None:
            self.atoms = atoms.copy()
        super().calculate(atoms=atoms, properties=properties, system_changes=system_changes)

        target_atoms = self.atoms if atoms is None else atoms
        batch = self.atoms_adapter.from_ase_atoms(target_atoms).to(self.device)
        magmoms_t: torch.Tensor | None = None
        if self.spin_adapter is not None:
            init_m = np.asarray(target_atoms.get_initial_magnetic_moments(), dtype=np.float32)
            magmoms_t = torch.as_tensor(init_m, dtype=torch.float32, device=self.device)
        if self.is_conservative:
            with torch.set_grad_enabled(True):
                batch.positions.requires_grad_(True)
                out = self.full_model(batch, magmoms=magmoms_t)
        else:
            with torch.no_grad():
                out = self.full_model(batch, magmoms=magmoms_t)

        energy = float(out["energy"].item())
        self.results = {
            "energy": energy,
            "free_energy": energy,
            "forces": out["forces"].detach().cpu().numpy(),
            "node_features": out["node_features"].detach().cpu().numpy(),
        }
        if out.get("stress") is not None:
            stress_np = out["stress"].detach().cpu().numpy()
            if stress_np.ndim > 1:
                stress_np = stress_np.squeeze(0)
            self.results["stress"] = stress_np
        if out.get("ldos") is not None:
            self.results["ldos"] = out["ldos"].detach().cpu().numpy()
        if out.get("magmoms") is not None:
            self.results["magmoms"] = out["magmoms"].detach().cpu().numpy()
        return self.results


def load_model_from_checkpoint(
    ckpt_path: str,
    device: str = "cpu",
    precision: str = "float32-high",
) -> tuple[nn.Module, LDOSHead | None, Any, dict[str, Any]]:
    """Load fine-tuned ORB model, optional LDOSHead, adapter, and checkpoint metadata."""
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = checkpoint.get("config", {})
    base_model_name = checkpoint.get(
        "base_model", config.get("model", {}).get("base_model", "orb_v3_direct_inf_omat")
    )

    model_factory = getattr(pretrained, base_model_name.replace("-", "_"))
    model, atoms_adapter = model_factory(device=device, precision=precision, compile=False)
    model.load_state_dict(checkpoint["state_dict"], strict=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    ldos_head: LDOSHead | None = None
    if checkpoint.get("ldos_head_state") is not None:
        latent_dim, ldos_cfg = _extract_ldos_kwargs(config)
        ldos_head = build_heads(latent_dim=latent_dim, device=device, ldos_cfg=ldos_cfg)
        assert ldos_head is not None
        ldos_head.load_state_dict(checkpoint["ldos_head_state"])
        ldos_head.eval()
        for p in ldos_head.parameters():
            p.requires_grad = False

    if "energy" in getattr(model, "heads", {}) and hasattr(model.heads["energy"], "reference"):
        ref_w = model.heads["energy"].reference.linear.weight.detach().cpu()
        nonzero = torch.nonzero(ref_w.abs() > 1e-8, as_tuple=False).flatten().tolist()
        for z in nonzero:
            sym = ase.data.chemical_symbols[z] if z < len(ase.data.chemical_symbols) else f"Z{z}"
            logger.info("Loaded reference energy %s (Z=%d): %.4f eV", sym, z, ref_w[z].item())

    return model, ldos_head, atoms_adapter, checkpoint


class TracedOrbDOSModule(nn.Module):
    """Pure-tensor TorchScript wrapper for C++ LibTorch inference (with autograd force support).

    Inputs:
        positions: ``[N, 3]`` float32 atomic Cartesian coordinates (Å).
        atomic_numbers: ``[N]`` int64 atomic numbers ``Z``.
        senders: ``[E]`` int64 source node indices.
        receivers: ``[E]`` int64 destination node indices.
        unit_shifts: ``[E, 3]`` float32 integer periodic image shifts.
        cell: ``[3, 3]`` float32 lattice matrix (row vectors, Å).
        n_node: ``[1]`` int64 node count tensor.
        n_edge: ``[1]`` int64 edge count tensor.

    Returns:
        Tuple ``(energy, node_features, ldos)`` where ``energy`` is ``[1]`` (eV),
        ``node_features`` is ``[N, D]``, and ``ldos`` is ``[N, M]`` (states/eV, or
        empty ``[N, 0]`` if ``ldos_head`` is ``None``).
    """

    def __init__(
        self,
        model: nn.Module,
        ldos_head: LDOSHead | None,
        radius: float = 6.0,
        max_num_neighbors: int = 20,
        spin_adapter: SpinConditioningAdapter | None = None,
        magmom_head: MagmomHead | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.ldos_head = ldos_head
        self.spin_adapter = spin_adapter
        self.magmom_head = magmom_head
        self.radius = float(radius)
        self.max_num_neighbors = int(max_num_neighbors)

    def _run_backbone(
        self,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        senders: torch.Tensor,
        receivers: torch.Tensor,
        unit_shifts: torch.Tensor,
        cell: torch.Tensor,
        n_node: torch.Tensor,
        n_edge: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        shifts_cart = torch.matmul(unit_shifts, cell)
        vectors = positions[receivers] - positions[senders] + shifts_cart
        z_long = atomic_numbers.long()
        z_onehot = F.one_hot(z_long, num_classes=118).to(positions.dtype)
        pbc = torch.tensor([[True, True, True]], device=positions.device)
        max_nbr = torch.tensor([self.max_num_neighbors], device=positions.device)
        ag = AtomGraphs(
            senders=senders.long(),
            receivers=receivers.long(),
            n_node=n_node.long(),
            n_edge=n_edge.long(),
            node_features={
                "positions": positions,
                "atomic_numbers": z_long,
                "atomic_numbers_embedding": z_onehot,
                "atom_identity": z_long,
            },
            edge_features={"vectors": vectors, "unit_shifts": unit_shifts},
            system_features={"cell": cell.unsqueeze(0), "pbc": pbc},
            node_targets={},
            edge_targets={},
            system_targets={},
            system_id=None,
            fix_atoms=None,
            tags=None,
            radius=self.radius,
            max_num_neighbors=max_nbr,
        )
        out = self.model.model(ag)  # type: ignore[operator]
        node_features = out["node_features"]
        e_raw = self.model.heads["energy"](node_features, ag)  # type: ignore[index]
        e_abs = self.model.heads["energy"].absolute_energy(e_raw, ag, fp64=False)  # type: ignore[index]
        return e_abs, node_features, z_long, vectors

    def forward(
        self,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        senders: torch.Tensor,
        receivers: torch.Tensor,
        unit_shifts: torch.Tensor,
        cell: torch.Tensor,
        n_node: torch.Tensor,
        n_edge: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e_abs, node_features, z_long, _ = self._run_backbone(
            positions, atomic_numbers, senders, receivers, unit_shifts, cell, n_node, n_edge
        )
        if self.ldos_head is not None:
            ldos = self.ldos_head(node_features, z_long)
        else:
            ldos = positions.new_empty((positions.size(0), 0))
        return e_abs, node_features, ldos


class TracedSpinOrbDOSModule(TracedOrbDOSModule):
    """Spin-polarized TorchScript wrapper returning ``(energy[1], node_features[N,D], ldos[N,2,M], magmoms[N])``."""

    def forward(  # type: ignore[override]
        self,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        senders: torch.Tensor,
        receivers: torch.Tensor,
        unit_shifts: torch.Tensor,
        cell: torch.Tensor,
        n_node: torch.Tensor,
        n_edge: torch.Tensor,
        magmoms: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        e_abs, node_features, z_long, vectors = self._run_backbone(
            positions, atomic_numbers, senders, receivers, unit_shifts, cell, n_node, n_edge
        )
        edge_dists = torch.linalg.norm(vectors, dim=-1)
        if self.spin_adapter is not None:
            h_even, h_odd, delta_e_mag = self.spin_adapter(
                node_features,
                magmoms=magmoms,
                senders=senders.long(),
                receivers=receivers.long(),
                edge_distances=edge_dists,
            )
            e_abs = e_abs + delta_e_mag.sum()
        else:
            h_even = node_features
            h_odd = torch.zeros_like(node_features)

        if self.ldos_head is not None:
            ldos = self.ldos_head(h_even, z_long, spin_features=h_odd)
        else:
            ldos = positions.new_empty((positions.size(0), 2, 0))

        if self.magmom_head is not None:
            pred_magmoms = self.magmom_head(h_odd, h_even, atomic_numbers=z_long)
        else:
            pred_magmoms = torch.zeros_like(magmoms)
        return e_abs, h_even, ldos, pred_magmoms


def _append_f32(buf: bytearray, tensor: torch.Tensor | np.ndarray, expected_shape: tuple[int, ...]) -> None:
    if isinstance(tensor, torch.Tensor):
        arr = tensor.detach().cpu().to(torch.float32).contiguous().numpy()
    else:
        arr = np.ascontiguousarray(tensor, dtype=np.float32)
    if arr.shape != expected_shape:
        raise ValueError(f"CORRORB3 shape mismatch: expected {expected_shape}, got {arr.shape}")
    buf.extend(arr.tobytes())


def _append_mlp_3layer_rmsnorm(
    buf: bytearray,
    sd: dict[str, Any],
    prefix: str,
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
) -> None:
    _append_f32(buf, sd[f"{prefix}.mlp.NN-0.weight"], (hidden_dim, in_dim))
    _append_f32(buf, sd[f"{prefix}.mlp.NN-0.bias"], (hidden_dim,))
    _append_f32(buf, sd[f"{prefix}.mlp.NN-1.weight"], (hidden_dim, hidden_dim))
    _append_f32(buf, sd[f"{prefix}.mlp.NN-1.bias"], (hidden_dim,))
    _append_f32(buf, sd[f"{prefix}.mlp.NN-2.weight"], (out_dim, hidden_dim))
    _append_f32(buf, sd[f"{prefix}.mlp.NN-2.bias"], (out_dim,))
    _append_f32(buf, sd[f"{prefix}.layer_norm.weight"], (out_dim,))


def pack_corrorb3_v2(
    sd: dict[str, Any],
    ldos_sd: dict[str, Any],
    ldos_cfg: LDOSConfig,
    max_neighbors: int = 20,
    r_max: float = 6.0,
    fermi_referenced: bool = True,
    spin_adapter_sd: dict[str, Any] | None = None,
    magmom_head_sd: dict[str, Any] | None = None,
) -> bytes:
    """Pack ORB-v3 + LDOSHead (and optional spin/magmom heads) into Correlation's ``CORRORB3`` v2 format.

    Header (72 bytes, ``<8s10I4f2I`` — first 64 bytes identical to ``CORRORB3`` v1):
      - ``magic`` (8B ``"CORRORB3"``), ``version`` (uint32 = 2)
      - ``latent_dim``, ``mlp_hidden_dim``, ``head_hidden_dim``, ``ldos_hidden_dim``
      - ``num_stacks``, ``num_rbf``, ``l_max``, ``ldos_bins``, ``max_neighbors``
      - ``r_max``, ``ldos_emin``, ``ldos_emax``, ``ldos_sigma``
      - ``element_embed_dim`` (uint32, e.g. 64 or 0), ``flags`` (uint32 bitmask:
        bit 0 = direct forces, bit 1 = direct stress, bit 2 = Fermi-referenced,
        bit 3 = spin-polarized 2-channel total_diff LDOS, bit 4 = site magmom head)
    """
    latent_dim = int(sd["model.atom_emb.embeddings.weight"].shape[1])
    mlp_hidden_dim = int(sd["model._encoder._node_fn.mlp.NN-0.weight"].shape[0])
    head_hidden_dim = int(sd["heads.energy.mlp.NN-0.weight"].shape[0])
    ldos_hidden_dim = int(ldos_sd["mlp.0.weight"].shape[0])
    ldos_bins = int(ldos_sd["mlp.7.weight"].shape[0])
    element_embed_dim = int(ldos_sd["element_embed.weight"].shape[1]) if "element_embed.weight" in ldos_sd else 0

    edge_in_dim = int(sd["model._encoder._edge_fn.mlp.NN-0.weight"].shape[1])
    l_max = 3
    num_rbf = edge_in_dim // ((l_max + 1) ** 2)
    num_stacks = sum(1 for k in sd if k.startswith("model.gnn_stacks.") and k.endswith("._receive_attn.bias"))

    has_direct_forces = "heads.forces.mlp.NN-0.weight" in sd
    has_direct_stress = "heads.stress.mlp.NN-0.weight" in sd
    has_spin_polarized = bool(ldos_cfg.spin_polarized and "spin_out.weight" in ldos_sd)
    has_magmom_head = bool(magmom_head_sd is not None and "odd_out.weight" in magmom_head_sd)
    flags = (
        (FLAG_HAS_DIRECT_FORCES if has_direct_forces else 0)
        | (FLAG_HAS_DIRECT_STRESS if has_direct_stress else 0)
        | (FLAG_FERMI_REFERENCED if fermi_referenced else 0)
        | (FLAG_SPIN_POLARIZED if has_spin_polarized else 0)
        | (FLAG_MAGMOM_HEAD if has_magmom_head else 0)
    )

    buf = bytearray()
    buf.extend(
        CORRORB3_V2_HEADER.pack(
            CORRORB3_MAGIC,
            CORRORB3_VERSION,
            latent_dim,
            mlp_hidden_dim,
            head_hidden_dim,
            ldos_hidden_dim,
            num_stacks,
            num_rbf,
            l_max,
            ldos_bins,
            max_neighbors,
            float(r_max),
            float(ldos_cfg.e_min),
            float(ldos_cfg.e_max),
            float(ldos_cfg.sigma),
            element_embed_dim,
            flags,
        )
    )

    # 1. Atom embeddings [119, latent_dim]
    _append_f32(buf, sd["model.atom_emb.embeddings.weight"], (119, latent_dim))

    # 2. Encoder node_fn & edge_fn
    _append_mlp_3layer_rmsnorm(buf, sd, "model._encoder._node_fn", latent_dim, mlp_hidden_dim, latent_dim)
    _append_mlp_3layer_rmsnorm(buf, sd, "model._encoder._edge_fn", edge_in_dim, mlp_hidden_dim, latent_dim)

    # 3. Message-passing stacks
    for idx in range(num_stacks):
        p = f"model.gnn_stacks.{idx}"
        _append_mlp_3layer_rmsnorm(buf, sd, f"{p}._edge_mlp", latent_dim * 3, mlp_hidden_dim, latent_dim)
        _append_mlp_3layer_rmsnorm(buf, sd, f"{p}._node_mlp", latent_dim * 3, mlp_hidden_dim, latent_dim)
        _append_f32(buf, sd[f"{p}._receive_attn.weight"], (1, latent_dim))
        _append_f32(buf, sd[f"{p}._receive_attn.bias"], (1,))
        _append_f32(buf, sd[f"{p}._send_attn.weight"], (1, latent_dim))
        _append_f32(buf, sd[f"{p}._send_attn.bias"], (1,))

    # 4. Physical readout heads (Energy + direct Forces/Stress or zero-padded slots)
    e_mean = float(sd["heads.energy.normalizer.bn.running_mean"].reshape(-1)[0].item())
    e_std = float(torch.sqrt(sd["heads.energy.normalizer.bn.running_var"].reshape(-1)[0]).item())
    _append_f32(buf, np.array([e_mean, e_std], dtype=np.float32), (2,))
    _append_f32(buf, sd["heads.energy.mlp.NN-0.weight"], (head_hidden_dim, latent_dim))
    _append_f32(buf, sd["heads.energy.mlp.NN-0.bias"], (head_hidden_dim,))
    _append_f32(buf, sd["heads.energy.mlp.NN-1.weight"], (1, head_hidden_dim))
    _append_f32(buf, sd["heads.energy.mlp.NN-1.bias"], (1,))
    _append_f32(buf, sd["heads.energy.reference.linear.weight"].reshape(118), (118,))

    if has_direct_forces:
        f_mean = float(sd["heads.forces.normalizer.bn.running_mean"].reshape(-1)[0].item())
        f_std = float(torch.sqrt(sd["heads.forces.normalizer.bn.running_var"].reshape(-1)[0]).item())
        _append_f32(buf, np.array([f_mean, f_std], dtype=np.float32), (2,))
        _append_f32(buf, sd["heads.forces.mlp.NN-0.weight"], (head_hidden_dim, latent_dim))
        _append_f32(buf, sd["heads.forces.mlp.NN-0.bias"], (head_hidden_dim,))
        _append_f32(buf, sd["heads.forces.mlp.NN-1.weight"], (3, head_hidden_dim))
        _append_f32(buf, sd["heads.forces.mlp.NN-1.bias"], (3,))
    else:
        _append_f32(buf, np.array([0.0, 1.0], dtype=np.float32), (2,))
        _append_f32(buf, np.zeros((head_hidden_dim, latent_dim), dtype=np.float32), (head_hidden_dim, latent_dim))
        _append_f32(buf, np.zeros((head_hidden_dim,), dtype=np.float32), (head_hidden_dim,))
        _append_f32(buf, np.zeros((3, head_hidden_dim), dtype=np.float32), (3, head_hidden_dim))
        _append_f32(buf, np.zeros((3,), dtype=np.float32), (3,))

    if has_direct_stress:
        s_dm = float(sd["heads.stress.diag_normalizer.bn.running_mean"].reshape(-1)[0].item())
        s_ds = float(torch.sqrt(sd["heads.stress.diag_normalizer.bn.running_var"].reshape(-1)[0]).item())
        s_om = float(sd["heads.stress.offdiag_normalizer.bn.running_mean"].reshape(-1)[0].item())
        s_os = float(torch.sqrt(sd["heads.stress.offdiag_normalizer.bn.running_var"].reshape(-1)[0]).item())
        _append_f32(buf, np.array([s_dm, s_ds, s_om, s_os], dtype=np.float32), (4,))
        _append_f32(buf, sd["heads.stress.mlp.NN-0.weight"], (head_hidden_dim, latent_dim))
        _append_f32(buf, sd["heads.stress.mlp.NN-0.bias"], (head_hidden_dim,))
        _append_f32(buf, sd["heads.stress.mlp.NN-1.weight"], (6, head_hidden_dim))
        _append_f32(buf, sd["heads.stress.mlp.NN-1.bias"], (6,))
    else:
        _append_f32(buf, np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32), (4,))
        _append_f32(buf, np.zeros((head_hidden_dim, latent_dim), dtype=np.float32), (head_hidden_dim, latent_dim))
        _append_f32(buf, np.zeros((head_hidden_dim,), dtype=np.float32), (head_hidden_dim,))
        _append_f32(buf, np.zeros((6, head_hidden_dim), dtype=np.float32), (6, head_hidden_dim))
        _append_f32(buf, np.zeros((6,), dtype=np.float32), (6,))

    # 5. LDOS head (optional element_embed [119, element_embed_dim] before mlp.0)
    _append_f32(buf, ldos_sd["node_norm.weight"], (latent_dim,))
    _append_f32(buf, ldos_sd["node_norm.bias"], (latent_dim,))
    if element_embed_dim > 0:
        _append_f32(buf, ldos_sd["element_embed.weight"], (119, element_embed_dim))
    _append_f32(buf, ldos_sd["mlp.0.weight"], (ldos_hidden_dim, latent_dim + element_embed_dim))
    _append_f32(buf, ldos_sd["mlp.0.bias"], (ldos_hidden_dim,))
    for blk_idx in (3, 4, 5):
        _append_f32(buf, ldos_sd[f"mlp.{blk_idx}.block.0.weight"], (ldos_hidden_dim,))
        _append_f32(buf, ldos_sd[f"mlp.{blk_idx}.block.0.bias"], (ldos_hidden_dim,))
        _append_f32(buf, ldos_sd[f"mlp.{blk_idx}.block.1.weight"], (ldos_hidden_dim, ldos_hidden_dim))
        _append_f32(buf, ldos_sd[f"mlp.{blk_idx}.block.1.bias"], (ldos_hidden_dim,))
    _append_f32(buf, ldos_sd["mlp.6.weight"], (ldos_hidden_dim,))
    _append_f32(buf, ldos_sd["mlp.6.bias"], (ldos_hidden_dim,))
    _append_f32(buf, ldos_sd["mlp.7.weight"], (ldos_bins, ldos_hidden_dim))
    _append_f32(buf, ldos_sd["mlp.7.bias"], (ldos_bins,))

    # 6. Optional Spin-Polarized extension (appended iff FLAG_SPIN_POLARIZED is set)
    if has_spin_polarized:
        spin_hidden_dim = int(ldos_sd["spin_in.weight"].shape[0])
        spin_adapter_dim = (
            int(spin_adapter_sd["even_in.weight"].shape[0]) if spin_adapter_sd is not None else 0
        )
        buf.extend(struct.pack("<2I", spin_adapter_dim, spin_hidden_dim))
        if spin_adapter_sd is not None and spin_adapter_dim > 0:
            _append_f32(buf, spin_adapter_sd["even_in.weight"], (spin_adapter_dim, 5))
            _append_f32(buf, spin_adapter_sd["even_out.weight"], (latent_dim, spin_adapter_dim))
            _append_f32(buf, spin_adapter_sd["even_node_gate.weight"], (latent_dim, latent_dim))
            _append_f32(buf, spin_adapter_sd["even_node_gate.bias"], (latent_dim,))
            _append_f32(buf, spin_adapter_sd["even_energy_head.weight"], (1, spin_adapter_dim))
            _append_f32(buf, spin_adapter_sd["odd_in.weight"], (spin_adapter_dim, 4))
            _append_f32(buf, spin_adapter_sd["odd_hidden.weight"], (spin_adapter_dim, spin_adapter_dim))
            _append_f32(buf, spin_adapter_sd["odd_out.weight"], (latent_dim, spin_adapter_dim))
            _append_f32(buf, spin_adapter_sd["odd_context_gate.weight"], (latent_dim, latent_dim))
            _append_f32(buf, spin_adapter_sd["odd_context_gate.bias"], (latent_dim,))
        _append_f32(buf, ldos_sd["spin_context_gate.0.weight"], (spin_hidden_dim, latent_dim + element_embed_dim))
        _append_f32(buf, ldos_sd["spin_context_gate.0.bias"], (spin_hidden_dim,))
        _append_f32(buf, ldos_sd["spin_in.weight"], (spin_hidden_dim, latent_dim))
        _append_f32(buf, ldos_sd["spin_res1.linear.weight"], (spin_hidden_dim, spin_hidden_dim))
        _append_f32(buf, ldos_sd["spin_res2.linear.weight"], (spin_hidden_dim, spin_hidden_dim))
        _append_f32(buf, ldos_sd["spin_out.weight"], (ldos_bins, spin_hidden_dim))

    # 7. Optional Site Magnetic Moment head extension (appended iff FLAG_MAGMOM_HEAD is set)
    if has_magmom_head and magmom_head_sd is not None:
        mag_hidden_dim = int(magmom_head_sd["odd_proj.weight"].shape[0])
        mag_elem_dim = (
            int(magmom_head_sd["element_embed.weight"].shape[1]) if "element_embed.weight" in magmom_head_sd else 0
        )
        buf.extend(struct.pack("<2I", mag_hidden_dim, mag_elem_dim))
        if mag_elem_dim > 0:
            _append_f32(buf, magmom_head_sd["element_embed.weight"], (119, mag_elem_dim))
        _append_f32(buf, magmom_head_sd["context_gate.0.weight"], (latent_dim + mag_elem_dim,))
        _append_f32(buf, magmom_head_sd["context_gate.0.bias"], (latent_dim + mag_elem_dim,))
        _append_f32(buf, magmom_head_sd["context_gate.1.weight"], (mag_hidden_dim, latent_dim + mag_elem_dim))
        _append_f32(buf, magmom_head_sd["context_gate.1.bias"], (mag_hidden_dim,))
        _append_f32(buf, magmom_head_sd["odd_proj.weight"], (mag_hidden_dim, latent_dim))
        _append_f32(buf, magmom_head_sd["odd_out.weight"], (1, mag_hidden_dim))

    return bytes(buf)


def export_mlip(
    ckpt_path: str,
    material_name: str | None = None,
    output_dir: str = "exported_models",
    export_format: str = "all",
    device: str = "cpu",
    precision: str = "float32-high",
    sample_structure_path: str | None = None,
) -> dict[str, str]:
    """Export standalone LAMMPS, Full-Head, TorchScript, and CORRORB3 v2 artifacts."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, ldos_head, adapter, checkpoint = load_model_from_checkpoint(
        ckpt_path, device=device, precision=precision
    )
    config = checkpoint.get("config", {})
    mat = material_name or config.get("material", {}).get("name", "orbdos")
    base_model_name = checkpoint.get(
        "base_model", config.get("model", {}).get("base_model", "orb_v3_direct_inf_omat")
    )
    latent_dim, ldos_cfg = _extract_ldos_kwargs(config)
    max_neighbors = int(getattr(adapter, "max_num_neighbors", 20))
    radius = float(getattr(adapter, "radius", 6.0))

    spin_adapter: SpinConditioningAdapter | None = None
    magmom_head: MagmomHead | None = None
    if ldos_cfg.spin_polarized or checkpoint.get("spin_adapter_state") is not None:
        spin_adapter, magmom_head = build_spin_modules(latent_dim=latent_dim, device=device, ldos_cfg=ldos_cfg)
        if spin_adapter is not None and checkpoint.get("spin_adapter_state") is not None:
            spin_adapter.load_state_dict(checkpoint["spin_adapter_state"])
            spin_adapter.eval()
            for p in spin_adapter.parameters():
                p.requires_grad = False
        if magmom_head is not None and checkpoint.get("magmom_head_state") is not None:
            magmom_head.load_state_dict(checkpoint["magmom_head_state"])
            magmom_head.eval()
            for p in magmom_head.parameters():
                p.requires_grad = False

    is_spin_polarized = bool(ldos_cfg.spin_polarized and ldos_head is not None and ldos_head.spin_polarized)
    has_magmom_head = bool(magmom_head is not None)

    exported: dict[str, str] = {}
    if export_format in ("lammps", "all"):
        lammps_path = out_dir / f"{mat}_lammps_mlip.pt"
        torch.save(
            {
                "material": mat,
                "base_model": base_model_name,
                "state_dict": model.state_dict(),
                "config": config,
                "epoch": checkpoint.get("epoch", -1),
            },
            lammps_path,
        )
        exported["lammps_weights"] = str(lammps_path)
        logger.info("Exported LAMMPS MLIP weights: %s", lammps_path)

    if export_format in ("full-cpp", "all"):
        full_path = out_dir / f"{mat}_full_heads.pt"
        torch.save(
            {
                "material": mat,
                "base_model": base_model_name,
                "state_dict": model.state_dict(),
                "ldos_head_state": ldos_head.state_dict() if ldos_head is not None else None,
                "spin_adapter_state": spin_adapter.state_dict() if spin_adapter is not None else None,
                "magmom_head_state": magmom_head.state_dict() if magmom_head is not None else None,
                "config": config,
                "epoch": checkpoint.get("epoch", -1),
            },
            full_path,
        )
        exported["full_cpp_model"] = str(full_path)
        logger.info("Exported Full-Head model: %s", full_path)

    if export_format in ("torchscript", "all"):
        ts_path = out_dir / f"{mat}_correlation.ts.pt"
        dummy = ase.Atoms("Bi2", positions=[[0.0, 0.0, 0.0], [3.1, 0.0, 0.0]], cell=[15.0, 15.0, 15.0], pbc=True)
        g_dummy = adapter.from_ase_atoms(dummy).to(device)
        if is_spin_polarized:
            wrapper: TracedOrbDOSModule = TracedSpinOrbDOSModule(
                model,
                ldos_head,
                radius=radius,
                max_num_neighbors=max_neighbors,
                spin_adapter=spin_adapter,
                magmom_head=magmom_head,
            ).eval()
            dummy_magmoms = torch.zeros((g_dummy.positions.size(0),), dtype=torch.float32, device=device)
            ts_inputs: tuple[torch.Tensor, ...] = (
                g_dummy.positions,
                g_dummy.atomic_numbers,
                g_dummy.senders,
                g_dummy.receivers,
                g_dummy.edge_features["unit_shifts"],
                g_dummy.cell.squeeze(0),
                g_dummy.n_node,
                g_dummy.n_edge,
                dummy_magmoms,
            )
        else:
            wrapper = TracedOrbDOSModule(model, ldos_head, radius=radius, max_num_neighbors=max_neighbors).eval()
            ts_inputs = (
                g_dummy.positions,
                g_dummy.atomic_numbers,
                g_dummy.senders,
                g_dummy.receivers,
                g_dummy.edge_features["unit_shifts"],
                g_dummy.cell.squeeze(0),
                g_dummy.n_node,
                g_dummy.n_edge,
            )
        traced = torch.jit.trace(wrapper, ts_inputs, check_trace=False)
        traced.save(str(ts_path))
        exported["torchscript_model"] = str(ts_path)
        logger.info("Exported LibTorch TorchScript module: %s", ts_path)

    if export_format in ("corrorb3", "all") and ldos_head is not None:
        bin_path = out_dir / f"{mat}_ldos.bin"
        payload = pack_corrorb3_v2(
            sd=model.state_dict(),
            ldos_sd=ldos_head.state_dict(),
            ldos_cfg=ldos_cfg,
            max_neighbors=max_neighbors,
            r_max=radius,
            fermi_referenced=True,
            spin_adapter_sd=spin_adapter.state_dict() if spin_adapter is not None else None,
            magmom_head_sd=magmom_head.state_dict() if magmom_head is not None else None,
        )
        bin_path.write_bytes(payload)
        exported["corrorb3_v2_bin"] = str(bin_path)
        logger.info("Exported CORRORB3 v2 binary: %s (%d bytes)", bin_path, len(payload))

    # Write machine-readable metadata manifest for Correlation / downstream loaders
    ref_energies: dict[str, float] = {}
    if "energy" in getattr(model, "heads", {}) and hasattr(model.heads["energy"], "reference"):
        ref_w = model.heads["energy"].reference.linear.weight.detach().cpu()
        for z in torch.nonzero(ref_w.abs() > 1e-8, as_tuple=False).flatten().tolist():
            if z < len(ase.data.chemical_symbols):
                ref_energies[ase.data.chemical_symbols[z]] = float(ref_w[z].item())

    ts_inputs_sig = [
        "positions[N,3]:f32",
        "atomic_numbers[N]:i64",
        "senders[E]:i64",
        "receivers[E]:i64",
        "unit_shifts[E,3]:f32",
        "cell[3,3]:f32",
        "n_node[1]:i64",
        "n_edge[1]:i64",
    ]
    if is_spin_polarized:
        ts_inputs_sig.append("magmoms[N]:f32")
        ts_outputs_sig = [
            "energy[1]:f32",
            f"node_features[N,{latent_dim}]:f32",
            f"ldos[N,2,{ldos_cfg.num_bins}]:f32",
            "magmoms[N]:f32",
        ]
    else:
        ts_outputs_sig = [
            "energy[1]:f32",
            f"node_features[N,{latent_dim}]:f32",
            f"ldos[N,{ldos_cfg.num_bins}]:f32",
        ]

    meta_path = out_dir / f"{mat}_metadata.json"
    meta = {
        "material": mat,
        "base_model": base_model_name,
        "is_conservative": "conservative" in base_model_name,
        "epoch": checkpoint.get("epoch", -1),
        "elements": config.get("material", {}).get("elements", sorted(ref_energies.keys())),
        "cutoff_angstrom": radius,
        "max_num_neighbors": max_neighbors,
        "reference_energies_ev": ref_energies,
        "spin_polarized": is_spin_polarized,
        "spin_channels": 2 if is_spin_polarized else 1,
        "spin_basis": ldos_cfg.spin_basis,
        "magmom_head": has_magmom_head,
        "magmom_input": "optional",
        "ldos": {
            "enabled": ldos_head is not None,
            "fermi_referenced": True,
            "e_min_ev": ldos_cfg.e_min,
            "e_max_ev": ldos_cfg.e_max,
            "num_bins": ldos_cfg.num_bins,
            "sigma_ev": ldos_cfg.sigma,
            "element_embed_dim": ldos_cfg.element_embed_dim,
            "spin_polarized": is_spin_polarized,
            "spin_channels": 2 if is_spin_polarized else 1,
            "spin_basis": ldos_cfg.spin_basis,
        },
        "corrorb3_v2": {
            "magic": "CORRORB3",
            "version": CORRORB3_VERSION,
            "header_bytes": CORRORB3_V2_HEADER.size,
            "header_struct": "<8s10I4f2I",
            "flags": {
                "has_direct_forces": "heads.forces.mlp.NN-0.weight" in model.state_dict(),
                "has_direct_stress": "heads.stress.mlp.NN-0.weight" in model.state_dict(),
                "fermi_referenced": True,
                "spin_polarized": is_spin_polarized,
                "magmom_head": has_magmom_head,
            },
        },
        "torchscript_signature": {
            "inputs": ts_inputs_sig,
            "outputs": ts_outputs_sig,
            "conservative_forces": "F = -d(energy)/d(positions) via LibTorch autograd",
        },
        "artifacts": exported,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    exported["metadata_json"] = str(meta_path)
    logger.info("Exported metadata manifest: %s", meta_path)

    if sample_structure_path and os.path.isfile(sample_structure_path):
        atoms = read(sample_structure_path, index=0)
        weights = exported.get("full_cpp_model", exported.get("lammps_weights", ""))
        calc = ASEOrbDOSCalculator(weights_path=weights, device=device, precision=precision)
        res = calc.calculate(atoms)
        logger.info(
            "Verification on %s (%d atoms): E=%.4f eV, |F|_mean=%.4f eV/Å%s",
            sample_structure_path,
            len(atoms),
            res["energy"],
            float(np.abs(res["forces"]).mean()),
            f", LDOS={res['ldos'].shape}" if "ldos" in res else "",
        )

    return exported


def main() -> None:
    """CLI entrypoint for ``orbdos-export``."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
    parser = argparse.ArgumentParser(description="Export OrbDOS checkpoint to LAMMPS, TorchScript & CORRORB3 artifacts.")
    parser.add_argument("--ckpt", required=True, help="Path to training checkpoint (.ckpt)")
    parser.add_argument("--material", default=None, help="Material prefix for exported files")
    parser.add_argument("--out-dir", default="exported_models", help="Output directory")
    parser.add_argument("--format", choices=["lammps", "full-cpp", "torchscript", "corrorb3", "all"], default="all")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", default="float32-high")
    parser.add_argument("--sample", default=None, help="Optional structure file to verify exported weights")
    args = parser.parse_args()

    export_mlip(
        ckpt_path=args.ckpt,
        material_name=args.material,
        output_dir=args.out_dir,
        export_format=args.format,
        device=args.device,
        precision=args.precision,
        sample_structure_path=args.sample,
    )


if __name__ == "__main__":
    main()
