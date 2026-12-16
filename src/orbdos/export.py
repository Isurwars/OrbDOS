"""Model export, ASE calculator, and LAMMPS/C++ LibTorch packaging for OrbDOS."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any, ClassVar

import ase
import ase.data
import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes
from ase.io import read
from orb_models.forcefield import pretrained
from torch import nn

from orbdos.config import LDOSConfig
from orbdos.models import LDOSHead, build_heads

logger = logging.getLogger(__name__)


class OrbDOSFullModel(nn.Module):
    """Unified PyTorch module bundling ORB backbone, physical heads, and optional LDOSHead."""

    def __init__(self, model: nn.Module, ldos_head: LDOSHead | None = None) -> None:
        super().__init__()
        self.model = model
        self.ldos_head = ldos_head

    def forward(self, batch: Any) -> dict[str, torch.Tensor]:
        """Compute absolute energy, forces, optional stress, optional LDOS, and node features."""
        out = self.model(batch)
        raw_energy = out["energy"]
        if "energy" in getattr(self.model, "heads", {}):
            abs_energy = self.model.heads["energy"].absolute_energy(raw_energy, batch, fp64=False)
        else:
            abs_energy = raw_energy

        forces = out.get("forces", out.get("grad_forces"))
        stress = out.get("stress", out.get("grad_stress"))
        node_features = out["node_features"]

        results: dict[str, torch.Tensor] = {
            "energy": abs_energy,
            "forces": forces,
            "node_features": node_features,
        }
        if stress is not None:
            results["stress"] = stress
        if self.ldos_head is not None:
            atomic_nums = getattr(batch, "atomic_numbers", None)
            results["ldos"] = self.ldos_head(node_features, atomic_numbers=atomic_nums)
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

        model_factory = getattr(pretrained, base_model_name.replace("-", "_"))
        self.model, self.atoms_adapter = model_factory(device=device, precision=precision, compile=False)
        self.model.load_state_dict(checkpoint["state_dict"], strict=False)
        self.model.eval()

        self.ldos_head: LDOSHead | None = None
        if checkpoint.get("ldos_head_state") is not None:
            latent_dim, ldos_cfg = _extract_ldos_kwargs(config)
            self.ldos_head = build_heads(latent_dim=latent_dim, device=device, ldos_cfg=ldos_cfg)
            assert self.ldos_head is not None
            self.ldos_head.load_state_dict(checkpoint["ldos_head_state"])
            self.ldos_head.eval()

        self.full_model = OrbDOSFullModel(self.model, self.ldos_head)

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
        with torch.no_grad():
            out = self.full_model(batch)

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


def export_mlip(
    ckpt_path: str,
    material_name: str | None = None,
    output_dir: str = "exported_models",
    export_format: str = "all",
    device: str = "cpu",
    precision: str = "float32-high",
    sample_structure_path: str | None = None,
) -> dict[str, str]:
    """Export standalone LAMMPS and Full-Head C++ LibTorch artifacts for any material."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, ldos_head, _adapter, checkpoint = load_model_from_checkpoint(
        ckpt_path, device=device, precision=precision
    )
    config = checkpoint.get("config", {})
    mat = material_name or config.get("material", {}).get("name", "orbdos")
    base_model_name = checkpoint.get(
        "base_model", config.get("model", {}).get("base_model", "orb_v3_direct_inf_omat")
    )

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
                "config": config,
                "epoch": checkpoint.get("epoch", -1),
            },
            full_path,
        )
        exported["full_cpp_model"] = str(full_path)
        logger.info("Exported Full-Head model: %s", full_path)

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
    parser = argparse.ArgumentParser(description="Export OrbDOS checkpoint to LAMMPS & Full-Head artifacts.")
    parser.add_argument("--ckpt", required=True, help="Path to training checkpoint (.ckpt)")
    parser.add_argument("--material", default=None, help="Material prefix for exported files")
    parser.add_argument("--out-dir", default="exported_models", help="Output directory")
    parser.add_argument("--format", choices=["lammps", "full-cpp", "all"], default="all")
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
