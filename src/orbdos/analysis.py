"""Material-agnostic structural & phase analysis (RDF, coordination, density) for OrbDOS."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import ase
import ase.io
import numpy as np
from ase.geometry.rdf import get_rdf
from ase.neighborlist import neighbor_list

logger = logging.getLogger(__name__)


def compute_structure_metrics(
    atoms: ase.Atoms,
    r_max: float = 6.0,
    n_bins: int = 120,
    coord_cutoff: float = 3.5,
) -> dict[str, Any]:
    """Compute density, mean coordination number, and RDF for a single structure."""
    volume = float(atoms.get_volume()) if atoms.pbc.any() else float("nan")
    number_density = len(atoms) / volume if volume > 0 else float("nan")

    rdf_vals, rdf_radii = get_rdf(atoms, rmax=r_max, nbins=n_bins) if atoms.pbc.any() else (np.array([]), np.array([]))
    i_idx = neighbor_list("i", atoms, cutoff=coord_cutoff)
    counts = np.bincount(i_idx, minlength=len(atoms)) if len(atoms) > 0 else np.array([])
    mean_coord = float(counts.mean()) if counts.size > 0 else 0.0
    std_coord = float(counts.std()) if counts.size > 0 else 0.0

    return {
        "num_atoms": len(atoms),
        "volume_A3": volume,
        "number_density_A3": number_density,
        "mean_coordination": mean_coord,
        "std_coordination": std_coord,
        "rdf_r": rdf_radii.tolist(),
        "rdf_g": rdf_vals.tolist(),
    }


def analyze_trajectory(
    traj_path: str | Path,
    out_dir: str | Path = "analysis_out",
    r_max: float = 6.0,
    n_bins: int = 120,
    coord_cutoff: float = 3.5,
    stride: int = 1,
) -> dict[str, Any]:
    """Analyze a trajectory and save averaged RDF and coordination summary to JSON."""
    frames = ase.io.read(str(traj_path), index=f"::{max(1, stride)}")
    if isinstance(frames, ase.Atoms):
        frames = [frames]

    densities: list[float] = []
    coords: list[float] = []
    rdf_stack: list[np.ndarray] = []
    rdf_r: list[float] = []

    for atoms in frames:
        m = compute_structure_metrics(atoms, r_max=r_max, n_bins=n_bins, coord_cutoff=coord_cutoff)
        densities.append(m["number_density_A3"])
        coords.append(m["mean_coordination"])
        if m["rdf_g"]:
            rdf_stack.append(np.asarray(m["rdf_g"], dtype=np.float64))
            rdf_r = m["rdf_r"]

    summary: dict[str, Any] = {
        "num_frames": len(frames),
        "mean_number_density_A3": float(np.nanmean(densities)) if densities else float("nan"),
        "mean_coordination": float(np.mean(coords)) if coords else 0.0,
        "rdf_r": rdf_r,
        "rdf_g_mean": np.mean(rdf_stack, axis=0).tolist() if rdf_stack else [],
    }

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "structural_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Saved structural analysis to %s", summary_path)
    return summary


def main() -> None:
    """CLI entrypoint for ``orbdos-analyze``."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Compute RDF, coordination, and density from MD trajectory.")
    parser.add_argument("--traj", required=True, help="Input trajectory (.traj, .xyz, .extxyz)")
    parser.add_argument("--out-dir", default="analysis_out")
    parser.add_argument("--r-max", type=float, default=6.0)
    parser.add_argument("--n-bins", type=int, default=120)
    parser.add_argument("--coord-cutoff", type=float, default=3.5)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()

    analyze_trajectory(
        traj_path=args.traj,
        out_dir=args.out_dir,
        r_max=args.r_max,
        n_bins=args.n_bins,
        coord_cutoff=args.coord_cutoff,
        stride=args.stride,
    )


if __name__ == "__main__":
    main()
