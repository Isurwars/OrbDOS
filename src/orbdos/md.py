"""Material-agnostic ASE molecular dynamics runner for OrbDOS (``orbdos-md``)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import ase.io
from ase import units
from ase.io.trajectory import Trajectory
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation
from ase.optimize import BFGS

from orbdos.export import ASEOrbDOSCalculator

logger = logging.getLogger(__name__)


def run_md(
    weights_path: str,
    structure_path: str,
    out_dir: str = "simulation_output",
    temperature_k: float = 300.0,
    timestep_fs: float = 1.0,
    friction: float = 0.01,
    steps: int = 1000,
    log_interval: int = 10,
    relax_fmax: float | None = 0.05,
    device: str = "cuda",
) -> Path:
    """Run optional BFGS relaxation followed by NVT Langevin MD with ``ASEOrbDOSCalculator``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    atoms = ase.io.read(structure_path, index=0)
    calc = ASEOrbDOSCalculator(weights_path=weights_path, device=device)
    atoms.calc = calc

    if relax_fmax is not None and relax_fmax > 0.0:
        logger.info("Running BFGS relaxation (fmax=%.4f eV/Å)...", relax_fmax)
        opt = BFGS(atoms, logfile=str(out / "relax.log"))
        opt.run(fmax=relax_fmax, steps=200)

    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature_k)
    Stationary(atoms)
    ZeroRotation(atoms)

    traj_path = out / "md.traj"
    traj = Trajectory(str(traj_path), "w", atoms)
    dyn = Langevin(atoms, timestep=timestep_fs * units.fs, temperature_K=temperature_k, friction=friction)
    dyn.attach(traj.write, interval=log_interval)

    def _log_step() -> None:
        epot = atoms.get_potential_energy() / len(atoms)
        ekin = atoms.get_kinetic_energy() / len(atoms)
        temp = atoms.get_temperature()
        logger.info("Step %6d | T=%7.2f K | Epot=%9.4f eV/at | Ekin=%7.4f eV/at", dyn.nsteps, temp, epot, ekin)

    dyn.attach(_log_step, interval=log_interval)
    dyn.run(steps)
    traj.close()
    logger.info("MD trajectory saved to %s", traj_path)
    return traj_path


def main() -> None:
    """CLI entrypoint for ``orbdos-md``."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Run ASE NVT MD using an exported OrbDOS model.")
    parser.add_argument("--weights", required=True, help="Exported OrbDOS weights (.pt)")
    parser.add_argument("--structure", required=True, help="Initial structure (.xyz, .cif, POSCAR, etc.)")
    parser.add_argument("--out-dir", default="simulation_output")
    parser.add_argument("--temperature", type=float, default=300.0, help="Target temperature in Kelvin")
    parser.add_argument("--timestep", type=float, default=1.0, help="Timestep in fs")
    parser.add_argument("--friction", type=float, default=0.01, help="Langevin friction in 1/fs")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--relax-fmax", type=float, default=0.05, help="Set <=0 to skip pre-relaxation")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    run_md(
        weights_path=args.weights,
        structure_path=args.structure,
        out_dir=args.out_dir,
        temperature_k=args.temperature,
        timestep_fs=args.timestep,
        friction=args.friction,
        steps=args.steps,
        log_interval=args.log_interval,
        relax_fmax=args.relax_fmax if args.relax_fmax > 0 else None,
        device=args.device,
    )


if __name__ == "__main__":
    main()
