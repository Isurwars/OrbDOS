#!/usr/bin/env python3
"""Translate Materials Studio .arc/.car trajectories into CASTEP 2025 SOC + PDOS jobs.

Generates:
  - Per-frame CASTEP ``.cell`` files with PBC lattice, Cartesian positions, Γ-point grids,
    and relativistic norm-conserving pseudopotential (NCP) definitions required for SOC.
  - A ``template.param`` configured for Spin-Orbit Coupling (``spin_treatment : vector``,
    ``spin_orbit_coupling : true``), Energy + Forces + Stress, and Spectral PDOS/bands.
  - Two-tier seed lists (``standard_seeds.txt`` for <=256 atoms, ``large_seeds.txt`` for >256 atoms)
    and ``manifest.csv`` tracking every extracted frame.
  - Resumable Beowulf SLURM job-array scripts (``submit_standard_array.sh``,
    ``submit_large_array.sh``) plus a 1-frame ``submit_smoke_test.sh`` preserving the
    Materials Studio 25.1 Intel MPI/SLURM workaround.
"""

from __future__ import annotations

import argparse
import csv
import re
import stat
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

# Default 5-valence (6s2 6p3) relativistic norm-conserving OTFG string for Bismuth.
# Covers the [-15, +10] eV valence/conduction LDOS window while running ~3-5x faster
# than the 15-valence (5d10 6s2 6p3) default NCP on 216-512 atom SOC cells.
DEFAULT_BI_5VAL_NCP = "Bi 3|2.4|2.4|2.0|10|11|12|60N:61N:52L"
DEFAULT_BI_BUILTIN_NCP = "Bi NCP"


@dataclass(frozen=True)
class BiosymFrame:
    """Single periodic atomic configuration parsed from a BIOSYM .arc or .car file."""

    source_file: str
    frame_index: int
    lattice_abc: tuple[float, float, float, float, float, float]
    species: tuple[str, ...]
    positions: tuple[tuple[float, float, float], ...]

    @property
    def num_atoms(self) -> int:
        """Return total number of atoms in this frame."""
        return len(self.species)


def _extract_element(tokens: list[str]) -> str:
    """Extract clean chemical symbol from a BIOSYM atom line."""
    # Standard BIOSYM .arc/.car line:
    # Bi1   x   y   z   XXXX 1   xx   Bi   0.000
    if len(tokens) >= 8 and re.fullmatch(r"[A-Za-z]{1,2}", tokens[7]):
        return tokens[7].capitalize()
    match = re.match(r"([A-Za-z]{1,2})", tokens[0])
    if not match:
        raise ValueError(f"Cannot parse element symbol from BIOSYM line: {' '.join(tokens)}")
    return match.group(1).capitalize()


def iter_biosym_frames(path: Path) -> Iterator[BiosymFrame]:
    """Stream periodic frames from a BIOSYM ``.arc`` (multi-frame) or ``.car`` (single-frame) file.

    Args:
        path: Path to a ``.arc`` or ``.car`` file.

    Yields:
        BiosymFrame instances in file order.

    Raises:
        ValueError: If a frame is missing a ``PBC`` lattice header or has malformed coordinates.
    """
    source_name = path.name
    frame_idx = 0
    in_frame = False
    lattice_abc: tuple[float, float, float, float, float, float] | None = None
    species: list[str] = []
    positions: list[tuple[float, float, float]] = []

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("!"):
                continue
            if line.startswith("PBC="):
                continue

            if line.startswith("PBC "):
                parts = line.split()
                if len(parts) < 7:
                    raise ValueError(f"Malformed PBC line in {path}: {line}")
                lattice_abc = (
                    float(parts[1]),
                    float(parts[2]),
                    float(parts[3]),
                    float(parts[4]),
                    float(parts[5]),
                    float(parts[6]),
                )
                in_frame = True
                species = []
                positions = []
                continue

            if line.lower().startswith("end"):
                if in_frame and species:
                    assert lattice_abc is not None
                    yield BiosymFrame(
                        source_file=source_name,
                        frame_index=frame_idx,
                        lattice_abc=lattice_abc,
                        species=tuple(species),
                        positions=tuple(positions),
                    )
                    frame_idx += 1
                    in_frame = False
                    species = []
                    positions = []
                continue

            if in_frame:
                tokens = line.split()
                if len(tokens) < 4:
                    continue
                elem = _extract_element(tokens)
                x, y, z = float(tokens[1]), float(tokens[2]), float(tokens[3])
                species.append(elem)
                positions.append((x, y, z))

    if in_frame and species and lattice_abc is not None:
        yield BiosymFrame(
            source_file=source_name,
            frame_index=frame_idx,
            lattice_abc=lattice_abc,
            species=tuple(species),
            positions=tuple(positions),
        )


def _sanitize_stem(filename: str) -> str:
    """Convert a source filename into a CASTEP-safe seed prefix."""
    stem = Path(filename).stem
    return re.sub(r"[^A-Za-z0-9_]+", "_", stem).strip("_")


def format_castep_cell(
    frame: BiosymFrame,
    pot_lines: list[str],
    kgrid: tuple[int, int, int] = (1, 1, 1),
    spectral_kgrid: tuple[int, int, int] = (1, 1, 1),
) -> str:
    """Format a BiosymFrame as a CASTEP ``.cell`` file for SOC + PDOS."""
    a, b, c, alpha, beta, gamma = frame.lattice_abc
    lines: list[str] = [
        f"# Source: {frame.source_file} | frame={frame.frame_index} | atoms={frame.num_atoms}",
        "%BLOCK LATTICE_ABC",
        "ang",
        f"  {a:14.8f}  {b:14.8f}  {c:14.8f}",
        f"  {alpha:14.8f}  {beta:14.8f}  {gamma:14.8f}",
        "%ENDBLOCK LATTICE_ABC",
        "",
        "%BLOCK POSITIONS_ABS",
        "ang",
    ]
    for elem, (x, y, z) in zip(frame.species, frame.positions, strict=True):
        lines.append(f"  {elem:<3s}  {x:16.10f}  {y:16.10f}  {z:16.10f}")
    lines.extend(
        [
            "%ENDBLOCK POSITIONS_ABS",
            "",
            "%BLOCK SPECIES_POT",
            *[f"  {p}" for p in pot_lines],
            "%ENDBLOCK SPECIES_POT",
            "",
            f"kpoint_mp_grid          {kgrid[0]} {kgrid[1]} {kgrid[2]}",
            f"spectral_kpoint_mp_grid {spectral_kgrid[0]} {spectral_kgrid[1]} {spectral_kgrid[2]}",
            "",
            "# Disordered liquid/amorphous cells stay P1 (no symmetry_generate)",
            "fix_all_cell : true",
            "",
        ]
    )
    return "\n".join(lines)


def format_castep_param(
    cutoff_ev: float = 480.0,
    extra_bands_pct: int = 40,
    smearing_ev: float = 0.1,
    max_scf_cycles: int = 150,
) -> str:
    """Generate CASTEP 2025 ``template.param`` for SOC Energy + Forces + Stress + PDOS."""
    return f"""# ==============================================================================
# CASTEP 2025 Parameter File: Bi Spin-Orbit Coupling (SOC) + Stress + PDOS
# Produces .castep (E/F/S), .bands (eigenvalues), and .pdos_bin for orbdos-ingest
# ==============================================================================
task                       : Spectral
spectral_task              : DOS
xc_functional              : PBE

# Spin-Orbit Coupling (requires relativistic norm-conserving pseudopotentials)
spin_treatment             : vector
spin_orbit_coupling        : true

# Forces (automatic in Spectral) + Stress tensor for NPT MLIP training
calculate_stress           : true
calculate_elf              : false
calculate_hirshfeld        : false

# Electronic DOS / Orbital-projected DOS outputs for OrbDOS LDOSHead
pdos_calculate_weights     : true
write_bands                : true
write_formatted_density    : false
write_formatted_potential  : false
write_checkpoint           : none
num_dump_cycles            : 0
backup_interval            : 0

# Basis & SCF Convergence (tuned for metallic liquid/amorphous Bi)
cut_off_energy             : {cutoff_ev:.1f} eV
grid_scale                 : 2.0
fine_grid_scale            : 2.5
perc_extra_bands           : {extra_bands_pct}
spectral_perc_extra_bands  : {extra_bands_pct}
metals_method              : dm
mixing_scheme              : Pulay
mix_history_length         : 20
mix_charge_amp             : 0.3
mix_spin_amp               : 0.5
smearing_scheme            : Gaussian
smearing_width             : {smearing_ev:.2f} eV
elec_energy_tol            : 1e-6 eV
max_scf_cycles             : {max_scf_cycles}
opt_strategy               : speed
"""


def _render_slurm_array_script(
    job_name: str,
    partition: str,
    ntasks: int,
    seed_list_name: str,
    num_seeds: int,
    max_concurrent: int,
    ms_root: str,
) -> str:
    """Render a resumable Beowulf SLURM job-array script using MS 25.1 RunCASTEP.sh."""
    array_spec = f"1-{max(num_seeds, 1)}%{max_concurrent}"
    return f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --partition={partition}
#SBATCH --nodes=1
#SBATCH --ntasks-per-node={ntasks}
#SBATCH --time=UNLIMITED
#SBATCH --array={array_spec}
#SBATCH --output=logs/{job_name}_%A_%a.out
#SBATCH --error=logs/{job_name}_%A_%a.err

set -uo pipefail

# ==============================================================================
# 1. Paths & Resumable Seed Lookup
# ==============================================================================
MS_ROOT="{ms_root}"
BASE_DIR="${{SLURM_SUBMIT_DIR:-$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)}}"
FRAMES_DIR="$BASE_DIR/frames"
RESULTS_DIR="$BASE_DIR/results"
TEMPLATE_PARAM="$BASE_DIR/template.param"
SEED_LIST="$BASE_DIR/{seed_list_name}"

cd "$BASE_DIR" || exit 1
mkdir -p "$RESULTS_DIR" "$BASE_DIR/logs"

SEED=$(sed -n "${{SLURM_ARRAY_TASK_ID}}p" "$SEED_LIST" | tr -d '\\r\\n')
if [ -z "$SEED" ]; then
    echo "[ERROR] No seed found at line ${{SLURM_ARRAY_TASK_ID}} in $SEED_LIST"
    exit 1
fi

# Skip already-completed frames (verified .castep + .bands + .pdos_bin + Final energy)
if [ -s "$RESULTS_DIR/$SEED.pdos_bin" ] && [ -s "$RESULTS_DIR/$SEED.bands" ] && \\
   [ -s "$RESULTS_DIR/$SEED.castep" ] && grep -q "Final energy" "$RESULTS_DIR/$SEED.castep"; then
    echo "[SKIP] $SEED already completed in $RESULTS_DIR"
    exit 0
fi

# ==============================================================================
# 2. Source Official Materials Studio 25.1 Environment
# ==============================================================================
if [ -f "$MS_ROOT/share/license/data/lic_setup.sh" ]; then
    eval "$("$MS_ROOT/share/license/data/lic_setup.sh" "$MS_ROOT" -s sh)"
fi
if [ -f "$MS_ROOT/share/bin/ms_setup.sh" ]; then
    eval "$("$MS_ROOT/share/bin/ms_setup.sh" "$MS_ROOT" -s sh)"
fi

# ==============================================================================
# 3. Beowulf SLURM / Intel MPI Step-Nesting Workaround
# ==============================================================================
RUN_DIR="$BASE_DIR/scratch/run_${{SEED}}"
mkdir -p "$RUN_DIR"

perl "$MS_ROOT/etc/Gateway/root_default/dsd/commands/queues/SLURM/CreateMachineFile.pl" > "$RUN_DIR/machines.LINUX"

export I_MPI_HYDRA_BOOTSTRAP="fork"
export I_MPI_FABRICS="shm"
unset SLURM_JOB_NODELIST
unset SLURM_NODELIST
unset SLURM_TASKS_PER_NODE

CASTEP_BIN="$MS_ROOT/etc/CASTEP/bin/RunCASTEP.sh"

cp "$FRAMES_DIR/$SEED.cell" "$RUN_DIR/$SEED.cell"
cp "$TEMPLATE_PARAM" "$RUN_DIR/$SEED.param"

cd "$RUN_DIR" || exit 1
export DATA_MACHINES="$RUN_DIR/machines.LINUX"

echo "=============================================================================="
echo " Host: $(hostname) | Task: ${{SLURM_ARRAY_TASK_ID}} | Seed: $SEED | NP: {ntasks}"
echo " Started: $(date)"
echo "=============================================================================="

"$CASTEP_BIN" -np {ntasks} "$SEED"
STATUS=$?

# ==============================================================================
# 4. Verify Outputs, Archive to results/, and Clean Scratch
# ==============================================================================
if [ "$STATUS" -eq 0 ] && [ -s "$RUN_DIR/$SEED.pdos_bin" ] && [ -s "$RUN_DIR/$SEED.bands" ] && \\
   [ -s "$RUN_DIR/$SEED.castep" ] && grep -q "Final energy" "$RUN_DIR/$SEED.castep"; then
    cp "$RUN_DIR/$SEED.castep"   "$RESULTS_DIR/$SEED.castep"
    cp "$RUN_DIR/$SEED.bands"    "$RESULTS_DIR/$SEED.bands"
    cp "$RUN_DIR/$SEED.pdos_bin" "$RESULTS_DIR/$SEED.pdos_bin"
    cd "$BASE_DIR" || exit 1
    rm -rf "$RUN_DIR"
    echo "[OK] Archived $SEED to $RESULTS_DIR and cleaned scratch at $(date)"
    exit 0
else
    echo "[FAIL] $SEED failed (exit=$STATUS) or missing .castep/.bands/.pdos_bin."
    echo "       Scratch preserved at: $RUN_DIR"
    exit 1
fi
"""


def _render_smoke_test_script(
    seed: str,
    partition: str,
    ntasks: int,
    ms_root: str,
) -> str:
    """Render a 1-frame SLURM smoke-test script to verify OTFG NCP + SOC + Stress + PDOS."""
    return f"""#!/bin/bash
#SBATCH --job-name=bi_soc_smoke
#SBATCH --partition={partition}
#SBATCH --nodes=1
#SBATCH --ntasks-per-node={ntasks}
#SBATCH --time=UNLIMITED
#SBATCH --output=logs/smoke_test_%j.out
#SBATCH --error=logs/smoke_test_%j.err

set -uo pipefail

MS_ROOT="{ms_root}"
BASE_DIR="${{SLURM_SUBMIT_DIR:-$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)}}"
SEED="{seed}"
RUN_DIR="$BASE_DIR/scratch/smoke_${{SEED}}"

cd "$BASE_DIR" || exit 1
mkdir -p "$RUN_DIR" "$BASE_DIR/logs"

if [ -f "$MS_ROOT/share/license/data/lic_setup.sh" ]; then
    eval "$("$MS_ROOT/share/license/data/lic_setup.sh" "$MS_ROOT" -s sh)"
fi
if [ -f "$MS_ROOT/share/bin/ms_setup.sh" ]; then
    eval "$("$MS_ROOT/share/bin/ms_setup.sh" "$MS_ROOT" -s sh)"
fi

perl "$MS_ROOT/etc/Gateway/root_default/dsd/commands/queues/SLURM/CreateMachineFile.pl" > "$RUN_DIR/machines.LINUX"
export I_MPI_HYDRA_BOOTSTRAP="fork"
export I_MPI_FABRICS="shm"
unset SLURM_JOB_NODELIST
unset SLURM_NODELIST
unset SLURM_TASKS_PER_NODE

cp "$BASE_DIR/frames/$SEED.cell" "$RUN_DIR/$SEED.cell"
cp "$BASE_DIR/template.param" "$RUN_DIR/$SEED.param"

cd "$RUN_DIR" || exit 1
export DATA_MACHINES="$RUN_DIR/machines.LINUX"

echo "=== Smoke test: $SEED on $(hostname) with {ntasks} ranks ==="
"$MS_ROOT/etc/CASTEP/bin/RunCASTEP.sh" -np {ntasks} "$SEED"
STATUS=$?

echo "=== Exit status: $STATUS ==="
echo "=== Verifying required OrbDOS outputs ==="
ls -lh "$SEED.castep" "$SEED.bands" "$SEED.pdos_bin" 2>&1 || true
grep -E "spin-orbit coupling|Final energy|Cartesian components|Stress Tensor" "$SEED.castep" | head -n 15 || true
exit "$STATUS"
"""


def _render_cluster_readme(
    out_dir: Path,
    n_standard: int,
    n_large: int,
    smoke_seed: str,
) -> str:
    """Generate cluster deployment instructions."""
    return f"""# Beowulf CASTEP 2025 SOC + PDOS Pipeline

Generated from `.arc`/`.car` trajectories:
- **Standard tier (`<=256` atoms, `32_cores`)**: {n_standard} frames (`standard_seeds.txt`)
- **Large tier (`>256` atoms, `64_cores`)**: {n_large} frames (`large_seeds.txt`)
- **Smoke-test seed (smallest cell)**: `{smoke_seed}`

## 1. Sync to Beowulf Cluster (`zerg`)
```bash
rsync -av --progress {out_dir}/ root@zerg:/opt/bismuth_soc/
```

## 2. Run 1-Frame Smoke Test First
Verify CASTEP 2025 accepts the 5-valence Bi OTFG NCP string + SOC + Stress + PDOS:
```bash
cd /opt/bismuth_soc
sbatch submit_smoke_test.sh
```
Check `logs/smoke_test_<jobid>.out` for:
- `spin-orbit coupling : on`
- `Final energy`
- `Cartesian components (eV/A)` and `Stress Tensor`
- Non-empty `.bands` and `.pdos_bin`

*(If you want the built-in 15-valence Bi NCP instead, re-run `prepare_castep_soc.py --use-default-ncp --cutoff 650`.)*

## 3. Launch Resumable SLURM Job Arrays
```bash
sbatch submit_standard_array.sh   # 32_cores tier ({n_standard} frames)
sbatch submit_large_array.sh      # 64_cores tier ({n_large} frames)
```
Both scripts skip already-completed frames in `results/` and delete scratch directories only after verifying `.castep` + `.bands` + `.pdos_bin`.

## 4. Ingest Results into OrbDOS
Copy `results/` back locally and ingest into `data/bismuth.db`:
```bash
uv run orbdos-ingest --input castep_runs/bismuth_soc/results --phase liquid --out-db data/bismuth.db --fit-refs configs/bismuth_refs.json
```
"""


def _make_executable(path: Path) -> None:
    """Set u+x,g+x,o+x permissions on generated shell scripts."""
    mode = path.stat().st_mode
    path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def prepare_pipeline(
    input_dir: Path,
    out_dir: Path,
    stride: int = 50,
    max_frames_per_file: int | None = None,
    skip_initial: bool = False,
    large_atom_threshold: int = 256,
    pot_string: str = DEFAULT_BI_5VAL_NCP,
    cutoff_ev: float = 480.0,
    extra_bands_pct: int = 40,
    kgrid: tuple[int, int, int] = (1, 1, 1),
    spectral_kgrid: tuple[int, int, int] = (1, 1, 1),
    ms_root: str = "/opt/BIOVIA/MaterialsStudio25.1",
    standard_partition: str = "32_cores",
    standard_ntasks: int = 32,
    large_partition: str = "64_cores",
    large_ntasks: int = 64,
    max_concurrent: int = 4,
) -> dict[str, int]:
    """Parse all ``.arc`` and ``.car`` files in ``input_dir`` and write CASTEP SOC job bundle."""
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")

    input_files = sorted(
        p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".arc", ".car"}
    )
    if not input_files:
        raise FileNotFoundError(f"No .arc or .car files found in {input_dir}")

    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    (out_dir / "results").mkdir(parents=True, exist_ok=True)

    standard_seeds: list[str] = []
    large_seeds: list[str] = []
    manifest_rows: list[dict[str, object]] = []
    smallest_seed: tuple[int, str] | None = None
    total_scanned = 0

    for src_path in input_files:
        stem = _sanitize_stem(src_path.name)
        kept_from_file = 0
        for frame in iter_biosym_frames(src_path):
            total_scanned += 1
            if skip_initial and frame.frame_index == 0:
                continue
            if frame.frame_index % stride != 0:
                continue
            if max_frames_per_file is not None and kept_from_file >= max_frames_per_file:
                break

            seed = f"frame_{stem}_{frame.frame_index:04d}_{frame.num_atoms}atoms"
            tier = "large" if frame.num_atoms > large_atom_threshold else "standard"

            cell_text = format_castep_cell(
                frame=frame,
                pot_lines=[pot_string],
                kgrid=kgrid,
                spectral_kgrid=spectral_kgrid,
            )
            (frames_dir / f"{seed}.cell").write_text(cell_text, encoding="utf-8")

            if tier == "large":
                large_seeds.append(seed)
            else:
                standard_seeds.append(seed)

            if smallest_seed is None or frame.num_atoms < smallest_seed[0]:
                smallest_seed = (frame.num_atoms, seed)

            a, b, c, alpha, beta, gamma = frame.lattice_abc
            manifest_rows.append(
                {
                    "seed": seed,
                    "source_file": str(src_path.relative_to(input_dir)),
                    "frame_index": frame.frame_index,
                    "num_atoms": frame.num_atoms,
                    "tier": tier,
                    "a": f"{a:.6f}",
                    "b": f"{b:.6f}",
                    "c": f"{c:.6f}",
                    "alpha": f"{alpha:.4f}",
                    "beta": f"{beta:.4f}",
                    "gamma": f"{gamma:.4f}",
                }
            )
            kept_from_file += 1

    # Write template.param
    (out_dir / "template.param").write_text(
        format_castep_param(cutoff_ev=cutoff_ev, extra_bands_pct=extra_bands_pct),
        encoding="utf-8",
    )

    # Write seed lists
    (out_dir / "standard_seeds.txt").write_text(
        "\n".join(standard_seeds) + ("\n" if standard_seeds else ""),
        encoding="utf-8",
    )
    (out_dir / "large_seeds.txt").write_text(
        "\n".join(large_seeds) + ("\n" if large_seeds else ""),
        encoding="utf-8",
    )

    # Write manifest.csv
    fieldnames = [
        "seed",
        "source_file",
        "frame_index",
        "num_atoms",
        "tier",
        "a",
        "b",
        "c",
        "alpha",
        "beta",
        "gamma",
    ]
    with (out_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    # Write SLURM submission scripts
    std_script = out_dir / "submit_standard_array.sh"
    std_script.write_text(
        _render_slurm_array_script(
            job_name="bi_soc_std",
            partition=standard_partition,
            ntasks=standard_ntasks,
            seed_list_name="standard_seeds.txt",
            num_seeds=len(standard_seeds),
            max_concurrent=max_concurrent,
            ms_root=ms_root,
        ),
        encoding="utf-8",
    )
    _make_executable(std_script)

    large_script = out_dir / "submit_large_array.sh"
    large_script.write_text(
        _render_slurm_array_script(
            job_name="bi_soc_lrg",
            partition=large_partition,
            ntasks=large_ntasks,
            seed_list_name="large_seeds.txt",
            num_seeds=len(large_seeds),
            max_concurrent=max(1, max_concurrent // 2),
            ms_root=ms_root,
        ),
        encoding="utf-8",
    )
    _make_executable(large_script)

    smoke_seed = smallest_seed[1] if smallest_seed is not None else ""
    if smoke_seed:
        smoke_script = out_dir / "submit_smoke_test.sh"
        smoke_script.write_text(
            _render_smoke_test_script(
                seed=smoke_seed,
                partition=standard_partition,
                ntasks=standard_ntasks,
                ms_root=ms_root,
            ),
            encoding="utf-8",
        )
        _make_executable(smoke_script)

    (out_dir / "README_CLUSTER.md").write_text(
        _render_cluster_readme(
            out_dir=out_dir,
            n_standard=len(standard_seeds),
            n_large=len(large_seeds),
            smoke_seed=smoke_seed,
        ),
        encoding="utf-8",
    )

    return {
        "input_files": len(input_files),
        "total_scanned": total_scanned,
        "standard_frames": len(standard_seeds),
        "large_frames": len(large_seeds),
        "total_generated": len(standard_seeds) + len(large_seeds),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Translate BIOSYM .arc/.car files to CASTEP 2025 SOC + PDOS SLURM jobs."
    )
    parser.add_argument("--input-dir", type=Path, default=Path("l-Bi"), help="Directory containing .arc/.car files")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("castep_runs/bismuth_soc"),
        help="Output staging directory for .cell, template.param, and SLURM scripts",
    )
    parser.add_argument("--stride", type=int, default=50, help="Keep every Nth frame per file (default: 50)")
    parser.add_argument(
        "--max-frames-per-file",
        type=int,
        default=None,
        help="Optional cap on kept frames per source file",
    )
    parser.add_argument(
        "--skip-initial",
        action="store_true",
        help="Skip frame 0 of each trajectory (e.g. unrelaxed initial crystal)",
    )
    parser.add_argument(
        "--large-atom-threshold",
        type=int,
        default=256,
        help="Atom count threshold separating 32_cores vs 64_cores tiers (default: 256)",
    )
    parser.add_argument(
        "--pot-string",
        type=str,
        default=DEFAULT_BI_5VAL_NCP,
        help="SPECIES_POT line for Bi relativistic NCP",
    )
    parser.add_argument(
        "--use-default-ncp",
        action="store_true",
        help="Use CASTEP built-in 15-valence 'Bi NCP' instead of the 5-valence OTFG string",
    )
    parser.add_argument("--cutoff", type=float, default=480.0, help="Plane-wave cut_off_energy in eV (default: 480.0)")
    parser.add_argument("--extra-bands", type=int, default=40, help="perc_extra_bands for conduction DOS (default: 40)")
    parser.add_argument(
        "--kgrid",
        type=int,
        nargs=3,
        default=(1, 1, 1),
        metavar=("KX", "KY", "KZ"),
        help="SCF MP k-point grid (default: 1 1 1)",
    )
    parser.add_argument(
        "--spectral-kgrid",
        type=int,
        nargs=3,
        default=(1, 1, 1),
        metavar=("KX", "KY", "KZ"),
        help="Spectral DOS MP k-point grid (default: 1 1 1)",
    )
    parser.add_argument(
        "--ms-root",
        type=str,
        default="/opt/BIOVIA/MaterialsStudio25.1",
        help="Materials Studio root path on the Beowulf cluster",
    )
    parser.add_argument("--standard-partition", type=str, default="32_cores")
    parser.add_argument("--standard-ntasks", type=int, default=32)
    parser.add_argument("--large-partition", type=str, default="64_cores")
    parser.add_argument("--large-ntasks", type=int, default=64)
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=4,
        help="Max concurrent SLURM array tasks for standard tier (default: 4)",
    )
    return parser


def main() -> None:
    """CLI entrypoint."""
    args = build_arg_parser().parse_args()
    pot_string = DEFAULT_BI_BUILTIN_NCP if args.use_default_ncp else args.pot_string
    summary = prepare_pipeline(
        input_dir=args.input_dir,
        out_dir=args.out_dir,
        stride=args.stride,
        max_frames_per_file=args.max_frames_per_file,
        skip_initial=args.skip_initial,
        large_atom_threshold=args.large_atom_threshold,
        pot_string=pot_string,
        cutoff_ev=args.cutoff,
        extra_bands_pct=args.extra_bands,
        kgrid=tuple(args.kgrid),
        spectral_kgrid=tuple(args.spectral_kgrid),
        ms_root=args.ms_root,
        standard_partition=args.standard_partition,
        standard_ntasks=args.standard_ntasks,
        large_partition=args.large_partition,
        large_ntasks=args.large_ntasks,
        max_concurrent=args.max_concurrent,
    )
    print(
        f"Prepared {summary['total_generated']} CASTEP SOC jobs "
        f"({summary['standard_frames']} standard <= {args.large_atom_threshold} atoms, "
        f"{summary['large_frames']} large > {args.large_atom_threshold} atoms) "
        f"from {summary['total_scanned']} frames across {summary['input_files']} files -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()
