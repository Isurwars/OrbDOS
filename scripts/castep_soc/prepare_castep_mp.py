#!/usr/bin/env python3
"""Generate a resumable Beowulf CASTEP 2025 curation bundle from ``data/mp_dos.db``.

Translates Materials Project structures stored in an ASE SQLite database into:
  - Per-structure CASTEP ``.cell`` files (exact ``LATTICE_CART``, ``POSITIONS_ABS``,
    built-in OTFG ``NCP`` pseudopotentials for all elements, ``kpoint_mp_spacing``)
  - Scalar-relativistic PBE ``template.param`` (Energy + Forces + Stress + PDOS + Bands)
  - Chunked, resumable Beowulf SLURM array script (``submit_mp_curate_array.sh``)
    avoiding SLURM ``MaxArraySize`` limits and per-job startup overhead on small cells
  - 1-structure ``submit_smoke_test.sh`` and ``manifest.csv``
"""

from __future__ import annotations

import argparse
import csv
import math
import stat
from pathlib import Path

import ase
import ase.db


def format_mp_cell(
    atoms: ase.Atoms,
    mp_id: str,
    kpoint_spacing: float = 0.05,
    pseudo_type: str = "NCP",
) -> str:
    """Format an ASE ``Atoms`` crystal as a CASTEP ``.cell`` file."""
    cell = atoms.get_cell().array
    symbols = atoms.get_chemical_symbols()
    positions = atoms.get_positions()

    unique_elems: list[str] = []
    for sym in symbols:
        if sym not in unique_elems:
            unique_elems.append(sym)

    lines: list[str] = [
        f"# Source: Materials Project {mp_id} | formula={atoms.get_chemical_formula()} | atoms={len(atoms)}",
        "%BLOCK LATTICE_CART",
        "ang",
    ]
    for row in cell:
        lines.append(f"  {row[0]:16.10f}  {row[1]:16.10f}  {row[2]:16.10f}")
    lines.extend(["%ENDBLOCK LATTICE_CART", "", "%BLOCK POSITIONS_ABS", "ang"])
    for sym, (x, y, z) in zip(symbols, positions, strict=True):
        lines.append(f"  {sym:<3s}  {x:16.10f}  {y:16.10f}  {z:16.10f}")
    lines.extend(["%ENDBLOCK POSITIONS_ABS", "", "%BLOCK SPECIES_POT"])
    for sym in unique_elems:
        lines.append(f"  {sym:<3s} {pseudo_type}")
    lines.extend(
        [
            "%ENDBLOCK SPECIES_POT",
            "",
            f"kpoint_mp_spacing : {kpoint_spacing:.4f}",
            "fix_all_cell      : true",
            "",
        ]
    )
    return "\n".join(lines)


def format_mp_param(
    cutoff_ev: float = 600.0,
    extra_bands_pct: int = 40,
    smearing_ev: float = 0.10,
    max_scf_cycles: int = 150,
) -> str:
    """Generate scalar-relativistic CASTEP 2025 ``template.param`` for MP curation."""
    return f"""# ==============================================================================
# CASTEP 2025 Parameter File: Universal MP Curation (PBE + Stress + PDOS)
# Produces .castep (E/F/S), .bands (eigenvalues), and .pdos_weights for OrbDOS
# ==============================================================================
task                       : SinglePoint
xc_functional              : PBE

# Scalar-relativistic non-spin-polarized PBE (consistent across all ~89 elements)
spin_polarized             : false
spin_orbit_coupling        : false

# Forces (automatic in SinglePoint) + Stress tensor
calculate_stress           : true
calculate_elf              : false
calculate_hirshfeld        : false

# Orbital-projected DOS & eigenvalues for OrbDOS LDOSHead
pdos_calculate_weights     : true
write_bands                : true
write_cst_esp              : false
write_formatted_density    : false
write_formatted_potential  : false
write_checkpoint           : none
num_dump_cycles            : 0
backup_interval            : 0

# Basis & SCF Convergence (universal metals + insulators)
cut_off_energy             : {cutoff_ev:.1f} eV
finite_basis_corr          : none
grid_scale                 : 2.0
fine_grid_scale            : 2.0
perc_extra_bands           : {extra_bands_pct}
metals_method              : dm
mixing_scheme              : Pulay
mix_history_length         : 20
mix_charge_amp             : 0.3
smearing_scheme            : Gaussian
smearing_width             : {smearing_ev:.2f} eV
elec_energy_tol            : 1e-6 eV
max_scf_cycles             : {max_scf_cycles}
opt_strategy               : speed
"""


def _render_chunked_slurm_script(
    num_seeds: int,
    chunk_size: int,
    partition: str,
    ntasks: int,
    max_concurrent: int,
    ms_root: str,
) -> str:
    """Render a chunked, resumable Beowulf SLURM array script for small MP crystals."""
    num_tasks = max(1, math.ceil(num_seeds / max(1, chunk_size)))
    return f"""#!/bin/bash
#SBATCH --job-name=mp_curate
#SBATCH --partition={partition}
#SBATCH --nodes=1
#SBATCH --ntasks-per-node={ntasks}
#SBATCH --time=UNLIMITED
#SBATCH --array=1-{num_tasks}%{max_concurrent}
#SBATCH --output=logs/mp_curate_%A_%a.out
#SBATCH --error=logs/mp_curate_%A_%a.err

set -uo pipefail

MS_ROOT="{ms_root}"
BASE_DIR="${{SLURM_SUBMIT_DIR:-$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)}}"
FRAMES_DIR="$BASE_DIR/frames"
RESULTS_DIR="$BASE_DIR/results"
TEMPLATE_PARAM="$BASE_DIR/template.param"
SEED_LIST="$BASE_DIR/mp_seeds.txt"
CHUNK_SIZE={chunk_size}
NP={ntasks}

cd "$BASE_DIR" || exit 1
mkdir -p "$RESULTS_DIR" "$BASE_DIR/logs"

if [ -f "$MS_ROOT/share/license/data/lic_setup.sh" ]; then
    eval "$("$MS_ROOT/share/license/data/lic_setup.sh" "$MS_ROOT" -s sh)"
fi
if [ -f "$MS_ROOT/share/bin/ms_setup.sh" ]; then
    eval "$("$MS_ROOT/share/bin/ms_setup.sh" "$MS_ROOT" -s sh)"
fi

CASTEP_BIN="$MS_ROOT/etc/CASTEP/bin/RunCASTEP.sh"
START_LINE=$(( (SLURM_ARRAY_TASK_ID - 1) * CHUNK_SIZE + 1 ))
END_LINE=$(( SLURM_ARRAY_TASK_ID * CHUNK_SIZE ))

export I_MPI_HYDRA_BOOTSTRAP="fork"
export I_MPI_FABRICS="shm"

# Generate host machinefile once per SLURM task before unsetting SLURM_* vars
TASK_MACHINES="$BASE_DIR/scratch/machines_${{SLURM_JOB_ID:-0}}_${{SLURM_ARRAY_TASK_ID:-1}}"
mkdir -p "$BASE_DIR/scratch"
perl "$MS_ROOT/etc/Gateway/root_default/dsd/commands/queues/SLURM/CreateMachineFile.pl" > "$TASK_MACHINES" || true
if [ "$(wc -l < "$TASK_MACHINES" 2>/dev/null || echo 0)" -ne "$NP" ]; then
    for ((i=0; i<NP; i++)); do hostname; done > "$TASK_MACHINES"
fi
unset SLURM_JOB_NODELIST
unset SLURM_NODELIST
unset SLURM_TASKS_PER_NODE
unset SLURM_NTASKS

FAIL_COUNT=0
for LINE_NO in $(seq "$START_LINE" "$END_LINE"); do
    SEED=$(sed -n "${{LINE_NO}}p" "$SEED_LIST" | tr -d '\\r\\n')
    [ -z "$SEED" ] && break

    if ( [ -s "$RESULTS_DIR/$SEED.pdos_weights" ] || [ -s "$RESULTS_DIR/$SEED.pdos_bin" ] ) && \\
       [ -s "$RESULTS_DIR/$SEED.bands" ] && [ -s "$RESULTS_DIR/$SEED.castep" ] && \\
       grep -q "Final energy" "$RESULTS_DIR/$SEED.castep"; then
        echo "[SKIP] $SEED already completed in $RESULTS_DIR"
        continue
    fi

    RUN_DIR="$BASE_DIR/scratch/run_${{SEED}}"
    mkdir -p "$RUN_DIR"
    cp "$TASK_MACHINES" "$RUN_DIR/machines.LINUX"
    cp "$FRAMES_DIR/$SEED.cell" "$RUN_DIR/$SEED.cell"
    cp "$TEMPLATE_PARAM" "$RUN_DIR/$SEED.param"

    cd "$RUN_DIR" || continue
    export DATA_MACHINES="$RUN_DIR/machines.LINUX"

    echo "=== Host: $(hostname) | Task: ${{SLURM_ARRAY_TASK_ID}} | Seed: $SEED | NP: $NP | $(date) ==="
    "$CASTEP_BIN" -np "$NP" "$SEED"
    STATUS=$?

    PDOS_SRC=""
    if [ -s "$RUN_DIR/$SEED.pdos_weights" ]; then
        PDOS_SRC="$RUN_DIR/$SEED.pdos_weights"
        PDOS_EXT="pdos_weights"
    elif [ -s "$RUN_DIR/$SEED.pdos_bin" ]; then
        PDOS_SRC="$RUN_DIR/$SEED.pdos_bin"
        PDOS_EXT="pdos_bin"
    fi

    if [ "$STATUS" -eq 0 ] && [ -n "$PDOS_SRC" ] && [ -s "$RUN_DIR/$SEED.bands" ] && \\
       [ -s "$RUN_DIR/$SEED.castep" ] && grep -q "Final energy" "$RUN_DIR/$SEED.castep"; then
        cp "$RUN_DIR/$SEED.castep" "$RESULTS_DIR/$SEED.castep"
        cp "$RUN_DIR/$SEED.bands"  "$RESULTS_DIR/$SEED.bands"
        cp "$PDOS_SRC"             "$RESULTS_DIR/$SEED.$PDOS_EXT"
        cd "$BASE_DIR" || exit 1
        rm -rf "$RUN_DIR"
        echo "[OK] Archived $SEED (.$PDOS_EXT) at $(date)"
    else
        echo "[FAIL] $SEED failed (exit=$STATUS); scratch preserved at $RUN_DIR"
        FAIL_COUNT=$((FAIL_COUNT + 1))
        cd "$BASE_DIR" || exit 1
    fi
done

rm -f "$TASK_MACHINES"
echo "=== Chunk ${{SLURM_ARRAY_TASK_ID}} finished with $FAIL_COUNT failures ==="
exit 0
"""


def _render_smoke_script(seed: str, partition: str, ntasks: int, ms_root: str) -> str:
    return f"""#!/bin/bash
#SBATCH --job-name=mp_curate_smoke
#SBATCH --partition={partition}
#SBATCH --nodes=1
#SBATCH --ntasks-per-node={ntasks}
#SBATCH --time=UNLIMITED
#SBATCH --output=logs/smoke_%j.out
#SBATCH --error=logs/smoke_%j.err

set -uo pipefail
MS_ROOT="{ms_root}"
BASE_DIR="${{SLURM_SUBMIT_DIR:-$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)}}"
SEED="{seed}"
RUN_DIR="$BASE_DIR/scratch/smoke_${{SEED}}"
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
unset SLURM_JOB_NODELIST SLURM_NODELIST SLURM_TASKS_PER_NODE SLURM_NTASKS

cp "$BASE_DIR/frames/$SEED.cell" "$RUN_DIR/$SEED.cell"
cp "$BASE_DIR/template.param" "$RUN_DIR/$SEED.param"
cd "$RUN_DIR" || exit 1
export DATA_MACHINES="$RUN_DIR/machines.LINUX"

"$MS_ROOT/etc/CASTEP/bin/RunCASTEP.sh" -np {ntasks} "$SEED"
STATUS=$?
ls -lh "$SEED.castep" "$SEED.bands" "$SEED.pdos_weights" "$SEED.pdos_bin" 2>&1 || true
grep -E "Final energy|Stress Tensor|Cartesian components" "$SEED.castep" | head -n 12 || true
exit "$STATUS"
"""


def _make_executable(path: Path) -> None:
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def prepare_mp_castep_bundle(
    db_path: Path,
    out_dir: Path,
    cutoff_ev: float = 600.0,
    kpoint_spacing: float = 0.05,
    chunk_size: int = 10,
    partition: str = "32_cores",
    ntasks: int = 32,
    max_concurrent: int = 2,
    ms_root: str = "/opt/BIOVIA/MaterialsStudio25.1",
) -> dict[str, int]:
    """Generate CASTEP curation `.cell`, `template.param`, and SLURM scripts from `mp_dos.db`."""
    if not db_path.is_file():
        raise FileNotFoundError(f"MP database not found: {db_path}")

    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    (out_dir / "results").mkdir(parents=True, exist_ok=True)

    db = ase.db.connect(str(db_path))
    seeds: list[str] = []
    manifest_rows: list[dict[str, object]] = []
    smallest: tuple[int, str] | None = None

    for row in db.select():
        atoms = row.toatoms()
        mp_id = str(row.get("mp_id", f"mp_{row.id:05d}")).replace("/", "_")
        cell_text = format_mp_cell(atoms, mp_id=mp_id, kpoint_spacing=kpoint_spacing)
        (frames_dir / f"{mp_id}.cell").write_text(cell_text, encoding="utf-8")
        seeds.append(mp_id)
        if smallest is None or len(atoms) < smallest[0]:
            smallest = (len(atoms), mp_id)
        manifest_rows.append(
            {
                "seed": mp_id,
                "formula": atoms.get_chemical_formula(),
                "num_atoms": len(atoms),
                "elements": ",".join(sorted(set(atoms.get_chemical_symbols()))),
            }
        )

    if not seeds:
        raise ValueError(f"No structures found in {db_path}")

    (out_dir / "template.param").write_text(format_mp_param(cutoff_ev=cutoff_ev), encoding="utf-8")
    (out_dir / "mp_seeds.txt").write_text("\n".join(seeds) + "\n", encoding="utf-8")

    with (out_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "formula", "num_atoms", "elements"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    array_script = out_dir / "submit_mp_curate_array.sh"
    array_script.write_text(
        _render_chunked_slurm_script(
            num_seeds=len(seeds),
            chunk_size=chunk_size,
            partition=partition,
            ntasks=ntasks,
            max_concurrent=max_concurrent,
            ms_root=ms_root,
        ),
        encoding="utf-8",
    )
    _make_executable(array_script)

    assert smallest is not None
    smoke_script = out_dir / "submit_smoke_test.sh"
    smoke_script.write_text(
        _render_smoke_script(seed=smallest[1], partition=partition, ntasks=ntasks, ms_root=ms_root),
        encoding="utf-8",
    )
    _make_executable(smoke_script)

    num_chunks = math.ceil(len(seeds) / max(1, chunk_size))
    return {"structures": len(seeds), "array_tasks": num_chunks, "chunk_size": chunk_size}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Beowulf CASTEP curation bundle from data/mp_dos.db.")
    parser.add_argument("--db", type=Path, default=Path("data/mp_dos.db"))
    parser.add_argument("--out-dir", type=Path, default=Path("castep_runs/mp_curate"))
    parser.add_argument("--cutoff", type=float, default=600.0)
    parser.add_argument("--kpoint-spacing", type=float, default=0.05)
    parser.add_argument("--chunk-size", type=int, default=10)
    parser.add_argument("--partition", type=str, default="32_cores")
    parser.add_argument("--ntasks", type=int, default=32)
    parser.add_argument("--max-concurrent", type=int, default=2)
    parser.add_argument("--ms-root", type=str, default="/opt/BIOVIA/MaterialsStudio25.1")
    args = parser.parse_args()

    summary = prepare_mp_castep_bundle(
        db_path=args.db,
        out_dir=args.out_dir,
        cutoff_ev=args.cutoff,
        kpoint_spacing=args.kpoint_spacing,
        chunk_size=args.chunk_size,
        partition=args.partition,
        ntasks=args.ntasks,
        max_concurrent=args.max_concurrent,
        ms_root=args.ms_root,
    )
    print(
        f"Prepared {summary['structures']} CASTEP MP curation jobs "
        f"({summary['array_tasks']} array tasks x {summary['chunk_size']} structures) -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()
