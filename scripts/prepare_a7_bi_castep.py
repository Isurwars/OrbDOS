#!/usr/bin/env python3
"""Generate crystalline A7 rhombohedral Bi supercells and dense-k CASTEP jobs.

Targets the semimetal pseudogap of A7 Bi (space group R-3m, #166):
  - Conventional hexagonal cell: a = 4.546 A, c = 11.862 A, u = 0.2341 (6 atoms/cell)
  - 3x short intrabilayer bonds (~3.074 A) + 3x longer interbilayer bonds (~3.526 A)
  - Dense k-point mesh (k-spacing <= 0.03 A^-1) to resolve the deep V-shaped pseudogap at E_F = 0 eV.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import ase
import ase.db
import numpy as np
from ase import Atoms

A7_BI_A: float = 4.546
A7_BI_C: float = 11.862
A7_BI_U: float = 0.2341
DEFAULT_BI_5VAL_NCP: str = "Bi 2|2.2|8|10|11|60N:61N(qc=7)"


def build_a7_bismuth_hex_cell(
    a: float = A7_BI_A,
    c: float = A7_BI_C,
    u: float = A7_BI_U,
) -> Atoms:
    """Build the 6-atom conventional hexagonal A7 rhombohedral Bismuth cell (R-3m).

    Wyckoff 6c sites: (0, 0, +/-u) plus rhombohedral centering translations
    (2/3, 1/3, 1/3) and (1/3, 2/3, 2/3).
    """
    cell = np.array(
        [
            [a, 0.0, 0.0],
            [-0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0],
            [0.0, 0.0, c],
        ],
        dtype=np.float64,
    )
    shifts = [
        (0.0, 0.0, 0.0),
        (2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        (1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0),
    ]
    scaled: list[list[float]] = []
    for sx, sy, sz in shifts:
        scaled.append([(sx) % 1.0, (sy) % 1.0, (sz + u) % 1.0])
        scaled.append([(sx) % 1.0, (sy) % 1.0, (sz - u) % 1.0])

    return Atoms(symbols=["Bi"] * 6, scaled_positions=scaled, cell=cell, pbc=True)


def compute_kpoint_grid(atoms: Atoms, kspacing_inv_ang: float = 0.03) -> tuple[int, int, int]:
    """Compute a Monkhorst-Pack k-grid achieving at least ``kspacing_inv_ang`` (1/A) density."""
    recip_lengths = np.linalg.norm(atoms.cell.reciprocal(), axis=1)  # cycles / Angstrom
    kgrid = tuple(max(1, int(math.ceil(float(rl) / kspacing_inv_ang))) for rl in recip_lengths)
    return (kgrid[0], kgrid[1], kgrid[2])


def generate_a7_bi_ensemble(
    seed: int = 42,
    n_rattled_221: int = 12,
    n_rattled_222: int = 12,
) -> list[tuple[str, Atoms]]:
    """Generate equilibrium, strained, and rattled crystalline A7 Bi structures.

    Returns:
        List of ``(structure_name, Atoms)`` tuples.
    """
    rng = np.random.RandomState(seed)
    structures: list[tuple[str, Atoms]] = []

    eq_cell = build_a7_bismuth_hex_cell()
    structures.append(("a7_bi_eq_1x1x1", eq_cell.copy()))

    # Isotropic & anisotropic c/a strains on the 6-atom conventional cell
    for eps in (-0.04, -0.02, 0.02, 0.04):
        tag = f"iso_{eps:+.2f}".replace("+", "p").replace("-", "m").replace(".", "d")
        strained = build_a7_bismuth_hex_cell(a=A7_BI_A * (1.0 + eps), c=A7_BI_C * (1.0 + eps))
        structures.append((f"a7_bi_{tag}", strained))

    for eps_c in (-0.03, 0.03):
        tag = f"cstrain_{eps_c:+.2f}".replace("+", "p").replace("-", "m").replace(".", "d")
        strained = build_a7_bismuth_hex_cell(a=A7_BI_A, c=A7_BI_C * (1.0 + eps_c))
        structures.append((f"a7_bi_{tag}", strained))

    # Internal Peierls distortion parameter u variations (modulates the semimetal pseudogap)
    for du in (-0.005, 0.005):
        tag = f"u_{A7_BI_U + du:.4f}".replace(".", "d")
        structures.append((f"a7_bi_{tag}", build_a7_bismuth_hex_cell(u=A7_BI_U + du)))

    # Thermally rattled 2x2x1 (24-atom) and 2x2x2 (48-atom) supercells
    sc_221 = eq_cell.repeat((2, 2, 1))
    for i in range(n_rattled_221):
        sigma_r = float(np.linspace(0.02, 0.12, max(1, n_rattled_221))[i])
        frame = sc_221.copy()
        frame.positions += rng.normal(0.0, sigma_r, size=frame.positions.shape)
        structures.append((f"a7_bi_2x2x1_rattle_{i:02d}", frame))

    sc_222 = eq_cell.repeat((2, 2, 2))
    for i in range(n_rattled_222):
        sigma_r = float(np.linspace(0.02, 0.12, max(1, n_rattled_222))[i])
        frame = sc_222.copy()
        frame.positions += rng.normal(0.0, sigma_r, size=frame.positions.shape)
        structures.append((f"a7_bi_2x2x2_rattle_{i:02d}", frame))

    return structures


def format_castep_cell(
    name: str,
    atoms: Atoms,
    kgrid: tuple[int, int, int],
    spectral_kgrid: tuple[int, int, int],
    pot_line: str = DEFAULT_BI_5VAL_NCP,
) -> str:
    """Format an ASE ``Atoms`` object as a CASTEP ``.cell`` file with dense k-grids."""
    cell = atoms.cell.array
    lines = [
        f"# Crystalline A7 Bi | seed={name} | atoms={len(atoms)}",
        "%BLOCK LATTICE_CART",
        "ang",
    ]
    for row in cell:
        lines.append(f"  {row[0]:16.10f}  {row[1]:16.10f}  {row[2]:16.10f}")
    lines.extend(["%ENDBLOCK LATTICE_CART", "", "%BLOCK POSITIONS_ABS", "ang"])
    for sym, pos in zip(atoms.get_chemical_symbols(), atoms.positions, strict=True):
        lines.append(f"  {sym:<3s}  {pos[0]:16.10f}  {pos[1]:16.10f}  {pos[2]:16.10f}")
    lines.extend(
        [
            "%ENDBLOCK POSITIONS_ABS",
            "",
            "%BLOCK SPECIES_POT",
            f"  {pot_line}",
            "%ENDBLOCK SPECIES_POT",
            "",
            f"kpoint_mp_grid          {kgrid[0]} {kgrid[1]} {kgrid[2]}",
            f"spectral_kpoint_mp_grid {spectral_kgrid[0]} {spectral_kgrid[1]} {spectral_kgrid[2]}",
            "",
        ]
    )
    return "\n".join(lines)


def format_castep_param(soc: bool = True, cutoff_ev: float = 450.0) -> str:
    """Format CASTEP ``template.param`` for high-resolution A7 Bi semimetal PDOS."""
    lines = [
        "task                    : Spectral",
        "spectral_task           : DOS",
        "xc_functional           : PBE",
        f"cut_off_energy          : {cutoff_ev:.1f} eV",
        "elec_energy_tol         : 1.0e-7 eV",
        "max_scf_cycles          : 150",
        "metals_method           : dm",
        "mixing_scheme           : Pulay",
        "smearing_scheme         : Gaussian",
        "smearing_width          : 0.05 eV",
        "perc_extra_bands        : 40",
        "spectral_perc_extra_bands : 40",
        "calculate_stress        : true",
        "pdos_calculate_weights  : true",
        "write_formatted_density : false",
        "write_bib               : false",
    ]
    if soc:
        lines.extend(
            [
                "spin_treatment          : vector",
                "spin_orbit_coupling     : true",
            ]
        )
    else:
        lines.append("spin_polarized          : false")
    return "\n".join(lines) + "\n"


def audit_bismuth_fermi_alignment(db_path: str | Path) -> dict[str, Any]:
    """Audit phase coverage and Fermi-level alignment (E_F = 0 eV) for Bi frames in an ASE SQLite DB."""
    from orbdos.data import compute_gaussian_broadening

    db = ase.db.connect(str(db_path))
    phase_summary: dict[str, dict[str, Any]] = {}
    grid = np.linspace(-15.0, 10.0, 512, dtype=np.float32)
    de = float(grid[1] - grid[0])
    ef_idx = int(np.argmin(np.abs(grid)))

    for row in db.select():
        if set(row.symbols) != {"Bi"}:
            continue
        ph = str(row.get("phase", "default"))
        d = row.data or {}
        if "ldos" in d:
            ldos = np.asarray(d["ldos"], dtype=np.float32)
            if ldos.ndim == 3:
                ldos = ldos[:, 0, :]
            n_ef = float(ldos[:, min(ef_idx, ldos.shape[-1] - 1)].mean())
            occ = float(ldos.mean(axis=0)[grid[: ldos.shape[-1]] <= 0.0].sum() * de)
        elif "eigenvalues" in d and "weights" in d:
            ldos = compute_gaussian_broadening(
                np.asarray(d["eigenvalues"], dtype=np.float32),
                np.asarray(d["weights"], dtype=np.float32),
                e_min=-15.0,
                e_max=10.0,
                num_bins=512,
                sigma=0.12,
            )
            mean_ldos = ldos.mean(axis=0)
            n_ef = float(mean_ldos[ef_idx])
            occ = float(mean_ldos[grid <= 0.0].sum() * de)
        else:
            continue
        entry = phase_summary.setdefault(ph, {"count": 0, "n_ef": [], "occ_states": []})
        entry["count"] += 1
        entry["n_ef"].append(n_ef)
        entry["occ_states"].append(occ)

    report: dict[str, Any] = {}
    for ph, data in phase_summary.items():
        report[ph] = {
            "count": data["count"],
            "mean_n_ef": float(np.mean(data["n_ef"])),
            "mean_occ_states": float(np.mean(data["occ_states"])),
        }
    return report


def prepare_a7_bi_jobs(
    out_dir: str | Path,
    kspacing: float = 0.03,
    spectral_kspacing: float = 0.02,
    soc: bool = True,
    seed: int = 42,
) -> Path:
    """Write CASTEP ``.cell`` files, ``template.param``, ``manifest.csv``, and ``a7_bi_seeds.txt``."""
    out = Path(out_dir)
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    (out / "results").mkdir(exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)

    structures = generate_a7_bi_ensemble(seed=seed)
    seeds: list[str] = []
    manifest_rows: list[dict[str, Any]] = []

    for name, atoms in structures:
        kgrid = compute_kpoint_grid(atoms, kspacing_inv_ang=kspacing)
        skgrid = compute_kpoint_grid(atoms, kspacing_inv_ang=spectral_kspacing)
        cell_text = format_castep_cell(name, atoms, kgrid=kgrid, spectral_kgrid=skgrid)
        (frames_dir / f"{name}.cell").write_text(cell_text, encoding="utf-8")
        seeds.append(name)
        manifest_rows.append(
            {
                "seed": name,
                "natoms": len(atoms),
                "kgrid": f"{kgrid[0]}x{kgrid[1]}x{kgrid[2]}",
                "spectral_kgrid": f"{skgrid[0]}x{skgrid[1]}x{skgrid[2]}",
                "volume_ang3": round(float(atoms.get_volume()), 4),
            }
        )

    (out / "template.param").write_text(format_castep_param(soc=soc), encoding="utf-8")
    (out / "a7_bi_seeds.txt").write_text("\n".join(seeds) + "\n", encoding="utf-8")
    manifest_path = out / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "natoms", "kgrid", "spectral_kgrid", "volume_ang3"])
        writer.writeheader()
        writer.writerows(manifest_rows)
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare crystalline A7 Bi CASTEP jobs & audit Fermi alignment.")
    parser.add_argument("--out-dir", default="castep_runs/a7_bi_crystalline", help="Output CASTEP job directory")
    parser.add_argument("--kspacing", type=float, default=0.03, help="SCF k-point spacing (1/A)")
    parser.add_argument("--spectral-kspacing", type=float, default=0.02, help="Spectral DOS k-point spacing (1/A)")
    parser.add_argument("--no-soc", action="store_true", help="Disable spin-orbit coupling in template.param")
    parser.add_argument("--verify-fermi-db", default=None, help="Audit Bi Fermi alignment in an ASE SQLite DB")
    args = parser.parse_args()

    if args.verify_fermi_db:
        report = audit_bismuth_fermi_alignment(args.verify_fermi_db)
        for ph, stats in report.items():
            print(
                f"phase={ph}: count={stats['count']}, "
                f"mean N(E_F=0)={stats['mean_n_ef']:.4f}, "
                f"mean occ_states={stats['mean_occ_states']:.3f}"
            )
        return

    manifest = prepare_a7_bi_jobs(
        out_dir=args.out_dir,
        kspacing=args.kspacing,
        spectral_kspacing=args.spectral_kspacing,
        soc=not args.no_soc,
    )
    print(f"Prepared crystalline A7 Bi CASTEP jobs: {manifest}")


if __name__ == "__main__":
    main()
