#!/usr/bin/env python3
"""Extract, validate, and homologize heterogeneous CASTEP runs into OrbDOS SQLite databases.

Handles:
  - Recursive and flat CASTEP run layouts while excluding stray test/venv directories
  - Both ``.pdos_bin`` and ``.pdos_weights`` orbital-projection formats
  - Single- and multi-k-point ``.bands`` + PDOS files via k-point-weighted concatenation
    (preserving the exact atomic LDOS integral sum rule)
  - Strict DFT level-of-theory auditing (functional, cutoff, pseudopotentials)
  - Per-element atomic reference energy fitting (``configs/*_refs.json``)
  - Structured JSON audit reporting (``data/homologization_report.json``)
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import ase.db
import castepxbin
import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from orbdos.ingest import (
    HARTREE_TO_EV,
    _natural_sort_key,
    fit_reference_energies,
    parse_castep_file,
    parse_castep_pdos_weights,
    transform_weights_to_logit,
    write_ase_database,
)

logger = logging.getLogger(__name__)

EXCLUDED_PATH_PARTS = frozenset({".venv", "venv", "site-packages", "__pycache__", ".git"})


@dataclass(frozen=True)
class SourceSpec:
    """Definition of one CASTEP source directory to extract and homologize."""

    run_label: str
    root_dir: Path
    recursive: bool = True


@dataclass(frozen=True)
class DFTMetadata:
    """DFT level-of-theory fingerprint extracted from a ``.castep`` header."""

    xc_functional: str | None
    cutoff_ev: float | None
    spin_treatment: str | None
    soc_enabled: bool
    num_kpoints: int
    pseudopotentials: tuple[str, ...]


@dataclass
class DatasetReport:
    """Summary audit statistics for one homologized OrbDOS database."""

    name: str
    out_db: str
    refs_path: str
    phase: str
    total_scanned: int = 0
    accepted: int = 0
    rejected: int = 0
    rejection_reasons: dict[str, int] = field(default_factory=dict)
    source_run_counts: dict[str, int] = field(default_factory=dict)
    atom_count_distribution: dict[str, int] = field(default_factory=dict)
    kpoint_distribution: dict[str, int] = field(default_factory=dict)
    frames_with_stress: int = 0
    frames_with_ldos: int = 0
    dft_fingerprints: list[dict[str, Any]] = field(default_factory=list)
    reference_energies_ev: dict[str, float] = field(default_factory=dict)


def extract_dft_metadata(castep_path: Path) -> DFTMetadata:
    """Extract functional, cutoff, spin/SOC, k-point count, and pseudopotentials."""
    text = castep_path.read_text(encoding="utf-8", errors="replace")

    def _match(pattern: str) -> str | None:
        m = re.search(pattern, text)
        return m.group(1).strip() if m else None

    xc = _match(r"using functional\s*:\s*(.+)")
    cutoff_str = _match(r"plane wave basis set cut-off\s*:\s*([0-9.]+)")
    cutoff = float(cutoff_str) if cutoff_str is not None else None
    spin = _match(r"treating system as\s*(.+)")
    soc_raw = _match(r"spin-orbit coupling\s*:\s*(.+)")
    soc = (soc_raw or "").lower() == "on"
    kpts_str = _match(r"Number of kpoints used\s*=\s*(\d+)")
    kpts = int(kpts_str) if kpts_str is not None else 0

    pots: list[str] = []
    pot_block = re.search(r"Files used for pseudopotentials:\s*\n((?:\s+\S+\s+.+\n)+)", text)
    if pot_block:
        for line in pot_block.group(1).splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("-"):
                break
            pots.append(stripped)

    return DFTMetadata(
        xc_functional=xc,
        cutoff_ev=cutoff,
        spin_treatment=spin,
        soc_enabled=soc,
        num_kpoints=kpts,
        pseudopotentials=tuple(pots),
    )


def parse_castep_bands_multik(bands_path: Path) -> tuple[np.ndarray, np.ndarray, float | None]:
    """Parse all k-points, k-point weights, and Fermi energy from a CASTEP ``.bands`` file.

    Args:
        bands_path: Path to a CASTEP ``.bands`` file.

    Returns:
        Tuple ``(eigenvalues_ha, kpoint_weights, fermi_ha)`` where:
        - ``eigenvalues_ha`` has shape ``[N_kpts, N_bands]`` in Hartree (float64).
        - ``kpoint_weights`` has shape ``[N_kpts]`` summing to 1.0 (float64).
        - ``fermi_ha`` is the Fermi energy in Hartree (or ``None`` if absent).

    Raises:
        ValueError: If no k-points or inconsistent band counts are found.
    """
    kpt_weights: list[float] = []
    kpt_eigs: list[list[float]] = []
    current_eigs: list[float] | None = None
    in_spin1 = False
    expected_bands: int | None = None
    fermi_ha: float | None = None

    with bands_path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            clean = re.sub(r"\\", "", raw_line).strip()
            if not clean:
                continue
            if clean.startswith("Number of eigenvalues"):
                match = re.search(r"Number of eigenvalues\s+(\d+)", clean)
                if match:
                    expected_bands = int(match.group(1))
                continue
            if clean.startswith("Fermi energy"):
                match = re.search(r"Fermi energy[^-\d]*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", clean)
                if match:
                    fermi_ha = float(match.group(1))
                continue
            if clean.startswith("K-point"):
                if current_eigs is not None:
                    kpt_eigs.append(current_eigs)
                parts = clean.split()
                weight = float(parts[-1]) if len(parts) >= 6 else 1.0
                kpt_weights.append(weight)
                current_eigs = []
                in_spin1 = False
                continue
            if clean.startswith("Spin component 1"):
                in_spin1 = True
                continue
            if clean.startswith("Spin component"):
                in_spin1 = False
                continue
            if in_spin1 and current_eigs is not None:
                try:
                    current_eigs.append(float(clean))
                except ValueError:
                    in_spin1 = False

    if current_eigs is not None:
        kpt_eigs.append(current_eigs)

    if not kpt_eigs:
        raise ValueError(f"No k-point eigenvalue blocks found in {bands_path}")

    if expected_bands is not None:
        for idx, block in enumerate(kpt_eigs):
            if len(block) != expected_bands:
                raise ValueError(
                    f"K-point {idx + 1} in {bands_path} has {len(block)} bands, expected {expected_bands}"
                )

    eigs_arr = np.asarray(kpt_eigs, dtype=np.float64)
    weights_arr = np.asarray(kpt_weights, dtype=np.float64)
    w_sum = float(weights_arr.sum())
    if w_sum > 0.0:
        weights_arr = weights_arr / w_sum
    return eigs_arr, weights_arr, fermi_ha


def _aggregate_atomic_pdos(
    pdos_path: Path,
    atoms_species: list[str],
    eigs_ha: np.ndarray,
    kpt_weights: np.ndarray,
    fermi_ha: float | None = None,
    fermi_reference: bool = True,
    no_logit: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate orbital PDOS weights to per-atom k-point-weighted arrays.

    Args:
        pdos_path: Path to ``.pdos_bin`` or ``.pdos_weights``.
        atoms_species: Ordered list of element symbols from ``.castep``.
        eigs_ha: Eigenvalues in Hartree of shape ``[N_kpts, N_bands]``.
        kpt_weights: Normalized k-point weights of shape ``[N_kpts]``.
        no_logit: If True, store raw physical weights instead of logit-transformed weights.

    Returns:
        Tuple ``(flat_eigs_ev, flat_atom_weights)`` with shapes ``[N_kpts * N_bands]``
        and ``[N_atoms, N_kpts * N_bands]`` (float32).
    """
    if pdos_path.suffix == ".pdos_weights":
        pdos_data = parse_castep_pdos_weights(pdos_path)
    else:
        pdos_data = castepxbin.read_pdos_bin(str(pdos_path))

    # Shape: [N_orb, N_bands, N_kpts, N_spins]
    weights = np.asarray(pdos_data["pdos_weights"], dtype=np.float64)
    ions = np.asarray(pdos_data["ion"], dtype=np.int64)
    species_indices = np.asarray(pdos_data["species"], dtype=np.int64)

    unique_species: list[str] = []
    for sym in atoms_species:
        if sym not in unique_species:
            unique_species.append(sym)
    species_map = {
        sym: [i for i, s in enumerate(atoms_species) if s == sym] for sym in unique_species
    }

    orb_to_atom = np.empty(weights.shape[0], dtype=np.int64)
    for orb_idx in range(weights.shape[0]):
        sym = unique_species[int(species_indices[orb_idx]) - 1]
        ion_idx = int(ions[orb_idx]) - 1
        orb_to_atom[orb_idx] = species_map[sym][ion_idx]

    n_kpts_pdos = weights.shape[2]
    n_bands_pdos = weights.shape[1]
    n_kpts = min(eigs_ha.shape[0], n_kpts_pdos)
    n_bands = min(eigs_ha.shape[1], n_bands_pdos)

    # Renormalize k-point weights if truncated
    kw = kpt_weights[:n_kpts].copy()
    kw = kw / float(kw.sum())

    num_atoms = len(atoms_species)
    atom_weights_k = np.zeros((num_atoms, n_kpts, n_bands), dtype=np.float64)
    # Sum orbital projections per atom for each k-point (spin channel 0)
    spin0 = weights[:, :n_bands, :n_kpts, 0]  # [N_orb, N_bands, N_kpts]
    spin0_kn = np.transpose(spin0, (0, 2, 1))  # [N_orb, N_kpts, N_bands]
    np.add.at(atom_weights_k, orb_to_atom, spin0_kn)

    # Apply k-point weights so integral over all (k, band) equals exact valence count
    atom_weights_k *= kw[None, :, None]

    eigs_slice = eigs_ha[:n_kpts, :n_bands]
    if fermi_reference and fermi_ha is not None:
        eigs_slice = eigs_slice - fermi_ha

    flat_eigs_ev = (eigs_slice.reshape(-1) * HARTREE_TO_EV).astype(np.float32)
    flat_weights = atom_weights_k.reshape(num_atoms, n_kpts * n_bands).astype(np.float32)

    if not no_logit:
        flat_weights = transform_weights_to_logit(flat_weights).astype(np.float32)

    return flat_eigs_ev, flat_weights


def discover_castep_files(spec: SourceSpec) -> list[Path]:
    """Discover ``.castep`` files under ``spec.root_dir``, skipping excluded subpaths."""
    if not spec.root_dir.exists():
        logger.warning("Source directory not found: %s", spec.root_dir)
        return []

    iterator = spec.root_dir.rglob("*.castep") if spec.recursive else spec.root_dir.glob("*.castep")
    paths = [
        p
        for p in iterator
        if p.is_file() and not any(part in EXCLUDED_PATH_PARTS for part in p.parts)
    ]
    return sorted(paths, key=lambda p: _natural_sort_key(str(p)))


def _find_pdos_file(castep_path: Path) -> Path | None:
    """Return matching ``.pdos_weights`` or ``.pdos_bin`` sibling file if present."""
    for ext in (".pdos_weights", ".pdos_bin"):
        candidate = castep_path.with_suffix(ext)
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return None


def homologize_dataset(
    name: str,
    sources: list[SourceSpec],
    out_db: Path,
    refs_path: Path,
    phase: str,
    require_ldos: bool = True,
    require_forces: bool = True,
    fermi_reference: bool = True,
    no_logit: bool = False,
    strict_dft_match: bool = True,
) -> DatasetReport:
    """Extract, audit, homologize, and write a unified OrbDOS SQLite database.

    Args:
        name: Logical dataset name (e.g. ``"cellulose"``, ``"bismuth"``).
        sources: Ordered list of ``SourceSpec`` directories to combine.
        out_db: Output ASE SQLite database path.
        refs_path: Output JSON path for ridge-fitted atomic reference energies.
        phase: Phase label stored in every ASE row's key-value pairs.
        require_ldos: Skip frames missing ``.bands`` or ``.pdos_bin``/``.pdos_weights``.
        require_forces: Skip frames missing Cartesian forces.
        no_logit: Store physical orbital weights instead of logit-transformed weights.
        strict_dft_match: Raise ``ValueError`` if functional/cutoff/pseudopotentials
            differ across accepted frames in this dataset.

    Returns:
        Populated ``DatasetReport`` with full counts and audit metadata.
    """
    report = DatasetReport(
        name=name,
        out_db=str(out_db),
        refs_path=str(refs_path),
        phase=phase,
    )
    rejection_counter: Counter[str] = Counter()
    source_counter: Counter[str] = Counter()
    atom_counter: Counter[str] = Counter()
    kpt_counter: Counter[str] = Counter()
    dft_counter: Counter[tuple[str | None, float | None, bool, tuple[str, ...]]] = Counter()

    records: list[tuple[Atoms, dict[str, Any], dict[str, Any]]] = []
    seen_sources: set[str] = set()

    for spec in sources:
        castep_files = discover_castep_files(spec)
        logger.info("[%s:%s] Discovered %d .castep files", name, spec.run_label, len(castep_files))

        for castep_path in castep_files:
            report.total_scanned += 1
            bands_path = castep_path.with_suffix(".bands")
            pdos_path = _find_pdos_file(castep_path)
            has_electronic = bands_path.is_file() and bands_path.stat().st_size > 0 and pdos_path is not None

            if require_ldos and not has_electronic:
                rejection_counter["missing_bands_or_pdos"] += 1
                continue

            try:
                frame = parse_castep_file(castep_path)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed parsing %s: %s", castep_path, exc)
                rejection_counter["castep_parse_error"] += 1
                continue

            if frame["energy"] is None or len(frame["species"]) == 0 or frame["lattice"].shape != (3, 3):
                rejection_counter["incomplete_scf_or_geometry"] += 1
                continue

            if require_forces and frame["forces"].shape != (len(frame["species"]), 3):
                rejection_counter["missing_forces"] += 1
                continue

            meta = extract_dft_metadata(castep_path)
            data_payload: dict[str, Any] = {}
            n_kpts = max(meta.num_kpoints, 1)
            fermi_ev: float | None = None

            if has_electronic and pdos_path is not None:
                try:
                    eigs_ha, kpt_weights, fermi_ha = parse_castep_bands_multik(bands_path)
                    if fermi_ha is not None:
                        fermi_ev = float(fermi_ha * HARTREE_TO_EV)
                    flat_eigs_ev, flat_weights = _aggregate_atomic_pdos(
                        pdos_path=pdos_path,
                        atoms_species=frame["species"],
                        eigs_ha=eigs_ha,
                        kpt_weights=kpt_weights,
                        fermi_ha=fermi_ha,
                        fermi_reference=fermi_reference,
                        no_logit=no_logit,
                    )
                    n_kpts = int(eigs_ha.shape[0])
                    data_payload["eigenvalues"] = flat_eigs_ev
                    data_payload["weights"] = flat_weights
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed parsing electronic files for %s: %s", castep_path, exc)
                    rejection_counter["electronic_parse_error"] += 1
                    continue

            atoms = Atoms(
                symbols=frame["species"],
                positions=frame["positions"],
                cell=frame["lattice"],
                pbc=True,
            )
            atoms.info["charge"] = 0.0
            atoms.info["spin"] = 1.0
            calc_kwargs: dict[str, Any] = {
                "energy": float(frame["energy"]),
                "forces": frame["forces"],
            }
            if frame.get("stress") is not None:
                calc_kwargs["stress"] = frame["stress"]
                report.frames_with_stress += 1
            atoms.calc = SinglePointCalculator(atoms=atoms, **calc_kwargs)

            source_id = f"{spec.run_label}_{castep_path.stem}"
            if source_id in seen_sources:
                rel_tag = "_".join(castep_path.relative_to(spec.root_dir).with_suffix("").parts)
                source_id = f"{spec.run_label}_{rel_tag}"
            seen_sources.add(source_id)

            kvp: dict[str, Any] = {
                "phase": phase,
                "source": source_id,
                "source_run": spec.run_label,
                "kpoints": n_kpts,
                "charge": 0.0,
                "spin": 1.0,
            }
            if fermi_ev is not None:
                kvp["fermi_energy_ev"] = fermi_ev
            records.append((atoms, kvp, data_payload))

            report.accepted += 1
            if data_payload:
                report.frames_with_ldos += 1
            source_counter[spec.run_label] += 1
            atom_counter[str(len(atoms))] += 1
            kpt_counter[str(n_kpts)] += 1
            dft_counter[(meta.xc_functional, meta.cutoff_ev, meta.soc_enabled, meta.pseudopotentials)] += 1

    report.rejected = report.total_scanned - report.accepted
    report.rejection_reasons = dict(rejection_counter)
    report.source_run_counts = dict(source_counter)
    report.atom_count_distribution = dict(sorted(atom_counter.items(), key=lambda kv: int(kv[0])))
    report.kpoint_distribution = dict(sorted(kpt_counter.items(), key=lambda kv: int(kv[0])))
    report.dft_fingerprints = [
        {
            "xc_functional": fp[0],
            "cutoff_ev": fp[1],
            "soc_enabled": fp[2],
            "pseudopotentials": list(fp[3]),
            "count": count,
        }
        for fp, count in dft_counter.most_common()
    ]

    if strict_dft_match and len(dft_counter) > 1:
        raise ValueError(
            f"DFT level-of-theory mismatch detected in '{name}': {report.dft_fingerprints}"
        )

    if not records:
        raise ValueError(f"No valid frames extracted for dataset '{name}'")

    write_ase_database(out_db, records, append=False)
    refs = fit_reference_energies(out_db)
    refs_path.parent.mkdir(parents=True, exist_ok=True)
    refs_path.write_text(json.dumps(refs, indent=2) + "\n", encoding="utf-8")
    report.reference_energies_ev = refs

    logger.info(
        "[%s] Wrote %d frames (rejected %d) -> %s | refs=%s",
        name,
        report.accepted,
        report.rejected,
        out_db,
        refs,
    )
    return report


def merge_universal_ldos_db(
    db_specs: list[tuple[str, Path]],
    out_db: Path,
) -> dict[str, Any]:
    """Merge multiple Fermi-referenced OrbDOS SQLite databases into one universal LDOS DB.

    Each input database's rows are tagged with ``phase=<material_label>`` so
    stratified splitting and phase-balanced sampling weight every material equally.

    Args:
        db_specs: Ordered ``(material_label, db_path)`` pairs to merge.
        out_db: Destination ASE SQLite database path.

    Returns:
        Summary dictionary with per-material and total frame counts.
    """
    out_db.parent.mkdir(parents=True, exist_ok=True)
    if out_db.exists():
        out_db.unlink()

    dst = ase.db.connect(str(out_db))
    counts: dict[str, int] = {}
    elements: set[str] = set()
    total = 0

    for label, src_path in db_specs:
        if not src_path.is_file():
            raise FileNotFoundError(f"Source database not found: {src_path}")
        src = ase.db.connect(str(src_path))
        n_copied = 0
        for row in src.select():
            atoms = row.toatoms()
            kvp = dict(row.key_value_pairs)
            kvp["original_phase"] = kvp.get("phase", label)
            kvp["phase"] = label
            kvp["material"] = label
            data_payload = dict(row.data) if row.data else None
            dst.write(atoms, key_value_pairs=kvp, data=data_payload)
            elements.update(atoms.get_chemical_symbols())
            n_copied += 1
        counts[label] = n_copied
        total += n_copied
        logger.info("[universal] Merged %d frames from %s (phase=%s)", n_copied, src_path, label)

    return {
        "out_db": str(out_db),
        "total_frames": total,
        "material_counts": counts,
        "elements": sorted(elements),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for dataset homologization."""
    parser = argparse.ArgumentParser(
        description="Extract, audit, and homologize CASTEP cellulose and bismuth runs for OrbDOS."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["cellulose", "bismuth", "universal", "universal_89"],
        default=["cellulose", "bismuth"],
        help="Which datasets to homologize or merge (default: cellulose bismuth)",
    )
    parser.add_argument(
        "--castep-root",
        type=Path,
        default=Path("castep_runs"),
        help="Root directory containing downloaded CASTEP runs (default: castep_runs)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Output directory for SQLite databases and audit report (default: data)",
    )
    parser.add_argument(
        "--configs-dir",
        type=Path,
        default=Path("configs"),
        help="Output directory for fitted reference energy JSONs (default: configs)",
    )
    parser.add_argument(
        "--no-logit",
        action="store_true",
        help="Store raw physical PDOS weights instead of logit-transformed weights",
    )
    parser.add_argument(
        "--allow-dft-mismatch",
        action="store_true",
        help="Log instead of raising if DFT settings differ within a dataset",
    )
    return parser


def main() -> None:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = build_arg_parser().parse_args()
    reports: dict[str, Any] = {}

    if "cellulose" in args.datasets:
        cell_report = homologize_dataset(
            name="cellulose",
            sources=[
                SourceSpec("run1", args.castep_root / "cellulose" / "run1" / "pdos_results", recursive=False),
                SourceSpec("run2", args.castep_root / "cellulose" / "run2", recursive=True),
            ],
            out_db=args.data_dir / "cellulose.db",
            refs_path=args.configs_dir / "cellulose_refs.json",
            phase="cellulose",
            no_logit=args.no_logit,
            strict_dft_match=not args.allow_dft_mismatch,
        )
        reports["cellulose"] = asdict(cell_report)

    if "bismuth" in args.datasets:
        bi_report = homologize_dataset(
            name="bismuth",
            sources=[
                SourceSpec("bismuth_soc", args.castep_root / "bismuth_soc" / "results", recursive=False),
            ],
            out_db=args.data_dir / "bismuth.db",
            refs_path=args.configs_dir / "bismuth_refs.json",
            phase="liquid",
            no_logit=args.no_logit,
            strict_dft_match=not args.allow_dft_mismatch,
        )
        reports["bismuth"] = asdict(bi_report)

    if "universal" in args.datasets:
        reports["universal"] = merge_universal_ldos_db(
            db_specs=[
                ("cellulose", args.data_dir / "cellulose.db"),
                ("bismuth", args.data_dir / "bismuth.db"),
            ],
            out_db=args.data_dir / "universal_ldos.db",
        )

    if "universal_89" in args.datasets:
        reports["universal_89"] = merge_universal_ldos_db(
            db_specs=[
                ("mp_dos", args.data_dir / "mp_dos.db"),
                ("cellulose", args.data_dir / "cellulose.db"),
                ("bismuth", args.data_dir / "bismuth.db"),
            ],
            out_db=args.data_dir / "universal_ldos_89.db",
        )

    report_path = args.data_dir / "homologization_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    logger.info("Saved homologization audit report to %s", report_path)


if __name__ == "__main__":
    main()
