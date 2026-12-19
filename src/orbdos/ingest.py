"""Multi-format DFT/atomistic data ingestion and reference energy fitting for OrbDOS.

Supports:
  - CASTEP (.castep + optional .bands / .pdos_bin)
  - VASP (vasprun.xml, OUTCAR)
  - Extended XYZ (.xyz / .extxyz) and ASE trajectories (.traj)
  - Merging existing ASE SQLite databases (.db) with explicit phase tagging
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import re
import struct
from collections import Counter
from pathlib import Path
from typing import Any

import ase
import ase.data
import ase.db
import ase.io
import ase.units
import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

logger = logging.getLogger(__name__)

HARTREE_TO_EV: float = 27.211386245988


def _natural_sort_key(text: str) -> list[int | str]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def transform_weights_to_logit(weights: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Transform orbital weights in [0, 1] into logit space."""
    clipped = np.clip(weights, eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def parse_castep_file(filename: str | Path) -> dict[str, Any]:
    """Parse lattice, species, positions, energy, forces, and stress from a ``.castep`` file.

    When multiple SCF blocks are present (e.g. from finite basis set correction),
    prefers the ``Total energy corrected for finite basis set`` value and otherwise
    uses the final ``Final energy, E`` entry rather than the first sub-cutoff block.
    Stress is converted from CASTEP GPa into ASE Voigt ``eV/A^3`` order
    ``[xx, yy, zz, yz, xz, xy]``.
    """
    with open(filename, encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    lattice: list[list[float]] = []
    species: list[str] = []
    coords_frac: list[list[float]] = []
    forces: list[list[float]] = []
    stress_rows: list[list[float]] = []
    mulliken_spins: list[float] = []
    final_energy: float | None = None
    corrected_energy: float | None = None
    fermi_energy_ev: float | None = None

    reading_lattice = False
    reading_positions = False
    reading_forces = False
    reading_stress = False
    reading_mulliken = False

    for line in lines:
        clean = re.sub(r"\\", "", line).strip()

        if "Total energy corrected for finite basis set" in clean:
            energy_match = re.search(r"=\s+(-?\d+\.\d+)", clean)
            if energy_match:
                corrected_energy = float(energy_match.group(1))
        elif "Final energy, E" in clean:
            energy_match = re.search(r"=\s+(-?\d+\.\d+)", clean)
            if energy_match:
                final_energy = float(energy_match.group(1))
        elif "Fermi energy for spin" in clean or "Fermi energy" in clean and "eV" in clean:
            fermi_match = re.search(r"(-?\d+\.\d+)\s*eV", clean)
            if fermi_match:
                fermi_energy_ev = float(fermi_match.group(1))

        if "Atomic Populations (Mulliken)" in clean:
            reading_mulliken = True
            mulliken_spins = []
            continue
        if reading_mulliken:
            if not clean or "======" in clean:
                if mulliken_spins:
                    reading_mulliken = False
                continue
            if "Species" in clean or "------" in clean:
                continue
            parts = clean.split()
            # Spin-polarized Mulliken table ends with "... Charge(e)  Spin(hbar/2)" (8+ cols)
            if len(parts) >= 8 and parts[1].isdigit():
                try:
                    mulliken_spins.append(float(parts[-1]))
                except ValueError:
                    pass
            elif len(parts) < 5:
                reading_mulliken = False

        if "Real Lattice(A)" in clean:
            reading_lattice = True
            continue
        if reading_lattice:
            parts = clean.split()
            if len(parts) >= 3 and len(lattice) < 3:
                lattice.append([float(x) for x in parts[:3]])
            elif len(lattice) == 3:
                reading_lattice = False

        if "Fractional coordinates of atoms" in clean:
            reading_positions = True
            continue
        if reading_positions:
            if "x---" in clean or "Element" in clean:
                continue
            if "xxxxxxxxxx" in clean or "No user defined" in clean:
                reading_positions = False
                continue
            parts = clean.replace("x", "").split()
            if len(parts) >= 5:
                species.append(parts[0])
                coords_frac.append([float(parts[2]), float(parts[3]), float(parts[4])])

        if "Cartesian components (eV/A)" in clean:
            reading_forces = True
            forces = []
            continue
        if reading_forces:
            if "---" in clean or "x  y  z" in clean:
                continue
            if "*" not in clean:
                reading_forces = False
                continue
            parts = clean.replace("*", "").split()
            if len(parts) >= 4:
                forces.append([float(parts[-3]), float(parts[-2]), float(parts[-1])])

        if "Cartesian components (GPa)" in clean:
            reading_stress = True
            stress_rows = []
            continue
        if reading_stress:
            if "Pressure:" in clean or (len(stress_rows) == 3):
                reading_stress = False
                continue
            if "---" in clean or "x" in clean.split()[:2] and len(clean.replace("*", "").split()) < 4:
                continue
            if "*" not in clean:
                reading_stress = False
                continue
            parts = clean.replace("*", "").split()
            if len(parts) == 4 and parts[0] in {"x", "y", "z"}:
                stress_rows.append([float(parts[1]), float(parts[2]), float(parts[3])])

    total_energy = corrected_energy if corrected_energy is not None else final_energy
    lattice_np = np.asarray(lattice, dtype=np.float64)
    coords_np = np.asarray(coords_frac, dtype=np.float64)
    positions_abs = coords_np @ lattice_np
    forces_np = np.asarray(forces, dtype=np.float64)

    stress_voigt: np.ndarray | None = None
    if len(stress_rows) == 3:
        stress_3x3 = np.asarray(stress_rows, dtype=np.float64) * ase.units.GPa
        stress_voigt = stress_3x3.reshape(9)[[0, 4, 8, 5, 2, 1]]

    magmoms_np: np.ndarray | None = None
    if len(mulliken_spins) == len(species) and len(species) > 0:
        magmoms_np = np.asarray(mulliken_spins, dtype=np.float32)

    return {
        "energy": total_energy,
        "lattice": lattice_np,
        "species": species,
        "positions": positions_abs,
        "forces": forces_np,
        "stress": stress_voigt,
        "magmoms": magmoms_np,
        "fermi_energy_ev": fermi_energy_ev,
    }


def parse_castep_bands(filename: str | Path) -> np.ndarray:
    """Parse Kohn-Sham eigenvalues (in Hartree) from a CASTEP ``.bands`` file."""
    with open(filename, encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    num_eigenvalues: int | None = None
    eigenvalues: list[float] = []
    reading = False

    for line in lines:
        clean = re.sub(r"\\", "", line).strip()
        if "Number of eigenvalues" in clean:
            match = re.search(r"Number of eigenvalues\s+(\d+)", clean)
            if match:
                num_eigenvalues = int(match.group(1))
        if "Spin component 1" in clean:
            if num_eigenvalues is not None and len(eigenvalues) >= num_eigenvalues:
                break
            reading = True
            continue
        if reading:
            if "K-point" in clean or not clean:
                if num_eigenvalues is not None and len(eigenvalues) >= num_eigenvalues:
                    break
                continue
            try:
                eigenvalues.append(float(clean))
                if num_eigenvalues is not None and len(eigenvalues) >= num_eigenvalues:
                    break
            except ValueError:
                continue

    return np.asarray(eigenvalues, dtype=np.float64)


def parse_castep_bands_full(filename: str | Path) -> dict[str, Any]:
    """Parse all k-points, spin channels, k-point weights, and Fermi energy from a CASTEP ``.bands`` file.

    Returns:
        Dictionary with:
          - ``eigenvalues``: ``[n_kpts, n_spins, n_bands]`` float64 array in Hartree.
          - ``kpt_weights``: ``[n_kpts]`` float64 array of normalized k-point weights.
          - ``fermi_energy_ha``: Optional Fermi energy in Hartree (mean of spin channels if 2).
          - ``num_spins``: Number of spin channels (1 or 2).
    """
    with open(filename, encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    num_kpoints = 1
    num_spins = 1
    num_eigs = 0
    fermi_vals: list[float] = []

    kpt_weights: list[float] = []
    # list of [spin_1_list, spin_2_list?] per k-point
    kpt_eigs: list[list[list[float]]] = []
    cur_kpt: int = -1
    cur_spin: int = -1

    for line in lines:
        clean = re.sub(r"\\", "", line).strip()
        if not clean:
            continue
        if clean.startswith("Number of k-points"):
            num_kpoints = int(clean.split()[-1])
        elif clean.startswith("Number of spin components"):
            num_spins = int(clean.split()[-1])
        elif clean.startswith("Number of eigenvalues"):
            num_eigs = int(clean.split()[-1])
        elif "Fermi energy" in clean and "atomic units" in clean:
            nums = re.findall(r"-?\d+\.\d+(?:[eEdD][+-]?\d+)?", clean)
            fermi_vals = [float(x.replace("D", "E").replace("d", "e")) for x in nums]
        elif clean.startswith("K-point"):
            parts = clean.split()
            weight = float(parts[-1]) if len(parts) >= 6 else 1.0
            kpt_weights.append(weight)
            kpt_eigs.append([[] for _ in range(num_spins)])
            cur_kpt = len(kpt_eigs) - 1
            cur_spin = -1
        elif clean.startswith("Spin component"):
            cur_spin = int(clean.split()[-1]) - 1
        elif cur_kpt >= 0 and cur_spin >= 0:
            try:
                kpt_eigs[cur_kpt][cur_spin].append(float(clean))
            except ValueError:
                pass

    n_k = len(kpt_eigs) or num_kpoints
    n_b = num_eigs or (len(kpt_eigs[0][0]) if kpt_eigs and kpt_eigs[0] else 0)
    eigs_arr = np.zeros((n_k, num_spins, n_b), dtype=np.float64)
    for ik, spin_lists in enumerate(kpt_eigs):
        for ispin, vals in enumerate(spin_lists):
            n_copy = min(len(vals), n_b)
            eigs_arr[ik, ispin, :n_copy] = vals[:n_copy]

    w_arr = np.asarray(kpt_weights, dtype=np.float64) if kpt_weights else np.ones((n_k,), dtype=np.float64)
    w_sum = float(w_arr.sum())
    if w_sum > 0.0:
        w_arr = w_arr / w_sum

    fermi_ha = float(np.mean(fermi_vals)) if fermi_vals else None
    return {
        "eigenvalues": eigs_arr,
        "kpt_weights": w_arr,
        "fermi_energy_ha": fermi_ha,
        "num_spins": num_spins,
    }


def parse_castep_pdos_weights(filename: str | Path) -> dict[str, Any]:
    """Parse a CASTEP binary ``.pdos_weights`` file (big-endian Fortran unformatted).

    CASTEP ``task : SinglePoint`` writes ``.pdos_weights`` (omitting the two-record
    ``fversion``/``fheader`` preamble of ``Spectral`` ``.pdos_bin``). Returns the
    same dictionary schema as ``castepxbin.read_pdos_bin``.

    Args:
        filename: Path to the ``.pdos_weights`` binary file.

    Returns:
        Dictionary containing ``species``, ``ion``, ``am_channel``, and
        ``pdos_weights`` of shape ``[num_popn_orb, max_eigenvalues, num_kpoints, num_spins]``.
    """
    with open(filename, "rb") as f:
        def _read_record(dtype: str) -> np.ndarray:
            hdr = f.read(4)
            if len(hdr) < 4:
                raise EOFError(f"Unexpected EOF reading record header in {filename}")
            n_bytes = struct.unpack(">i", hdr)[0]
            data = f.read(n_bytes)
            trl = struct.unpack(">i", f.read(4))[0]
            if n_bytes != trl:
                raise ValueError(f"Fortran record length mismatch ({n_bytes} != {trl}) in {filename}")
            return np.frombuffer(data, dtype=dtype)

        num_kpoints = int(_read_record(">i4")[0])
        num_spins = int(_read_record(">i4")[0])
        num_popn_orb = int(_read_record(">i4")[0])
        max_eigenvalues = int(_read_record(">i4")[0])
        species = _read_record(">i4").copy()
        ion = _read_record(">i4").copy()
        am_channel = _read_record(">i4").copy()

        weights = np.zeros(
            (num_popn_orb, max_eigenvalues, num_kpoints, num_spins),
            dtype=np.float64,
        )
        for ik in range(num_kpoints):
            # K-point header record: int32 index + 3x float64 fractional coords (28 bytes)
            hdr = f.read(4)
            n_bytes = struct.unpack(">i", hdr)[0]
            f.read(n_bytes)
            trl = struct.unpack(">i", f.read(4))[0]
            if n_bytes != trl:
                raise ValueError(f"K-point record mismatch ({n_bytes} != {trl}) in {filename}")

            for ispin in range(num_spins):
                _ = _read_record(">i4")  # spin index
                num_eigs = int(_read_record(">i4")[0])
                for ib in range(num_eigs):
                    weights[:, ib, ik, ispin] = _read_record(">f8")

    return {
        "species": species,
        "ion": ion,
        "am_channel": am_channel,
        "pdos_weights": weights,
    }


def _flatten_castep_spin_channel(
    weights: np.ndarray,
    eigs_all_ha: np.ndarray,
    kpt_w: np.ndarray,
    species_indices_pdos: np.ndarray,
    ions: np.ndarray,
    unique_species: list[str],
    species_map: dict[str, list[int]],
    num_atoms: int,
    spin_idx: int,
    fermi_shift_ev: float,
    no_logit: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate CASTEP orbital PDOS weights per atom across k-points for one spin channel."""
    num_bands = weights.shape[1]
    num_kpts = weights.shape[2]
    atom_w_k = np.zeros((num_atoms, num_kpts, num_bands), dtype=np.float32)
    for orb_idx in range(weights.shape[0]):
        sp_idx = int(species_indices_pdos[orb_idx]) - 1
        sym = unique_species[sp_idx]
        ion_idx = int(ions[orb_idx]) - 1
        atom_idx = species_map[sym][ion_idx]
        atom_w_k[atom_idx, :, :] += weights[orb_idx, :, :, spin_idx].T
    if num_kpts > 1:
        atom_w_k *= kpt_w[None, :, None].astype(np.float32)
    flat_w = atom_w_k.reshape(num_atoms, num_kpts * num_bands)
    spin_col = min(spin_idx, eigs_all_ha.shape[1] - 1)
    if num_kpts == 1 and eigs_all_ha.shape[0] >= 1:
        flat_eigs = eigs_all_ha[0, spin_col, :num_bands]
    else:
        flat_eigs = eigs_all_ha[:num_kpts, spin_col, :num_bands].reshape(-1)
    eigs_ev = (flat_eigs * HARTREE_TO_EV - fermi_shift_ev).astype(np.float32)
    if not no_logit and num_kpts == 1:
        flat_w = transform_weights_to_logit(flat_w).astype(np.float32)
    return eigs_ev, flat_w


def ingest_castep_dir(
    castep_dir: str | Path,
    phase: str = "default",
    pattern: str = "*.castep",
    no_logit: bool = False,
    require_ldos: bool = False,
    energy_is_per_atom: bool = False,
    fermi_align: bool = False,
) -> list[tuple[Atoms, dict[str, Any], dict[str, Any]]]:
    """Ingest a directory of CASTEP files (with optional ``.bands`` and ``.pdos_bin``)."""
    import castepxbin

    files = sorted(glob.glob(os.path.join(str(castep_dir), pattern)), key=_natural_sort_key)
    logger.info("Found %d CASTEP files matching %r in %s", len(files), pattern, castep_dir)

    records: list[tuple[Atoms, dict[str, Any], dict[str, Any]]] = []
    for castep_path in files:
        base = os.path.splitext(os.path.basename(castep_path))[0]
        folder = os.path.dirname(castep_path)
        bands_path = os.path.join(folder, f"{base}.bands")
        pdos_weights_path = os.path.join(folder, f"{base}.pdos_weights")
        pdos_bin_path = os.path.join(folder, f"{base}.pdos_bin")
        pdos_path = pdos_weights_path if os.path.isfile(pdos_weights_path) else pdos_bin_path

        has_electronic = os.path.isfile(bands_path) and os.path.isfile(pdos_path)
        if require_ldos and not has_electronic:
            logger.warning("Skipping %s: missing .bands or .pdos_weights/.pdos_bin", base)
            continue

        frame = parse_castep_file(castep_path)
        if frame["energy"] is None or len(frame["species"]) == 0:
            logger.warning("Skipping %s: incomplete energy/species", base)
            continue

        atoms = Atoms(
            symbols=frame["species"],
            positions=frame["positions"],
            cell=frame["lattice"],
            pbc=True,
        )
        energy_val = float(frame["energy"])
        if energy_is_per_atom:
            energy_val = energy_val / len(atoms)

        calc_kwargs: dict[str, Any] = {
            "energy": energy_val,
            "forces": frame["forces"],
        }
        if frame.get("stress") is not None:
            calc_kwargs["stress"] = frame["stress"]
        atoms.calc = SinglePointCalculator(atoms=atoms, **calc_kwargs)

        data_payload: dict[str, Any] = {}
        if frame.get("magmoms") is not None:
            data_payload["magmoms"] = frame["magmoms"]
            atoms.set_initial_magnetic_moments(frame["magmoms"])

        if has_electronic:
            bands_full = parse_castep_bands_full(bands_path)
            if pdos_path.endswith(".pdos_weights"):
                pdos_data = parse_castep_pdos_weights(pdos_path)
            else:
                pdos_data = castepxbin.read_pdos_bin(pdos_path)
            weights = pdos_data["pdos_weights"]  # [n_orb, n_bands, n_kpts, n_spins]
            ions = pdos_data["ion"]
            species_indices_pdos = pdos_data["species"]

            atoms_species = frame["species"]
            unique_species: list[str] = []
            for sym in atoms_species:
                if sym not in unique_species:
                    unique_species.append(sym)
            species_map = {
                s: [i for i, sym in enumerate(atoms_species) if sym == s] for s in unique_species
            }

            num_atoms = len(atoms_species)
            num_kpts = weights.shape[2]
            num_spins = weights.shape[3]

            eigs_all_ha = bands_full["eigenvalues"]  # [n_kpts, n_spins, n_bands]
            kpt_w = bands_full["kpt_weights"]
            if len(kpt_w) != num_kpts:
                kpt_w = np.full((num_kpts,), 1.0 / max(1, num_kpts), dtype=np.float64)

            fermi_shift_ev = 0.0
            if fermi_align:
                if bands_full["fermi_energy_ha"] is not None:
                    fermi_shift_ev = bands_full["fermi_energy_ha"] * HARTREE_TO_EV
                elif frame.get("fermi_energy_ev") is not None:
                    fermi_shift_ev = float(frame["fermi_energy_ev"])

            if num_spins == 2:
                eigs_up, w_up = _flatten_castep_spin_channel(
                    weights,
                    eigs_all_ha,
                    kpt_w,
                    species_indices_pdos,
                    ions,
                    unique_species,
                    species_map,
                    num_atoms,
                    0,
                    fermi_shift_ev,
                    no_logit,
                )
                eigs_dn, w_dn = _flatten_castep_spin_channel(
                    weights,
                    eigs_all_ha,
                    kpt_w,
                    species_indices_pdos,
                    ions,
                    unique_species,
                    species_map,
                    num_atoms,
                    1,
                    fermi_shift_ev,
                    no_logit,
                )
                data_payload["eigenvalues_up"] = eigs_up
                data_payload["weights_up"] = w_up
                data_payload["eigenvalues_down"] = eigs_dn
                data_payload["weights_down"] = w_dn
                data_payload["eigenvalues"] = eigs_up
                data_payload["weights"] = w_up
            else:
                eigs_ev, flat_w = _flatten_castep_spin_channel(
                    weights,
                    eigs_all_ha,
                    kpt_w,
                    species_indices_pdos,
                    ions,
                    unique_species,
                    species_map,
                    num_atoms,
                    0,
                    fermi_shift_ev,
                    no_logit,
                )
                data_payload["eigenvalues"] = eigs_ev
                data_payload["weights"] = flat_w

        kvp = {"phase": phase, "source": base}
        records.append((atoms, kvp, data_payload))

    return records


def _extract_electronic_payload(atoms: Atoms) -> dict[str, Any]:
    """Extract optional electronic structure arrays from ``atoms.info`` / ``atoms.arrays``."""
    payload: dict[str, Any] = {}
    for eig_key in ("eigenvalues", "eigen_energies"):
        if eig_key in atoms.info:
            raw_eigs = atoms.info[eig_key]
            if isinstance(raw_eigs, str):
                payload["eigenvalues"] = np.fromstring(raw_eigs, sep=" ", dtype=np.float32)
            else:
                payload["eigenvalues"] = np.asarray(raw_eigs, dtype=np.float32)
            break

    for w_key in ("weights", "eigen_weights"):
        if w_key in atoms.arrays:
            payload["weights"] = np.asarray(atoms.arrays[w_key], dtype=np.float32)
            break

    for ldos_key in ("ldos", "pdos", "pdos_grid"):
        if ldos_key in atoms.arrays:
            payload["ldos"] = np.asarray(atoms.arrays[ldos_key], dtype=np.float32)
            break

    for spin_key in ("ldos_up", "ldos_down", "weights_up", "weights_down"):
        if spin_key in atoms.arrays:
            payload[spin_key] = np.asarray(atoms.arrays[spin_key], dtype=np.float32)
    for eig_spin_key in ("eigenvalues_up", "eigenvalues_down"):
        if eig_spin_key in atoms.info:
            raw = atoms.info[eig_spin_key]
            payload[eig_spin_key] = (
                np.fromstring(raw, sep=" ", dtype=np.float32)
                if isinstance(raw, str)
                else np.asarray(raw, dtype=np.float32)
            )

    if "magmoms" in atoms.arrays:
        payload["magmoms"] = np.asarray(atoms.arrays["magmoms"], dtype=np.float32)
    elif atoms.calc is not None and "magmoms" in getattr(atoms.calc, "results", {}):
        payload["magmoms"] = np.asarray(atoms.calc.results["magmoms"], dtype=np.float32)
    elif atoms.has("initial_magmoms"):
        init_m = np.asarray(atoms.get_initial_magnetic_moments(), dtype=np.float32)
        if np.any(np.abs(init_m) > 0.0):
            payload["magmoms"] = init_m

    return payload


def ingest_ase_source(
    input_path: str | Path,
    phase: str = "default",
    fmt: str | None = None,
) -> list[tuple[Atoms, dict[str, Any], dict[str, Any]]]:
    """Ingest VASP, Extended XYZ, trajectory, or existing ASE SQLite ``.db`` files."""
    path_str = str(input_path)
    records: list[tuple[Atoms, dict[str, Any], dict[str, Any]]] = []

    if path_str.endswith(".db") and (fmt is None or fmt == "db"):
        src_db = ase.db.connect(path_str)
        for row in src_db.select():
            atoms = row.toatoms()
            row_phase = str(row.get("phase", phase))
            data_payload = dict(row.data) if hasattr(row, "data") and row.data else {}
            kvp = {"phase": row_phase, "source": Path(path_str).stem}
            records.append((atoms, kvp, data_payload))
        return records

    frames = ase.io.read(path_str, index=":", format=fmt)
    if isinstance(frames, Atoms):
        frames = [frames]

    source_name = Path(path_str).stem
    for idx, atoms in enumerate(frames):
        # Ensure calculator holds energy/forces/stress if stored in info/arrays
        if atoms.calc is None:
            energy = atoms.info.get("energy", atoms.info.get("REF_energy"))
            forces = atoms.arrays.get("forces", atoms.arrays.get("REF_forces"))
            stress = atoms.info.get("stress", atoms.info.get("REF_stress"))
            calc_kwargs: dict[str, Any] = {}
            if energy is not None:
                calc_kwargs["energy"] = float(energy)
            if forces is not None:
                calc_kwargs["forces"] = np.asarray(forces, dtype=np.float64)
            if stress is not None:
                calc_kwargs["stress"] = np.asarray(stress, dtype=np.float64)
            if calc_kwargs:
                atoms.calc = SinglePointCalculator(atoms=atoms, **calc_kwargs)

        row_phase = str(atoms.info.get("phase", phase))
        data_payload = _extract_electronic_payload(atoms)
        kvp = {"phase": row_phase, "source": f"{source_name}_{idx}"}
        records.append((atoms, kvp, data_payload))

    return records


def write_ase_database(
    db_path: str | Path,
    records: list[tuple[Atoms, dict[str, Any], dict[str, Any]]],
    append: bool = False,
) -> int:
    """Write or append atomistic records into an ASE SQLite database."""
    out = Path(db_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not append:
        out.unlink()

    db = ase.db.connect(str(out))
    for atoms, kvp, data_payload in records:
        db.write(atoms, key_value_pairs=kvp, data=data_payload or None)
    return len(records)


def fit_reference_energies(
    db_path: str | Path,
    ridge_alpha: float = 1e-6,
) -> dict[str, float]:
    """Fit linear per-element atomic reference energies ``E0`` via ridge regression.

    Solves ``min_E0 || N @ E0 - E_total ||_2^2 + alpha || E0 ||_2^2`` where
    ``N[i, s]`` is the atom count of species ``s`` in structure ``i``.

    Args:
        db_path: Path to the ASE SQLite database.
        ridge_alpha: Small L2 regularization to stabilize collinear stoichiometries.

    Returns:
        Mapping from chemical symbol (e.g. ``"Bi"``, ``"H"``, ``"O"``) to reference energy (eV).
    """
    db = ase.db.connect(str(db_path))
    species_counts: list[Counter[str]] = []
    energies: list[float] = []
    all_symbols: set[str] = set()

    for row in db.select():
        if row.get("energy") is None:
            continue
        symbols = row.symbols
        counts = Counter(symbols)
        species_counts.append(counts)
        all_symbols.update(counts.keys())
        energies.append(float(row.energy))

    if not energies:
        raise ValueError(f"No structures with energy found in {db_path}")

    sorted_symbols = sorted(all_symbols, key=lambda s: ase.data.atomic_numbers[s])
    sym_to_col = {s: j for j, s in enumerate(sorted_symbols)}

    design = np.zeros((len(energies), len(sorted_symbols)), dtype=np.float64)
    for i, counts in enumerate(species_counts):
        for sym, cnt in counts.items():
            design[i, sym_to_col[sym]] = float(cnt)

    y = np.asarray(energies, dtype=np.float64)
    gram = design.T @ design + ridge_alpha * np.eye(len(sorted_symbols), dtype=np.float64)
    rhs = design.T @ y
    e0_vals = np.linalg.solve(gram, rhs)

    refs = {sym: float(val) for sym, val in zip(sorted_symbols, e0_vals, strict=True)}
    logger.info("Fitted atomic reference energies (eV): %s", refs)
    return refs


def main() -> None:
    """CLI entrypoint for ``orbdos-ingest``."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Ingest CASTEP, VASP, extxyz, or ASE .db into OrbDOS SQLite DB.")
    parser.add_argument("--input", required=True, help="Input file (extxyz/VASP/db) or directory (CASTEP)")
    parser.add_argument("--out-db", required=True, help="Output ASE SQLite database path")
    parser.add_argument(
        "--backend",
        choices=["auto", "castep", "ase"],
        default="auto",
        help="Ingestion backend (auto detects CASTEP dir vs ASE-readable file)",
    )
    parser.add_argument("--format", default=None, help="Explicit ASE format override (e.g. extxyz, vasp-out, vasp-xml)")
    parser.add_argument("--phase", default="default", help="Phase metadata label (e.g. crystalline, amorphous, liquid)")
    parser.add_argument("--pattern", default="*.castep", help="Glob pattern for CASTEP directory ingestion")
    parser.add_argument("--no-logit", action="store_true", help="Store raw CASTEP PDOS weights instead of logits")
    parser.add_argument("--require-ldos", action="store_true", help="Skip CASTEP frames missing .bands/.pdos_bin")
    parser.add_argument("--append", action="store_true", help="Append to existing output database")
    parser.add_argument("--fit-refs", default=None, help="Optional JSON output path to fit & save E0 reference energies")
    args = parser.parse_args()

    backend = args.backend
    if backend == "auto":
        backend = "castep" if os.path.isdir(args.input) else "ase"

    if backend == "castep":
        records = ingest_castep_dir(
            args.input,
            phase=args.phase,
            pattern=args.pattern,
            no_logit=args.no_logit,
            require_ldos=args.require_ldos,
        )
    else:
        records = ingest_ase_source(args.input, phase=args.phase, fmt=args.format)

    written = write_ase_database(args.out_db, records, append=args.append)
    logger.info("Wrote %d structures (phase=%s) to %s", written, args.phase, args.out_db)

    if args.fit_refs:
        refs = fit_reference_energies(args.out_db)
        ref_path = Path(args.fit_refs)
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        with ref_path.open("w", encoding="utf-8") as f:
            json.dump(refs, f, indent=2)
        logger.info("Saved fitted reference energies to %s", ref_path)


if __name__ == "__main__":
    main()
