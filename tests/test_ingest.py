"""Unit tests for multi-format ingestion, phase tagging, and E0 reference fitting."""

import struct
from pathlib import Path

import ase
import ase.io
import ase.units
import numpy as np
import pytest
from ase.calculators.singlepoint import SinglePointCalculator

from orbdos.data import get_phase_labels, load_custom_reference_energies, reference_dict_to_tensor
from orbdos.ingest import (
    fit_reference_energies,
    ingest_ase_source,
    parse_castep_file,
    parse_castep_pdos_weights,
    write_ase_database,
)


def _make_frame(symbols: str, cell_len: float, energy: float) -> ase.Atoms:
    n = len(ase.Atoms(symbols))
    positions = np.arange(n * 3, dtype=np.float64).reshape(n, 3) * 0.5
    atoms = ase.Atoms(symbols=symbols, positions=positions, cell=[cell_len] * 3, pbc=True)
    forces = np.zeros((n, 3), dtype=np.float64)
    atoms.calc = SinglePointCalculator(atoms=atoms, energy=energy, forces=forces)
    return atoms


def test_multiphase_bismuth_ingest_and_e0_fit(tmp_path: Path) -> None:
    # True E0(Bi) = -125.0 eV/atom
    cryst = [_make_frame("Bi4", 10.0, -500.2), _make_frame("Bi4", 10.0, -499.8)]
    amorph = [_make_frame("Bi6", 12.0, -749.5)]
    liquid = [_make_frame("Bi8", 14.0, -999.0)]

    cryst_xyz = tmp_path / "cryst_bi.xyz"
    amorph_xyz = tmp_path / "amorph_bi.xyz"
    liquid_xyz = tmp_path / "liquid_bi.xyz"
    ase.io.write(str(cryst_xyz), cryst, format="extxyz")
    ase.io.write(str(amorph_xyz), amorph, format="extxyz")
    ase.io.write(str(liquid_xyz), liquid, format="extxyz")

    db_path = tmp_path / "bismuth.db"
    write_ase_database(db_path, ingest_ase_source(cryst_xyz, phase="crystalline"), append=False)
    write_ase_database(db_path, ingest_ase_source(amorph_xyz, phase="amorphous"), append=True)
    write_ase_database(db_path, ingest_ase_source(liquid_xyz, phase="liquid"), append=True)

    phases = get_phase_labels(str(db_path))
    assert phases == ["crystalline", "crystalline", "amorphous", "liquid"]

    refs = fit_reference_energies(db_path)
    assert "Bi" in refs
    assert refs["Bi"] == pytest.approx(-125.0, abs=0.25)

    ref_tensor = reference_dict_to_tensor(refs, num_elements=118)
    assert ref_tensor.shape == (118,)
    assert ref_tensor[83].item() == pytest.approx(refs["Bi"], abs=1e-4)


def test_ice_two_element_e0_fit_and_json_loader(tmp_path: Path) -> None:
    # H = -13.6 eV, O = -430.0 eV -> H2O = -457.2 eV; include varied stoichiometry for identifiability
    frames = [
        _make_frame("H2O", 10.0, 2 * -13.6 + -430.0),
        _make_frame("H4O2", 10.0, 4 * -13.6 + 2 * -430.0),
        _make_frame("H3O", 10.0, 3 * -13.6 + -430.0),
    ]
    xyz_path = tmp_path / "ice.xyz"
    ase.io.write(str(xyz_path), frames, format="extxyz")

    db_path = tmp_path / "ice.db"
    write_ase_database(db_path, ingest_ase_source(xyz_path, phase="amorphous"))

    refs = fit_reference_energies(db_path, ridge_alpha=1e-9)
    assert refs["H"] == pytest.approx(-13.6, abs=1e-3)
    assert refs["O"] == pytest.approx(-430.0, abs=1e-3)

    ref_txt = tmp_path / "refs.txt"
    ref_txt.write_text("# comment\nBi -125.0\nH -13.6\n8 -430.0\n", encoding="utf-8")
    loaded = load_custom_reference_energies(str(ref_txt), num_elements=118)
    assert loaded[83].item() == pytest.approx(-125.0)
    assert loaded[1].item() == pytest.approx(-13.6)
    assert loaded[8].item() == pytest.approx(-430.0)


SAMPLE_CASTEP_FBSC = """
                           -------------------------------
                                      Unit Cell
                           -------------------------------
        Real Lattice(A)                      Reciprocal Lattice(1/A)
    10.0000000     0.0000000     0.0000000        0.6283185  0.0000000  0.0000000
     0.0000000    10.0000000     0.0000000        0.0000000  0.6283185  0.0000000
     0.0000000     0.0000000    10.0000000        0.0000000  0.0000000  0.6283185

            xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
            x  Element    Atom        Fractional coordinates of atoms  x
            x            Number           u          v          w      x
            x----------------------------------------------------------x
            x  Bi           1         0.000000   0.000000   0.000000   x
            x  Bi           2         0.500000   0.500000   0.500000   x
            xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

Final energy, E             =  -1380.10000000     eV
Final energy, E             =  -1380.25000000     eV
Final energy, E             =  -1380.40000000     eV
 Total energy corrected for finite basis set =  -1380.550000 eV

 ************************** Forces **************************
 *               Cartesian components (eV/A)                *
 * -------------------------------------------------------- *
 *                         x            y            z      *
 * Bi              1      0.10000     -0.20000      0.30000 *
 * Bi              2     -0.10000      0.20000     -0.30000 *
 ************************************************************

 ***************** Stress Tensor *****************
 *          Cartesian components (GPa)           *
 * --------------------------------------------- *
 *             x             y             z     *
 *  x      1.000000      0.200000      0.300000  *
 *  y      0.200000     -5.000000     -0.400000  *
 *  z      0.300000     -0.400000     -5.000000  *
 *  Pressure:    3.0000                          *
 *************************************************
"""


def test_parse_castep_file_prefers_corrected_energy_and_parses_stress(tmp_path: Path) -> None:
    castep_file = tmp_path / "sample.castep"
    castep_file.write_text(SAMPLE_CASTEP_FBSC, encoding="utf-8")

    parsed = parse_castep_file(castep_file)
    assert parsed["energy"] == pytest.approx(-1380.55)
    assert parsed["forces"].shape == (2, 3)
    assert parsed["forces"][0] == pytest.approx([0.1, -0.2, 0.3])

    expected_voigt = np.array([1.0, -5.0, -5.0, -0.4, 0.3, 0.2]) * ase.units.GPa
    assert parsed["stress"] is not None
    assert parsed["stress"] == pytest.approx(expected_voigt, rel=1e-6)
    pressure_gpa = -float(np.mean(parsed["stress"][:3])) / ase.units.GPa
    assert pressure_gpa == pytest.approx(3.0, abs=1e-5)

    # Without FBSC line, should pick the last Final energy, E (not the first)
    no_fbsc = tmp_path / "no_fbsc.castep"
    no_fbsc.write_text(
        "\n".join(
            line
            for line in SAMPLE_CASTEP_FBSC.splitlines()
            if "Total energy corrected" not in line
        ),
        encoding="utf-8",
    )
    assert parse_castep_file(no_fbsc)["energy"] == pytest.approx(-1380.40)


def test_parse_castep_pdos_weights_big_endian_records(tmp_path: Path) -> None:
    """Verify Fortran unformatted .pdos_weights parsing matches CASTEP SinglePoint layout."""
    pdos_path = tmp_path / "sample.pdos_weights"

    def _write_rec(fh, arr: np.ndarray) -> None:
        raw = arr.tobytes()
        fh.write(struct.pack(">i", len(raw)))
        fh.write(raw)
        fh.write(struct.pack(">i", len(raw)))

    expected = np.array([[0.6, 0.2], [0.4, 0.8]], dtype=">f8")  # (norb=2, nbands=2)
    with pdos_path.open("wb") as fh:
        _write_rec(fh, np.array([1], dtype=">i4"))  # nkpts
        _write_rec(fh, np.array([1], dtype=">i4"))  # nspins
        _write_rec(fh, np.array([2], dtype=">i4"))  # norb
        _write_rec(fh, np.array([2], dtype=">i4"))  # max_eig
        _write_rec(fh, np.array([1, 1], dtype=">i4"))  # species
        _write_rec(fh, np.array([1, 2], dtype=">i4"))  # ion
        _write_rec(fh, np.array([0, 1], dtype=">i4"))  # am_channel
        # kpt header (int32 + 3x float64 = 28 bytes)
        kpt_raw = struct.pack(">i3d", 1, 0.0, 0.0, 0.0)
        fh.write(struct.pack(">i", len(kpt_raw)) + kpt_raw + struct.pack(">i", len(kpt_raw)))
        _write_rec(fh, np.array([1], dtype=">i4"))  # spin index
        _write_rec(fh, np.array([2], dtype=">i4"))  # neigs
        _write_rec(fh, expected[:, 0])
        _write_rec(fh, expected[:, 1])

    parsed = parse_castep_pdos_weights(pdos_path)
    assert list(parsed["ion"]) == [1, 2]
    assert list(parsed["am_channel"]) == [0, 1]
    assert parsed["pdos_weights"].shape == (2, 2, 1, 1)
    assert parsed["pdos_weights"][:, :, 0, 0] == pytest.approx(expected.astype(np.float64))
