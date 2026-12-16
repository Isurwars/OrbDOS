"""Tests for CASTEP dataset extraction and homologization pipeline."""

from __future__ import annotations

import importlib.util
import struct
import sys
from pathlib import Path

import ase.db
import numpy as np
import pytest

from orbdos.data import compute_gaussian_broadening

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "homologize_datasets.py"
SPEC = importlib.util.spec_from_file_location("homologize_datasets", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
hom = importlib.util.module_from_spec(SPEC)
sys.modules["homologize_datasets"] = hom
SPEC.loader.exec_module(hom)


def _write_fortran_record(handle, fmt: str, *values: float | int) -> None:
    payload = struct.pack(fmt, *values)
    n_bytes = len(payload)
    handle.write(struct.pack(">i", n_bytes))
    handle.write(payload)
    handle.write(struct.pack(">i", n_bytes))


def _write_fake_castep(path: Path, cutoff: float = 630.0, energy: float = -100.0) -> None:
    text = f"""
 using functional                               : Perdew Burke Ernzerhof
 plane wave basis set cut-off                   :  {cutoff:.4f}   eV
 treating system as non-spin-polarized
 spin-orbit coupling                            : off
 Files used for pseudopotentials:
   H 1|0.6|13|15|17|10(qc=8)
   O 2|1.1|17|20|23|20:21(qc=8)
 -------------------------------
 Number of kpoints used =             2
 Total number of ions in cell =       2
 Real Lattice(A)
   10.0 0.0 0.0
    0.0 10.0 0.0
    0.0 0.0 10.0
 Fractional coordinates of atoms
 x---
 x  H  1  0.10 0.10 0.10  x
 x  O  1  0.50 0.50 0.50  x
 xxxxxxxxxx
 Final energy, E             =  {energy:.6f} eV
 Cartesian components (eV/A)
 ---
 * H 1  0.01  -0.02  0.03 *
 * O 1 -0.01   0.02 -0.03 *
"""
    path.write_text(text, encoding="utf-8")


def _write_fake_bands_2k(path: Path) -> None:
    text = """Number of k-points        2
Number of spin components 1
Number of electrons  8.0
Number of eigenvalues      2
Fermi energy (in atomic units)    -0.100000
Unit cell vectors
   10.0 0.0 0.0
    0.0 10.0 0.0
    0.0 0.0 10.0
K-point        1 -0.25000000  0.00000000  0.25000000  0.25000000
Spin component 1
   -0.50000000
   -0.20000000
K-point        2  0.25000000  0.00000000  0.25000000  0.75000000
Spin component 1
   -0.40000000
   -0.10000000
"""
    path.write_text(text, encoding="utf-8")


def _write_fake_pdos_weights_2k(path: Path) -> None:
    """Write a big-endian CASTEP .pdos_weights file with 2 orbitals, 2 bands, 2 k-points."""
    with path.open("wb") as f:
        _write_fortran_record(f, ">i", 2)  # num_kpoints
        _write_fortran_record(f, ">i", 1)  # num_spins
        _write_fortran_record(f, ">i", 2)  # num_popn_orb (1 on H, 1 on O)
        _write_fortran_record(f, ">i", 2)  # max_eigs
        _write_fortran_record(f, ">2i", 1, 2)  # species (1=H, 2=O)
        _write_fortran_record(f, ">2i", 1, 1)  # ion
        _write_fortran_record(f, ">2i", 0, 1)  # am_channel
        # K-point 1
        _write_fortran_record(f, ">i3d", 1, -0.25, 0.0, 0.25)
        _write_fortran_record(f, ">i", 1)  # spin 1
        _write_fortran_record(f, ">i", 2)  # 2 bands
        _write_fortran_record(f, ">2d", 0.8, 0.2)  # band 1: H=0.8, O=0.2
        _write_fortran_record(f, ">2d", 0.2, 0.8)  # band 2: H=0.2, O=0.8
        # K-point 2
        _write_fortran_record(f, ">i3d", 2, 0.25, 0.0, 0.25)
        _write_fortran_record(f, ">i", 1)  # spin 1
        _write_fortran_record(f, ">i", 2)  # 2 bands
        _write_fortran_record(f, ">2d", 0.6, 0.4)  # band 1: H=0.6, O=0.4
        _write_fortran_record(f, ">2d", 0.4, 0.6)  # band 2: H=0.4, O=0.6


def test_parse_castep_bands_multik(tmp_path: Path) -> None:
    bands = tmp_path / "test.bands"
    _write_fake_bands_2k(bands)
    eigs_ha, kw, fermi_ha = hom.parse_castep_bands_multik(bands)
    assert eigs_ha.shape == (2, 2)
    assert np.allclose(kw, [0.25, 0.75])
    assert np.isclose(eigs_ha[0, 0], -0.5)
    assert np.isclose(eigs_ha[1, 1], -0.1)
    assert fermi_ha is not None and np.isclose(fermi_ha, -0.1)


def test_discover_skips_venv(tmp_path: Path) -> None:
    (tmp_path / "good").mkdir()
    (tmp_path / "good" / "f1.castep").write_text("ok", encoding="utf-8")
    (tmp_path / ".venv" / "lib").mkdir(parents=True)
    (tmp_path / ".venv" / "lib" / "stray.castep").write_text("skip", encoding="utf-8")

    found = hom.discover_castep_files(hom.SourceSpec("run1", tmp_path, recursive=True))
    assert [p.name for p in found] == ["f1.castep"]


def test_homologize_dataset_end_to_end_and_sum_rule(tmp_path: Path) -> None:
    run1 = tmp_path / "run1"
    run2 = tmp_path / "run2" / "vaul" / "f0"
    run2_bad = tmp_path / "run2" / "vaul" / "bad"
    run1.mkdir(parents=True)
    run2.mkdir(parents=True)
    run2_bad.mkdir(parents=True)

    for folder, energy in [(run1, -100.0), (run2, -101.0)]:
        _write_fake_castep(folder / "frame_0.castep", cutoff=630.0, energy=energy)
        _write_fake_bands_2k(folder / "frame_0.bands")
        _write_fake_pdos_weights_2k(folder / "frame_0.pdos_weights")

    # Failed frame without bands/pdos
    (run2_bad / "failed.castep").write_text("empty\n", encoding="utf-8")

    out_db = tmp_path / "out" / "cellulose.db"
    refs_path = tmp_path / "out" / "cellulose_refs.json"
    report = hom.homologize_dataset(
        name="cellulose",
        sources=[
            hom.SourceSpec("run1", run1, recursive=False),
            hom.SourceSpec("run2", tmp_path / "run2", recursive=True),
        ],
        out_db=out_db,
        refs_path=refs_path,
        phase="cellulose",
        no_logit=False,
        strict_dft_match=True,
    )

    assert report.total_scanned == 3
    assert report.accepted == 2
    assert report.rejected == 1
    assert report.rejection_reasons == {"missing_bands_or_pdos": 1}
    assert report.kpoint_distribution == {"2": 2}
    assert refs_path.is_file()

    db = ase.db.connect(str(out_db))
    rows = list(db.select())
    assert len(rows) == 2
    assert {r.source for r in rows} == {"run1_frame_0", "run2_frame_0"}
    assert all(r.phase == "cellulose" for r in rows)
    assert all(r.charge == 0.0 and r.spin == 1.0 for r in rows)
    # Fermi energy (-0.1 Ha) subtracted -> max eigenvalue (-0.1 Ha) becomes 0.0 eV
    assert np.isclose(float(rows[0].data["eigenvalues"].max()), 0.0, atol=1e-4)

    # Verify LDOS integral sum rule: each atom has total weight 0.25*(0.8+0.2) + 0.75*(0.6+0.4) = 1.0
    row0 = rows[0]
    ldos = compute_gaussian_broadening(
        row0.data["eigenvalues"],
        row0.data["weights"],
        e_min=-30.0,
        e_max=15.0,
        num_bins=512,
        sigma=0.2,
    )
    grid = np.linspace(-30.0, 15.0, 512)
    integrals = np.trapezoid(ldos, grid, axis=1)
    assert np.allclose(integrals, [1.0, 1.0], atol=1e-2)


def test_homologize_detects_dft_mismatch(tmp_path: Path) -> None:
    d = tmp_path / "mix"
    d.mkdir()
    for name, cutoff in [("a", 630.0), ("b", 480.0)]:
        _write_fake_castep(d / f"{name}.castep", cutoff=cutoff)
        _write_fake_bands_2k(d / f"{name}.bands")
        _write_fake_pdos_weights_2k(d / f"{name}.pdos_weights")

    with pytest.raises(ValueError, match="DFT level-of-theory mismatch"):
        hom.homologize_dataset(
            name="mixed",
            sources=[hom.SourceSpec("mix", d, recursive=False)],
            out_db=tmp_path / "mixed.db",
            refs_path=tmp_path / "mixed_refs.json",
            phase="test",
            strict_dft_match=True,
        )
