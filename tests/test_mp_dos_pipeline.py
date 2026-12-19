"""Unit tests for Stage B Materials Project DOS ingestion and CASTEP curation prep."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import ase
import ase.db
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


mp_ing = _load_module("ingest_mp_dos", "scripts/ingest_mp_dos.py")
mp_prep = _load_module("prepare_castep_mp", "scripts/castep_soc/prepare_castep_mp.py")


def test_resample_and_broaden_preserves_spin_scaled_integral() -> None:
    src_e = np.linspace(-30.0, 15.0, 2001)
    # Single normalized Gaussian peak of total area 2.0 (2e/band in VASP) at E - E_F = -5 eV
    sigma_src = 0.05
    src_d = 2.0 * np.exp(-0.5 * ((src_e + 5.0) / sigma_src) ** 2) / (sigma_src * np.sqrt(2.0 * np.pi))

    ldos = mp_ing.resample_and_broaden_site_dos(
        energies_rel_ev=src_e,
        total_site_dos=src_d,
        e_min=-30.0,
        e_max=15.0,
        num_bins=512,
        sigma=0.15,
        spin_scale=0.5,
    )
    assert ldos.shape == (512,)
    assert ldos.dtype == np.float32
    assert float(ldos.min()) >= 0.0
    grid = np.linspace(-30.0, 15.0, 512)
    area = float(np.trapezoid(ldos, grid))
    # 0.5 * 2.0 = 1.0 spatial orbital
    assert area == pytest.approx(1.0, abs=2e-2)


def test_select_element_stratified_ids_balances_rare_elements() -> None:
    docs = [
        {"material_id": f"mp-{i}", "elements": ["Fe", "O"], "nsites": 4, "energy_above_hull": 0.0, "band_gap": float(i % 2)}
        for i in range(10)
    ] + [
        {"material_id": "mp-rare1", "elements": ["Bi", "Te"], "nsites": 5, "energy_above_hull": 0.01, "band_gap": 0.2},
        {"material_id": "mp-rare2", "elements": ["Bi", "Se"], "nsites": 5, "energy_above_hull": 0.02, "band_gap": 0.0},
    ]
    selected = mp_ing.select_element_stratified_ids(docs, per_element=2, max_structures=4)
    assert "mp-rare1" in selected
    assert "mp-rare2" in selected
    assert len(selected) == 4
    assert len(set(selected)) == 4


def test_prepare_mp_castep_bundle_creates_chunked_slurm(tmp_path: Path) -> None:
    db_path = tmp_path / "mp_dos.db"
    db = ase.db.connect(str(db_path))
    for i, sym in enumerate(["Si2", "Cu4", "Bi2"]):
        atoms = ase.Atoms(sym, positions=[[0.0, 0.0, 0.0]] * len(ase.Atoms(sym)), cell=[5.0, 5.0, 5.0], pbc=True)
        db.write(atoms, key_value_pairs={"mp_id": f"mp-{100 + i}", "phase": "mp_dos"})

    out_dir = tmp_path / "mp_curate"
    summary = mp_prep.prepare_mp_castep_bundle(db_path=db_path, out_dir=out_dir, chunk_size=2)
    assert summary["structures"] == 3
    assert summary["array_tasks"] == 2

    cell_txt = (out_dir / "frames" / "mp-100.cell").read_text(encoding="utf-8")
    assert "%BLOCK LATTICE_CART" in cell_txt
    assert "Si  NCP" in cell_txt
    assert "kpoint_mp_spacing : 0.0500" in cell_txt

    param_txt = (out_dir / "template.param").read_text(encoding="utf-8")
    assert "spin_orbit_coupling        : false" in param_txt
    assert "pdos_calculate_weights     : true" in param_txt

    slurm_txt = (out_dir / "submit_mp_curate_array.sh").read_text(encoding="utf-8")
    assert "#SBATCH --array=1-2%2" in slurm_txt
    assert "CHUNK_SIZE=2" in slurm_txt
    assert ".pdos_weights" in slurm_txt
