"""Tests for BIOSYM .arc/.car -> CASTEP 2025 SOC + PDOS pipeline generator."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "castep_soc" / "prepare_castep_soc.py"
SPEC = importlib.util.spec_from_file_location("prepare_castep_soc", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
prep = importlib.util.module_from_spec(SPEC)
sys.modules["prepare_castep_soc"] = prep
SPEC.loader.exec_module(prep)


SAMPLE_ARC = """!BIOSYM archive 3
PBC=ON

!DATE     Aug 09 09:32:41 2024
PBC   10.0000   10.0000   10.0000   90.0000   90.0000   90.0000
Bi1      0.000000000    0.000000000    0.000000000 XXXX 1      xx      Bi  0.000
Bi2      2.500000000    2.500000000    2.500000000 XXXX 1      xx      Bi  0.000
end
end

!DATE     Aug 09 09:33:41 2024
PBC   10.1000   10.1000   10.1000   90.0000   90.0000   90.0000
Bi1      0.100000000    0.000000000    0.000000000 XXXX 1      xx      Bi  0.000
Bi2      2.600000000    2.500000000    2.500000000 XXXX 1      xx      Bi  0.000
end
end

!DATE     Aug 09 09:34:41 2024
PBC   10.2000   10.2000   10.2000   90.0000   90.0000   90.0000
Bi1      0.200000000    0.000000000    0.000000000 XXXX 1      xx      Bi  0.000
Bi2      2.700000000    2.500000000    2.500000000 XXXX 1      xx      Bi  0.000
end
end
"""

SAMPLE_CAR = """!BIOSYM archive 3
PBC=ON
Materials Studio Generated CAR File
!DATE     Aug 09 09:32:41 2024
PBC   20.0000   20.0000   20.0000   90.0000   90.0000   90.0000
Bi1      0.000000000    0.000000000    0.000000000 XXXX 1      xx      Bi  0.000
Bi2      3.000000000    3.000000000    3.000000000 XXXX 1      xx      Bi  0.000
Bi3      6.000000000    6.000000000    6.000000000 XXXX 1      xx      Bi  0.000
Bi4      9.000000000    9.000000000    9.000000000 XXXX 1      xx      Bi  0.000
end
end
"""


def test_iter_biosym_frames_arc_and_car(tmp_path: Path) -> None:
    arc_path = tmp_path / "traj.arc"
    car_path = tmp_path / "single.car"
    arc_path.write_text(SAMPLE_ARC, encoding="utf-8")
    car_path.write_text(SAMPLE_CAR, encoding="utf-8")

    arc_frames = list(prep.iter_biosym_frames(arc_path))
    assert len(arc_frames) == 3
    assert arc_frames[0].num_atoms == 2
    assert arc_frames[2].lattice_abc[0] == 10.2
    assert arc_frames[2].positions[1] == (2.7, 2.5, 2.5)

    car_frames = list(prep.iter_biosym_frames(car_path))
    assert len(car_frames) == 1
    assert car_frames[0].num_atoms == 4


def test_prepare_pipeline_tiers_and_soc_outputs(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    (in_dir / "small.arc").write_text(SAMPLE_ARC, encoding="utf-8")
    (in_dir / "big.car").write_text(SAMPLE_CAR, encoding="utf-8")

    summary = prep.prepare_pipeline(
        input_dir=in_dir,
        out_dir=out_dir,
        stride=2,
        large_atom_threshold=3,
    )

    assert summary["input_files"] == 2
    assert summary["total_scanned"] == 4
    assert summary["standard_frames"] == 2  # frames 0 and 2 from small.arc (2 atoms)
    assert summary["large_frames"] == 1     # frame 0 from big.car (4 atoms)

    # Check .cell translation
    cell_file = out_dir / "frames" / "frame_small_0000_2atoms.cell"
    assert cell_file.is_file()
    cell_text = cell_file.read_text(encoding="utf-8")
    assert "%BLOCK LATTICE_ABC" in cell_text
    assert "%BLOCK POSITIONS_ABS" in cell_text
    assert "%BLOCK SPECIES_POT" in cell_text
    assert prep.DEFAULT_BI_5VAL_NCP in cell_text
    assert "kpoint_mp_grid          1 1 1" in cell_text

    # Check SOC + Stress + PDOS .param
    param_text = (out_dir / "template.param").read_text(encoding="utf-8")
    assert "spin_treatment             : vector" in param_text
    assert "spin_orbit_coupling        : true" in param_text
    assert "calculate_stress           : true" in param_text
    assert "pdos_calculate_weights     : true" in param_text
    assert "write_bands                : true" in param_text
    assert "write_checkpoint           : none" in param_text

    # Check Beowulf SLURM script preserves MS 25.1 MPI workaround & resumability
    std_sh = (out_dir / "submit_standard_array.sh").read_text(encoding="utf-8")
    assert "#SBATCH --partition=32_cores" in std_sh
    assert "CreateMachineFile.pl" in std_sh
    assert 'I_MPI_HYDRA_BOOTSTRAP="fork"' in std_sh
    assert 'I_MPI_FABRICS="shm"' in std_sh
    assert "unset SLURM_JOB_NODELIST" in std_sh
    assert "RunCASTEP.sh" in std_sh
    assert "[SKIP]" in std_sh

    lrg_sh = (out_dir / "submit_large_array.sh").read_text(encoding="utf-8")
    assert "#SBATCH --partition=64_cores" in lrg_sh
    assert "#SBATCH --ntasks-per-node=64" in lrg_sh

    smoke_sh = (out_dir / "submit_smoke_test.sh").read_text(encoding="utf-8")
    assert 'SEED="frame_small_0000_2atoms"' in smoke_sh
