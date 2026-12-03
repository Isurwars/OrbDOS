"""Unit tests for OrbDOS YAML configuration loading and validation."""

from pathlib import Path

import pytest

from orbdos.config import LDOSConfig, OrbDOSConfig, load_config, save_config

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


@pytest.mark.parametrize("filename", ["cellulose.yaml", "bismuth.yaml", "ice.yaml"])
def test_builtin_material_configs_load_and_validate(filename: str) -> None:
    cfg = load_config(CONFIGS_DIR / filename)
    assert cfg.material.name == filename.replace(".yaml", "")
    assert len(cfg.material.elements) >= 1
    assert cfg.ldos.delta_e > 0.0


def test_config_roundtrip(tmp_path: Path) -> None:
    cfg = load_config(CONFIGS_DIR / "bismuth.yaml")
    out = tmp_path / "bi_copy.yaml"
    save_config(cfg, out)
    reloaded = load_config(out)
    assert reloaded.to_dict() == cfg.to_dict()


def test_invalid_ldos_grid_raises() -> None:
    cfg = OrbDOSConfig(ldos=LDOSConfig(enabled=True, e_min=10.0, e_max=-5.0))
    with pytest.raises(ValueError, match="e_max"):
        cfg.validate()


def test_invalid_force_loss_type_raises() -> None:
    cfg = OrbDOSConfig()
    cfg.loss.force_loss_type = "l1_unknown"
    with pytest.raises(ValueError, match="force_loss_type"):
        cfg.validate()
