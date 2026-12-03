---
name: release-packaging
description: Guides build, verification, and distribution of Python packages and release artifacts using uv, setuptools, wheel, and PyPI standards.
---

# Release Packaging Skill (Python & uv)

This skill automates the creation of distributable Python release artifacts (wheels, source distributions) for the Cellulose package.

## 1. Pre-Packaging Checklist

1. **Version Bump:** Ensure `pyproject.toml` contains the correct version: `version = "x.y.z"`.
2. **Lint & Type Check:**
   ```bash
   uv run ruff check .
   python -m py_compile *.py
   ```
3. **Test Suite Verification:**
   ```bash
   uv run pytest tests/
   ```
4. **Dry-Run Evaluation:**
   ```bash
   uv run python train.py --data_fraction 0.01 --max_epochs 1
   ```

---

## 2. Build Protocol (`uv` & `build`)

Build wheel and source distribution packages using `uv`:

```bash
# Clean previous build artifacts
rm -rf dist/ build/ *.egg-info

# Build wheel (.whl) and source tarball (.tar.gz)
uv build
```

Verify output artifacts in `dist/`:
```bash
ls -lh dist/
```

---

## 3. Package Inspection

Inspect built wheel contents to ensure no checkpoint files, SQLite databases, or local cache directories are packaged:

```bash
uv run python -m tarfile --list dist/*.tar.gz
```

Ensure `ckpts/`, `pdos_results/`, `*.db`, `.cache/`, and `graphify-out/` are excluded by `.gitignore` / `MANIFEST.in`.

---

## 4. Distribution Protocol

Publish to PyPI or internal package index using `twine` or `uv publish`:

```bash
# Check distribution integrity
uv run twine check dist/*

# Upload to PyPI (requires PyPI API token)
uv run twine upload dist/*
```

---

## 5. Post-Release Verification

1. Install into a clean venv:
   ```bash
   uv pip install cellulose --find-links dist/
   ```
2. Verify import and version:
   ```bash
   python -c "import cellulose; print(cellulose.__version__)"
   ```
