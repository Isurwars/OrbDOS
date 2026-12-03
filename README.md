# OrbDOS

**OrbDOS** is a material-agnostic Machine Learning Interatomic Potential (MLIP) and Atomic Local Density of States (LDOS) / Kohn-Sham eigenvalue prediction suite built on `orb-models` and PyTorch.

## Key Capabilities

- **Multi-Material Profiles:** YAML-driven configs for **Cellulose** (C/H/O), **Bismuth** (crystalline/amorphous/liquid Bi), **Ice** (crystalline/amorphous H₂O), and arbitrary new materials.
- **Configurable Electronic LDOS Head:** Toggleable `LDOSHead` predicting continuous per-atom LDOS spectra $g_i(E)$ with per-material energy grids (`e_min`, `e_max`, `num_bins`, `sigma`) and valence-electron integral conservation loss.
- **Multi-Format Ingestion (`orbdos-ingest`):** Ingest CASTEP (`.castep`/`.bands`/`.pdos_bin`), VASP (`vasprun.xml`/`OUTCAR`), Extended XYZ, or merge multiple ASE `.db` files with `phase` metadata tags and automatic least-squares atomic reference energy (`E0`) fitting.
- **Phase-Stratified Training (`orbdos-train`):** Stratified train/val and K-fold splits preserving crystalline/amorphous/liquid ratios, MSE or Huber force loss, backbone freeze/unfreeze schedules, and atomic checkpointing.
- **Deployment & Analysis (`orbdos-export`, `orbdos-md`, `orbdos-analyze`, `cpp/`):** Export LAMMPS-ready and Full-Head C++ LibTorch potentials, run NVT/NPT/melt-quench MD, and analyze RDF, coordination, and LDOS distributions.

## Quickstart

```bash
uv sync --extra dev

# 1. Ingest multi-phase datasets (example: Bismuth)
orbdos-ingest --input cryst_bi.xyz --phase crystalline --out-db data/bismuth.db
orbdos-ingest --input amorph_bi.xyz --phase amorphous --out-db data/bismuth.db --append
orbdos-ingest --input liquid_bi.xyz --phase liquid --out-db data/bismuth.db --append --fit-refs configs/bismuth_refs.json

# 2. Train
orbdos-train --config configs/bismuth.yaml

# 3. Export
orbdos-export --ckpt ckpts/bismuth/best_model.ckpt --material bismuth --out-dir exported_models/bismuth

# 4. Run MD & analyze
orbdos-md --weights exported_models/bismuth/bismuth_full_heads.pt --structure init.xyz --temperature 600 --steps 5000
orbdos-analyze --traj simulation_output/md.traj --r-max 6.0 --out-dir analysis_out
```
cd /home/isurwars/Projects/OrbDOS
uv sync --extra dev

# Merge multi-phase Bismuth (or Ice) datasets into one phase-tagged DB + auto-fit E0
uv run orbdos-ingest --input /path/to/cryst_bi --phase crystalline --out-db data/bismuth.db
uv run orbdos-ingest --input /path/to/amorph_bi --phase amorphous --out-db data/bismuth.db --append
uv run orbdos-ingest --input /path/to/liquid_bi --phase liquid --out-db data/bismuth.db --append --fit-refs configs/bismuth_refs.json

# Train (use --no-ldos if dataset has E/F/S only)
uv run orbdos-train --config configs/bismuth.yaml
uv run orbdos-train --config configs/ice.yaml
