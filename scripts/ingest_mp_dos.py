#!/usr/bin/env python3
"""Element-stratified Materials Project CompleteDos ingestion for OrbDOS Stage B.

Downloads site-projected PDOS across all ~89 elements via ``mp-api``, converts
total spin-summed VASP DOS to OrbDOS's per-spin spatial-orbital convention
(``0.5 * total_dos``, matching CASTEP ``.pdos_weights``/``.pdos_bin`` integrals),
resamples onto the shared Fermi-referenced ``[-30, +15]`` eV ``512``-bin grid,
and writes a resumable ASE SQLite database (``data/mp_dos.db``).

Requires ``MP_API_KEY`` in the environment (never stored on disk).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

import ase.db
import numpy as np

logger = logging.getLogger(__name__)


def resample_and_broaden_site_dos(
    energies_rel_ev: np.ndarray,
    total_site_dos: np.ndarray,
    e_min: float = -30.0,
    e_max: float = 15.0,
    num_bins: int = 512,
    sigma: float = 0.15,
    spin_scale: float = 0.5,
) -> np.ndarray:
    """Interpolate and Gaussian-broaden one atom's Fermi-referenced DOS onto a uniform grid.

    Args:
        energies_rel_ev: Source energy grid ``E - E_F`` in eV, shape ``[M_src]``.
        total_site_dos: Spin-summed site DOS in states/eV, shape ``[M_src]``.
        e_min: Target grid minimum (eV).
        e_max: Target grid maximum (eV).
        num_bins: Target grid bin count.
        sigma: Gaussian broadening width in eV (0 disables smoothing).
        spin_scale: Multiplier converting VASP total DOS (2e/band) to CASTEP per-spin
            orbital convention (default ``0.5``).

    Returns:
        Non-negative float32 LDOS curve of shape ``[num_bins]``.
    """
    src_e = np.asarray(energies_rel_ev, dtype=np.float64)
    src_d = np.clip(np.asarray(total_site_dos, dtype=np.float64), 0.0, None) * spin_scale

    order = np.argsort(src_e)
    src_e = src_e[order]
    src_d = src_d[order]

    grid = np.linspace(e_min, e_max, num_bins, dtype=np.float64)
    interp = np.interp(grid, src_e, src_d, left=0.0, right=0.0)

    if sigma > 0.0:
        delta_e = (e_max - e_min) / float(num_bins - 1)
        half_width = max(1, int(np.ceil(4.0 * sigma / delta_e)))
        offsets = np.arange(-half_width, half_width + 1, dtype=np.float64) * delta_e
        kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
        kernel /= float(kernel.sum())
        interp = np.convolve(interp, kernel, mode="same")

    return np.clip(interp, 0.0, None).astype(np.float32)


def select_element_stratified_ids(
    docs: list[dict[str, Any]],
    per_element: int = 40,
    max_structures: int = 3500,
) -> list[str]:
    """Select a diverse, element-stratified subset of Materials Project IDs.

    Prioritizes stable structures (low ``energy_above_hull``), mixes metals and
    non-metals, and greedily balances coverage across all elements present in ``docs``.
    """
    # Sort candidates by stability, then smaller cells for fast CASTEP curation
    ranked = sorted(
        docs,
        key=lambda d: (
            float(d.get("energy_above_hull") or 0.0),
            int(d.get("nsites") or 32),
            str(d["material_id"]),
        ),
    )

    # Group candidate indices by element
    by_elem: dict[str, list[dict[str, Any]]] = {}
    for doc in ranked:
        for el in doc["elements"]:
            by_elem.setdefault(str(el), []).append(doc)

    # Process rarest elements first so rare elements always reach their quota
    elem_order = sorted(by_elem.keys(), key=lambda el: len(by_elem[el]))
    elem_counts: Counter[str] = Counter()
    selected: list[str] = []
    seen: set[str] = set()

    for round_idx in range(per_element):
        added_this_round = False
        want_metal = (round_idx % 2) == 0
        for el in elem_order:
            if len(selected) >= max_structures:
                return selected
            if elem_counts[el] >= per_element:
                continue
            pool = by_elem[el]
            chosen: dict[str, Any] | None = None
            for doc in pool:
                mp_id = str(doc["material_id"])
                if mp_id in seen:
                    continue
                bg = float(doc.get("band_gap") or 0.0)
                is_metal = bg <= 1e-3
                if is_metal == want_metal:
                    chosen = doc
                    break
            if chosen is None:
                for doc in pool:
                    mp_id = str(doc["material_id"])
                    if mp_id not in seen:
                        chosen = doc
                        break
            if chosen is not None:
                mp_id = str(chosen["material_id"])
                seen.add(mp_id)
                selected.append(mp_id)
                for member_el in chosen["elements"]:
                    elem_counts[str(member_el)] += 1
                added_this_round = True
        if not added_this_round:
            break

    return selected


def _fetch_dos_batch_delta(
    dos_rester: Any,
    task_id_to_mp: dict[str, str],
) -> dict[str, Any]:
    """Fetch a batch of CompleteDos objects in two Delta SQL IN-queries (~50-100x faster)."""
    from emmet.core.band_theory import ElectronicDos
    from emmet.core.mpid import AlphaID

    id_map: dict[str, str] = {}
    for task_id, mp_id in task_id_to_mp.items():
        alpha = str(AlphaID(task_id.split("-")[-1], padlen=8))
        id_map[alpha] = mp_id

    if not id_map:
        return {}

    in_clause = ", ".join(f"'{aid}'" for aid in id_map)
    dos_lbl, _ = dos_rester._get_delta_table(
        "materialsproject-parsed",
        "core/electronic-structure/total-dos/",
        label="total_dos",
    )
    proj_lbl, _ = dos_rester._get_delta_table(
        "materialsproject-parsed",
        "core/electronic-structure/projected-dos/",
        label="dos_projections",
    )

    tot_table = dos_rester._query_delta_single(
        f"SELECT * FROM {dos_lbl} WHERE identifier IN ({in_clause})",
        label=dos_lbl,
    )
    proj_table = dos_rester._query_delta_single(
        f"SELECT * FROM {proj_lbl} WHERE identifier IN ({in_clause})",
        label=proj_lbl,
    )

    proj_by_id: dict[str, dict[str, Any]] = {}
    for row in proj_table.to_pylist(maps_as_pydicts="strict"):
        ident = str(row.get("identifier", ""))
        if ident:
            proj_by_id[ident] = row

    results: dict[str, Any] = {}
    for row in tot_table.to_pylist(maps_as_pydicts="strict"):
        ident = str(row.get("identifier", ""))
        mp_id = id_map.get(ident)
        if not mp_id or ident not in proj_by_id:
            continue
        row["projected_densities"] = proj_by_id[ident]
        try:
            results[mp_id] = ElectronicDos(**row).to_pmg()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed reconstructing ElectronicDos for %s: %s", mp_id, exc)
    return results


def ingest_mp_dos(
    out_db: Path,
    report_path: Path,
    per_element: int = 40,
    max_structures: int = 3500,
    max_sites: int = 32,
    batch_size: int = 100,
    e_min: float = -30.0,
    e_max: float = 15.0,
    num_bins: int = 512,
    sigma: float = 0.15,
    spin_scale: float = 0.5,
) -> dict[str, Any]:
    """Download curated Materials Project CompleteDos into a resumable ASE SQLite DB."""
    api_key = os.environ.get("MP_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("MP_API_KEY environment variable is not set.")

    from mp_api.client import MPRester
    from pymatgen.io.ase import AseAtomsAdaptor

    out_db.parent.mkdir(parents=True, exist_ok=True)
    db = ase.db.connect(str(out_db))

    existing_ids: set[str] = set()
    for row in db.select():
        mp_id = row.get("mp_id")
        if mp_id:
            existing_ids.add(str(mp_id))
    logger.info("Found %d existing structures in %s (resuming)", len(existing_ids), out_db)

    with MPRester(api_key=api_key, mute_progress_bars=True) as mpr:
        logger.info("Querying Materials Project summary (has_props=['dos'], nsites<=%d)...", max_sites)
        summary_docs = mpr.materials.summary.search(
            has_props=["dos"],
            num_sites=(1, max_sites),
            energy_above_hull=(0.0, 0.2),
            fields=["material_id", "elements", "nsites", "energy_above_hull", "band_gap"],
        )
        doc_dicts = [
            {
                "material_id": str(d.material_id),
                "elements": [str(el) for el in d.elements],
                "nsites": int(d.nsites),
                "energy_above_hull": float(d.energy_above_hull or 0.0),
                "band_gap": float(d.band_gap or 0.0),
            }
            for d in summary_docs
        ]
        logger.info("Retrieved %d candidate MP DOS materials", len(doc_dicts))

        target_ids = select_element_stratified_ids(
            doc_dicts,
            per_element=per_element,
            max_structures=max_structures,
        )
        pending_ids = [mp_id for mp_id in target_ids if mp_id not in existing_ids]
        logger.info(
            "Selected %d element-stratified IDs (%d already in DB, %d pending)",
            len(target_ids),
            len(target_ids) - len(pending_ids),
            len(pending_ids),
        )

        # Resolve DOS task_ids in chunks of 200
        mp_to_task: dict[str, str] = {}
        for start in range(0, len(pending_ids), 200):
            chunk = pending_ids[start : start + 200]
            es_docs = mpr.materials.electronic_structure.search(
                material_ids=chunk,
                fields=["material_id", "dos"],
            )
            for es_doc in es_docs:
                dos_info = getattr(es_doc, "dos", None)
                task_id = getattr(dos_info, "task_id", None) if dos_info is not None else None
                if task_id:
                    mp_to_task[str(es_doc.material_id)] = str(task_id)
        logger.info("Resolved %d DOS task IDs for %d pending materials", len(mp_to_task), len(pending_ids))

        added = 0
        skipped = len(pending_ids) - len(mp_to_task)
        elem_counter: Counter[str] = Counter()
        task_pairs = list(mp_to_task.items())
        dos_rester = mpr.materials.electronic_structure_dos

        for start in range(0, len(task_pairs), batch_size):
            batch_pairs = task_pairs[start : start + batch_size]
            task_to_mp = {tid: mid for mid, tid in batch_pairs}
            t_b0 = time.time()
            dos_map: dict[str, Any] = {}
            for attempt in range(3):
                try:
                    dos_map = _fetch_dos_batch_delta(dos_rester, task_to_mp)
                    break
                except Exception as exc:  # noqa: BLE001
                    if attempt == 2:
                        logger.warning("Batch %d-%d failed after 3 attempts: %s", start, start + len(batch_pairs), exc)
                    else:
                        time.sleep(2.0 * (attempt + 1))

            for mp_id, _ in batch_pairs:
                dos = dos_map.get(mp_id)
                if dos is None or not getattr(dos, "pdos", None):
                    skipped += 1
                    continue

                try:
                    struct = dos.structure
                    atoms = AseAtomsAdaptor.get_atoms(struct)
                    energies_rel = np.asarray(dos.energies, dtype=np.float64) - float(dos.efermi)
                    ldos_rows: list[np.ndarray] = []
                    for site in struct:
                        site_dos = dos.get_site_dos(site)
                        total_dens = site_dos.get_densities()
                        ldos_rows.append(
                            resample_and_broaden_site_dos(
                                energies_rel_ev=energies_rel,
                                total_site_dos=total_dens,
                                e_min=e_min,
                                e_max=e_max,
                                num_bins=num_bins,
                                sigma=sigma,
                                spin_scale=spin_scale,
                            )
                        )
                    ldos_arr = np.stack(ldos_rows, axis=0).astype(np.float32)
                    if not np.isfinite(ldos_arr).all() or float(ldos_arr.sum()) <= 0.0:
                        skipped += 1
                        continue

                    atoms.info["charge"] = 0.0
                    atoms.info["spin"] = 1.0
                    kvp = {
                        "phase": "mp_dos",
                        "mp_id": mp_id,
                        "source": mp_id,
                        "source_run": "mp_dos",
                        "fermi_energy_ev": float(dos.efermi),
                        "charge": 0.0,
                        "spin": 1.0,
                    }
                    db.write(atoms, key_value_pairs=kvp, data={"ldos": ldos_arr})
                    added += 1
                    for sym in set(atoms.get_chemical_symbols()):
                        elem_counter[sym] += 1
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed processing site DOS for %s: %s", mp_id, exc)
                    skipped += 1

            logger.info(
                "Batch %d-%d/%d done in %.1fs | added=%d | skipped=%d | unique_elements=%d",
                start + 1,
                min(start + batch_size, len(task_pairs)),
                len(task_pairs),
                time.time() - t_b0,
                added,
                skipped,
                len(elem_counter),
            )

    # Full DB element audit
    total_elems: Counter[str] = Counter()
    total_rows = 0
    for row in db.select():
        total_rows += 1
        for sym in set(row.symbols):
            total_elems[sym] += 1

    report = {
        "out_db": str(out_db),
        "total_structures": total_rows,
        "added_this_run": added,
        "skipped_this_run": skipped,
        "unique_elements": len(total_elems),
        "element_counts": dict(sorted(total_elems.items())),
        "ldos_grid": {
            "e_min": e_min,
            "e_max": e_max,
            "num_bins": num_bins,
            "sigma": sigma,
            "spin_scale": spin_scale,
            "fermi_referenced": True,
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "MP DOS ingestion complete: %d structures across %d elements -> %s",
        total_rows,
        len(total_elems),
        out_db,
    )
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Ingest element-stratified Materials Project CompleteDos.")
    parser.add_argument("--out-db", type=Path, default=Path("data/mp_dos.db"))
    parser.add_argument("--report", type=Path, default=Path("data/mp_dos_report.json"))
    parser.add_argument("--per-element", type=int, default=40)
    parser.add_argument("--max-structures", type=int, default=3500)
    parser.add_argument("--max-sites", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--e-min", type=float, default=-30.0)
    parser.add_argument("--e-max", type=float, default=15.0)
    parser.add_argument("--num-bins", type=int, default=512)
    parser.add_argument("--sigma", type=float, default=0.15)
    parser.add_argument("--spin-scale", type=float, default=0.5)
    args = parser.parse_args()

    ingest_mp_dos(
        out_db=args.out_db,
        report_path=args.report,
        per_element=args.per_element,
        max_structures=args.max_structures,
        max_sites=args.max_sites,
        batch_size=args.batch_size,
        e_min=args.e_min,
        e_max=args.e_max,
        num_bins=args.num_bins,
        sigma=args.sigma,
        spin_scale=args.spin_scale,
    )


if __name__ == "__main__":
    main()
