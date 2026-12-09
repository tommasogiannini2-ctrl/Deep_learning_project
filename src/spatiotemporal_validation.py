"""Protocollo di validazione interna spazio-temporale (4 viste + embargo) e audit anti-leakage.

Opera esclusivamente dentro lo split ufficiale `train` (`DATA/train_multi_output_clear_sky`)
senza mai leggere `id`, `ood_s` o `ood_t`:
1. `build_spatiotemporal_split`: partiziona il `train` in 4 viste attive
   (`fitting`, `val_spatial`, `val_temporal`, `val_combined`), più `reserve` ed `excluded`,
   applicando un embargo di `embargo_days` giorni attorno a `cutoff` e mantenendo i
   medesimi indici globali di `VegetationDataset`.
2. `audit_spatiotemporal_split`: verifica indipendente di `manifest_sha256`,
   `tile_timestamp_hashes`, assenza di duplicati/buchi, rispetto dei confini temporali
   ed embargo, regola di holdout temporale puro (`fitting` non vuoto per le aree di
   `val_temporal`) e assenza di sovrapposizioni per `csv` e intervalli `[t_start, t_end]`.
3. `audit_spatial_split`: audit anti-leakage sullo split principale 80/20 per area.
4. Pipeline CLI end-to-end (`--audit-only`, `--train-only`, `--eval-only`) per addestrare
   su `fitting` (early stopping su `val_spatial`) e valutare su `val_spatial`,
   `val_temporal` e `val_combined` (incluso `ens_multiarch_st` e `+cqr` calibrato su `val_spatial`).

Esempio:
    python3 -m src.spatiotemporal_validation --audit-only
    python3 -m src.spatiotemporal_validation
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if __package__ is None:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.contract import QUANTILES
from src.dataset import PreprocessingConfig, VegetationCollateFn, VegetationDataset
from src.eval import (
    apply_cqr_offsets,
    combine_ensemble_predictions,
    evaluate_split,
    fit_cqr_offsets,
    predict,
    to_original_scale,
    to_original_scale_targets,
)
from src.preprocessing import ArcsinhScaler, make_train_val_split
from src.train import load_model_from_checkpoint, resolve_device, train

ACTIVE_PARTITIONS: tuple[str, ...] = (
    "fitting",
    "val_spatial",
    "val_temporal",
    "val_combined",
)
ALL_PARTITIONS: tuple[str, ...] = (
    "fitting",
    "val_spatial",
    "val_temporal",
    "val_combined",
    "reserve",
    "excluded",
)
NEURAL_ENSEMBLE_ORDER: tuple[str, ...] = ("residual_mlp", "gru_encdec", "transformer", "gbdt")
DEFAULT_MODELS: tuple[str, ...] = (
    "persistence",
    "probabilistic_persistence",
    "residual_mlp",
    "gru_encdec",
    "transformer",
    "gbdt",
)
ACTIVE_PAIRS: tuple[tuple[str, str], ...] = (
    ("fitting", "val_spatial"),
    ("fitting", "val_temporal"),
    ("fitting", "val_combined"),
    ("val_spatial", "val_temporal"),
    ("val_spatial", "val_combined"),
    ("val_temporal", "val_combined"),
)
DISJOINT_GEO_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("fitting", "val_spatial"),
        ("fitting", "val_combined"),
        ("val_spatial", "val_temporal"),
        ("val_temporal", "val_combined"),
    }
)


def _resolve_path(raw: str | Path, project_root: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else project_root / p


def _canonical_json_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _window_timestamp_strings(
    hts_i: Any,
    fts_i: Any,
    tts_i: Any | None = None,
) -> tuple[list[str], list[str], list[str]]:
    h_str = [str(x)[:10] for x in hts_i]
    f_str = [str(x)[:10] for x in fts_i]
    t_str = [str(x)[:10] for x in tts_i] if tts_i is not None else []
    return h_str, f_str, t_str


def _window_support_bounds(
    hts_i: Any,
    fts_i: Any,
    tts_i: Any | None = None,
) -> tuple[np.datetime64, np.datetime64]:
    h_str, f_str, t_str = _window_timestamp_strings(hts_i, fts_i, tts_i)
    all_dates = h_str + f_str + t_str
    if not all_dates:
        raise ValueError("Finestra priva di timestamp validi.")
    dates_d = np.array(all_dates, dtype="datetime64[D]")
    return dates_d.min(), dates_d.max()


def _compute_tile_timestamp_hash(
    hts_arr: Any,
    fts_arr: Any,
    tts_arr: Any | None,
) -> str:
    hasher = hashlib.sha256()
    n = len(hts_arr)
    for i in range(n):
        h_str, f_str, t_str = _window_timestamp_strings(
            hts_arr[i],
            fts_arr[i],
            tts_arr[i] if tts_arr is not None else None,
        )
        rec = json.dumps([h_str, f_str, t_str], separators=(",", ":")).encode("utf-8")
        hasher.update(rec)
        hasher.update(b"\n")
    return hasher.hexdigest()


def build_spatiotemporal_split(
    cfg: Mapping[str, Any] | None = None,
    *,
    cutoff: str = "2019-01-01",
    embargo_days: int = 30,
    validation_end: str = "2020-01-01",
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Costruisce il manifest deterministico della partizione spazio-temporale a 4 viste."""
    if cfg is None:
        cfg = load_config()
    if embargo_days < 0:
        raise ValueError(f"embargo_days deve essere >= 0, trovato {embargo_days}.")

    cutoff_d = np.datetime64(cutoff, "D")
    late_start_d = cutoff_d + np.timedelta64(int(embargo_days), "D")
    val_end_d = np.datetime64(validation_end, "D")
    if not (cutoff_d <= late_start_d < val_end_d):
        raise ValueError(
            f"Intervalli non coerenti: cutoff={cutoff}, embargo_days={embargo_days}, validation_end={validation_end}."
        )

    split = make_train_val_split(cfg, project_root=project_root)
    if split.mode != "area":
        raise ValueError(f"build_spatiotemporal_split richiede split.mode='area', trovato {split.mode!r}.")

    train_areas = sorted(split.train_areas)
    val_areas = sorted(split.val_areas)
    train_set = set(train_areas)
    allowed_set = train_set | set(val_areas)

    data_cfg = cfg["data"]
    train_dir = _resolve_path(Path(data_cfg["root"]) / data_cfg["splits"]["train"], project_root)
    all_npz = sorted(train_dir.glob("*.npz"))
    if not all_npz:
        raise FileNotFoundError(f"Nessun file .npz trovato in {train_dir}")

    partitions: dict[str, list[int]] = {k: [] for k in ALL_PARTITIONS}
    excluded_reasons: dict[str, int] = {
        "cutoff_or_embargo": 0,
        "crosses_validation_end": 0,
        "no_eligible_fitting_history": 0,
    }
    per_tile_counts: dict[str, dict[str, int]] = {}
    tile_timestamp_hashes: dict[str, str] = {}
    val_temporal_candidates_by_tile: dict[str, list[int]] = {}
    fitting_count_by_tile: dict[str, int] = {}

    global_cursor = 0
    for npz_path in all_npz:
        area = npz_path.stem
        with np.load(npz_path, allow_pickle=True) as d:
            n_area = int(d["target"].shape[0])
            area_start = global_cursor
            global_cursor += n_area
            if area not in allowed_set:
                continue

            hts = d["history_timestamps"]
            fts = d["future_timestamps"]
            tts = d["target_timestamps"] if "target_timestamps" in d else None
            tile_timestamp_hashes[area] = _compute_tile_timestamp_hash(hts, fts, tts)

            is_train_tile = area in train_set
            tile_counts = {k: 0 for k in ALL_PARTITIONS}
            val_temp_idx: list[int] = []

            for local_i in range(n_area):
                global_i = area_start + local_i
                t_start, t_end = _window_support_bounds(
                    hts[local_i],
                    fts[local_i],
                    tts[local_i] if tts is not None else None,
                )
                if t_end < cutoff_d:
                    part = "fitting" if is_train_tile else "val_spatial"
                    partitions[part].append(global_i)
                    tile_counts[part] += 1
                elif t_start >= late_start_d and t_end < val_end_d:
                    if is_train_tile:
                        val_temp_idx.append(global_i)
                    else:
                        partitions["val_combined"].append(global_i)
                        tile_counts["val_combined"] += 1
                elif t_start >= val_end_d:
                    partitions["reserve"].append(global_i)
                    tile_counts["reserve"] += 1
                elif t_start < val_end_d <= t_end:
                    partitions["excluded"].append(global_i)
                    tile_counts["excluded"] += 1
                    excluded_reasons["crosses_validation_end"] += 1
                else:
                    partitions["excluded"].append(global_i)
                    tile_counts["excluded"] += 1
                    excluded_reasons["cutoff_or_embargo"] += 1

            per_tile_counts[area] = tile_counts
            if is_train_tile:
                fitting_count_by_tile[area] = tile_counts["fitting"]
                val_temporal_candidates_by_tile[area] = val_temp_idx

    # Regola holdout temporale puro: una tile di train senza righe in fitting non può entrare in val_temporal.
    for area, cand_indices in sorted(val_temporal_candidates_by_tile.items()):
        if not cand_indices:
            continue
        if fitting_count_by_tile.get(area, 0) > 0:
            partitions["val_temporal"].extend(cand_indices)
            per_tile_counts[area]["val_temporal"] += len(cand_indices)
        else:
            partitions["excluded"].extend(cand_indices)
            per_tile_counts[area]["excluded"] += len(cand_indices)
            excluded_reasons["no_eligible_fitting_history"] += len(cand_indices)

    for part in ALL_PARTITIONS:
        partitions[part].sort()

    manifest: dict[str, Any] = {
        "parameters": {
            "cutoff": str(cutoff_d),
            "embargo_days": int(embargo_days),
            "late_start": str(late_start_d),
            "validation_end": str(val_end_d),
            "val_fraction": float(data_cfg.get("val_fraction", 0.20)),
            "val_balance_climate": bool(data_cfg.get("val_balance_climate", True)),
            "val_split_seed": int(data_cfg.get("val_split_seed", cfg.get("seed", 42))),
            "train_areas_file": data_cfg.get("train_areas_file"),
        },
        "geographic_split": {
            "train_areas": train_areas,
            "val_areas": val_areas,
        },
        "partitions": partitions,
        "excluded_reasons": excluded_reasons,
        "per_tile_counts": {k: per_tile_counts[k] for k in sorted(per_tile_counts)},
        "tile_timestamp_hashes": {k: tile_timestamp_hashes[k] for k in sorted(tile_timestamp_hashes)},
    }
    manifest["manifest_sha256"] = _canonical_json_sha256(manifest)
    return manifest


def _load_tile_csv_ids(json_path: Path, expected_count: int) -> list[str]:
    if not json_path.is_file():
        raise ValueError(f"File metadati JSON mancante per l'audit: {json_path}")
    with open(json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    records = meta.get("metadata_records")
    if not isinstance(records, list) or len(records) != expected_count:
        raise ValueError(
            f"metadata_records incoerenti in {json_path.name}: "
            f"{len(records) if isinstance(records, list) else 'missing'} != {expected_count}."
        )
    csv_ids: list[str] = []
    for idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise ValueError(f"Record metadati non valido in {json_path.name} riga {idx}.")
        csv_id = str(rec.get("csv", "")).strip()
        if not csv_id:
            raise ValueError(f"Campo 'csv' mancante o vuoto in {json_path.name} riga {idx}.")
        csv_ids.append(csv_id)
    return csv_ids


def _intervals_overlap(a: tuple[np.datetime64, np.datetime64], b: tuple[np.datetime64, np.datetime64]) -> bool:
    return max(a[0], b[0]) <= min(a[1], b[1])


def audit_spatiotemporal_split(
    manifest: Mapping[str, Any],
    train_dir: str | Path,
) -> dict[str, Any]:
    """Audit indipendente anti-leakage su manifest, timestamp, tile, `csv` e intervalli."""
    train_path = Path(train_dir)
    if not train_path.is_dir():
        raise FileNotFoundError(f"Cartella train non trovata: {train_path}")

    # 1. Integrità SHA-256 del manifest
    expected_sha = manifest.get("manifest_sha256")
    if not expected_sha:
        raise ValueError("manifest_sha256 mancante nel manifest.")
    payload_no_sha = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    actual_sha = _canonical_json_sha256(payload_no_sha)
    if actual_sha != expected_sha:
        raise ValueError(f"manifest_sha256 non valido: atteso {actual_sha}, trovato {expected_sha}.")

    params = manifest["parameters"]
    cutoff_d = np.datetime64(params["cutoff"], "D")
    embargo_days = int(params["embargo_days"])
    late_start_d = cutoff_d + np.timedelta64(embargo_days, "D")
    val_end_d = np.datetime64(params["validation_end"], "D")

    geo = manifest["geographic_split"]
    train_areas = list(geo["train_areas"])
    val_areas = list(geo["val_areas"])
    if set(train_areas) & set(val_areas):
        raise ValueError("Overlap geografico tra train_areas e val_areas.")
    allowed_set = set(train_areas) | set(val_areas)
    if not allowed_set:
        raise ValueError("Nessuna area nel manifest.")

    # 2. Scansione indipendente NPZ + JSON e verifica tile_timestamp_hashes
    all_npz = sorted(train_path.glob("*.npz"))
    window_meta: dict[int, tuple[str, str, np.datetime64, np.datetime64]] = {}
    csv_to_tiles: dict[str, set[str]] = defaultdict(set)
    seen_hashes: dict[str, str] = {}
    max_span_days = 0

    global_cursor = 0
    for npz_path in all_npz:
        area = npz_path.stem
        with np.load(npz_path, allow_pickle=True) as d:
            n_area = int(d["target"].shape[0])
            area_start = global_cursor
            global_cursor += n_area
            if area not in allowed_set:
                continue

            hts = d["history_timestamps"]
            fts = d["future_timestamps"]
            tts = d["target_timestamps"] if "target_timestamps" in d else None
            seen_hashes[area] = _compute_tile_timestamp_hash(hts, fts, tts)
            csv_ids = _load_tile_csv_ids(npz_path.with_suffix(".json"), n_area)

            for local_i in range(n_area):
                global_i = area_start + local_i
                t_start, t_end = _window_support_bounds(
                    hts[local_i],
                    fts[local_i],
                    tts[local_i] if tts is not None else None,
                )
                span_days = int((t_end - t_start).astype("timedelta64[D]").astype(int)) + 1
                if span_days > max_span_days:
                    max_span_days = span_days
                csv_id = csv_ids[local_i]
                csv_to_tiles[csv_id].add(area)
                window_meta[global_i] = (area, csv_id, t_start, t_end)

    if set(seen_hashes) != allowed_set:
        raise ValueError(f"Aree mancanti su disco: {sorted(allowed_set - set(seen_hashes))}")

    expected_hashes = manifest.get("tile_timestamp_hashes", {})
    if set(expected_hashes) != allowed_set:
        raise ValueError("Insieme tile in tile_timestamp_hashes diverso da train_areas | val_areas.")
    for area, hval in seen_hashes.items():
        if expected_hashes.get(area) != hval:
            raise ValueError(f"Hash timestamp alterato per la tile {area}.")

    shared_csv_across_tiles = sum(1 for tiles in csv_to_tiles.values() if len(tiles) > 1)
    if shared_csv_across_tiles > 0:
        raise ValueError(f"Trovati {shared_csv_across_tiles} source CSV condivisi tra tile diverse.")

    # 3. Partizione completa e disgiunta di tutte le finestre
    partitions = manifest.get("partitions", {})
    if set(partitions) != set(ALL_PARTITIONS):
        raise ValueError(f"Chiavi partizioni non valide: {sorted(partitions)}")

    assigned_seen: set[int] = set()
    for part in ALL_PARTITIONS:
        indices = partitions[part]
        part_set = set(indices)
        if len(part_set) != len(indices):
            raise ValueError(f"Indici duplicati nella partizione {part}.")
        dup_cross = assigned_seen & part_set
        if dup_cross:
            raise ValueError(f"Indici presenti in più partizioni (es. {min(dup_cross)} in {part}).")
        out_of_scope = part_set - set(window_meta)
        if out_of_scope:
            raise ValueError(f"Indici fuori perimetro in {part}: es. {min(out_of_scope)}.")
        assigned_seen |= part_set

    if assigned_seen != set(window_meta):
        missing_cnt = len(set(window_meta) - assigned_seen)
        raise ValueError(f"Mancano {missing_cnt} finestre nelle partizioni del manifest.")

    # 4. Verifica confini temporali, embargo e regola holdout temporale puro
    train_set = set(train_areas)
    val_set = set(val_areas)
    split_stats: dict[str, dict[str, Any]] = {}
    split_tiles: dict[str, set[str]] = {}
    split_csv_intervals: dict[str, dict[str, list[tuple[np.datetime64, np.datetime64]]]] = {}

    for part in ALL_PARTITIONS:
        indices = partitions[part]
        tiles_p: set[str] = set()
        csv_int: dict[str, list[tuple[np.datetime64, np.datetime64]]] = defaultdict(list)
        min_d: np.datetime64 | None = None
        max_d: np.datetime64 | None = None

        for g_idx in indices:
            area, csv_id, t_start, t_end = window_meta[g_idx]
            tiles_p.add(area)
            csv_int[csv_id].append((t_start, t_end))
            min_d = t_start if min_d is None or t_start < min_d else min_d
            max_d = t_end if max_d is None or t_end > max_d else max_d

            if part == "fitting":
                if area not in train_set or not (t_end < cutoff_d):
                    raise ValueError(f"Finestra {g_idx} ({area}, {t_end}) viola il contratto di fitting.")
            elif part == "val_spatial":
                if area not in val_set or not (t_end < cutoff_d):
                    raise ValueError(f"Finestra {g_idx} ({area}, {t_end}) viola il contratto di val_spatial.")
            elif part == "val_temporal":
                if area not in train_set or not (t_start >= late_start_d and t_end < val_end_d):
                    raise ValueError(f"Finestra {g_idx} ({area}, {t_start}..{t_end}) viola embargo/cutoff di val_temporal.")
            elif part == "val_combined":
                if area not in val_set or not (t_start >= late_start_d and t_end < val_end_d):
                    raise ValueError(f"Finestra {g_idx} ({area}, {t_start}..{t_end}) viola embargo/cutoff di val_combined.")
            elif part == "reserve":
                if not (t_start >= val_end_d):
                    raise ValueError(f"Finestra {g_idx} ({area}, {t_start}) in reserve prima di {val_end_d}.")

        split_tiles[part] = tiles_p
        split_csv_intervals[part] = csv_int
        split_stats[part] = {
            "windows": len(indices),
            "tiles": len(tiles_p),
            "source_csv_ids": len(csv_int),
            "min_timestamp": str(min_d) if min_d is not None else None,
            "max_timestamp": str(max_d) if max_d is not None else None,
        }

    # Nessuna tile di train può stare in val_temporal se non ha almeno 1 finestra in fitting
    bad_temporal_tiles = split_tiles["val_temporal"] - split_tiles["fitting"]
    if bad_temporal_tiles:
        raise ValueError(
            f"Tile presenti in val_temporal senza finestre di fitting: {sorted(bad_temporal_tiles)}."
        )

    early_max_candidates = [
        np.datetime64(split_stats[p]["max_timestamp"], "D")
        for p in ("fitting", "val_spatial")
        if split_stats[p]["max_timestamp"] is not None
    ]
    late_min_candidates = [
        np.datetime64(split_stats[p]["min_timestamp"], "D")
        for p in ("val_temporal", "val_combined")
        if split_stats[p]["min_timestamp"] is not None
    ]
    if early_max_candidates and late_min_candidates:
        early_latest = max(early_max_candidates)
        late_earliest = min(late_min_candidates)
        empty_days = int((late_earliest - early_latest).astype("timedelta64[D]").astype(int)) - 1
        if empty_days < embargo_days:
            raise ValueError(
                f"Embargo violato: solo {empty_days} giorni liberi tra {early_latest} e {late_earliest} (< {embargo_days})."
            )
    else:
        early_latest = None
        late_earliest = None
        empty_days = None

    # 5. Verifica tutte e 6 le coppie di partizioni attive
    pairwise_active: dict[str, dict[str, int]] = {}
    for left, right in ACTIVE_PAIRS:
        shared_tiles = len(split_tiles[left] & split_tiles[right])
        shared_csvs = sorted(set(split_csv_intervals[left]) & set(split_csv_intervals[right]))
        overlapping_csvs = 0
        for csv_id in shared_csvs:
            ints_l = split_csv_intervals[left][csv_id]
            ints_r = split_csv_intervals[right][csv_id]
            if any(_intervals_overlap(il, ir) for il in ints_l for ir in ints_r):
                overlapping_csvs += 1

        if (left, right) in DISJOINT_GEO_PAIRS and (shared_tiles > 0 or len(shared_csvs) > 0):
            raise ValueError(
                f"Leakage geografico tra {left} e {right}: shared_tiles={shared_tiles}, shared_csv_ids={len(shared_csvs)}."
            )
        if overlapping_csvs > 0:
            raise ValueError(
                f"Overlap temporale su {overlapping_csvs} CSV condivisi tra {left} e {right}."
            )
        pairwise_active[f"{left}__{right}"] = {
            "shared_tiles": shared_tiles,
            "shared_source_csv_ids": len(shared_csvs),
            "source_ids_with_overlapping_intervals": overlapping_csvs,
        }

    return {
        "status": "PASS",
        "manifest_sha256": expected_sha,
        "total_windows": len(window_meta),
        "unique_source_csv_ids": len(csv_to_tiles),
        "source_ids_shared_across_tiles": shared_csv_across_tiles,
        "tile_timestamp_hashes_verified": len(seen_hashes),
        "early_latest_timestamp": str(early_latest) if early_latest is not None else None,
        "late_earliest_timestamp": str(late_earliest) if late_earliest is not None else None,
        "full_empty_calendar_days_between_periods": empty_days,
        "max_window_calendar_span_days": max_span_days,
        "excluded_reasons": dict(manifest.get("excluded_reasons", {})),
        "splits": split_stats,
        "pairwise_active_splits": pairwise_active,
    }


def audit_spatial_split(
    cfg: Mapping[str, Any] | None = None,
    *,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Audit anti-leakage sullo split principale 80/20 per area (`make_train_val_split`)."""
    if cfg is None:
        cfg = load_config()
    split = make_train_val_split(cfg, project_root=project_root)
    if split.mode != "area":
        raise ValueError(f"audit_spatial_split richiede mode='area', trovato {split.mode!r}.")

    train_set = set(split.train_areas)
    val_set = set(split.val_areas)
    if train_set & val_set:
        raise ValueError("Overlap tra train_areas e val_areas nello split 80/20.")

    data_cfg = cfg["data"]
    train_dir = _resolve_path(Path(data_cfg["root"]) / data_cfg["splits"]["train"], project_root)
    train_csvs: set[str] = set()
    val_csvs: set[str] = set()
    n_train_win = 0
    n_val_win = 0

    for area in sorted(train_set | val_set):
        npz_path = train_dir / f"{area}.npz"
        with np.load(npz_path, allow_pickle=True) as d:
            n_area = int(d["target"].shape[0])
        csvs = set(_load_tile_csv_ids(npz_path.with_suffix(".json"), n_area))
        if area in train_set:
            train_csvs |= csvs
            n_train_win += n_area
        else:
            val_csvs |= csvs
            n_val_win += n_area

    shared_csvs = len(train_csvs & val_csvs)
    if shared_csvs > 0:
        raise ValueError(f"Split 80/20 ha {shared_csvs} CSV condivisi tra train e val.")

    return {
        "status": "PASS",
        "mode": split.mode,
        "train_areas": len(train_set),
        "val_areas": len(val_set),
        "train_windows": n_train_win,
        "val_windows": n_val_win,
        "shared_tiles": 0,
        "shared_source_csv_ids": shared_csvs,
        "train_climate_counts": dict(split.train_climate_counts),
        "val_climate_counts": dict(split.val_climate_counts),
    }


def build_spatiotemporal_loaders(
    cfg: Mapping[str, Any],
    manifest: Mapping[str, Any],
    *,
    splits: Sequence[str] = ACTIVE_PARTITIONS,
    batch_size: int | None = None,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, DataLoader]:
    """Costruisce i DataLoader PyTorch per le viste richieste del manifest spazio-temporale."""
    prep = PreprocessingConfig.from_config(cfg)
    if prep.normalize_features or prep.normalize_targets:
        fit_idx = (
            manifest["partitions"]["fitting"]
            if (prep.normalize_features and bool(prep.domain_features))
            else None
        )
        scaler = ArcsinhScaler.from_config(cfg, project_root=project_root, fit_indices=fit_idx)
    else:
        scaler = None
    data_cfg = cfg["data"]
    train_dir = _resolve_path(Path(data_cfg["root"]) / data_cfg["splits"]["train"], project_root)
    bs = int(batch_size or cfg["training"]["batch_size"])
    num_workers = int(data_cfg.get("num_workers", 0))
    collate_fn = VegetationCollateFn.from_preprocessing(prep)
    seed = int(cfg.get("seed", 42))

    loaders: dict[str, DataLoader] = {}
    for split_name in splits:
        indices = manifest["partitions"][split_name]
        ds = VegetationDataset(
            train_dir,
            scaler=scaler,
            preprocessing=prep,
            indices=indices,
            verify_json=True,
        )
        is_fit = split_name == "fitting"
        generator = torch.Generator().manual_seed(seed) if is_fit else None
        loaders[split_name] = DataLoader(
            ds,
            batch_size=bs,
            shuffle=is_fit,
            num_workers=num_workers,
            collate_fn=collate_fn,
            generator=generator,
        )
    return loaders


def _predict_raw_on_split(
    model: torch.nn.Module,
    ckpt_cfg: Mapping[str, Any],
    loader: DataLoader,
    device: torch.device | str,
    *,
    project_root: Path = PROJECT_ROOT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], np.ndarray]:
    prep = PreprocessingConfig.from_config(ckpt_cfg)
    if prep.normalize_targets:
        scaler_path = _resolve_path(
            Path(ckpt_cfg["data"]["root"]) / ckpt_cfg["data"]["scaler_file"], project_root
        )
        scaler = ArcsinhScaler.from_json(scaler_path)
    else:
        scaler = None
    pred_set = predict(model, loader, device=device)
    preds_raw = to_original_scale(pred_set.preds, scaler)
    last_obs_raw = (
        to_original_scale_targets(pred_set.last_obs, scaler)
        if pred_set.last_obs is not None
        else None
    )
    if last_obs_raw is None:
        raise ValueError("Il batch non contiene last_obs.")
    return preds_raw, pred_set.target_raw, pred_set.target_mask, pred_set.areas, last_obs_raw


def _metrics_row(model_label: str, split_name: str, report: Mapping[str, Any]) -> dict[str, Any]:
    ov = report["overall"]
    return {
        "model": model_label,
        "split": split_name,
        "n_samples": int(report["n_samples"]),
        "n_valid_targets": int(report["n_valid_targets"]),
        "rmse": float(ov["rmse"]),
        "mae": float(ov["mae"]),
        "wmape": float(ov["wmape"]),
        "mase": float(ov["mase"]),
        "pinball_loss": float(ov["pinball_loss"]),
        "crps": float(ov["crps"]),
        "coverage": float(ov["coverage"]),
        "interval_width": float(ov["interval_width"]),
        "crossing_rate": float(ov["crossing_rate"]),
    }


def evaluate_spatiotemporal_checkpoints(
    cfg: Mapping[str, Any],
    manifest: Mapping[str, Any],
    ckpt_paths: Mapping[str, Path],
    *,
    output_dir: Path,
    device: str = "auto",
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Valuta i checkpoint addestrati su `fitting` su `val_spatial`, `val_temporal`, `val_combined`."""
    eval_splits = ("val_spatial", "val_temporal", "val_combined")
    loaders = build_spatiotemporal_loaders(cfg, manifest, splits=eval_splits, project_root=project_root)
    dev = resolve_device(device)
    quantiles = tuple(cfg.get("task", {}).get("quantiles", QUANTILES))

    rows: list[dict[str, Any]] = []
    reports: dict[str, dict[str, Any]] = {}
    raw_cache: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, list[str], np.ndarray]]] = {}

    for model_label, ckpt_path in ckpt_paths.items():
        model, ckpt = load_model_from_checkpoint(ckpt_path, device=dev)
        ckpt_cfg = ckpt["config"]
        raw_cache[model_label] = {}
        reports[model_label] = {}

        for sp in eval_splits:
            preds_raw, target_raw, target_mask, areas, last_obs_raw = _predict_raw_on_split(
                model, ckpt_cfg, loaders[sp], dev, project_root=project_root
            )
            raw_cache[model_label][sp] = (preds_raw, target_raw, target_mask, areas, last_obs_raw)
            rep = evaluate_split(
                preds_raw, target_raw, target_mask, areas=areas, naive=last_obs_raw, quantiles=quantiles
            )
            reports[model_label][sp] = rep
            rows.append(_metrics_row(model_label, sp, rep))

        # CQR calibrato esclusivamente su val_spatial (solo per modelli con intervalli o probabilistic_persistence)
        if model_label != "persistence":
            vp, vt, vm, _, _ = raw_cache[model_label]["val_spatial"]
            cqr_offsets = fit_cqr_offsets(vp, vt, vm, quantiles=quantiles)
            cqr_label = f"{model_label}+cqr"
            reports[cqr_label] = {}
            for sp in eval_splits:
                preds_raw, target_raw, target_mask, areas, last_obs_raw = raw_cache[model_label][sp]
                preds_cqr = apply_cqr_offsets(preds_raw, cqr_offsets)
                rep = evaluate_split(
                    preds_cqr, target_raw, target_mask, areas=areas, naive=last_obs_raw, quantiles=quantiles
                )
                reports[cqr_label][sp] = rep
                rows.append(_metrics_row(cqr_label, sp, rep))

    # Ensemble multi-architettura su fitting (MLP + GRU + Transformer + GBDT)
    neural_labels = [
        lbl for name in NEURAL_ENSEMBLE_ORDER for lbl in ckpt_paths if lbl.startswith(f"{name}_")
    ]
    if len(neural_labels) >= 2:
        ens_raw_preds: dict[str, np.ndarray] = {}
        reports["ens_multiarch_st"] = {}
        for sp in eval_splits:
            preds_list = [raw_cache[lbl][sp][0] for lbl in neural_labels]
            _, target_raw, target_mask, areas, last_obs_raw = raw_cache[neural_labels[0]][sp]
            ens_preds = combine_ensemble_predictions(preds_list)
            ens_raw_preds[sp] = ens_preds
            rep = evaluate_split(
                ens_preds, target_raw, target_mask, areas=areas, naive=last_obs_raw, quantiles=quantiles
            )
            reports["ens_multiarch_st"][sp] = rep
            rows.append(_metrics_row("ens_multiarch_st", sp, rep))

        _, vt, vm, _, _ = raw_cache[neural_labels[0]]["val_spatial"]
        ens_offsets = fit_cqr_offsets(ens_raw_preds["val_spatial"], vt, vm, quantiles=quantiles)
        reports["ens_multiarch_st+cqr"] = {}
        for sp in eval_splits:
            _, target_raw, target_mask, areas, last_obs_raw = raw_cache[neural_labels[0]][sp]
            ens_cqr = apply_cqr_offsets(ens_raw_preds[sp], ens_offsets)
            rep = evaluate_split(
                ens_cqr, target_raw, target_mask, areas=areas, naive=last_obs_raw, quantiles=quantiles
            )
            reports["ens_multiarch_st+cqr"][sp] = rep
            rows.append(_metrics_row("ens_multiarch_st+cqr", sp, rep))

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "spatiotemporal_metrics.csv"
    fieldnames = list(rows[0].keys()) if rows else []
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    json_path = output_dir / "spatiotemporal_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "rows": rows,
                "calibration_split": "val_spatial",
                "ensemble_members": neural_labels,
            },
            f,
            indent=2,
        )
    return {"rows": rows, "csv_path": str(csv_path), "json_path": str(json_path)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Split spazio-temporale a 4 viste, audit anti-leakage e verifica benchmark."
    )
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--cutoff", type=str, default="2019-01-01")
    parser.add_argument("--embargo-days", type=int, default=30)
    parser.add_argument("--validation-end", type=str, default="2020-01-01")
    parser.add_argument("--runs-dir", type=str, default="runs/spatiotemporal")
    parser.add_argument("--output-dir", type=str, default="docs/figures/spatiotemporal")
    parser.add_argument("--models", nargs="+", default=None, help="modelli da addestrare/valutare (default: DEFAULT_MODELS)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args(argv)

    if args.train_only and args.eval_only:
        raise ValueError("Specificare al più uno tra --train-only ed --eval-only.")

    cfg = load_config(args.config)
    runs_dir = _resolve_path(args.runs_dir, PROJECT_ROOT)
    out_dir = _resolve_path(args.output_dir, PROJECT_ROOT)
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_dir = _resolve_path(Path(cfg["data"]["root"]) / cfg["data"]["splits"]["train"], PROJECT_ROOT)
    manifest = build_spatiotemporal_split(
        cfg,
        cutoff=args.cutoff,
        embargo_days=args.embargo_days,
        validation_end=args.validation_end,
        project_root=PROJECT_ROOT,
    )
    manifest_path = runs_dir / "split.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    audit_st = audit_spatiotemporal_split(manifest, train_dir)
    audit_sp = audit_spatial_split(cfg, project_root=PROJECT_ROOT)
    audit_path = out_dir / "leakage_audit.json"
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump({"spatial_80_20": audit_sp, "spatiotemporal_4view": audit_st}, f, indent=2)

    print(
        f"[Audit PASS] 80/20: {audit_sp['train_windows']} train / {audit_sp['val_windows']} val | "
        f"4-viste: fitting={audit_st['splits']['fitting']['windows']}, "
        f"val_spatial={audit_st['splits']['val_spatial']['windows']}, "
        f"val_temporal={audit_st['splits']['val_temporal']['windows']}, "
        f"val_combined={audit_st['splits']['val_combined']['windows']} "
        f"(embargo={audit_st['full_empty_calendar_days_between_periods']}gg)"
    )

    if args.audit_only:
        return 0

    explicit_models = args.models is not None
    selected_models = list(args.models) if explicit_models else list(DEFAULT_MODELS)

    if not args.eval_only:
        loaders = build_spatiotemporal_loaders(
            cfg, manifest, splits=("fitting", "val_spatial"), project_root=PROJECT_ROOT
        )
        for model_name in selected_models:
            cfg_m = copy.deepcopy(cfg)
            cfg_m["seed"] = int(args.seed)
            cfg_m["model"]["name"] = model_name
            cfg_m["output"]["dir"] = str(runs_dir)
            exp_name = f"{model_name}_seed{args.seed}"
            cfg_m["output"]["experiment_name"] = exp_name
            train(
                cfg_m,
                loaders["fitting"],
                loaders["val_spatial"],
                output_dir=runs_dir / exp_name,
            )

    if not args.train_only:
        ckpt_paths: dict[str, Path] = {}
        for model_name in selected_models:
            exp_name = f"{model_name}_seed{args.seed}"
            ckpt = runs_dir / exp_name / "best.pt"
            if ckpt.is_file():
                ckpt_paths[exp_name] = ckpt
            elif explicit_models or not args.eval_only:
                raise FileNotFoundError(f"Checkpoint mancante: {ckpt}")
        if not ckpt_paths:
            raise FileNotFoundError(f"Nessun checkpoint trovato in {runs_dir} per seed {args.seed}.")
        res = evaluate_spatiotemporal_checkpoints(
            cfg, manifest, ckpt_paths, output_dir=out_dir, project_root=PROJECT_ROOT
        )
        print(f"Metriche spazio-temporali salvate in {res['csv_path']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
