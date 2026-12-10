"""Valutazione dei modelli addestrati sugli split id / ood_s / ood_t.

Flusso per ogni checkpoint (`runs/<nome>/best.pt`):

1. ricrea il modello con la configurazione salvata nel checkpoint
   (`load_model_from_checkpoint`), quindi preprocessing e architettura
   coincidono sempre con quelli usati in addestramento;
2. costruisce i DataLoader degli split richiesti con lo scaler del SOLO train;
3. calcola le predizioni `(B, 3, 3, 3)` e le riporta sulla scala originale
   degli indici con l'inversa dello scaler (`inverse_transform_predictions`);
4. confronta con `batch["target_raw"]` calcolando le metriche ufficiali
   (src/metrics.py) per indice (NDVI/GNDVI/EVI), complessive (media sui 3 indici),
   per (step, indice) e come macro-media per area;
5. scrive `runs/<nome>/eval/metrics.json` e una tabella riassuntiva
   `summary.csv` / `summary.md` che confronta tutti i checkpoint valutati;
6. salva i grafici diagnostici accanto al report, salvo `--no-plots`.

Scala della MASE
----------------
Come da specifica ufficiale (src/metrics.py), la MASE è calcolata
separatamente per NDVI, GNDVI ed EVI sullo stesso split oggetto di valutazione
come rapporto tra il MAE del modello e il MAE della baseline di persistenza
(`last_obs_raw`, ultimo valore storico valido ripetuto sui 3 step).
Per costruzione, la baseline di persistenza ha MASE = 1.0 su ogni split.

Uso da riga di comando (vedi main.py):

    python main.py eval runs/transformer_f31/best.pt
    python main.py eval runs/*/best.pt --splits id ood_s ood_t
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from src.config import PROJECT_ROOT
from src.contract import QUANTILES, TARGET_SHORT_NAMES, move_batch_to_device
from src.metrics import VIS, metrics as compute_vi_metrics

DEFAULT_EVAL_SPLITS: tuple[str, ...] = ("id", "ood_s", "ood_t")
DEFAULT_BUNDLE_DIR: Path = Path("checkpoints") / "ensemble_4arch"
BUNDLE_MANIFEST_FILE = "manifest.json"
METRICS_FILE = "metrics.json"
METRICS_CQR_FILE = "metrics_cqr.json"
METRICS_CQR_DAYS_FILE = "metrics_cqr_days.json"
PREDICTIONS_FILE_TEMPLATE = "predictions_{split}.npz"
PREDICTIONS_CQR_FILE_TEMPLATE = "predictions_cqr_{split}.npz"
PREDICTIONS_CQR_DAYS_FILE_TEMPLATE = "predictions_cqr_days_{split}.npz"

# Metriche riportate nelle tabelle riassuntive (nome chiave in src/metrics.py).
SUMMARY_METRICS: tuple[str, ...] = (
    "mse",
    "rmse",
    "mae",
    "wmape",
    "mase",
    "pinball_loss",
    "crps",
    "coverage",
    "interval_width",
    "crossing_rate",
)


# =============================================================================
# 1. Predizioni
# =============================================================================


@dataclass
class ForecastMetadata:
    climates: list[str]
    dates: list[str | None]
    sample_indices: np.ndarray
    target_days: np.ndarray   # (N, H), giorni dopo t0


@dataclass
class PredictionSet:
    """Predizioni di un modello su uno split, insieme ai target e ai metadati.

    `preds` è nella scala in cui lavora il modello (normalizzata se
    `preprocessing.normalize_targets` è True); `target_raw` è sempre sulla
    scala originale degli indici.
    """

    preds: np.ndarray        # (N, H, C, Q)
    target_raw: np.ndarray   # (N, H, C)
    target_mask: np.ndarray  # (N, H, C) bool, True = target da escludere
    areas: list[str]         # (N,)
    climates: list[str] | None = None
    sample_idx: np.ndarray | None = None
    last_obs: np.ndarray | None = None
    target_delta_t: np.ndarray | None = None
    metadata: ForecastMetadata | None = None

    def __len__(self) -> int:
        return int(self.preds.shape[0])


@torch.no_grad()
def predict(
    model: nn.Module,
    loader: Iterable[Mapping[str, Any]],
    device: torch.device | str = "cpu",
    *,
    include_metadata: bool = False,
) -> PredictionSet:
    """Esegue il modello su tutto il loader (modalità eval, senza gradienti)."""
    device = torch.device(device)
    model.eval()
    preds, targets, masks, areas = [], [], [], []
    climates: list[str] = []
    sample_indices: list[np.ndarray] = []
    last_obs_list: list[np.ndarray] = []
    target_dts: list[np.ndarray] = []
    dates: list[str | None] = []
    target_days: list[np.ndarray] = []
    has_climate = has_sample_idx = has_last_obs = has_target_dt = True

    for batch in loader:
        batch_dev = move_batch_to_device(batch, device)
        batch_dev.pop("forecast_date", None)
        out = model(batch_dev)
        preds.append(out.detach().cpu().numpy().astype(np.float64))
        targets.append(batch["target_raw"].cpu().numpy().astype(np.float64))
        masks.append(batch["target_mask"].cpu().numpy().astype(bool))
        areas.extend(str(a) for a in batch["area"])
        if has_climate and "climate" in batch:
            climates.extend(str(c) for c in batch["climate"])
        else:
            has_climate = False
        if has_sample_idx and "sample_idx" in batch:
            sample_indices.append(batch["sample_idx"].cpu().numpy().astype(np.int64))
        else:
            has_sample_idx = False
        if has_last_obs and "last_obs" in batch:
            last_obs_list.append(batch["last_obs"].cpu().numpy().astype(np.float64))
        else:
            has_last_obs = False
        if has_target_dt and "target_delta_t" in batch:
            target_dts.append(batch["target_delta_t"].cpu().numpy().astype(np.float64))
        else:
            has_target_dt = False
        if include_metadata:
            dates.extend(batch.get("forecast_date", [None] * out.shape[0]))
            target_days.append(batch["future_target_positions"].cpu().numpy() + 1)

    if not preds:
        raise ValueError("Il loader è vuoto: nessuna predizione calcolata.")
    sample_idx = np.concatenate(sample_indices, axis=0) if has_sample_idx else None
    metadata = None
    if include_metadata:
        metadata = ForecastMetadata(
            climates if has_climate else ["unknown"] * len(dates),
            dates,
            sample_idx if sample_idx is not None else np.arange(len(dates)),
            np.concatenate(target_days),
        )
    return PredictionSet(
        preds=np.concatenate(preds, axis=0),
        target_raw=np.concatenate(targets, axis=0),
        target_mask=np.concatenate(masks, axis=0),
        areas=areas,
        climates=climates if has_climate else None,
        sample_idx=sample_idx,
        last_obs=np.concatenate(last_obs_list, axis=0) if has_last_obs else None,
        target_delta_t=np.concatenate(target_dts, axis=0) if has_target_dt else None,
        metadata=metadata,
    )


def to_original_scale(preds: np.ndarray, scaler: Any | None) -> np.ndarray:
    """Riporta le predizioni `(N, H, C, Q)` sulla scala originale degli indici.

    Con `scaler=None` (target non normalizzati) le predizioni sono già sulla
    scala originale. L'inversa di `standardization_arcsinh` è monotona
    crescente, quindi l'ordine dei quantili resta garantito.
    """
    if scaler is None:
        return np.asarray(preds, dtype=np.float64)
    return np.asarray(scaler.inverse_transform_predictions(np.asarray(preds, dtype=np.float64)), dtype=np.float64)


def to_original_scale_targets(values: np.ndarray, scaler: Any | None) -> np.ndarray:
    """Riporta un tensore target `(N, C)` o `(N, H, C)` (es. `last_obs`) sulla scala originale."""
    if scaler is None:
        return np.asarray(values, dtype=np.float64)
    return np.asarray(scaler.inverse_transform_targets(np.asarray(values, dtype=np.float64)), dtype=np.float64)


def save_predictions_npz(
    path: str | Path,
    preds_raw: np.ndarray,
    pred_set: PredictionSet,
    *,
    last_obs_raw: np.ndarray | None = None,
) -> Path:
    """Salva predizioni (scala originale), target e metadati in formato `.npz` compresso."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "preds_raw": np.asarray(preds_raw, dtype=np.float32),
        "target_raw": np.asarray(pred_set.target_raw, dtype=np.float32),
        "target_mask": np.asarray(pred_set.target_mask, dtype=bool),
        "areas": np.asarray(pred_set.areas, dtype=str),
    }
    if pred_set.climates is not None:
        payload["climates"] = np.asarray(pred_set.climates, dtype=str)
    if pred_set.sample_idx is not None:
        payload["sample_idx"] = np.asarray(pred_set.sample_idx, dtype=np.int64)
    if last_obs_raw is not None:
        payload["last_obs_raw"] = np.asarray(last_obs_raw, dtype=np.float32)
    if pred_set.target_delta_t is not None:
        payload["target_delta_t"] = np.asarray(pred_set.target_delta_t, dtype=np.float32)
    if pred_set.metadata is not None and pred_set.metadata.dates:
        payload["target_days"] = np.asarray(pred_set.metadata.target_days, dtype=np.int64)
        payload["forecast_date"] = np.asarray(
            ["" if d is None else str(d) for d in pred_set.metadata.dates], dtype=str
        )
    np.savez_compressed(out_path, **payload)
    return out_path


def load_predictions_npz(path: str | Path) -> dict[str, np.ndarray]:
    """Carica un file `.npz` salvato da `save_predictions_npz`."""
    npz_path = Path(path)
    if not npz_path.is_file():
        raise FileNotFoundError(f"File predizioni non trovato: {npz_path}")
    with np.load(npz_path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def fit_cqr_offsets(
    val_preds_raw: np.ndarray,
    val_target_raw: np.ndarray,
    val_target_mask: np.ndarray | None = None,
    *,
    quantiles: Sequence[float] = QUANTILES,
    alpha: float | None = None,
    allow_shrink: bool = False,
) -> np.ndarray:
    """Stima gli offset conformi CQR `(H, C)` sulla sola validazione (scala originale).

    Per ogni orizzonte `h` e indice `c` calcola lo score di non-conformità
    `E_i = max(q_low(x_i) - y_i, y_i - q_high(x_i))` e prende il quantile empirico
    con correzione a campione finito `ceil((n + 1) * (1 - alpha)) / n`.
    Con `allow_shrink=False` (default) impone `offsets >= 0` così non restringe
    mai intervalli che raggiungono già la copertura nominale su `val`.
    """
    preds = np.asarray(val_preds_raw, dtype=np.float64)
    target = np.asarray(val_target_raw, dtype=np.float64)
    if preds.ndim != 4 or preds.shape[-1] < 2:
        raise ValueError(f"Attese val_preds_raw (N, H, C, Q>=2), trovata shape {preds.shape}.")
    if target.shape != preds.shape[:-1]:
        raise ValueError(f"Shape incompatibile tra val_target_raw {target.shape} e val_preds_raw {preds.shape}.")
    if val_target_mask is None:
        mask = np.zeros(target.shape, dtype=bool)
    else:
        mask = np.asarray(val_target_mask, dtype=bool)
        if mask.shape != target.shape:
            raise ValueError(f"val_target_mask {mask.shape} != val_target_raw {target.shape}.")

    q = np.asarray(quantiles, dtype=np.float64)
    if alpha is None:
        if q.size < 2:
            raise ValueError("Servono almeno 2 quantili per ricavare alpha.")
        alpha = 1.0 - (float(q[-1]) - float(q[0]))
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha deve essere in (0, 1), trovato {alpha}.")

    _, n_h, n_c, _ = preds.shape
    offsets = np.zeros((n_h, n_c), dtype=np.float64)
    for h in range(n_h):
        for c in range(n_c):
            valid = (
                (~mask[:, h, c])
                & np.isfinite(target[:, h, c])
                & np.isfinite(preds[:, h, c, 0])
                & np.isfinite(preds[:, h, c, -1])
            )
            if not np.any(valid):
                raise ValueError(f"Nessun campione valido in val per CQR a (step={h}, target={c}).")
            scores = np.maximum(
                preds[valid, h, c, 0] - target[valid, h, c],
                target[valid, h, c] - preds[valid, h, c, -1],
            )
            n = int(scores.size)
            level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
            q_hat = float(np.quantile(scores, level, method="inverted_cdf"))
            if not allow_shrink:
                q_hat = max(0.0, q_hat)
            offsets[h, c] = q_hat
    return offsets


def apply_cqr_offsets(preds_raw: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Applica gli offset CQR `(H, C)` agli estremi `[q_low, q_high]` lasciando invariata la mediana."""
    out = np.asarray(preds_raw, dtype=np.float64).copy()
    off = np.asarray(offsets, dtype=np.float64)
    if out.ndim != 4 or out.shape[-1] < 2:
        raise ValueError(f"Attese preds_raw (N, H, C, Q>=2), trovata shape {out.shape}.")
    if off.shape != out.shape[1:3]:
        raise ValueError(f"Shape offsets {off.shape} != attesa {out.shape[1:3]}.")
    out[..., 0] = out[..., 0] - off[None, :, :]
    out[..., -1] = out[..., -1] + off[None, :, :]
    if out.shape[-1] >= 3:
        out[..., 0] = np.minimum(out[..., 0], out[..., 1])
        out[..., -1] = np.maximum(out[..., -1], out[..., -2])
    else:
        mid = 0.5 * (out[..., 0] + out[..., 1])
        out[..., 0] = np.minimum(out[..., 0], mid)
        out[..., 1] = np.maximum(out[..., 1], mid)
    return out


def combine_ensemble_predictions(
    preds_list: Sequence[np.ndarray],
    weights: Sequence[float] | None = None,
) -> np.ndarray:
    """Combina più predizioni `(N, H, C, Q)` tramite media quantile-per-quantile."""
    if len(preds_list) < 2:
        raise ValueError("L'ensemble richiede almeno 2 modelli.")
    arrays = [np.asarray(p, dtype=np.float64) for p in preds_list]
    ref_shape = arrays[0].shape
    if len(ref_shape) != 4:
        raise ValueError(f"Attese predizioni 4D (N, H, C, Q), trovata shape {ref_shape}.")
    for i, arr in enumerate(arrays[1:], start=1):
        if arr.shape != ref_shape:
            raise ValueError(f"Shape incoerente nel membro {i}: {arr.shape} != {ref_shape}.")

    if weights is None:
        w = np.full(len(arrays), 1.0 / len(arrays), dtype=np.float64)
    else:
        if len(weights) != len(arrays):
            raise ValueError(f"Numero di pesi ({len(weights)}) != numero di modelli ({len(arrays)}).")
        w = np.asarray(weights, dtype=np.float64)
        if not np.all(np.isfinite(w)) or np.any(w < 0.0) or float(w.sum()) <= 0.0:
            raise ValueError("I pesi dell'ensemble devono essere finiti, >= 0 e con somma > 0.")
        w = w / float(w.sum())

    out = np.zeros(ref_shape, dtype=np.float64)
    for weight, arr in zip(w, arrays):
        out += weight * arr
    return out


# =============================================================================
# 2. Report delle metriche per uno split (tramite src/metrics.py)
# =============================================================================


def _to_target_with_nan(target_raw: np.ndarray, target_mask: np.ndarray | None) -> np.ndarray:
    """Restituisce `target_raw` con `np.nan` nelle posizioni mascherate (`target_mask=True`)."""
    out = np.asarray(target_raw, dtype=np.float64).copy()
    if target_mask is not None:
        mask = np.asarray(target_mask, dtype=bool)
        if mask.shape != out.shape:
            raise ValueError(f"target_mask {mask.shape} incompatibile con target_raw {out.shape}.")
        out[mask] = np.nan
    return out


def _empty_vi_metrics(n_windows: int, quantiles: Sequence[float]) -> dict[str, Any]:
    """Dizionario coerente con `src.metrics.metrics` quando una cella non ha item validi."""
    out: dict[str, Any] = {
        "n_items": 0,
        "n_windows": int(n_windows),
        "mse": float("nan"),
        "mse_std": float("nan"),
        "rmse": float("nan"),
        "rmse_std": float("nan"),
        "mae": float("nan"),
        "mae_std": float("nan"),
        "wmape": float("nan"),
        "wmape_std": float("nan"),
        "naive_mae": float("nan"),
        "mase": float("nan"),
        "mase_std": float("nan"),
    }
    if len(quantiles) > 1:
        out.update({
            "pinball_loss": float("nan"),
            "pinball_loss_std": float("nan"),
            "crps": float("nan"),
            "crps_std": float("nan"),
            "coverage": float("nan"),
            "interval_width": float("nan"),
            "crossing_rate": float("nan"),
        })
        for tau in quantiles:
            t = float(tau)
            out[f"pinball_q{t:.2f}"] = float("nan")
            out[f"pinball_q{t:.2f}_std"] = float("nan")
    return out


def _safe_vi_metrics(
    pred_vi: np.ndarray,
    target_vi_nan: np.ndarray,
    naive_vi: np.ndarray,
    quantiles: Sequence[float],
    *,
    threshold: float | None = 1.0,
) -> dict[str, Any]:
    """Chiama `src.metrics.metrics` gestendo il caso limite di zero item validi."""
    valid = np.isfinite(target_vi_nan)
    if threshold is not None:
        valid &= np.abs(target_vi_nan) <= threshold
    if not np.any(valid):
        return _empty_vi_metrics(target_vi_nan.shape[0], quantiles)
    return compute_vi_metrics(pred_vi, target_vi_nan, naive_vi, list(quantiles), threshold=threshold)


def _nanmean_or_nan(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    return float(finite.mean()) if finite.size > 0 else float("nan")


def _to_jsonable(obj: Any) -> Any:
    """Converte ricorsivamente array NumPy e scalari in tipi serializzabili in JSON."""
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return value if np.isfinite(value) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def evaluate_split(
    preds_raw: np.ndarray,
    target_raw: np.ndarray,
    target_mask: np.ndarray | None = None,
    areas: Sequence[str] | None = None,
    *,
    naive: np.ndarray | None = None,
    quantiles: Sequence[float] = QUANTILES,
    threshold: float | None = 1.0,
) -> dict[str, Any]:
    """Report completo di uno split tramite `src.metrics.metrics` (scala originale).

    Struttura del risultato:
        n_samples, n_valid_targets
        overall:    media sui 3 indici delle metriche ufficiali (mse, rmse, mae, wmape,
                    mase, pinball_loss, crps, coverage, interval_width, crossing_rate)
        by_target:  {NDVI: {...}, GNDVI: {...}, EVI: {...}} (output diretto di `metrics()`)
        by_horizon_target: {metrica: matrice (H, C)}
        macro_by_area:     {metrica: valore, n_groups}   (solo se `areas` è fornito)
    """
    preds_raw = np.asarray(preds_raw, dtype=np.float64)
    target_raw = np.asarray(target_raw, dtype=np.float64)
    if preds_raw.ndim != 4 or target_raw.shape != preds_raw.shape[:-1]:
        raise ValueError("Attese preds_raw (N, H, C, Q) e target_raw (N, H, C).")

    n_windows, n_h, n_c = target_raw.shape
    q = [float(x) for x in quantiles]
    target_nan = _to_target_with_nan(target_raw, target_mask)

    if naive is None:
        naive_arr = np.full((n_windows, n_c), np.nan, dtype=np.float64)
    else:
        naive_arr = np.asarray(naive, dtype=np.float64)
        if naive_arr.shape != (n_windows, n_c):
            raise ValueError(f"naive shape {naive_arr.shape} incompatibile con {(n_windows, n_c)}.")

    vi_names = VIS[:n_c] if n_c <= len(VIS) else list(TARGET_SHORT_NAMES[:n_c])
    by_target: dict[str, dict[str, Any]] = {}
    for c, name in enumerate(vi_names):
        by_target[name] = _safe_vi_metrics(
            preds_raw[:, :, c, :],
            target_nan[:, :, c],
            naive_arr[:, c],
            q,
            threshold=threshold,
        )

    sample_keys = [k for k in (*SUMMARY_METRICS, "naive_mae") if k in by_target[vi_names[0]]]
    if len(q) > 1:
        for tau in q:
            qk = f"pinball_q{tau:.2f}"
            if qk in by_target[vi_names[0]]:
                sample_keys.append(qk)

    overall: dict[str, float] = {
        key: _nanmean_or_nan([by_target[name][key] for name in vi_names])
        for key in sample_keys
    }

    cell_keys = [k for k in (*SUMMARY_METRICS, "naive_mae") if k in overall]
    by_cell: dict[str, np.ndarray] = {
        key: np.full((n_h, n_c), np.nan, dtype=np.float64) for key in cell_keys
    }
    for h in range(n_h):
        for c in range(n_c):
            cell_res = _safe_vi_metrics(
                preds_raw[:, h : h + 1, c, :],
                target_nan[:, h : h + 1, c],
                naive_arr[:, c],
                q,
                threshold=threshold,
            )
            for key in cell_keys:
                by_cell[key][h, c] = cell_res[key]

    report: dict[str, Any] = {
        "n_samples": int(n_windows),
        "n_valid_targets": int(sum(by_target[name]["n_items"] for name in vi_names)),
        "overall": overall,
        "by_target": by_target,
        "by_horizon_target": by_cell,
        "horizon_order": list(range(1, n_h + 1)),
        "target_order": list(vi_names),
    }

    if areas is not None:
        groups = np.asarray(list(areas))
        if groups.ndim != 1 or groups.size != n_windows:
            raise ValueError("areas deve avere una voce per ogni campione.")
        unique_groups = np.unique(groups)
        group_overalls: list[dict[str, float]] = []
        for g in unique_groups:
            idx = groups == g
            g_rep = evaluate_split(
                preds_raw[idx],
                target_raw[idx],
                None if target_mask is None else np.asarray(target_mask, dtype=bool)[idx],
                areas=None,
                naive=None if naive is None else naive_arr[idx],
                quantiles=q,
                threshold=threshold,
            )
            group_overalls.append(g_rep["overall"])
        macro: dict[str, Any] = {
            key: _nanmean_or_nan([go[key] for go in group_overalls])
            for key in overall
        }
        macro["n_groups"] = int(unique_groups.size)
        report["macro_by_area"] = macro

    return report


def _forecast_season(forecast_date: str | None) -> str:
    if forecast_date is None:
        return "Sconosciuta"
    try:
        month = date.fromisoformat(forecast_date).month
    except ValueError:
        return "Sconosciuta"
    return ("Inverno", "Primavera", "Estate", "Autunno")[month % 12 // 3]


def _mae_by_group(
    median: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    labels: Sequence[str],
    threshold: float | None = 1.0,
) -> dict[str, Any]:
    """MAE per indice, aggregato sui target validi dei tre step di ogni gruppo."""
    groups = np.asarray(labels)
    report = {}
    for label in sorted(set(labels)):
        selected = groups == label
        p, y, m = median[selected], target[selected], mask[selected]
        valid = (~m) & np.isfinite(p) & np.isfinite(y)
        if threshold is not None:
            valid &= np.abs(y) <= threshold
        by_target = {}
        for c, name in enumerate(VIS[: target.shape[-1]]):
            vc = valid[..., c]
            mae_val = float(np.abs(p[..., c] - y[..., c])[vc].mean()) if vc.any() else float("nan")
            by_target[name] = {
                "mae": mae_val,
                "n_valid_targets": int(vc.sum()),
            }
        report[label] = {
            "n_samples": int(selected.sum()),
            "by_target": by_target,
        }
    return report


# =============================================================================
# 4. Valutazione di uno o più checkpoint
# =============================================================================


def parse_split_dirs(specs: Sequence[str] | None) -> dict[str, str]:
    """Analizza argomenti CLI `--split-dir NOME=PERCORSO` in un dizionario `{nome: percorso}`.

    Usato per valutare checkpoint già addestrati su uno split esterno (es. il test
    nascosto fornito a fine progetto) senza modificare il checkpoint né `config.yaml`:

        --splits test --split-dir test=DATA/test_hidden
    """
    out: dict[str, str] = {}
    if not specs:
        return out
    for raw in specs:
        if "=" not in raw:
            raise ValueError(
                f"Formato --split-dir non valido: {raw!r}. Atteso NOME=PERCORSO (es. test=DATA/test_hidden)."
            )
        name, path_str = raw.split("=", 1)
        name = name.strip()
        path_str = path_str.strip()
        if not name or not path_str:
            raise ValueError(
                f"Formato --split-dir non valido: {raw!r}. Sia NOME che PERCORSO devono essere non vuoti."
            )
        if name in ("train", "val"):
            raise ValueError(
                f"Impossibile sovrascrivere lo split '{name}' via --split-dir: train/val provengono "
                "dalla configurazione del checkpoint (stesso scaler e stessa partizione)."
            )
        out[name] = path_str
    return out


def _resolve_eval_config(
    ckpt_cfg: Mapping[str, Any],
    ordered_splits: Sequence[str],
    *,
    split_dirs: Mapping[str, str | Path] | None = None,
    base_cfg: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Copia `ckpt_cfg` iniettando eventuali cartelle split esterne o definite in `config.yaml`."""
    eval_cfg = dict(ckpt_cfg)
    data_cfg = dict(ckpt_cfg.get("data") or {})
    splits_map = dict(data_cfg.get("splits") or {})

    # Fallback: se uno split richiesto è stato aggiunto a `config.yaml` dopo il training,
    # lo ereditiamo per i soli split mancanti dalla config salvata nel checkpoint.
    if base_cfg is not None:
        base_splits = (base_cfg.get("data") or {}).get("splits") or {}
        for sp in ordered_splits:
            if sp not in ("train", "val") and sp not in splits_map and sp in base_splits:
                splits_map[sp] = base_splits[sp]

    # Override esplicito da CLI/API (`--split-dir NOME=PERCORSO`): ha sempre precedenza.
    if split_dirs:
        for name, path in split_dirs.items():
            if name in ("train", "val"):
                raise ValueError(
                    f"Impossibile sovrascrivere lo split '{name}' tramite split_dirs."
                )
            splits_map[str(name)] = str(path)

    data_cfg["splits"] = splits_map
    eval_cfg["data"] = data_cfg
    return eval_cfg


def _data_cache_key(
    cfg: Mapping[str, Any],
    include_forecast_dates: bool,
    domain_stats: Mapping[str, Any] | None = None,
    scaler_file_override: str | Path | None = None,
) -> str:
    """Chiave che identifica i dati prodotti da una configurazione (per riusare i DataLoader)."""
    data_cfg = dict(cfg.get("data") or {})
    raw_val_seed = data_cfg.get("val_split_seed")
    data_cfg["val_split_seed"] = int(raw_val_seed) if raw_val_seed is not None else int(cfg.get("seed", 42))
    return json.dumps(
        {
            "data": data_cfg,
            "preprocessing": cfg.get("preprocessing"),
            "dates": include_forecast_dates,
            "domain_stats": domain_stats,
            "scaler_file_override": str(scaler_file_override) if scaler_file_override is not None else None,
        },
        sort_keys=True,
        default=str,
    )


def _predict_checkpoint_splits(
    checkpoint_path: str | Path,
    *,
    splits: Sequence[str],
    device: str = "auto",
    batch_size: int | None = None,
    loader_cache: dict[str, dict[str, Any]] | None = None,
    project_root: Path = PROJECT_ROOT,
    verbose: bool = True,
    include_metadata: bool = False,
    split_dirs: Mapping[str, str | Path] | None = None,
    base_cfg: Mapping[str, Any] | None = None,
    scaler_file_override: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, PredictionSet], dict[str, np.ndarray], dict[str, np.ndarray | None]]:
    """Carica un checkpoint ed esegue l'inferenza (scala originale) sugli split indicati."""
    from src.dataset import PreprocessingConfig, build_dataloaders
    from src.preprocessing import ArcsinhScaler
    from src.train import load_model_from_checkpoint, resolve_device

    checkpoint_path = Path(checkpoint_path)
    dev = resolve_device(device)
    model, ckpt = load_model_from_checkpoint(checkpoint_path, device=dev)
    ordered_splits = tuple(dict.fromkeys(splits))
    cfg = _resolve_eval_config(ckpt["config"], ordered_splits, split_dirs=split_dirs, base_cfg=base_cfg)
    prep = PreprocessingConfig.from_config(cfg)

    # Stesso scaler (solo train) e stesso preprocessing usati in addestramento.
    needs_scaler = prep.normalize_features or prep.normalize_targets
    ckpt_domain_stats = ckpt.get("domain_stats")
    if needs_scaler:
        if scaler_file_override is not None:
            scaler = ArcsinhScaler.from_json(scaler_file_override)
            if prep.mask_wind_zeros:
                scaler = scaler.with_positive_wind_stats()
            if ckpt_domain_stats is not None:
                scaler = scaler.with_domain_stats(ckpt_domain_stats["mean"], ckpt_domain_stats["var"])
        else:
            scaler = ArcsinhScaler.from_config(cfg, project_root=project_root, domain_stats=ckpt_domain_stats)
    else:
        scaler = None
    target_scaler = scaler if prep.normalize_targets else None

    # I DataLoader dipendono solo da dati, preprocessing e domain_stats: li riusiamo tra checkpoint compatibili.
    key = _data_cache_key(
        cfg,
        include_metadata,
        domain_stats=ckpt_domain_stats,
        scaler_file_override=scaler_file_override,
    )
    cache = loader_cache.setdefault(key, {}) if loader_cache is not None else {}
    missing = [s for s in ordered_splits if s not in cache]
    if missing:
        if verbose:
            print(f"  Caricamento split {missing} ...")
        cache.update(
            build_dataloaders(
                cfg, splits=missing, scaler=scaler, batch_size=batch_size,
                project_root=project_root, include_forecast_dates=include_metadata,
            )
        )

    quantiles = cfg.get("task", {}).get("quantiles", QUANTILES)
    exp_name = checkpoint_path.parent.name if checkpoint_path.name == "best.pt" else checkpoint_path.stem
    meta: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "experiment": exp_name,
        "model": cfg["model"]["name"],
        "num_features": int(ckpt["num_features"]),
        "best_epoch": int(ckpt["best_epoch"]),
        "best_val_loss": float(ckpt["best_val_loss"]),
        "quantiles": list(quantiles),
    }

    pred_sets: dict[str, PredictionSet] = {}
    preds_raw: dict[str, np.ndarray] = {}
    last_obs_raw: dict[str, np.ndarray | None] = {}
    for split in ordered_splits:
        pred_set = predict(model, cache[split], dev, include_metadata=include_metadata)
        pred_sets[split] = pred_set
        preds_raw[split] = to_original_scale(pred_set.preds, target_scaler)
        last_obs_raw[split] = (
            to_original_scale_targets(pred_set.last_obs, target_scaler)
            if pred_set.last_obs is not None
            else None
        )
    return meta, pred_sets, preds_raw, last_obs_raw


def _build_report_from_predictions(
    meta: Mapping[str, Any],
    preds_by_split: Mapping[str, np.ndarray],
    pred_sets: Mapping[str, PredictionSet],
    splits: Sequence[str],
    *,
    last_obs_by_split: Mapping[str, np.ndarray | None] | None = None,
    experiment_name: str | None = None,
    extra_fields: Mapping[str, Any] | None = None,
    verbose: bool = True,
    plots_dir: Path | None = None,
) -> dict[str, Any]:
    """Costruisce il report completo sugli split richiesti a partire da predizioni già calcolate."""
    quantiles = meta.get("quantiles", QUANTILES)
    report: dict[str, Any] = {
        "checkpoint": meta.get("checkpoint"),
        "experiment": experiment_name if experiment_name is not None else meta["experiment"],
        "model": meta["model"],
        "num_features": meta.get("num_features"),
        "best_epoch": meta.get("best_epoch"),
        "best_val_loss": meta.get("best_val_loss"),
        "splits": {},
    }
    if extra_fields:
        report.update(extra_fields)

    for split in splits:
        start = time.time()
        pred_set = pred_sets[split]
        preds_raw = preds_by_split[split]
        naive = last_obs_by_split.get(split) if last_obs_by_split is not None else None
        split_report = evaluate_split(
            preds_raw, pred_set.target_raw, pred_set.target_mask, pred_set.areas,
            naive=naive, quantiles=quantiles,
        )
        report["splits"][split] = split_report
        if plots_dir is not None and pred_set.metadata is not None:
            from src.eval_plots import plot_split

            median_idx = int(np.flatnonzero(np.isclose(quantiles, 0.5))[0])
            median = preds_raw[..., median_idx]
            seasons = [_forecast_season(day) for day in pred_set.metadata.dates]
            climates = pred_set.metadata.climates
            if any(climate != "unknown" for climate in climates):
                split_report["by_climate"] = _mae_by_group(
                    median, pred_set.target_raw, pred_set.target_mask, climates,
                )
            else:
                split_report["climate_note"] = "La classe climatica è sconosciuta per il 100% delle finestre."
            split_report["by_season"] = _mae_by_group(
                median, pred_set.target_raw, pred_set.target_mask, seasons,
            )
            plot_split(split, split_report, pred_set, preds_raw, plots_dir / split)
        if verbose:
            o = report["splits"][split]["overall"]
            print(
                f"  {split:6s} | N={len(pred_set):6d} | MAE {o['mae']:.4f} | RMSE {o['rmse']:.4f} | "
                f"MASE {o.get('mase', float('nan')):.3f} | CRPS {o.get('crps', float('nan')):.4f} | "
                f"pinball {o.get('pinball_loss', float('nan')):.4f} | cov80 {o.get('coverage', float('nan')):.3f} | "
                f"{time.time() - start:.1f}s"
            )
    return report


def summary_rows(reports: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Righe (esperimento, split, indice) con le metriche principali, per CSV e tabelle."""
    rows: list[dict[str, Any]] = []
    for rep in reports:
        for split, split_rep in rep["splits"].items():
            blocks = [("ALL", split_rep["overall"])] + list(split_rep["by_target"].items())
            for target, metrics in blocks:
                row = {"experiment": rep["experiment"], "model": rep["model"], "split": split, "target": target}
                row.update({m: metrics.get(m) for m in SUMMARY_METRICS})
                rows.append(row)
    return rows


def _fmt(value: Any, digits: int = 4) -> str:
    return "–" if value is None or (isinstance(value, float) and not np.isfinite(value)) else f"{value:.{digits}f}"


def summary_markdown(reports: Sequence[Mapping[str, Any]]) -> str:
    """Tabella markdown con le metriche complessive e le note sui dati per ciascuno split."""
    header = "| Esperimento | Split | RMSE | MAE | WMAPE | MASE | Pinball | CRPS | Copertura 80% |"
    lines = [header, "|" + "---|" * 9]
    notes = []
    for rep in reports:
        for split, split_rep in rep["splits"].items():
            o = split_rep["overall"]
            lines.append(
                f"| `{rep['experiment']}` | `{split}` | {_fmt(o.get('rmse'))} | {_fmt(o.get('mae'))} | "
                f"{_fmt(o.get('wmape'))} | {_fmt(o.get('mase'), 3)} | {_fmt(o.get('pinball_loss'))} | "
                f"{_fmt(o.get('crps'))} | {_fmt(o.get('coverage'), 3)} |"
            )
            if note := split_rep.get("climate_note"):
                notes.append(f"- `{rep['experiment']}` / `{split}`. {note}")
    if notes:
        lines.extend(["", *notes])
    return "\n".join(lines) + "\n"


def write_report(report: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_to_jsonable(report), indent=2), encoding="utf-8")


def write_summary(reports: Sequence[Mapping[str, Any]], output_dir: Path) -> tuple[Path, Path]:
    """Scrive `summary.csv` (per indice) e `summary.md` (complessivo) in `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = summary_rows(reports)
    csv_path = output_dir / "summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["experiment", "model", "split", "target", *SUMMARY_METRICS])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (_to_jsonable(v) if v is not None else "") for k, v in row.items()})
    md_path = output_dir / "summary.md"
    md_path.write_text(summary_markdown(reports), encoding="utf-8")
    return csv_path, md_path


def _save_split_predictions(
    target_dir: Path,
    splits: Sequence[str],
    preds_by_split: Mapping[str, np.ndarray],
    pred_sets: Mapping[str, PredictionSet],
    last_obs_by_split: Mapping[str, np.ndarray | None],
    *,
    template: str = PREDICTIONS_FILE_TEMPLATE,
) -> None:
    for split in splits:
        save_predictions_npz(
            target_dir / template.format(split=split),
            preds_by_split[split],
            pred_sets[split],
            last_obs_raw=last_obs_by_split.get(split),
        )


def _check_ensemble_alignment(
    member_pred_sets: Sequence[Mapping[str, PredictionSet]],
    splits: Sequence[str],
) -> None:
    ref_sets = member_pred_sets[0]
    for split in splits:
        ref = ref_sets[split]
        for idx, cur_sets in enumerate(member_pred_sets[1:], start=1):
            cur = cur_sets[split]
            if cur.target_raw.shape != ref.target_raw.shape or not np.allclose(cur.target_raw, ref.target_raw, atol=1e-6):
                raise ValueError(f"target_raw incompatibile tra membro 0 e membro {idx} su split '{split}'.")
            if not np.array_equal(cur.target_mask, ref.target_mask):
                raise ValueError(f"target_mask incompatibile tra membro 0 e membro {idx} su split '{split}'.")
            if cur.areas != ref.areas:
                raise ValueError(f"areas incompatibile tra membro 0 e membro {idx} su split '{split}'.")


def _prediction_set_days(pred_set: PredictionSet) -> np.ndarray:
    """Estrae i giorni effettivi da t0 `(N, H)` da un `PredictionSet`."""
    if pred_set.metadata is not None and np.any(pred_set.metadata.target_days > 0):
        return np.asarray(pred_set.metadata.target_days, dtype=np.float64)
    if pred_set.target_delta_t is not None and np.any(pred_set.target_delta_t > 0):
        return np.asarray(pred_set.target_delta_t, dtype=np.float64)
    raise ValueError("CQR per fascia di giorni richiede target_days o target_delta_t positivi.")


def _calibrate_cqr_predictions(
    preds_by_split: Mapping[str, np.ndarray],
    pred_sets: Mapping[str, PredictionSet],
    needed_splits: Sequence[str],
    *,
    quantiles: Sequence[float],
    cqr_by_days: bool,
) -> tuple[dict[str, np.ndarray], dict[str, Any], str, str, str, str, str]:
    """Applica la calibrazione CQR stimata su `val` (per passo o per fascia di giorni)."""
    val_ps = pred_sets["val"]
    if not cqr_by_days:
        offsets = fit_cqr_offsets(
            preds_by_split["val"], val_ps.target_raw, val_ps.target_mask, quantiles=quantiles
        )
        cqr_preds = {sp: apply_cqr_offsets(preds_by_split[sp], offsets) for sp in needed_splits}
        return (
            cqr_preds,
            {"cqr_offsets": offsets},
            "+cqr",
            METRICS_CQR_FILE,
            PREDICTIONS_CQR_FILE_TEMPLATE,
            "plots_cqr",
            "CQR stimato su val",
        )

    from src.cqr_days import DAY_BINS, DAY_CUTOFFS, apply_binned_offsets, fit_binned_offsets

    q = np.asarray(quantiles, dtype=np.float64)
    if q.size < 2:
        raise ValueError("Servono almeno 2 quantili per ricavare alpha nella CQR.")
    alpha = 1.0 - (float(q[-1]) - float(q[0]))
    days_by_split = {sp: _prediction_set_days(pred_sets[sp]) for sp in needed_splits}
    offsets = fit_binned_offsets(
        preds_by_split["val"],
        val_ps.target_raw,
        val_ps.target_mask,
        days_by_split["val"],
        alpha=alpha,
        allow_shrink=False,
    )
    cqr_preds = {
        sp: apply_binned_offsets(preds_by_split[sp], days_by_split[sp], offsets)
        for sp in needed_splits
    }
    extra = {
        "cqr_mode": "by_days",
        "cqr_day_cutoffs": list(DAY_CUTOFFS),
        "cqr_day_bins": list(DAY_BINS),
        "cqr_offsets": offsets,
    }
    return (
        cqr_preds,
        extra,
        "+cqr_days",
        METRICS_CQR_DAYS_FILE,
        PREDICTIONS_CQR_DAYS_FILE_TEMPLATE,
        "plots_cqr_days",
        "CQR per fascia di giorni stimato su val",
    )


def run_evaluation(
    checkpoints: Sequence[str | Path],
    *,
    splits: Sequence[str] = DEFAULT_EVAL_SPLITS,
    split_dirs: Mapping[str, str | Path] | None = None,
    device: str = "auto",
    batch_size: int | None = None,
    summary_dir: str | Path | None = None,
    use_mase: bool = True,
    make_plots: bool = True,
    save_preds: bool = False,
    calibrate_cqr: bool = False,
    cqr_by_days: bool = False,
    ensemble: bool = False,
    ensemble_members: Sequence[str | Path] | None = None,
    ensemble_name: str = "ensemble",
    project_root: Path = PROJECT_ROOT,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Valuta tutti i checkpoint, salva `metrics.json` accanto a ciascuno e la tabella riassuntiva.

    Ogni report finisce in `<cartella del checkpoint>/eval/metrics.json`; il
    riepilogo comparativo in `summary_dir` (default: `runs/eval_summary/`).
    Le figure delle predizioni base si trovano in `<cartella del checkpoint>/eval/plots/`.

    Opzioni aggiuntive:
    - `split_dirs`: dizionario `{nome_split: percorso}` per valutare checkpoint già
      addestrati su split esterni non presenti nel checkpoint (es. test set nascosto);
    - `save_preds`: salva `predictions_<split>.npz` nella cartella `eval/` di ogni modello;
    - `calibrate_cqr`: stima gli offset CQR sulla sola validazione (`val`) e aggiunge il
      report `<experiment>+cqr` salvando `metrics_cqr.json`;
    - `cqr_by_days`: attiva `calibrate_cqr` stimando gli offset per fascia di giorni
      effettivi da `t0` (`<experiment>+cqr_days`, `metrics_cqr_days.json`);
    - `ensemble` / `ensemble_members`: calcola l'ensemble (media dei quantili sulla scala
      originale) dei checkpoint indicati salvandolo in `<summary_dir>/<ensemble_name>/`.
    """
    from src.config import load_config

    if not checkpoints:
        raise ValueError("Nessun checkpoint da valutare.")
    paths = [Path(c) for c in checkpoints]
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint non trovato: {p}")

    do_ensemble = bool(ensemble or ensemble_members is not None)
    member_paths = [Path(c) for c in ensemble_members] if ensemble_members is not None else list(paths)
    if do_ensemble:
        if len(member_paths) < 2:
            raise ValueError("L'ensemble richiede almeno 2 checkpoint.")
        for p in member_paths:
            if not p.is_file():
                raise FileNotFoundError(f"Checkpoint membro ensemble non trovato: {p}")

    do_cqr = bool(calibrate_cqr or cqr_by_days)
    requested_splits = tuple(dict.fromkeys(splits))
    needed_splits = tuple(dict.fromkeys((*requested_splits, "val"))) if do_cqr else requested_splits

    cfg_file = Path(project_root) / "config.yaml"
    base_cfg = load_config(cfg_file) if cfg_file.is_file() else load_config()
    runs_dir = Path(project_root) / base_cfg.get("output", {}).get("dir", "runs")

    loader_cache: dict[str, dict[str, Any]] = {}
    cached_outputs: dict[Path, tuple[dict[str, Any], dict[str, PredictionSet], dict[str, np.ndarray], dict[str, np.ndarray | None]]] = {}

    def _get_outputs(ckpt_path: Path) -> tuple[dict[str, Any], dict[str, PredictionSet], dict[str, np.ndarray], dict[str, np.ndarray | None]]:
        resolved = ckpt_path.resolve()
        if resolved not in cached_outputs:
            cached_outputs[resolved] = _predict_checkpoint_splits(
                ckpt_path,
                splits=needed_splits,
                device=device,
                batch_size=batch_size,
                loader_cache=loader_cache,
                project_root=project_root,
                verbose=verbose,
                include_metadata=make_plots or save_preds or cqr_by_days,
                split_dirs=split_dirs,
                base_cfg=base_cfg,
            )
        return cached_outputs[resolved]

    reports = []
    for path in paths:
        if verbose:
            print(f"\nValutazione di {path}")
        eval_dir = path.parent / "eval"
        plots_dir = eval_dir / "plots" if make_plots else None
        meta, pred_sets, preds_raw, last_obs_raw = _get_outputs(path)
        naive_map = last_obs_raw if use_mase else None
        rep = _build_report_from_predictions(
            meta, preds_raw, pred_sets, requested_splits, last_obs_by_split=naive_map, verbose=verbose, plots_dir=plots_dir,
        )
        write_report(rep, eval_dir / METRICS_FILE)
        if plots_dir is not None:
            from src.eval_plots import plot_training_history
            from src.train import HISTORY_NAME

            plot_training_history(path.parent / HISTORY_NAME, plots_dir / "training_loss.png")
        if save_preds:
            _save_split_predictions(eval_dir, needed_splits, preds_raw, pred_sets, last_obs_raw)
        reports.append(rep)

        if do_cqr:
            cqr_preds, extra_cqr, suffix, metrics_name, preds_tpl, _, tag = _calibrate_cqr_predictions(
                preds_raw,
                pred_sets,
                needed_splits,
                quantiles=meta["quantiles"],
                cqr_by_days=cqr_by_days,
            )
            if verbose:
                print(f"  [{tag}] {meta['experiment']}{suffix}")
            rep_cqr = _build_report_from_predictions(
                meta,
                cqr_preds,
                pred_sets,
                requested_splits,
                last_obs_by_split=naive_map,
                experiment_name=f"{rep['experiment']}{suffix}",
                extra_fields=extra_cqr,
                verbose=verbose,
            )
            write_report(rep_cqr, eval_dir / metrics_name)
            if save_preds:
                _save_split_predictions(
                    eval_dir,
                    needed_splits,
                    cqr_preds,
                    pred_sets,
                    last_obs_raw,
                    template=preds_tpl,
                )
            reports.append(rep_cqr)

    out_dir = Path(summary_dir) if summary_dir is not None else runs_dir / "eval_summary"

    if do_ensemble:
        if verbose:
            print(f"\nValutazione ensemble '{ensemble_name}' ({len(member_paths)} membri)")
        member_outputs = [_get_outputs(mp) for mp in member_paths]
        _check_ensemble_alignment([mo[1] for mo in member_outputs], needed_splits)
        ref_meta = member_outputs[0][0]
        ref_sets = member_outputs[0][1]
        ref_last_obs = member_outputs[0][3]
        ens_naive_map = ref_last_obs if use_mase else None
        ens_preds = {
            sp: combine_ensemble_predictions([mo[2][sp] for mo in member_outputs])
            for sp in needed_splits
        }
        ens_meta = {
            "checkpoint": None,
            "experiment": ensemble_name,
            "model": "ensemble",
            "num_features": None,
            "best_epoch": None,
            "best_val_loss": None,
            "quantiles": ref_meta["quantiles"],
        }
        ens_extra = {"members": [mo[0]["experiment"] for mo in member_outputs]}
        ens_dir = out_dir / ensemble_name
        ens_plots_dir = ens_dir / "plots" if make_plots else None
        ens_rep = _build_report_from_predictions(
            ens_meta,
            ens_preds,
            ref_sets,
            requested_splits,
            last_obs_by_split=ens_naive_map,
            extra_fields=ens_extra,
            verbose=verbose,
            plots_dir=ens_plots_dir,
        )
        write_report(ens_rep, ens_dir / METRICS_FILE)
        if save_preds:
            _save_split_predictions(ens_dir, needed_splits, ens_preds, ref_sets, ref_last_obs)
        reports.append(ens_rep)

        if do_cqr:
            ens_cqr_preds, extra_cqr, suffix, metrics_name, preds_tpl, plots_subdir, tag = _calibrate_cqr_predictions(
                ens_preds,
                ref_sets,
                needed_splits,
                quantiles=ens_meta["quantiles"],
                cqr_by_days=cqr_by_days,
            )
            if verbose:
                print(f"  [{tag}] {ensemble_name}{suffix}")
            ens_cqr_plots_dir = ens_dir / plots_subdir if make_plots else None
            ens_rep_cqr = _build_report_from_predictions(
                ens_meta,
                ens_cqr_preds,
                ref_sets,
                requested_splits,
                last_obs_by_split=ens_naive_map,
                experiment_name=f"{ensemble_name}{suffix}",
                extra_fields={**ens_extra, **extra_cqr},
                verbose=verbose,
                plots_dir=ens_cqr_plots_dir,
            )
            write_report(ens_rep_cqr, ens_dir / metrics_name)
            if save_preds:
                _save_split_predictions(
                    ens_dir,
                    needed_splits,
                    ens_cqr_preds,
                    ref_sets,
                    ref_last_obs,
                    template=preds_tpl,
                )
            reports.append(ens_rep_cqr)

    csv_path, md_path = write_summary(reports, out_dir)
    if verbose:
        print("\n" + summary_markdown(reports))
        print(f"Report per checkpoint: <cartella checkpoint>/eval/{METRICS_FILE}")
        if make_plots:
            print("Grafici per checkpoint: <cartella checkpoint>/eval/plots/")
        print(f"Riepilogo: {csv_path} e {md_path}")
    return reports


def export_ensemble_bundle(
    checkpoints: Sequence[str | Path],
    scaler_path: str | Path,
    cqr_offsets: np.ndarray | Sequence[Sequence[float]],
    output_dir: str | Path,
    *,
    ensemble_name: str = "ensemble_4arch",
    quantiles: Sequence[float] = QUANTILES,
    cqr_calibration_note: str = "CQR offsets fitted exclusively on internal validation split (val)",
) -> Path:
    """Esporta un bundle auto-contenuto (checkpoint + scaler.json + offset CQR congelati).

    Consente di valutare l'ensemble finale su qualsiasi dataset esterno con il solo
    percorso della cartella dati (`python main.py test <dataset_path>`), senza avere
    `DATA/train_multi_output_clear_sky/` né riaddestrare.
    """
    if len(checkpoints) < 2:
        raise ValueError("Il bundle ensemble richiede almeno 2 checkpoint.")
    ckpt_paths = [Path(c) for c in checkpoints]
    for p in ckpt_paths:
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint non trovato: {p}")

    scaler_src = Path(scaler_path)
    if not scaler_src.is_file():
        raise FileNotFoundError(f"File scaler.json non trovato: {scaler_src}")

    offsets = np.asarray(cqr_offsets, dtype=np.float64)
    if offsets.ndim != 2 or offsets.shape[0] <= 0 or offsets.shape[1] <= 0 or not np.all(np.isfinite(offsets)):
        raise ValueError(f"cqr_offsets deve essere una matrice 2D finita non vuota, trovata shape {offsets.shape}.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scaler_dst = out_dir / "scaler.json"
    if scaler_src.resolve() != scaler_dst.resolve():
        shutil.copy2(scaler_src, scaler_dst)

    members: list[str] = []
    seen: set[str] = set()
    for p in ckpt_paths:
        fname = f"{p.parent.name}.pt" if p.name == "best.pt" else p.name
        if fname in seen:
            raise ValueError(f"Nome file duplicato nel bundle ensemble: {fname!r}.")
        seen.add(fname)
        dst = out_dir / fname
        if p.resolve() != dst.resolve():
            shutil.copy2(p, dst)
        members.append(fname)

    manifest = {
        "format_version": 1,
        "ensemble_name": str(ensemble_name),
        "scaler_file": "scaler.json",
        "quantiles": [float(q) for q in quantiles],
        "cqr_offsets": offsets.tolist(),
        "cqr_calibration_note": str(cqr_calibration_note),
        "members": members,
    }
    (out_dir / BUNDLE_MANIFEST_FILE).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_dir


def run_bundle_test(
    dataset_dir: str | Path,
    *,
    bundle_dir: str | Path | None = None,
    split_name: str = "test",
    device: str = "auto",
    batch_size: int | None = None,
    output_dir: str | Path | None = None,
    use_mase: bool = True,
    make_plots: bool = True,
    save_preds: bool = False,
    project_root: Path = PROJECT_ROOT,
    verbose: bool = True,
) -> dict[str, Any]:
    """Valuta il bundle pre-addestrato `ensemble_4arch+cqr` su un dataset esterno.

    Richiede unicamente `dataset_dir` (cartella di file `<area>.npz`/`.json` nello
    stesso formato del benchmark). Usa `scaler.json`, `domain_stats` nei checkpoint e
    gli offset CQR congelati dentro il bundle, senza accedere a `DATA/train_*`.
    """
    data_dir = Path(dataset_dir).expanduser().resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Cartella dataset non trovata: {data_dir}")
    if split_name in ("train", "val"):
        raise ValueError(f"split_name non può essere '{split_name}' in run_bundle_test.")

    bdir = (
        Path(bundle_dir).expanduser().resolve()
        if bundle_dir is not None
        else (Path(project_root) / DEFAULT_BUNDLE_DIR)
    )
    manifest_path = bdir / BUNDLE_MANIFEST_FILE
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest del bundle non trovato: {manifest_path}. "
            "Assicurati che il repository contenga `checkpoints/ensemble_4arch/manifest.json`."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    scaler_rel = manifest.get("scaler_file")
    scaler_path = (bdir / str(scaler_rel)).resolve() if scaler_rel else None
    if scaler_path is not None and not scaler_path.is_file():
        raise FileNotFoundError(f"Scaler del bundle non trovato: {scaler_path}")

    members_raw = manifest.get("members") or []
    member_paths = [(bdir / str(m)).resolve() for m in members_raw]
    if len(member_paths) < 2:
        raise ValueError(f"Il manifest {manifest_path} deve elencare almeno 2 membri.")
    for mp in member_paths:
        if not mp.is_file():
            raise FileNotFoundError(f"Checkpoint membro del bundle non trovato: {mp}")

    ensemble_name = str(manifest.get("ensemble_name", "ensemble_4arch"))
    raw_offsets = manifest.get("cqr_offsets")
    cqr_offsets = np.asarray(raw_offsets, dtype=np.float64) if raw_offsets is not None else None

    if verbose:
        print(f"Valutazione bundle '{ensemble_name}' ({len(member_paths)} modelli) su: {data_dir}")

    loader_cache: dict[str, dict[str, Any]] = {}
    member_outputs: list[
        tuple[dict[str, Any], dict[str, PredictionSet], dict[str, np.ndarray], dict[str, np.ndarray | None]]
    ] = []
    for idx, mp in enumerate(member_paths, start=1):
        if verbose:
            print(f"  [{idx:2d}/{len(member_paths)}] Inferenza {mp.stem} ...", flush=True)
        member_outputs.append(
            _predict_checkpoint_splits(
                mp,
                splits=(split_name,),
                device=device,
                batch_size=batch_size,
                loader_cache=loader_cache,
                project_root=project_root,
                verbose=(idx == 1 and verbose),
                include_metadata=make_plots or save_preds,
                split_dirs={split_name: data_dir},
                scaler_file_override=scaler_path,
            )
        )

    _check_ensemble_alignment([mo[1] for mo in member_outputs], (split_name,))
    ref_meta = member_outputs[0][0]
    ref_sets = member_outputs[0][1]
    ref_last_obs = member_outputs[0][3]
    naive_map = ref_last_obs if use_mase else None

    ens_preds = {
        split_name: combine_ensemble_predictions([mo[2][split_name] for mo in member_outputs]),
    }
    ens_meta = {
        "checkpoint": None,
        "experiment": ensemble_name,
        "model": "ensemble",
        "num_features": None,
        "best_epoch": None,
        "best_val_loss": None,
        "quantiles": ref_meta["quantiles"],
    }
    ens_extra: dict[str, Any] = {
        "members": [mo[0]["experiment"] for mo in member_outputs],
        "bundle_dir": str(bdir),
        "dataset_dir": str(data_dir),
    }

    out_dir = Path(output_dir) if output_dir is not None else (Path(project_root) / "runs" / "test_eval")
    out_dir.mkdir(parents=True, exist_ok=True)

    ens_plots_dir = out_dir / "plots" if make_plots else None
    ens_rep = _build_report_from_predictions(
        ens_meta,
        ens_preds,
        ref_sets,
        (split_name,),
        last_obs_by_split=naive_map,
        extra_fields=ens_extra,
        verbose=verbose,
        plots_dir=ens_plots_dir,
    )
    write_report(ens_rep, out_dir / METRICS_FILE)
    if save_preds:
        _save_split_predictions(out_dir, (split_name,), ens_preds, ref_sets, ref_last_obs)

    reports: list[dict[str, Any]] = [ens_rep]
    ens_rep_cqr: dict[str, Any] | None = None
    if cqr_offsets is not None:
        ens_cqr_preds = {split_name: apply_cqr_offsets(ens_preds[split_name], cqr_offsets)}
        if verbose:
            print(f"  [CQR congelato da val] {ensemble_name}+cqr")
        ens_cqr_plots_dir = out_dir / "plots_cqr" if make_plots else None
        ens_rep_cqr = _build_report_from_predictions(
            ens_meta,
            ens_cqr_preds,
            ref_sets,
            (split_name,),
            last_obs_by_split=naive_map,
            experiment_name=f"{ensemble_name}+cqr",
            extra_fields={**ens_extra, "cqr_mode": "frozen_val", "cqr_offsets": cqr_offsets},
            verbose=verbose,
            plots_dir=ens_cqr_plots_dir,
        )
        write_report(ens_rep_cqr, out_dir / METRICS_CQR_FILE)
        if save_preds:
            _save_split_predictions(
                out_dir,
                (split_name,),
                ens_cqr_preds,
                ref_sets,
                ref_last_obs,
                template=PREDICTIONS_CQR_FILE_TEMPLATE,
            )
        reports.append(ens_rep_cqr)

    csv_path, md_path = write_summary(reports, out_dir)
    if verbose:
        print("\n" + summary_markdown(reports))
        final_rep = ens_rep_cqr if ens_rep_cqr is not None else ens_rep
        by_target = final_rep["splits"][split_name]["by_target"]
        print(f"Dettaglio per indice ({final_rep['experiment']}):")
        for vi_name, tm in by_target.items():
            print(
                f"  {vi_name:5s} | MAE {tm['mae']:.4f} | RMSE {tm['rmse']:.4f} | "
                f"MASE {tm.get('mase', float('nan')):.3f} | CRPS {tm.get('crps', float('nan')):.4f} | "
                f"pinball {tm.get('pinball_loss', float('nan')):.4f} | cov80 {tm.get('coverage', float('nan')):.3f}"
            )
        print(f"\nReport salvati in: {out_dir} ({csv_path.name}, {md_path.name}, {METRICS_CQR_FILE})")

    return {"raw": ens_rep, "cqr": ens_rep_cqr, "output_dir": str(out_dir)}
