"""CQR condizionato sui giorni effettivi da t0, applicato a posteriori alle predizioni salvate.

Confronta, sulle stesse predizioni grezze (`predictions_<split>.npz`), tre calibrazioni stimate solo su `val`:

- `per_passo`: offset per passo e indice, come `main.py eval --calibrate-cqr`;
- `per_fascia`: offset per fascia di giorni effettivi e indice (anche negativi, cioè intervalli più stretti);
- `per_fascia_min0`: come `per_fascia`, ma con offset non negativi come in `main.py eval`;
- `scalato_g<γ>`: offset per indice moltiplicato per `(giorni / giorni_rif) ** γ` (CQR normalizzato).

Esempio:
    python -m src.cqr_days runs/eval_summary_4arch/ensemble_4arch --output-dir docs/figures/cqr_days
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from src.contract import QUANTILES, TARGET_SHORT_NAMES
from src.eval import apply_cqr_offsets, fit_cqr_offsets, load_predictions_npz
from src.metrics import metrics

DAY_CUTOFFS = (8, 15, 22, 29)
DAY_BINS = ("1–7", "8–14", "15–21", "22–28", "29+")
REFERENCE_DAYS = 10.0
TEST_SPLITS = ("id", "ood_s", "ood_t")


def target_days(data: dict[str, np.ndarray]) -> np.ndarray:
    """Giorni effettivi da t0 `(N, H)`; usa `target_delta_t` se `target_days` manca."""
    days = data["target_days"] if "target_days" in data else data["target_delta_t"]
    days = np.asarray(days, dtype=np.float64)
    if not np.any(days > 0):
        raise ValueError("giorni dal t0 assenti o nulli: riesportare con main.py eval --save-preds.")
    return days


def _alpha(quantiles: Sequence[float]) -> float:
    return 1.0 - (float(quantiles[-1]) - float(quantiles[0]))


def _valid(preds: np.ndarray, target: np.ndarray, mask: np.ndarray, days: np.ndarray) -> np.ndarray:
    return (
        ~mask
        & np.isfinite(target)
        & np.isfinite(preds[..., 0])
        & np.isfinite(preds[..., -1])
        & (np.isfinite(days) & (days > 0))[..., None]
    )


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    n = int(scores.size)
    if n == 0:
        raise ValueError("nessun campione di calibrazione")
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, level, method="inverted_cdf"))


def _scores(preds: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.maximum(preds[..., 0] - target, target - preds[..., -1])


def day_bin_index(days: np.ndarray, cutoffs: Sequence[float] = DAY_CUTOFFS) -> np.ndarray:
    return np.digitize(np.nan_to_num(days, nan=0.0), cutoffs)


def fit_binned_offsets(
    preds: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    days: np.ndarray,
    *,
    cutoffs: Sequence[float] = DAY_CUTOFFS,
    alpha: float | None = None,
    allow_shrink: bool = True,
    min_samples: int = 200,
) -> np.ndarray:
    """Offset `(n_fasce, C)`: quantile conforme degli score per fascia di giorni, unendo i passi.

    Le fasce con meno di `min_samples` campioni ereditano l'offset della fascia precedente.
    """
    alpha = _alpha(QUANTILES) if alpha is None else alpha
    valid = _valid(preds, target, mask, days)
    bins = np.broadcast_to(day_bin_index(days, cutoffs)[..., None], target.shape)
    scores = _scores(preds, target)
    offsets = np.full((len(cutoffs) + 1, target.shape[-1]), np.nan)
    for c in range(target.shape[-1]):
        for b in range(len(cutoffs) + 1):
            keep = valid[..., c] & (bins[..., c] == b)
            if keep.sum() >= min_samples:
                offsets[b, c] = _conformal_quantile(scores[..., c][keep], alpha)
            elif b > 0:
                offsets[b, c] = offsets[b - 1, c]
            else:
                offsets[b, c] = _conformal_quantile(scores[..., c][valid[..., c]], alpha)
    return offsets if allow_shrink else np.maximum(offsets, 0.0)


def apply_binned_offsets(
    preds: np.ndarray, days: np.ndarray, offsets: np.ndarray, *, cutoffs: Sequence[float] = DAY_CUTOFFS
) -> np.ndarray:
    widen = offsets[day_bin_index(days, cutoffs)]  # (N, H, C)
    return _widen(preds, widen)


def _scale(days: np.ndarray, gamma: float, reference: float) -> np.ndarray:
    return np.power(np.clip(np.nan_to_num(days, nan=reference), 1.0, None) / reference, gamma)


def fit_scaled_offsets(
    preds: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    days: np.ndarray,
    *,
    gamma: float,
    reference: float = REFERENCE_DAYS,
    alpha: float | None = None,
) -> np.ndarray:
    """Offset `(C,)` stimati sugli score divisi per `(giorni / reference) ** gamma`."""
    alpha = _alpha(QUANTILES) if alpha is None else alpha
    valid = _valid(preds, target, mask, days)
    scaled = _scores(preds, target) / _scale(days, gamma, reference)[..., None]
    return np.array([_conformal_quantile(scaled[..., c][valid[..., c]], alpha) for c in range(target.shape[-1])])


def apply_scaled_offsets(
    preds: np.ndarray, days: np.ndarray, offsets: np.ndarray, *, gamma: float, reference: float = REFERENCE_DAYS
) -> np.ndarray:
    return _widen(preds, _scale(days, gamma, reference)[..., None] * offsets[None, None, :])


def _widen(preds: np.ndarray, widen: np.ndarray) -> np.ndarray:
    out = np.asarray(preds, dtype=np.float64).copy()
    out[..., 0] = np.minimum(out[..., 0] - widen, out[..., 1])
    out[..., -1] = np.maximum(out[..., -1] + widen, out[..., -2])
    return out


def estimate_gamma(preds: np.ndarray, target: np.ndarray, mask: np.ndarray, days: np.ndarray) -> float:
    """Pendenza log–log tra giorni e MAE della mediana su `val` (crescita dell'errore con l'orizzonte)."""
    valid = _valid(preds, target, mask, days)
    error = np.abs(preds[..., 1] - target)
    d = np.broadcast_to(days[..., None], target.shape)[valid]
    e = error[valid]
    levels = np.unique(d)
    centers, maes = [], []
    for level in levels:
        sel = d == level
        if sel.sum() >= 100:
            centers.append(level)
            maes.append(e[sel].mean())
    if len(centers) < 2:
        raise ValueError("servono almeno due valori di giorni con 100 campioni per stimare gamma")
    return float(np.polyfit(np.log(centers), np.log(maes), 1)[0])


def interval_score(lo: np.ndarray, hi: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Interval (Winkler) score: ampiezza più penalità 2/α per le osservazioni fuori."""
    return (hi - lo) + (2.0 / alpha) * (np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0))


def evaluate(
    preds: np.ndarray, data: dict[str, np.ndarray], days: np.ndarray, method: str, split: str
) -> list[dict]:
    target = data["target_raw"].astype(np.float64)
    target = np.where(data["target_mask"], np.nan, target)
    last = data["last_obs_raw"].astype(np.float64)
    alpha = _alpha(QUANTILES)
    bins = day_bin_index(days)
    rows = []
    for c, name in enumerate(TARGET_SHORT_NAMES):
        groups = [("Tutti", np.ones(days.shape, dtype=bool))]
        groups += [(label, bins == b) for b, label in enumerate(DAY_BINS)]
        groups += [("36+", days >= 36)]
        for label, selection in groups:
            y = np.where(selection, target[..., c], np.nan)
            keep = np.isfinite(y) & (np.abs(y) <= 1.0)
            if not keep.any():
                continue
            scores = metrics(preds[..., c, :], y, last[:, c], QUANTILES)
            p = preds[..., c, :][keep]
            rows.append({
                "metodo": method,
                "split": split,
                "indice": name,
                "giorni": label,
                "n_target": int(keep.sum()),
                "copertura_80": scores["coverage"],
                "ampiezza_media": scores["interval_width"],
                "interval_score": float(interval_score(p[:, 0], p[:, -1], y[keep], alpha).mean()),
                "crps": scores["crps"],
                "pinball": scores["pinball_loss"],
                "mase": scores["mase"],
            })
    return rows


def calibrators(val: dict[str, np.ndarray], val_days: np.ndarray, gammas: Sequence[float]) -> dict[str, Callable]:
    preds = val["preds_raw"].astype(np.float64)
    target = val["target_raw"].astype(np.float64)
    mask = val["target_mask"].astype(bool)
    step_offsets = fit_cqr_offsets(preds, target, mask)
    bin_offsets = fit_binned_offsets(preds, target, mask, val_days)
    bin_offsets_min0 = np.maximum(bin_offsets, 0.0)
    out: dict[str, Callable] = {
        "grezzo": lambda p, d: np.asarray(p, dtype=np.float64),
        "per_passo": lambda p, d: apply_cqr_offsets(p, step_offsets),
        "per_fascia": lambda p, d: apply_binned_offsets(p, d, bin_offsets),
        "per_fascia_min0": lambda p, d: apply_binned_offsets(p, d, bin_offsets_min0),
    }
    for gamma in gammas:
        offsets = fit_scaled_offsets(preds, target, mask, val_days, gamma=gamma)
        out[f"scalato_g{gamma:.2f}"] = (
            lambda p, d, o=offsets, g=gamma: apply_scaled_offsets(p, d, o, gamma=g)
        )
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions_dir", type=Path, help="cartella con predictions_<split>.npz (senza CQR)")
    parser.add_argument("--splits", nargs="+", default=list(TEST_SPLITS))
    parser.add_argument("--gammas", nargs="*", type=float, default=[0.5, 1.0], help="esponenti fissi per lo scalamento")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    output = args.output_dir or args.predictions_dir / "cqr_days"

    try:
        val = load_predictions_npz(args.predictions_dir / "predictions_val.npz")
        val_days = target_days(val)
        gamma_hat = estimate_gamma(
            val["preds_raw"].astype(np.float64), val["target_raw"].astype(np.float64),
            val["target_mask"].astype(bool), val_days,
        )
        gammas = sorted({round(g, 2) for g in [*args.gammas, gamma_hat]})
        methods = calibrators(val, val_days, gammas)
        rows = []
        for split in ["val", *args.splits]:
            data = val if split == "val" else load_predictions_npz(args.predictions_dir / f"predictions_{split}.npz")
            days = target_days(data)
            for name, calibrate in methods.items():
                rows.extend(evaluate(calibrate(data["preds_raw"], days), data, days, name, split))
    except (FileNotFoundError, KeyError, ValueError) as error:
        parser.error(str(error))

    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "cqr_per_giorni.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"gamma stimato su val: {gamma_hat:.3f}")
    print(csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
