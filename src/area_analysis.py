"""Analisi delle predizioni per singola area (e profilo latitudinale se le aree sono latitudini).

Esempio:
    python -m src.area_analysis runs/eval_summary_4arch/ensemble_4arch --split ood_s --output-dir docs/figures/area_analysis
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Sequence

import numpy as np

from src.contract import QUANTILES, TARGET_SHORT_NAMES
from src.eval import _forecast_season, load_predictions_npz
from src.metrics import metrics

LATITUDE_BANDS: tuple[tuple[float, float, str], ...] = (
    (36.0, 42.0, "36–41,75°N (Sud)"),
    (42.0, 48.0, "42–47,75°N (Centro-Sud)"),
    (48.0, 55.0, "48–54,75°N (Temperata)"),
    (55.0, 58.0, "55–57,75°N (Nord)"),
    (58.0, 65.0, "≥58°N (Boreale)"),
)


def _are_numeric_areas(labels: Sequence[str]) -> bool:
    if not labels:
        return False
    try:
        for label in labels:
            val = float(label)
            if not np.isfinite(val):
                return False
        return True
    except ValueError:
        return False


def _sort_areas(labels: Sequence[str]) -> list[str]:
    unique = list(set(str(a) for a in labels))
    if _are_numeric_areas(unique):
        return sorted(unique, key=lambda s: float(s))
    return sorted(unique)


def _valid_days(data: dict[str, np.ndarray], selection: np.ndarray) -> np.ndarray:
    days_key = "target_days" if "target_days" in data else "target_delta_t"
    if days_key not in data:
        return np.array([], dtype=np.float64)
    days = data[days_key][selection].astype(np.float64)
    ndvi_idx = TARGET_SHORT_NAMES.index("NDVI")
    target_ndvi = data["target_raw"][selection, :, ndvi_idx].astype(np.float64)
    valid_ndvi = (
        (~data["target_mask"][selection, :, ndvi_idx])
        & np.isfinite(target_ndvi)
        & (np.abs(target_ndvi) <= 1.0)
    )
    sel_days = days[valid_ndvi]
    return sel_days[np.isfinite(sel_days) & (sel_days > 0)]


def _compute_subset_metrics(
    data: dict[str, np.ndarray],
    selection: np.ndarray,
) -> dict[str, float | int]:
    target = data["target_raw"][selection].astype(np.float64)
    target_masked = np.where(data["target_mask"][selection], np.nan, target)
    preds = data["preds_raw"][selection].astype(np.float64)
    last_obs = data["last_obs_raw"][selection].astype(np.float64)

    per_index = [
        metrics(preds[:, :, c, :], target_masked[:, :, c], last_obs[:, c], QUANTILES)
        for c in range(len(TARGET_SHORT_NAMES))
    ]
    ndvi_idx = TARGET_SHORT_NAMES.index("NDVI")
    ndvi_m = per_index[ndvi_idx]
    valid_days = _valid_days(data, selection)

    if "forecast_date" in data:
        dates = data["forecast_date"][selection]
        winter_frac = float(np.mean([_forecast_season(str(d)) == "Inverno" for d in dates]))
    else:
        winter_frac = float("nan")

    return {
        "n_finestre": int(selection.sum()),
        "n_target": int(sum(m["n_items"] for m in per_index)),
        "n_target_ndvi": int(ndvi_m["n_items"]),
        "giorni_mediani": float(np.median(valid_days)) if valid_days.size else float("nan"),
        "quota_29_plus": float((valid_days >= 29).mean()) if valid_days.size else float("nan"),
        "quota_inverno": winter_frac,
        "mae": float(np.mean([m["mae"] for m in per_index])),
        "mae_persistenza": float(np.mean([m["naive_mae"] for m in per_index])),
        "mase": float(np.mean([m["mase"] for m in per_index])),
        "crps": float(np.mean([m["crps"] for m in per_index])),
        "copertura_80": float(np.mean([m["coverage"] for m in per_index])),
        "ampiezza_media": float(np.mean([m["interval_width"] for m in per_index])),
        "mae_ndvi": float(ndvi_m["mae"]),
        "mase_ndvi": float(ndvi_m["mase"]),
        "copertura_ndvi": float(ndvi_m["coverage"]),
    }


def analyze_areas(data: dict[str, np.ndarray]) -> list[dict]:
    """Calcola le metriche per ogni area unica presente in `data['areas']`."""
    areas_arr = np.asarray([str(a) for a in data["areas"]])
    rows: list[dict] = []
    for area in _sort_areas(areas_arr):
        sel = areas_arr == area
        if not np.any(sel):
            continue
        summary = _compute_subset_metrics(data, sel)
        rows.append({"area": area, **summary})
    return rows


def summarize_latitude_bands(
    data: dict[str, np.ndarray],
    bands: Sequence[tuple[float, float, str]] = LATITUDE_BANDS,
) -> list[dict]:
    """Aggrega i target per fascia latitudinale quando le aree sono latitudini numeriche."""
    areas_arr = np.asarray([str(a) for a in data["areas"]])
    if not _are_numeric_areas(list(set(areas_arr))):
        raise ValueError("summarize_latitude_bands richiede etichette di area numeriche.")
    lats = np.asarray([float(a) for a in areas_arr], dtype=np.float64)
    total_windows = len(lats)
    rows: list[dict] = []
    for lo, hi, label in bands:
        sel = (lats >= lo) & (lats < hi)
        if not np.any(sel):
            continue
        summary = _compute_subset_metrics(data, sel)
        rows.append({
            "fascia": label,
            "n_aree": int(len(set(areas_arr[sel]))),
            "n_finestre": summary["n_finestre"],
            "quota_finestre": float(summary["n_finestre"]) / float(total_windows),
            "giorni_mediani": summary["giorni_mediani"],
            "quota_29_plus": summary["quota_29_plus"],
            "mae": summary["mae"],
            "mae_persistenza": summary["mae_persistenza"],
            "mase": summary["mase"],
            "crps": summary["crps"],
            "copertura_80": summary["copertura_80"],
            "ampiezza_media": summary["ampiezza_media"],
        })
    return rows


def _plot_latitude_profile(rows: list[dict], split: str, label: str, output: Path) -> None:
    from matplotlib.ticker import PercentFormatter

    from src.eval_plots import _figure

    lats = np.array([float(r["area"]) for r in rows])
    mae = np.array([float(r["mae"]) for r in rows])
    pers = np.array([float(r["mae_persistenza"]) for r in rows])
    mase = np.array([float(r["mase"]) for r in rows])
    cov = np.array([float(r["copertura_80"]) for r in rows])
    n_win = np.array([float(r["n_finestre"]) for r in rows])

    fig = _figure(10.5, 7.6)
    axes = fig.subplots(3, 1, sharex=True)

    # Pannello 1: MAE modello vs persistenza
    ax0 = axes[0]
    ax0.axvspan(58.0, lats.max() + 0.5, color="#a24d0d", alpha=0.07, zorder=0)
    ax0.fill_between(lats, mae, pers, color="#16735d", alpha=0.10, label="Guadagno sulla persistenza")
    ax0.plot(lats, pers, color="#666666", linestyle="--", marker="s", markersize=3.5, linewidth=1.4, label="MAE persistenza")
    ax0.plot(lats, mae, color="#a24d0d", marker="o", markersize=4.2, linewidth=1.8, label="MAE modello")
    ax0.set_ylabel("MAE medio")
    ax0.set_title("Errore assoluto medio rispetto alla persistenza", loc="left", fontsize=11, weight="bold")
    ax0.grid(axis="y", alpha=0.25)
    ax0.legend(loc="upper left", frameon=False, fontsize=9)

    # Pannello 2: MASE + volume finestre su asse secondario
    ax1 = axes[1]
    ax1.axvspan(58.0, lats.max() + 0.5, color="#a24d0d", alpha=0.07, zorder=0)
    ax1_vol = ax1.twinx()
    ax1_vol.bar(lats, n_win, width=0.38, color="#888888", alpha=0.18, label="Finestre per area", zorder=1)
    ax1_vol.set_ylabel("N. finestre", color="#666666", fontsize=9)
    ax1_vol.tick_params(axis="y", labelcolor="#666666", labelsize=8)
    ax1_vol.set_ylim(0, n_win.max() * 1.25)
    ax1_vol.spines["top"].set_visible(False)

    ax1.set_zorder(ax1_vol.get_zorder() + 1)
    ax1.patch.set_visible(False)
    ax1.axhline(1.0, color="#555555", linestyle="--", linewidth=1.2, label="Persistenza (1,00)")
    med_mase = float(np.median(mase))
    ax1.axhline(med_mase, color="#16735d", linestyle=":", linewidth=1.1, label=f"Mediana aree ({med_mase:.3f})")
    ax1.plot(lats, mase, color="#16735d", marker="o", markersize=4.2, linewidth=1.8, label="MASE", zorder=4)
    ax1.set_ylabel("MASE")
    ax1.set_ylim(min(0.60, float(mase.min()) - 0.04), max(1.09, float(mase.max()) + 0.04))
    ax1.set_title("Errore relativo alla persistenza (MASE) e numerosità campionaria", loc="left", fontsize=11, weight="bold")
    ax1.grid(axis="y", alpha=0.25)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_vol.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", ncols=4, frameon=False, fontsize=8.5)

    # Pannello 3: Copertura q10-q90
    ax2 = axes[2]
    ax2.axvspan(58.0, lats.max() + 0.5, color="#a24d0d", alpha=0.07, zorder=0)
    ax2.axhline(0.80, color="#555555", linestyle="--", linewidth=1.2, label="Nominale (80%)")
    ax2.plot(lats, cov, color="#4b5eb4", marker="o", markersize=4.2, linewidth=1.8, label="Copertura q10–q90")
    ax2.set_ylabel("Copertura 80%")
    ax2.set_xlabel("Latitudine (°N)")
    y_lo = min(0.45, float(cov.min()) - 0.04)
    y_hi = max(0.92, float(cov.max()) + 0.04)
    ax2.set_ylim(y_lo, y_hi)
    ax2.yaxis.set_major_formatter(PercentFormatter(1))
    ax2.set_title("Copertura degli intervalli q10–q90 (area evidenziata: fascia boreale ≥58°N)", loc="left", fontsize=11, weight="bold")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="lower left", frameon=False, fontsize=9)

    ax2.set_xlim(lats.min() - 0.5, lats.max() + 0.5)
    fig.suptitle(f"Profilo per singola area su {split} · {label}", fontsize=14, weight="bold")
    fig.savefig(output, dpi=180)


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions_dir", type=Path, help="cartella dei file di predizioni .npz")
    parser.add_argument("--split", default="ood_s", help="split da analizzare (default: ood_s)")
    parser.add_argument("--raw", action="store_true", help="usa predictions_<split>.npz senza CQR")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--label", default=None, help="nome del modello da mostrare nel grafico")
    args = parser.parse_args(argv)

    prefix = "predictions" if args.raw else "predictions_cqr"
    label = args.label or args.predictions_dir.name + ("" if args.raw else "+cqr")
    output = args.output_dir or args.predictions_dir / f"area_analysis_{args.split}"
    try:
        data = load_predictions_npz(args.predictions_dir / f"{prefix}_{args.split}.npz")
        area_rows = analyze_areas(data)
    except (FileNotFoundError, KeyError, ValueError) as error:
        parser.error(str(error))
    if not area_rows:
        parser.error("Nessuna area valida trovata nello split richiesto.")

    output.mkdir(parents=True, exist_ok=True)
    area_csv = output / "metriche_per_area.csv"
    _write_csv(area_csv, area_rows)
    print(area_csv)

    if _are_numeric_areas([r["area"] for r in area_rows]):
        band_rows = summarize_latitude_bands(data)
        if band_rows:
            band_csv = output / "metriche_per_fascia_latitudine.csv"
            _write_csv(band_csv, band_rows)
            print(band_csv)
        plot_path = output / f"errore_per_latitudine_{args.split}.png"
        _plot_latitude_profile(area_rows, args.split, label, plot_path)
        print(plot_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
