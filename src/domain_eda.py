"""Domain Exploratory Data Analysis (Domain EDA) — Fisica della Clorofilla e Agrometeorologia.

Protocollo metodologico (zero test-set peeking):
- Le Sezioni 1–4 e la diagnosi degli artefatti sensore/E-OBS sono calcolate ESCLUSIVAMENTE
  sullo split `train` (104.699 finestre) e ancorate alla letteratura biofisica/agronomica
  (Gitelson et al., 1996, 2003; Allen et al., 1998 FAO-56; Porter & Gawith, 1999). Tutte le
  scelte di feature engineering in `src/preprocessing.py` derivano unicamente da qui.
- La caratterizzazione degli split `id`, `ood_s` e `ood_t` (Sezione 5) è prodotta in sola
  lettura come appendice diagnostica per interpretare a posteriori l'error analysis finale,
  senza alcuno sconfinamento nella progettazione di soglie, feature o iperparametri.

Temi analizzati:
1. Spettroscopia della clorofilla e saturazione di Beer-Lambert (solo `train`):
   - transizione ottica suolo/stoppie (Red > Green, GNDVI > NDVI) vs chioma clorofilliana
     attiva (Green > Red, NDVI > GNDVI);
   - saturazione dell'NDVI ad alta biomassa rispetto a EVI e al Chlorophyll Index Green
     (CI_green = 2*GNDVI / (1 - GNDVI), Gitelson et al. 2003);
   - ricostruzione algebrica del rapporto visibile Green/Red senza bande grezze.
2. Fenologia delle colture europee per clima di Köppen (solo `train`):
   - inversione stagionale interna al `train` tra cereali autunno-vernini mediterranei
     (Csa/BSk: picco primaverile, senescenza/mietitura estiva) e colture temperato-continentali/boreali
     (Cfb/Dfb/Dfc: picco tardo-primaverile/estivo), che rende ambiguo il solo `day_of_year`.
3. Driver agrometeorologici della sintesi e degradazione della clorofilla (solo `train`):
   - Vapor Pressure Deficit (VPD, formula di Tetens, FAO-56) x Pioggia cumulata;
   - soglie termiche fisiologiche dei cereali (Porter & Gawith, 1999): base GDD (5°C),
     ottimo fotosintetico e soglia critica di Heat Stress (>30°C).
4. Dinamica temporale, artefatti nubi/vento ed eteroschedasticità dei quantili (solo `train`):
   - compressione del quantile alto (q0.9) per saturazione e coda lunga bassa (q0.1) per
     senescenza/raccolto ad alti livelli di clorofilla;
   - allargamento dell'incertezza (q0.9 - q0.1) in funzione dell'orizzonte effettivo Δt (giorni);
   - nubi/ombre residue nei giorni "clear-sky" a t0 (34% del `train`) e bimodalità `wind == 0`
     in 32/84 aree del `train` (stazioni E-OBS mancanti codificate con 0.0).
5. Appendice diagnostica sugli split di benchmark (`id`, `ood_s`, `ood_t` — sola lettura):
   - distribuzione per fascia latitudinale di `ood_s` e anomalie termico-evaporative estive di `ood_t`.

Uso:
    python -m src.domain_eda
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if __package__ is None:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.preprocessing import resolve_train_areas

# Indici colonne canoniche in history / future (21 feature)
COL_WIND = 0
COL_HUM = 1
COL_RAD = 2
COL_RAIN = 3
COL_PRES = 4
COL_TAVG = 5
COL_TMIN = 6
COL_TMAX = 7
COL_THICK = 8
COL_THIN = 9
COL_SHADOW = 10
COL_DOY = 11
COL_NDVI = 18
COL_GNDVI = 19
COL_EVI = 20


def parse_lat_band(area: str) -> str:
    """Mappa sia i tile MGRS Sentinel-2 (es. '29SND') sia le latitudini di ood_s (es. '36.25')
    nelle 4 fasce latitudinali europee standard MGRS:
      - S (32°-40°N): Mediterraneo / Sud Europa
      - T (40°-48°N): Sud-Centro Europa
      - U (48°-56°N): Centro-Nord Europa
      - V (56°-64°N): Nord Europa / Boreale
    """
    try:
        lat = float(area)
        if lat < 40.0:
            return "32-40°N (Fascia S)"
        if lat < 48.0:
            return "40-48°N (Fascia T)"
        if lat < 56.0:
            return "48-56°N (Fascia U)"
        return "56-64°N (Fascia V)"
    except ValueError:
        if len(area) >= 3 and area[:2].isdigit():
            band = area[2].upper()
            mapping = {
                "S": "32-40°N (Fascia S)",
                "T": "40-48°N (Fascia T)",
                "U": "48-56°N (Fascia U)",
                "V": "56-64°N (Fascia V)",
            }
            return mapping.get(band, "Altro")
        return "Altro"


def compute_vpd_kpa(temp_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """Calcola il Vapor Pressure Deficit (VPD, in kPa) con l'equazione di Tetens.

    Restituisce NaN dove temperatura o umidità sono NaN.
    """
    es = 0.6108 * np.exp((17.27 * temp_c) / (temp_c + 237.3))
    deficit_frac = np.clip(1.0 - rh_pct / 100.0, 0.0, 1.0)
    return es * deficit_frac


def extract_domain_table(
    split_name: str,
    split_dir: Path,
    *,
    allowed_areas: set[str] | None = None,
) -> pd.DataFrame:
    """Estrae una tabella compatta per campione con indicatori biofisici e agrometeo."""
    npz_files = [p for p in sorted(split_dir.glob("*.npz")) if allowed_areas is None or p.stem in allowed_areas]
    records: list[dict[str, Any]] = []

    for npz_path in npz_files:
        area = npz_path.stem
        lat_band = parse_lat_band(area)
        try:
            lat_num = float(area)
        except ValueError:
            lat_num = np.nan

        with np.load(npz_path, allow_pickle=True) as d:
            h_arr = d["history"]
            hts_arr = d["history_timestamps"]
            f_arr = d["future"]
            t_arr = d["target"]                    # (N, 3, 3) -> [NDVI, GNDVI, EVI]
            pos_arr = d["future_target_positions"]  # (N, 3)
            clim_arr = d["climate"]

            n = len(t_arr)
            # Concatena tutte le finestre dell'area (CSR) per calcolare VPD/GDD/medie in modo vettorizzato
            h_lens = np.array([h_arr[i].shape[0] for i in range(n)], dtype=np.int64)
            p1_arr = pos_arr[:, 0].astype(np.int64)
            p2_arr = pos_arr[:, 1].astype(np.int64)
            p3_arr = pos_arr[:, 2].astype(np.int64)
            dt_s1_arr = p1_arr + 1
            dt_s2_arr = p2_arr + 1
            dt_s3_arr = p3_arr + 1

            h_cat = np.concatenate(list(h_arr), axis=0).astype(np.float64, copy=False)
            h_offsets = np.zeros(n + 1, dtype=np.int64)
            np.cumsum(h_lens, out=h_offsets[1:])

            f_wins = [f_arr[i][: p3_arr[i] + 1] for i in range(n)]
            f_cat = np.concatenate(f_wins, axis=0).astype(np.float64, copy=False)
            f_offsets = np.zeros(n + 1, dtype=np.int64)
            np.cumsum(dt_s3_arr, out=f_offsets[1:])

            def csr_nanmean(vals_1d: np.ndarray, offsets: np.ndarray) -> np.ndarray:
                valid = ~np.isnan(vals_1d)
                clean = np.where(valid, vals_1d, 0.0)
                sums = np.add.reduceat(clean, offsets[:-1])
                cnts = np.add.reduceat(valid.astype(np.int64), offsets[:-1])
                out = np.full(len(offsets) - 1, np.nan, dtype=np.float64)
                nz = cnts > 0
                out[nz] = sums[nz] / cnts[nz]
                return out

            def csr_nanmax(vals_1d: np.ndarray, offsets: np.ndarray) -> np.ndarray:
                valid = ~np.isnan(vals_1d)
                clean = np.where(valid, vals_1d, -np.inf)
                mx = np.maximum.reduceat(clean, offsets[:-1])
                mx[mx == -np.inf] = np.nan
                return mx

            vpd_h_1d = compute_vpd_kpa(h_cat[:, COL_TAVG], h_cat[:, COL_HUM])
            vpd_f_1d = compute_vpd_kpa(f_cat[:, COL_TAVG], f_cat[:, COL_HUM])
            vpd_max_f_1d = compute_vpd_kpa(f_cat[:, COL_TMAX], f_cat[:, COL_HUM])
            gdd_f_1d = np.where(np.isnan(f_cat[:, COL_TAVG]), np.nan, np.maximum(0.0, f_cat[:, COL_TAVG] - 5.0))
            heat_f_1d = np.where(np.isnan(f_cat[:, COL_TMAX]), np.nan, np.maximum(0.0, f_cat[:, COL_TMAX] - 30.0))
            dtr_f_1d = f_cat[:, COL_TMAX] - f_cat[:, COL_TMIN]
            wind_zero_1d = np.where(np.isnan(h_cat[:, COL_WIND]), np.nan, (h_cat[:, COL_WIND] == 0.0).astype(np.float64))

            tavg_fut_means = csr_nanmean(f_cat[:, COL_TAVG], f_offsets)
            tmax_fut_means = csr_nanmean(f_cat[:, COL_TMAX], f_offsets)
            tmax_fut_maxs = csr_nanmax(f_cat[:, COL_TMAX], f_offsets)
            hum_fut_means = csr_nanmean(f_cat[:, COL_HUM], f_offsets)
            rad_fut_means = csr_nanmean(f_cat[:, COL_RAD], f_offsets)
            rain_fut_means = csr_nanmean(f_cat[:, COL_RAIN], f_offsets)
            rain_hist_means = csr_nanmean(h_cat[:, COL_RAIN], h_offsets)
            vpd_hist_means = csr_nanmean(vpd_h_1d, h_offsets)
            vpd_fut_means = csr_nanmean(vpd_f_1d, f_offsets)
            vpd_max_fut_means = csr_nanmean(vpd_max_f_1d, f_offsets)
            gdd_fut_means = csr_nanmean(gdd_f_1d, f_offsets)
            heat_fut_means = csr_nanmean(heat_f_1d, f_offsets)
            dtr_fut_means = csr_nanmean(dtr_f_1d, f_offsets)
            wind_zero_fracs = csr_nanmean(wind_zero_1d, h_offsets)

            for i in range(n):
                h = h_arr[i]   # (L_h, 21)
                f = f_arr[i]   # (L_f, 21)
                targ = t_arr[i]  # (3, 3)
                hl = int(h_lens[i])

                t_now_str = str(hts_arr[i][-1])[:10]
                year = int(t_now_str[:4])
                month = int(t_now_str[5:7])
                doy_t0 = float(h[-1, COL_DOY])

                # 3 osservazioni clear-sky storiche
                valid_idx = np.flatnonzero(~np.isnan(h[:, COL_NDVI]))
                idx0 = int(valid_idx[0])
                idx1 = int(valid_idx[1]) if valid_idx.size >= 2 else idx0
                idx2 = int(valid_idx[-1])

                v_tm2 = h[idx0, COL_NDVI : COL_EVI + 1]
                v_tm1 = h[idx1, COL_NDVI : COL_EVI + 1]
                v_t0 = h[idx2, COL_NDVI : COL_EVI + 1]

                dt_prev1 = max(idx2 - idx1, 1)
                dt_prev_tot = max(idx2 - idx0, 1)

                slope_ndvi = float((v_t0[0] - v_tm1[0]) / dt_prev1)
                slope_gndvi = float((v_t0[1] - v_tm1[1]) / dt_prev1)
                slope_evi = float((v_t0[2] - v_tm1[2]) / dt_prev1)
                slope_gndvi_tot = float((v_t0[1] - v_tm2[1]) / dt_prev_tot)

                p1, p2, p3 = int(p1_arr[i]), int(p2_arr[i]), int(p3_arr[i])
                dt_s1, dt_s2, dt_s3 = int(dt_s1_arr[i]), int(dt_s2_arr[i]), int(dt_s3_arr[i])
                clouds_t0 = float(h[idx2, COL_THICK] + h[idx2, COL_THIN] + h[idx2, COL_SHADOW])
                clouds_s1 = float(f[p1, COL_THICK] + f[p1, COL_THIN] + f[p1, COL_SHADOW])

                rain_fut_mean = float(rain_fut_means[i])
                rain_hist_mean = float(rain_hist_means[i])
                gdd_fut_mean = float(gdd_fut_means[i])
                heat_fut_mean = float(heat_fut_means[i])
                rad_fut_mean = float(rad_fut_means[i])

                rain_fut_cum = rain_fut_mean * dt_s3 if not np.isnan(rain_fut_mean) else np.nan
                rain_hist_cum = rain_hist_mean * hl if not np.isnan(rain_hist_mean) else np.nan
                gdd_fut_cum = gdd_fut_mean * dt_s3 if not np.isnan(gdd_fut_mean) else np.nan
                heat_fut_cum = heat_fut_mean * dt_s3 if not np.isnan(heat_fut_mean) else np.nan
                rad_fut_cum = rad_fut_mean * dt_s3 if not np.isnan(rad_fut_mean) else np.nan

                records.append(
                    {
                        "split": split_name,
                        "area": area,
                        "climate": str(clim_arr[i]),
                        "lat_band": lat_band,
                        "lat_num": lat_num,
                        "year": year,
                        "month": month,
                        "doy_t0": doy_t0,
                        "hist_len": hl,
                        "dt_prev1": dt_prev1,
                        "dt_s1": dt_s1,
                        "dt_s2": dt_s2,
                        "dt_s3": dt_s3,
                        # Valori a t0
                        "ndvi_t0": float(v_t0[0]),
                        "gndvi_t0": float(v_t0[1]),
                        "evi_t0": float(v_t0[2]),
                        # Target step 1, 2 e 3
                        "ndvi_s1": float(targ[0, 0]),
                        "gndvi_s1": float(targ[0, 1]),
                        "evi_s1": float(targ[0, 2]),
                        "ndvi_s2": float(targ[1, 0]),
                        "gndvi_s2": float(targ[1, 1]),
                        "evi_s2": float(targ[1, 2]),
                        "ndvi_s3": float(targ[2, 0]),
                        "gndvi_s3": float(targ[2, 1]),
                        "evi_s3": float(targ[2, 2]),
                        # Velocità storiche
                        "slope_ndvi": slope_ndvi,
                        "slope_gndvi": slope_gndvi,
                        "slope_evi": slope_evi,
                        "slope_gndvi_tot": slope_gndvi_tot,
                        # Nubi e vento
                        "clouds_t0": clouds_t0,
                        "clouds_s1": clouds_s1,
                        "wind_zero_frac": float(wind_zero_fracs[i]),
                        # Agrometeo
                        "tavg_fut_mean": float(tavg_fut_means[i]),
                        "tmax_fut_mean": float(tmax_fut_means[i]),
                        "tmax_fut_max": float(tmax_fut_maxs[i]),
                        "hum_fut_mean": float(hum_fut_means[i]),
                        "rad_fut_mean": rad_fut_mean,
                        "rad_fut_cum": rad_fut_cum,
                        "rain_hist_mean": rain_hist_mean,
                        "rain_hist_cum": rain_hist_cum,
                        "rain_fut_mean": rain_fut_mean,
                        "rain_fut_cum": rain_fut_cum,
                        "vpd_hist_mean": float(vpd_hist_means[i]),
                        "vpd_fut_mean": float(vpd_fut_means[i]),
                        "vpd_max_fut_mean": float(vpd_max_fut_means[i]),
                        "gdd_fut_mean": gdd_fut_mean,
                        "gdd_fut_cum": gdd_fut_cum,
                        "heat_fut_mean": heat_fut_mean,
                        "heat_fut_cum": heat_fut_cum,
                        "dtr_fut_mean": float(dtr_fut_means[i]),
                    }
                )

    df = pd.DataFrame.from_records(records)

    # Feature bio-ottiche derivate (calcolate in modo vettorizzato e sicuro)
    ndvi_clip = df["ndvi_t0"].clip(-0.95, 0.95)
    gndvi_clip = df["gndvi_t0"].clip(-0.95, 0.95)

    # Chlorophyll Index Green: CI_green = NIR/Green - 1 = 2*GNDVI / (1 - GNDVI)
    df["ci_green_t0"] = (2.0 * gndvi_clip) / (1.0 - gndvi_clip)
    # Simple Ratio: NIR/Red = (1 + NDVI) / (1 - NDVI)
    df["sr_t0"] = (1.0 + ndvi_clip) / (1.0 - ndvi_clip)
    # Rapporto visibile ricostruito: Green/Red = ((1 - GNDVI)/(1 + GNDVI)) * ((1 + NDVI)/(1 - NDVI))
    df["green_red_ratio_t0"] = ((1.0 - gndvi_clip) / (1.0 + gndvi_clip)) * (
        (1.0 + ndvi_clip) / (1.0 - ndvi_clip)
    )
    # Gap pigmenti-saturazione
    df["gndvi_minus_ndvi_t0"] = df["gndvi_t0"] - df["ndvi_t0"]
    df["ndvi_minus_evi_t0"] = df["ndvi_t0"] - df["evi_t0"]

    # Variazioni future (residui rispetto a t0) e tassi giornalieri
    for s in (1, 2, 3):
        for idx_name in ("ndvi", "gndvi", "evi"):
            df[f"d_{idx_name}_s{s}"] = df[f"{idx_name}_s{s}"] - df[f"{idx_name}_t0"]
            df[f"rate_{idx_name}_s{s}"] = df[f"d_{idx_name}_s{s}"] / df[f"dt_s{s}"]

    # CI_green target a step 3 per analisi su scala lineare della clorofilla
    gndvi_s3_clip = df["gndvi_s3"].clip(-0.95, 0.95)
    df["ci_green_s3"] = (2.0 * gndvi_s3_clip) / (1.0 - gndvi_s3_clip)
    df["d_ci_green_s3"] = df["ci_green_s3"] - df["ci_green_t0"]

    # Bilancio idrico cumulato su ~history + future (mm totali disponibili)
    df["rain_tot_cum"] = df["rain_hist_cum"] + df["rain_fut_cum"]

    return df


def compute_domain_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Calcola tutte le metriche quantitative chiave per il report di Domain EDA."""
    tr = df[df["split"] == "train"].copy()
    id_df = df[df["split"] == "id"].copy()
    oods = df[df["split"] == "ood_s"].copy()
    oodt = df[df["split"] == "ood_t"].copy()

    # 1. Spettroscopia & saturazione sul train
    frac_gndvi_gt_ndvi_all = float((tr["gndvi_t0"] > tr["ndvi_t0"]).mean())
    frac_gndvi_gt_ndvi_low = float((tr.loc[tr["ndvi_t0"] < 0.40, "gndvi_t0"] > tr.loc[tr["ndvi_t0"] < 0.40, "ndvi_t0"]).mean())
    frac_ndvi_gt_gndvi_high = float((tr.loc[tr["ndvi_t0"] > 0.65, "ndvi_t0"] > tr.loc[tr["ndvi_t0"] > 0.65, "gndvi_t0"]).mean())

    # Stima crossover medio dove NDVI == GNDVI (Green/Red == 1)
    near_cross = tr[(tr["ndvi_t0"] - tr["gndvi_t0"]).abs() < 0.01]
    crossover_ndvi = float(near_cross["ndvi_t0"].median()) if len(near_cross) > 0 else np.nan

    # Confronto pendenza locale (sensibilità) rispetto a EVI tra bassa/media biomassa vs alta biomassa
    mid_canopy = tr[(tr["evi_t0"] >= 0.20) & (tr["evi_t0"] < 0.45)]
    dense_canopy = tr[(tr["evi_t0"] >= 0.50) & (tr["evi_t0"] <= 0.85)]
    slope_ndvi_mid = float(np.polyfit(mid_canopy["evi_t0"], mid_canopy["ndvi_t0"], 1)[0])
    slope_ndvi_dense = float(np.polyfit(dense_canopy["evi_t0"], dense_canopy["ndvi_t0"], 1)[0])
    slope_cig_mid = float(np.polyfit(mid_canopy["evi_t0"], mid_canopy["ci_green_t0"], 1)[0])
    slope_cig_dense = float(np.polyfit(dense_canopy["evi_t0"], dense_canopy["ci_green_t0"], 1)[0])
    slope_gndvi_mid = float(np.polyfit(mid_canopy["evi_t0"], mid_canopy["gndvi_t0"], 1)[0])
    slope_gndvi_dense = float(np.polyfit(dense_canopy["evi_t0"], dense_canopy["gndvi_t0"], 1)[0])

    # 2. Fenologia per clima (Train) e per latitudine (OOD-S)
    phenology_train_climate: dict[str, dict[str, float]] = {}
    for clim in ["Csa", "BSk", "Cfb", "Dfb", "Csb", "Cfa", "Dfc"]:
        sub = tr[tr["climate"] == clim]
        if len(sub) == 0:
            continue
        m_means = sub.groupby("month")["gndvi_t0"].mean()
        peak_m = int(m_means.idxmax())
        min_m = int(m_means.idxmin())
        phenology_train_climate[clim] = {
            "n_samples": int(len(sub)),
            "peak_month_gndvi": peak_m,
            "peak_gndvi": float(m_means.loc[peak_m]),
            "min_month_gndvi": min_m,
            "min_gndvi": float(m_means.loc[min_m]),
            "april_may_mean_gndvi": float(sub[sub["month"].isin([4, 5])]["gndvi_t0"].mean()),
            "july_aug_mean_gndvi": float(sub[sub["month"].isin([7, 8])]["gndvi_t0"].mean()),
        }

    phenology_oods_lat: dict[str, dict[str, float]] = {}
    for band in sorted(oods["lat_band"].unique()):
        sub = oods[oods["lat_band"] == band]
        if len(sub) < 50:
            continue
        m_means = sub.groupby("month")["gndvi_t0"].mean()
        peak_m = int(m_means.idxmax())
        phenology_oods_lat[band] = {
            "n_samples": int(len(sub)),
            "peak_month_gndvi": peak_m,
            "peak_gndvi": float(m_means.loc[peak_m]),
            "april_may_mean_gndvi": float(sub[sub["month"].isin([4, 5])]["gndvi_t0"].mean()),
            "july_aug_mean_gndvi": float(sub[sub["month"].isin([7, 8])]["gndvi_t0"].mean()),
            "mean_tavg": float(sub["tavg_fut_mean"].mean()),
            "median_dt_s3": float(sub["dt_s3"].median()),
            "p95_dt_s3": float(sub["dt_s3"].quantile(0.95)),
        }

    # 3. Driver agrometeo su colture attive (gndvi_t0 > 0.40 o ndvi_t0 > 0.35 nel train)
    active = tr[tr["ndvi_t0"] >= 0.35].copy()
    wet_mild = active[(active["vpd_fut_mean"] < 0.8) & (active["rain_tot_cum"] >= 35.0)]
    dry_hot = active[(active["vpd_fut_mean"] >= 1.5) & (active["rain_tot_cum"] < 10.0)]
    no_heat = active[active["tmax_fut_max"] <= 26.0]
    severe_heat = active[active["tmax_fut_max"] >= 33.0]

    # Correlazioni di Spearman con d_gndvi_s3 e d_ndvi_s3 sulle colture attive
    candidate_cols = [
        "vpd_fut_mean",
        "vpd_max_fut_mean",
        "tmax_fut_mean",
        "tmax_fut_max",
        "heat_fut_cum",
        "tavg_fut_mean",
        "gdd_fut_cum",
        "hum_fut_mean",
        "rain_fut_mean",
        "rain_fut_cum",
        "rain_tot_cum",
        "rad_fut_mean",
        "dtr_fut_mean",
        "slope_gndvi",
        "slope_ndvi",
        "gndvi_minus_ndvi_t0",
        "green_red_ratio_t0",
        "ci_green_t0",
    ]
    spearman_active: dict[str, dict[str, float]] = {}
    for col in candidate_cols:
        valid = active[[col, "d_gndvi_s3", "d_ndvi_s3", "d_evi_s3"]].dropna()
        r_g, _ = stats.spearmanr(valid[col], valid["d_gndvi_s3"])
        r_n, _ = stats.spearmanr(valid[col], valid["d_ndvi_s3"])
        r_e, _ = stats.spearmanr(valid[col], valid["d_evi_s3"])
        spearman_active[col] = {
            "d_gndvi_s3": float(r_g),
            "d_ndvi_s3": float(r_n),
            "d_evi_s3": float(r_e),
        }

    # 4. Asimmetria dei quantili (eteroschedasticità dipendente dallo stato) a Step 3
    bins_ndvi = [(0.10, 0.30, "Suolo/Emergenza (0.10-0.30)"),
                 (0.30, 0.55, "Sviluppo intermedio (0.30-0.55)"),
                 (0.55, 0.72, "Chioma densa (0.55-0.72)"),
                 (0.72, 0.95, "Picco clorofilla (0.72-0.95)")]
    quantile_asymmetry: dict[str, Any] = {}
    for lo, hi, label in bins_ndvi:
        sub = tr[(tr["ndvi_t0"] >= lo) & (tr["ndvi_t0"] < hi)]
        q10_n, q50_n, q90_n = np.percentile(sub["d_ndvi_s3"], [10, 50, 90])
        q10_g, q50_g, q90_g = np.percentile(sub["d_gndvi_s3"], [10, 50, 90])
        up_n = float(q90_n - q50_n)
        down_n = float(q50_n - q10_n)
        up_g = float(q90_g - q50_g)
        down_g = float(q50_g - q10_g)
        quantile_asymmetry[label] = {
            "n_samples": int(len(sub)),
            "ndvi_q10_q50_q90": [float(q10_n), float(q50_n), float(q90_n)],
            "ndvi_upper_spread": up_n,
            "ndvi_lower_spread": down_n,
            "ndvi_down_to_up_ratio": float(down_n / max(up_n, 1e-6)),
            "gndvi_q10_q50_q90": [float(q10_g), float(q50_g), float(q90_g)],
            "gndvi_upper_spread": up_g,
            "gndvi_lower_spread": down_g,
            "gndvi_down_to_up_ratio": float(down_g / max(up_g, 1e-6)),
            "abrupt_drop_pct_ndvi_lt_m020": float(100.0 * (sub["d_ndvi_s3"] < -0.20).mean()),
        }

    # Effetto della velocità passata (slope) stratificato per stato iniziale
    mid_state = tr[(tr["ndvi_t0"] >= 0.30) & (tr["ndvi_t0"] <= 0.65)]
    rising_past = mid_state[mid_state["slope_gndvi"] > 0.005]
    falling_past = mid_state[mid_state["slope_gndvi"] < -0.005]

    # 5. Shift temporale OOD-T (2021-2022) sulle 80 aree comuni in estate (Giugno-Agosto)
    shared_areas = set(id_df["area"].unique()) & set(oodt["area"].unique())
    summer_splits = {}
    for s_name, s_df in [("train", tr), ("id", id_df), ("ood_t", oodt)]:
        sub = s_df[(s_df["area"].isin(shared_areas)) & (s_df["month"].isin([6, 7, 8]))]
        summer_splits[s_name] = {
            "n_samples": int(len(sub)),
            "mean_tmax": float(sub["tmax_fut_mean"].mean()),
            "pct_heat_stress_tmax_gt_32": float(100.0 * (sub["tmax_fut_max"] > 32.0).mean()),
            "mean_vpd_kpa": float(sub["vpd_fut_mean"].mean()),
            "mean_rain_mm_day": float(sub["rain_fut_mean"].mean()),
            "mean_gndvi_t0": float(sub["gndvi_t0"].mean()),
            "mean_ndvi_t0": float(sub["ndvi_t0"].mean()),
            "mean_d_gndvi_s3": float(sub["d_gndvi_s3"].mean()),
        }
    # Anno 2022 isolato in ood_t
    sub_2022 = oodt[(oodt["area"].isin(shared_areas)) & (oodt["month"].isin([6, 7, 8])) & (oodt["year"] == 2022)]
    summer_splits["ood_t_2022_only"] = {
        "n_samples": int(len(sub_2022)),
        "mean_tmax": float(sub_2022["tmax_fut_mean"].mean()),
        "pct_heat_stress_tmax_gt_32": float(100.0 * (sub_2022["tmax_fut_max"] > 32.0).mean()),
        "mean_vpd_kpa": float(sub_2022["vpd_fut_mean"].mean()),
        "mean_rain_mm_day": float(sub_2022["rain_fut_mean"].mean()),
        "mean_gndvi_t0": float(sub_2022["gndvi_t0"].mean()),
        "mean_ndvi_t0": float(sub_2022["ndvi_t0"].mean()),
        "mean_d_gndvi_s3": float(sub_2022["d_gndvi_s3"].mean()),
    }

    # 6. Artefatto nubi residue nei giorni "clear-sky" t0 + anomalia wind == 0
    pure_clear_t0 = tr[tr["clouds_t0"] == 0.0]
    cloudy_clear_t0 = tr[tr["clouds_t0"] >= 5.0]
    very_cloudy_t0 = tr[tr["clouds_t0"] >= 20.0]

    wind_by_year = {
        str(yr): float(100.0 * grp["wind_zero_frac"].mean())
        for yr, grp in tr.groupby("year")
    }
    area_wind_zero = tr.groupby("area")["wind_zero_frac"].mean()
    n_areas_all_wind_zero = int((area_wind_zero > 0.95).sum())
    n_areas_normal_wind = int((area_wind_zero < 0.15).sum())

    return {
        "spectroscopy_and_saturation": {
            "train_frac_gndvi_gt_ndvi_overall": frac_gndvi_gt_ndvi_all,
            "train_frac_gndvi_gt_ndvi_when_ndvi_lt_040": frac_gndvi_gt_ndvi_low,
            "train_frac_ndvi_gt_gndvi_when_ndvi_gt_065": frac_ndvi_gt_gndvi_high,
            "optical_crossover_ndvi_eq_gndvi": crossover_ndvi,
            "sensitivity_vs_evi": {
                "ndvi_slope_mid_evi_020_045": slope_ndvi_mid,
                "ndvi_slope_dense_evi_050_085": slope_ndvi_dense,
                "ndvi_slope_drop_pct": float(100.0 * (1.0 - slope_ndvi_dense / slope_ndvi_mid)),
                "gndvi_slope_mid_evi_020_045": slope_gndvi_mid,
                "gndvi_slope_dense_evi_050_085": slope_gndvi_dense,
                "ci_green_slope_mid_evi_020_045": slope_cig_mid,
                "ci_green_slope_dense_evi_050_085": slope_cig_dense,
                "ci_green_slope_gain_pct": float(100.0 * (slope_cig_dense / slope_cig_mid - 1.0)),
            },
        },
        "phenology_by_climate_train": phenology_train_climate,
        "phenology_by_latitude_ood_s": phenology_oods_lat,
        "agrometeo_stress_on_active_crops": {
            "n_active_samples": int(len(active)),
            "wet_mild_vpd_lt_08_rain_ge_35": {
                "n": int(len(wet_mild)),
                "mean_d_gndvi_s3": float(wet_mild["d_gndvi_s3"].mean()),
                "mean_d_ndvi_s3": float(wet_mild["d_ndvi_s3"].mean()),
                "median_d_gndvi_s3": float(wet_mild["d_gndvi_s3"].median()),
            },
            "dry_hot_vpd_ge_15_rain_lt_10": {
                "n": int(len(dry_hot)),
                "mean_d_gndvi_s3": float(dry_hot["d_gndvi_s3"].mean()),
                "mean_d_ndvi_s3": float(dry_hot["d_ndvi_s3"].mean()),
                "median_d_gndvi_s3": float(dry_hot["d_gndvi_s3"].median()),
            },
            "mild_temp_tmax_le_26": {
                "n": int(len(no_heat)),
                "mean_d_gndvi_s3": float(no_heat["d_gndvi_s3"].mean()),
                "mean_d_ndvi_s3": float(no_heat["d_ndvi_s3"].mean()),
            },
            "severe_heat_tmax_ge_33": {
                "n": int(len(severe_heat)),
                "mean_d_gndvi_s3": float(severe_heat["d_gndvi_s3"].mean()),
                "mean_d_ndvi_s3": float(severe_heat["d_ndvi_s3"].mean()),
            },
            "spearman_correlations_active_crops": spearman_active,
        },
        "dynamics_and_quantile_asymmetry": {
            "by_initial_ndvi_bin": quantile_asymmetry,
            "momentum_mid_canopy_ndvi_030_065": {
                "rising_past_slope_gt_0005_mean_d_gndvi_s1": float(rising_past["d_gndvi_s1"].mean()),
                "rising_past_slope_gt_0005_mean_d_gndvi_s3": float(rising_past["d_gndvi_s3"].mean()),
                "falling_past_slope_lt_m0005_mean_d_gndvi_s1": float(falling_past["d_gndvi_s1"].mean()),
                "falling_past_slope_lt_m0005_mean_d_gndvi_s3": float(falling_past["d_gndvi_s3"].mean()),
            },
        },
        "summer_shift_shared_80_areas": summer_splits,
        "sensor_and_data_artifacts": {
            "residual_clouds_on_clearsky_t0": {
                "pct_samples_with_clouds_t0_gt_0": float(100.0 * (tr["clouds_t0"] > 0.0).mean()),
                "pct_samples_with_clouds_t0_ge_5": float(100.0 * (tr["clouds_t0"] >= 5.0).mean()),
                "pct_samples_with_clouds_t0_ge_20": float(100.0 * (tr["clouds_t0"] >= 20.0).mean()),
                "pure_clear_t0_mean_ndvi_t0": float(pure_clear_t0["ndvi_t0"].mean()),
                "cloudy_ge20_t0_mean_ndvi_t0": float(very_cloudy_t0["ndvi_t0"].mean()),
                "pure_clear_t0_mean_d_ndvi_s1": float(pure_clear_t0["d_ndvi_s1"].mean()),
                "cloudy_ge5_t0_mean_d_ndvi_s1": float(cloudy_clear_t0["d_ndvi_s1"].mean()),
                "cloudy_ge20_t0_mean_d_ndvi_s1": float(very_cloudy_t0["d_ndvi_s1"].mean()),
            },
            "wind_zero_diagnosis_train": {
                "by_year_pct": wind_by_year,
                "n_areas_almost_always_zero_gt95pct": n_areas_all_wind_zero,
                "n_areas_normal_lt15pct": n_areas_normal_wind,
                "total_train_areas": int(tr["area"].nunique()),
            },
        },
    }


def make_domain_plots(df: pd.DataFrame, summary: dict[str, Any], out_dir: Path) -> None:
    """Genera 5 figure diagnostiche ad alta leggibilità per report e slide."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    tr = df[df["split"] == "train"].copy()
    id_df = df[df["split"] == "id"].copy()
    oods = df[df["split"] == "ood_s"].copy()
    oodt = df[df["split"] == "ood_t"].copy()

    # =========================================================================
    # FIGURA 1: Fisica spettrale della Clorofilla e Saturazione (Beer-Lambert)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.4))

    # Pannello A: NDVI vs GNDVI e linea di transizione ottica Green/Red = 1
    sub_plot = tr[(tr["ndvi_t0"] > -0.1) & (tr["gndvi_t0"] > -0.1)]
    hb = axes[0].hexbin(
        sub_plot["ndvi_t0"],
        sub_plot["gndvi_t0"],
        gridsize=55,
        cmap="YlGn",
        bins="log",
        mincnt=3,
    )
    plt.colorbar(hb, ax=axes[0], label="log10(conteggio campioni)")
    axes[0].plot([-0.1, 1.0], [-0.1, 1.0], "k--", lw=1.4, label="NDVI = GNDVI (Green/Red = 1)")
    cross_val = summary["spectroscopy_and_saturation"]["optical_crossover_ndvi_eq_gndvi"]
    axes[0].axvline(cross_val, color="#c62828", ls=":", lw=1.5, label=f"Crossover ≈ {cross_val:.2f}")
    axes[0].text(0.05, 0.78, "Suolo / stoppie / senescenza\n(Red > Green → GNDVI > NDVI)", fontsize=8.5,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85))
    axes[0].text(0.54, 0.22, "Chioma verde attiva\n(Forte assorb. Red clorofilla\n→ Green > Red, NDVI > GNDVI)", fontsize=8.5,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85))
    axes[0].set_xlim(-0.05, 0.98)
    axes[0].set_ylim(-0.05, 0.98)
    axes[0].set_title("A. Spazio ottico NDVI vs GNDVI (Train)")
    axes[0].set_xlabel("NDVI (basato su Red ~665 nm)")
    axes[0].set_ylabel("GNDVI (basato su Green ~560 nm)")
    axes[0].legend(loc="lower right", fontsize=8)

    # Pannello B: Saturazione di NDVI vs risposta lineare di CI_green al crescere di EVI (struttura/LAI)
    evi_bins = np.linspace(0.05, 0.80, 26)
    tr_evi = tr[(tr["evi_t0"] >= 0.05) & (tr["evi_t0"] <= 0.80)].copy()
    tr_evi["evi_bin"] = pd.cut(tr_evi["evi_t0"], bins=evi_bins)
    grp_evi = tr_evi.groupby("evi_bin", observed=True).agg(
        evi_mid=("evi_t0", "mean"),
        ndvi_med=("ndvi_t0", "median"),
        gndvi_med=("gndvi_t0", "median"),
        cig_med=("ci_green_t0", "median"),
        cnt=("evi_t0", "count"),
    )
    grp_evi = grp_evi[grp_evi["cnt"] >= 30]

    ax1 = axes[1]
    ax1_r = ax1.twinx()
    l1 = ax1.plot(grp_evi["evi_mid"], grp_evi["ndvi_med"], color="#1b5e20", lw=2.5, marker="o", ms=4, label="NDVI (mediana)")
    l2 = ax1.plot(grp_evi["evi_mid"], grp_evi["gndvi_med"], color="#66bb6a", lw=2.5, marker="s", ms=4, label="GNDVI (mediana)")
    l3 = ax1_r.plot(grp_evi["evi_mid"], grp_evi["cig_med"], color="#e65100", lw=2.5, ls="--", marker="^", ms=4,
                    label="CI_green = 2·GNDVI/(1−GNDVI)")
    ax1.axvspan(0.50, 0.80, color="#fff3e0", alpha=0.6, label="Zona saturazione Red (EVI > 0.5)")
    ax1.set_title("B. Saturazione Beer-Lambert di NDVI vs CI_green")
    ax1.set_xlabel("EVI (proxy non-saturo di biomassa/LAI)")
    ax1.set_ylabel("NDVI / GNDVI", color="#1b5e20")
    ax1_r.set_ylabel("CI_green (lineare nella clorofilla)", color="#e65100")
    ax1_r.grid(False)
    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper left", fontsize=8)

    # Pannello C: Rapporto visibile ricostruito Green/Red lungo il ciclo di vigore
    ndvi_bins = np.linspace(0.05, 0.90, 25)
    tr_nb = tr[(tr["ndvi_t0"] >= 0.05) & (tr["ndvi_t0"] <= 0.90)].copy()
    tr_nb["n_bin"] = pd.cut(tr_nb["ndvi_t0"], bins=ndvi_bins)
    grp_gr = tr_nb.groupby("n_bin", observed=True).agg(
        ndvi_mid=("ndvi_t0", "mean"),
        gr_p25=("green_red_ratio_t0", lambda s: np.percentile(s, 25)),
        gr_med=("green_red_ratio_t0", "median"),
        gr_p75=("green_red_ratio_t0", lambda s: np.percentile(s, 75)),
        cnt=("ndvi_t0", "count"),
    )
    grp_gr = grp_gr[grp_gr["cnt"] >= 30]
    axes[2].plot(grp_gr["ndvi_mid"], grp_gr["gr_med"], color="#00695c", lw=2.5, label="Mediana Green/Red")
    axes[2].fill_between(grp_gr["ndvi_mid"], grp_gr["gr_p25"], grp_gr["gr_p75"], color="#4db6ac", alpha=0.3, label="IQR (25%-75%)")
    axes[2].axhline(1.0, color="#c62828", ls="--", lw=1.3, label="Green/Red = 1 (soglia inverdimento)")
    axes[2].set_title("C. Rapporto fisico Green/Red ricostruito dagli indici")
    axes[2].set_xlabel("NDVI a t0")
    axes[2].set_ylabel("Riflettanza Green / Red")
    axes[2].legend(loc="upper left", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_dir / "01_chlorophyll_spectroscopy_and_saturation.png", dpi=160, bbox_inches="tight")
    plt.close()

    # =========================================================================
    # FIGURA 2: Fenologia Europea per Clima (Train) e Latitudine (OOD-S)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.3))

    clim_palette = {
        "Csa": ("#ef6c00", "Csa — Mediterraneo caldo"),
        "BSk": ("#d84315", "BSk — Semi-arido freddo"),
        "Cfb": ("#2e7d32", "Cfb — Temperato oceanico"),
        "Dfb": ("#1565c0", "Dfb — Continentale umido"),
        "Dfc": ("#6a1b9a", "Dfc — Boreale / Subartico"),
    }
    for clim, (col, base_lbl) in clim_palette.items():
        sub = tr[tr["climate"] == clim]
        if len(sub) == 0:
            continue
        m_curve = sub.groupby("month")["gndvi_t0"].mean()
        axes[0].plot(
            m_curve.index,
            m_curve.values,
            marker="o",
            lw=2.3,
            color=col,
            label=f"{base_lbl} ({len(sub) / 1000.0:.1f}k)",
        )
    axes[0].axvspan(5.5, 8.5, color="#fff8e1", alpha=0.7)
    axes[0].set_xticks(range(1, 13))
    axes[0].set_title("A. Ciclo stagionale Clorofilla (GNDVI) per Clima — Train")
    axes[0].set_xlabel("Mese dell'anno")
    axes[0].set_ylabel("GNDVI medio clear-sky")
    axes[0].legend(fontsize=8, loc="lower left")

    # Pannello B: OOD-S (climate="unknown" al 100%) per fasce di latitudine reali
    lat_palette = {
        "32-40°N (Fascia S)": ("#e65100", "36°-40°N Sud / Mediterraneo"),
        "40-48°N (Fascia T)": ("#fbc02d", "40°-48°N Sud-Centro Europa"),
        "48-56°N (Fascia U)": ("#2e7d32", "48°-56°N Centro-Nord Europa"),
        "56-64°N (Fascia V)": ("#1565c0", "56°-61°N Nord / Boreale"),
    }
    for band, (col, lbl) in lat_palette.items():
        sub = oods[oods["lat_band"] == band]
        if len(sub) < 50:
            continue
        m_curve = sub.groupby("month")["gndvi_t0"].mean()
        axes[1].plot(m_curve.index, m_curve.values, marker="s", lw=2.3, color=col, label=f"{lbl} (n={len(sub)})")
    axes[1].axvspan(5.5, 8.5, color="#fff8e1", alpha=0.7)
    axes[1].set_xticks(range(1, 13))
    axes[1].set_title("B. Ciclo GNDVI per Latitudine in OOD-S (dove climate='unknown')")
    axes[1].set_xlabel("Mese dell'anno")
    axes[1].set_ylabel("GNDVI medio clear-sky")
    axes[1].legend(fontsize=8, loc="lower left")

    # Pannello C: Perché day_of_year inganna tra Maggio e Luglio — Tasso variazione GNDVI per mese e clima
    for clim, (col, lbl) in [("Csa", ("#ef6c00", "Csa (Mediterraneo: grano vernino)")),
                             ("Cfb", ("#2e7d32", "Cfb (Oceanico: colture estive)")),
                             ("Dfb", ("#1565c0", "Dfb (Continentale: colture estive)"))]:
        sub = tr[tr["climate"] == clim]
        m_delta = sub.groupby("month")["d_gndvi_s3"].mean()
        axes[2].plot(m_delta.index, m_delta.values, marker="o", lw=2.3, color=col, label=lbl)
    axes[2].axhline(0.0, color="black", ls="--", lw=1.2)
    axes[2].set_xticks(range(1, 13))
    axes[2].set_title("C. Inversione di segno di ΔGNDVI (Step 3) a parità di mese")
    axes[2].set_xlabel("Mese dell'anno (a t0)")
    axes[2].set_ylabel("Variazione media ΔGNDVI (Step 3 − t0)")
    axes[2].legend(fontsize=8.5, loc="lower left")

    plt.tight_layout()
    plt.savefig(out_dir / "02_phenology_climate_and_latitude_ood.png", dpi=160, bbox_inches="tight")
    plt.close()

    # =========================================================================
    # FIGURA 3: Driver Agrometeorologici — VPD x Pioggia e Soglia Heat Stress
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.4))
    active = tr[tr["ndvi_t0"] >= 0.35].copy()

    # Pannello A: Heatmap 2D ΔGNDVI_s3 su VPD medio futuro vs Pioggia cumulata totale
    vpd_edges = [0.0, 0.5, 0.85, 1.2, 1.6, 4.5]
    vpd_labels = ["<0.5\n(Umido)", "0.5-0.85\n(Mite)", "0.85-1.2\n(Mod.)", "1.2-1.6\n(Secco)", ">1.6\n(Arido)"]
    rain_edges = [-0.1, 5.0, 15.0, 35.0, 70.0, 2000.0]
    rain_labels = ["0-5 mm", "5-15 mm", "15-35 mm", "35-70 mm", ">70 mm"]

    act_hm = active.dropna(subset=["vpd_fut_mean", "rain_tot_cum", "d_gndvi_s3"]).copy()
    act_hm["vpd_cat"] = pd.cut(act_hm["vpd_fut_mean"], bins=vpd_edges, labels=vpd_labels)
    act_hm["rain_cat"] = pd.cut(act_hm["rain_tot_cum"], bins=rain_edges, labels=rain_labels)

    piv = act_hm.pivot_table(index="rain_cat", columns="vpd_cat", values="d_gndvi_s3", aggfunc="mean", observed=False)
    piv_cnt = act_hm.pivot_table(index="rain_cat", columns="vpd_cat", values="d_gndvi_s3", aggfunc="count", observed=False)
    piv = piv.where(piv_cnt >= 40).iloc[::-1]  # pioggia alta in alto

    sns.heatmap(
        piv,
        annot=True,
        fmt="+.03f",
        cmap="RdYlGn",
        center=0.0,
        cbar_kws={"label": "Media ΔGNDVI (Step 3)"},
        ax=axes[0],
    )
    axes[0].set_title("A. Bilancio Idrico-Stomatico: ΔGNDVI (colture attive)")
    axes[0].set_xlabel("VPD medio futuro (kPa — domanda evaporativa)")
    axes[0].set_ylabel("Pioggia cumulata History + Future (mm)")

    # Pannello B: Curva non-lineare di risposta a T_max (ottimo termico vs Heat Stress > 30°C)
    tmax_bins = np.arange(4.0, 41.0, 2.5)
    act_t = active.dropna(subset=["tmax_fut_mean"]).copy()
    act_t["t_bin"] = pd.cut(act_t["tmax_fut_mean"], bins=tmax_bins)
    grp_t = act_t.groupby("t_bin", observed=True).agg(
        t_mid=("tmax_fut_mean", "mean"),
        dg_med=("d_gndvi_s3", "median"),
        dg_q10=("d_gndvi_s3", lambda s: np.percentile(s, 10)),
        dg_q90=("d_gndvi_s3", lambda s: np.percentile(s, 90)),
        dn_med=("d_ndvi_s3", "median"),
        de_med=("d_evi_s3", "median"),
        cnt=("d_gndvi_s3", "count"),
    )
    grp_t = grp_t[grp_t["cnt"] >= 40]

    axes[1].plot(grp_t["t_mid"], grp_t["dg_med"], color="#2e7d32", lw=2.5, marker="o", ms=4, label="ΔGNDVI mediana")
    axes[1].plot(grp_t["t_mid"], grp_t["dn_med"], color="#1565c0", lw=2.0, ls="--", label="ΔNDVI mediana")
    axes[1].plot(grp_t["t_mid"], grp_t["de_med"], color="#6a1b9a", lw=2.0, ls=":", label="ΔEVI mediana")
    axes[1].fill_between(grp_t["t_mid"], grp_t["dg_q10"], grp_t["dg_q90"], color="#81c784", alpha=0.22,
                         label="ΔGNDVI fascia 10%-90%")
    axes[1].axhline(0.0, color="black", ls="--", lw=1.0)
    axes[1].axvline(30.0, color="#c62828", ls="--", lw=1.6, label="Soglia Heat Stress (30°C)")
    axes[1].set_title("B. Risposta Termica Non-Lineare e Soglia Heat Stress")
    axes[1].set_xlabel("Temperatura massima media futura (°C)")
    axes[1].set_ylabel("Variazione indice a Step 3")
    axes[1].legend(fontsize=8, loc="lower left")

    # Pannello C: Correlazioni di Spearman con ΔGNDVI_s3 (colture attive)
    sp_map = summary["agrometeo_stress_on_active_crops"]["spearman_correlations_active_crops"]
    pretty_names = {
        "vpd_max_fut_mean": "VPD a T_max [derivata]",
        "vpd_fut_mean": "VPD medio [derivata]",
        "heat_fut_cum": "Heat Stress cumulato >30°C [derivata]",
        "tmax_fut_mean": "T_max media [grezza]",
        "dtr_fut_mean": "Escursione termica DTR [derivata]",
        "rad_fut_mean": "Irraggiamento solare [grezza]",
        "hum_fut_mean": "Umidità relativa [grezza]",
        "rain_tot_cum": "Pioggia cumulata tot. [derivata]",
        "rain_fut_mean": "Pioggia media futura [grezza]",
        "slope_gndvi": "Velocità storica GNDVI [derivata]",
        "gndvi_minus_ndvi_t0": "Gap GNDVI − NDVI a t0 [derivata]",
    }
    sp_items = sorted(
        [(pretty_names[k], sp_map[k]["d_gndvi_s3"], "[derivata]" in pretty_names[k]) for k in pretty_names],
        key=lambda x: x[1],
    )
    bar_colors = ["#1b5e20" if is_der else "#78909c" for _, _, is_der in sp_items]
    axes[2].barh([x[0] for x in sp_items], [x[1] for x in sp_items], color=bar_colors)
    axes[2].axvline(0.0, color="black", lw=1.0)
    axes[2].set_title("C. Spearman con ΔGNDVI Step 3 (colture attive)")
    axes[2].set_xlabel("Coefficiente di Spearman ρ")
    axes[2].tick_params(axis="y", labelsize=8.5)

    plt.tight_layout()
    plt.savefig(out_dir / "03_agrometeo_stress_drivers_chlorophyll.png", dpi=160, bbox_inches="tight")
    plt.close()

    # =========================================================================
    # FIGURA 4: Eteroschedasticità Asimmetrica dei Quantili, Slope e Orizzonte Δt
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.3))

    # Pannello A: Quantili q0.1, q0.5, q0.9 di ΔNDVI e ΔGNDVI in funzione di V(t0)
    v0_bins = np.linspace(0.05, 0.90, 22)
    tr_q = tr[(tr["ndvi_t0"] >= 0.05) & (tr["ndvi_t0"] <= 0.90)].copy()
    tr_q["v_bin"] = pd.cut(tr_q["ndvi_t0"], bins=v0_bins)
    grp_q = tr_q.groupby("v_bin", observed=True).agg(
        v_mid=("ndvi_t0", "mean"),
        q10=("d_ndvi_s3", lambda s: np.percentile(s, 10)),
        q50=("d_ndvi_s3", "median"),
        q90=("d_ndvi_s3", lambda s: np.percentile(s, 90)),
        cnt=("d_ndvi_s3", "count"),
    )
    grp_q = grp_q[grp_q["cnt"] >= 50]

    axes[0].plot(grp_q["v_mid"], grp_q["q50"], color="#1b5e20", lw=2.5, label="Mediana q0.5 (ΔNDVI Step 3)")
    axes[0].plot(grp_q["v_mid"], grp_q["q90"], color="#2e7d32", ls="--", lw=2.0, label="Quantile alto q0.9 (green-up)")
    axes[0].plot(grp_q["v_mid"], grp_q["q10"], color="#c62828", ls="--", lw=2.0, label="Quantile basso q0.1 (senescenza/taglio)")
    axes[0].fill_between(grp_q["v_mid"], grp_q["q50"], grp_q["q90"], color="#66bb6a", alpha=0.25, label="Spread alto (q0.9 − q0.5)")
    axes[0].fill_between(grp_q["v_mid"], grp_q["q10"], grp_q["q50"], color="#ef5350", alpha=0.22, label="Spread basso (q0.5 − q0.1)")
    axes[0].axhline(0.0, color="black", lw=1.0)
    axes[0].set_title("A. Asimmetria Fisica dei Quantili (0.1, 0.5, 0.9) vs Stato t0")
    axes[0].set_xlabel("NDVI iniziale a t0")
    axes[0].set_ylabel("Variazione ΔNDVI a Step 3")
    axes[0].legend(fontsize=8, loc="lower left")

    # Pannello B: Velocità storica (Slope passata) vs variazione futura, separando t0 puro vs t0 con nubi residue
    mid_s = tr[(tr["gndvi_t0"] >= 0.35) & (tr["gndvi_t0"] <= 0.65)].copy()
    sl_bins = np.linspace(-0.02, 0.02, 15)
    mid_s["sl_bin"] = pd.cut(mid_s["slope_gndvi"], bins=sl_bins)

    pure_sl = mid_s[mid_s["clouds_t0"] == 0.0].groupby("sl_bin", observed=True).agg(
        sl_mid=("slope_gndvi", "mean"), ds1=("d_gndvi_s1", "mean"), cnt=("d_gndvi_s1", "count")
    )
    pure_sl = pure_sl[pure_sl["cnt"] >= 40]

    cloud_sl = mid_s[mid_s["clouds_t0"] >= 10.0].groupby("sl_bin", observed=True).agg(
        sl_mid=("slope_gndvi", "mean"), ds1=("d_gndvi_s1", "mean"), cnt=("d_gndvi_s1", "count")
    )
    cloud_sl = cloud_sl[cloud_sl["cnt"] >= 25]

    all_sl = mid_s.groupby("sl_bin", observed=True).agg(
        sl_mid=("slope_gndvi", "mean"), ds3=("d_gndvi_s3", "mean"), cnt=("d_gndvi_s3", "count")
    )
    all_sl = all_sl[all_sl["cnt"] >= 40]

    axes[1].plot(pure_sl["sl_mid"], pure_sl["ds1"], color="#1b5e20", lw=2.4, marker="o", ms=4,
                 label="Step 1 | t0 puro (clouds_t0 = 0%)")
    axes[1].plot(cloud_sl["sl_mid"], cloud_sl["ds1"], color="#0277bd", lw=2.2, ls="--", marker="^", ms=4,
                 label="Step 1 | t0 con nubi residue (≥10%)")
    axes[1].plot(all_sl["sl_mid"], all_sl["ds3"], color="#ef6c00", lw=2.2, marker="s", ms=4,
                 label="Step 3 (~20 gg, tutti)")
    axes[1].axhline(0.0, color="black", ls="--", lw=1.0)
    axes[1].axvline(0.0, color="gray", ls=":", lw=1.0)
    axes[1].set_title("B. Mean-Reversion Ottica vs Dinamica Fenologica")
    axes[1].set_xlabel("Slope storica GNDVI: (GNDVI_t0 − GNDVI_t-1) / Δt  [1/giorno]")
    axes[1].set_ylabel("Variazione futura media ΔGNDVI")
    axes[1].legend(fontsize=8)

    # Pannello C: Ampiezza intervallo 80% (q0.9 - q0.1) in funzione dell'orizzonte reale Δt (giorni)
    # Uniamo tutti e 3 gli step del train per mappare Δt da 5 a 55 giorni
    dt_all = np.concatenate([tr["dt_s1"].values, tr["dt_s2"].values, tr["dt_s3"].values])
    dn_all = np.concatenate([tr["d_ndvi_s1"].values, tr["d_ndvi_s2"].values, tr["d_ndvi_s3"].values])
    dg_all = np.concatenate([tr["d_gndvi_s1"].values, tr["d_gndvi_s2"].values, tr["d_gndvi_s3"].values])
    de_all = np.concatenate([tr["d_evi_s1"].values, tr["d_evi_s2"].values, tr["d_evi_s3"].values])

    dt_df = pd.DataFrame({"dt": dt_all, "dn": dn_all, "dg": dg_all, "de": de_all})
    dt_bins = [0, 6, 11, 16, 22, 30, 42, 75]
    dt_df["dt_bin"] = pd.cut(dt_df["dt"], bins=dt_bins)
    grp_dt = dt_df.groupby("dt_bin", observed=True).agg(
        dt_mid=("dt", "mean"),
        w_ndvi=("dn", lambda s: np.percentile(s, 90) - np.percentile(s, 10)),
        w_gndvi=("dg", lambda s: np.percentile(s, 90) - np.percentile(s, 10)),
        w_evi=("de", lambda s: np.percentile(s, 90) - np.percentile(s, 10)),
        cnt=("dt", "count"),
    )
    grp_dt = grp_dt[grp_dt["cnt"] >= 100]
    axes[2].plot(grp_dt["dt_mid"], grp_dt["w_ndvi"], color="#1b5e20", lw=2.5, marker="o", label="NDVI (q0.9 − q0.1)")
    axes[2].plot(grp_dt["dt_mid"], grp_dt["w_evi"], color="#6a1b9a", lw=2.5, marker="^", label="EVI (q0.9 − q0.1)")
    axes[2].plot(grp_dt["dt_mid"], grp_dt["w_gndvi"], color="#ef6c00", lw=2.5, marker="s", label="GNDVI (q0.9 − q0.1)")
    axes[2].axvline(14.0, color="black", ls="--", lw=1.1, label="14 gg nominali")
    axes[2].set_title("C. Crescita dell'Incertezza (Spread 80%) con l'Orizzonte Reale Δt")
    axes[2].set_xlabel("Giorni effettivi Δt dopo l'ultima acquisizione clear-sky")
    axes[2].set_ylabel("Ampiezza empirica intervallo 80% (q0.9 − q0.1)")
    axes[2].legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_dir / "04_dynamics_asymmetry_and_quantiles.png", dpi=160, bbox_inches="tight")
    plt.close()

    # =========================================================================
    # FIGURA 5: Shift Temporale Siccità 2022 (OOD-T) e Artefatti Nubi / Vento
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.3))

    # Pannello A: Estate (Giu-Ago) sulle 80 aree comuni — Train vs ID (2020) vs OOD-T (2021 vs 2022)
    shared_areas = set(id_df["area"].unique()) & set(oodt["area"].unique())
    cohorts = [
        ("Train\n(2017-19)", tr[(tr["area"].isin(shared_areas)) & (tr["month"].isin([6, 7, 8]))]),
        ("ID\n(2020)", id_df[(id_df["area"].isin(shared_areas)) & (id_df["month"].isin([6, 7, 8]))]),
        ("OOD-T\n(2021)", oodt[(oodt["area"].isin(shared_areas)) & (oodt["month"].isin([6, 7, 8])) & (oodt["year"] == 2021)]),
        ("OOD-T\n(2022 siccità)", oodt[(oodt["area"].isin(shared_areas)) & (oodt["month"].isin([6, 7, 8])) & (oodt["year"] == 2022)]),
    ]
    x_pos = np.arange(len(cohorts))
    vpd_vals = [c[1]["vpd_fut_mean"].mean() for c in cohorts]
    gndvi_vals = [c[1]["gndvi_t0"].mean() for c in cohorts]

    ax_a = axes[0]
    ax_a2 = ax_a.twinx()
    bars = ax_a.bar(x_pos - 0.17, vpd_vals, width=0.34, color="#ef6c00", alpha=0.85, label="VPD estivo medio (kPa)")
    bars2 = ax_a2.bar(x_pos + 0.17, gndvi_vals, width=0.34, color="#2e7d32", alpha=0.85, label="GNDVI estivo medio")
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels([c[0] for c in cohorts])
    ax_a.set_ylabel("VPD estivo medio (kPa)", color="#ef6c00")
    ax_a2.set_ylabel("GNDVI estivo medio (80 aree comuni)", color="#2e7d32")
    ax_a2.set_ylim(0.40, 0.56)
    ax_a2.grid(False)
    ax_a.set_title("A. Shift Estivo OOD-T (Siccità Europea 2022, 80 aree comuni)")
    ax_a.legend([bars, bars2], ["VPD estivo (kPa)", "GNDVI estivo"], loc="upper left", fontsize=8.5)

    # Pannello B: Contaminazione residua da nubi/ombre nei giorni "clear-sky" a t0
    cl_bins = [-0.1, 0.0, 2.0, 10.0, 25.0, 300.0]
    cl_labels = ["0%\n(Puro)", "0-2%", "2-10%", "10-25%", ">25%\n(Parz. nuvolo)"]
    tr_cl = tr.copy()
    tr_cl["cl_cat"] = pd.cut(tr_cl["clouds_t0"], bins=cl_bins, labels=cl_labels)
    grp_cl = tr_cl.groupby("cl_cat", observed=True).agg(
        ndvi_t0=("ndvi_t0", "mean"),
        d_ndvi_s1=("d_ndvi_s1", "mean"),
        d_gndvi_s1=("d_gndvi_s1", "mean"),
        cnt=("ndvi_t0", "count"),
    )
    x_cl = np.arange(len(grp_cl))
    axes[1].bar(x_cl - 0.17, grp_cl["d_ndvi_s1"], width=0.34, color="#1565c0", label="Media ΔNDVI (Step 1 − t0)")
    axes[1].bar(x_cl + 0.17, grp_cl["d_gndvi_s1"], width=0.34, color="#66bb6a", label="Media ΔGNDVI (Step 1 − t0)")
    axes[1].axhline(0.0, color="black", lw=1.0)
    axes[1].set_xticks(x_cl)
    axes[1].set_xticklabels(grp_cl.index, fontsize=8.5)
    axes[1].set_title("B. Rimbalzo Apparente da Nubi/Ombre Residue a t0")
    axes[1].set_xlabel("Somma frazioni nubi + ombre al giorno 'clear-sky' t0")
    axes[1].set_ylabel("Variazione media al primo passaggio futuro (Step 1)")
    axes[1].legend(fontsize=8.5)

    # Pannello C: Diagnosi anomalia wind == 0 per split e anno
    yr_rows = []
    for sp_lbl, sp_df in [("Train", tr), ("ID", id_df), ("OOD-S", oods), ("OOD-T", oodt)]:
        for yr, grp in sp_df.groupby("year"):
            yr_rows.append({"Gruppo": f"{sp_lbl}\n{yr}", "Split": sp_lbl, "pct_zero": 100.0 * grp["wind_zero_frac"].mean()})
    yr_df = pd.DataFrame(yr_rows)
    palette_sp = {"Train": "#1b5e20", "ID": "#0277bd", "OOD-S": "#ef6c00", "OOD-T": "#8e24aa"}
    axes[2].bar(
        yr_df["Gruppo"],
        yr_df["pct_zero"],
        color=[palette_sp[s] for s in yr_df["Split"]],
    )
    axes[2].set_title("C. Diagnosi Anomalia 'wind == 0' per Split e Anno")
    axes[2].set_ylabel("% giorni con wind == 0 in History")
    axes[2].tick_params(axis="x", labelsize=7.5, rotation=35)

    plt.tight_layout()
    plt.savefig(out_dir / "05_ood_temporal_2022_drought_and_anomalies.png", dpi=160, bbox_inches="tight")
    plt.close()


def main() -> None:
    cfg = load_config()
    data_root = PROJECT_ROOT / cfg["data"]["root"]
    splits_map = cfg["data"]["splits"]
    train_allowed = resolve_train_areas(cfg, project_root=PROJECT_ROOT)
    train_allowed_set = set(train_allowed) if train_allowed is not None else None

    dfs: list[pd.DataFrame] = []
    for split_key, folder_name in splits_map.items():
        print(f"[Domain EDA] Estrazione indicatori biofisici da '{split_key}' ({folder_name})...", flush=True)
        allowed = train_allowed_set if split_key == "train" else None
        dfs.append(extract_domain_table(split_key, data_root / folder_name, allowed_areas=allowed))

    full_df = pd.concat(dfs, ignore_index=True)
    print(f"[Domain EDA] Totale finestre analizzate: {len(full_df):,}", flush=True)

    summary = compute_domain_summary(full_df)
    out_dir = PROJECT_ROOT / "runs" / "domain_eda"
    make_domain_plots(full_df, summary, out_dir)

    summary_path = out_dir / "domain_eda_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Stampa sintesi numerica dei risultati principali
    spec = summary["spectroscopy_and_saturation"]
    sens = spec["sensitivity_vs_evi"]
    agro = summary["agrometeo_stress_on_active_crops"]
    art = summary["sensor_and_data_artifacts"]

    print("\n================ RIEPILOGO DOMAIN EDA ================")
    print(
        f"1. Spettroscopia Clorofilla:\n"
        f"   - Crossover ottico NDVI == GNDVI (Green/Red = 1): NDVI ≈ {spec['optical_crossover_ndvi_eq_gndvi']:.3f}\n"
        f"   - Quota GNDVI > NDVI per NDVI < 0.40 (suolo/stoppie): {100*spec['train_frac_gndvi_gt_ndvi_when_ndvi_lt_040']:.1f}%\n"
        f"   - Quota NDVI > GNDVI per NDVI > 0.65 (chioma verde):  {100*spec['train_frac_ndvi_gt_gndvi_when_ndvi_gt_065']:.1f}%\n"
        f"   - Calo pendenza NDVI su chioma densa (EVI>0.5 vs 0.2-0.45): -{sens['ndvi_slope_drop_pct']:.1f}% "
        f"(CI_green invece +{sens['ci_green_slope_gain_pct']:.1f}%)"
    )
    print(
        f"2. Stress Agrometeo su colture attive (NDVI_t0 >= 0.35, n={agro['n_active_samples']:,}):\n"
        f"   - Regime Umido-Mite (VPD<0.8, Rain>=35mm): ΔGNDVI_s3 = {agro['wet_mild_vpd_lt_08_rain_ge_35']['mean_d_gndvi_s3']:+.4f}\n"
        f"   - Regime Secco-Caldo (VPD>=1.5, Rain<10mm): ΔGNDVI_s3 = {agro['dry_hot_vpd_ge_15_rain_lt_10']['mean_d_gndvi_s3']:+.4f}\n"
        f"   - Heat Stress severo (Tmax>=33°C vs <=26°C): ΔGNDVI_s3 = {agro['severe_heat_tmax_ge_33']['mean_d_gndvi_s3']:+.4f} "
        f"vs {agro['mild_temp_tmax_le_26']['mean_d_gndvi_s3']:+.4f}"
    )
    rc = art["residual_clouds_on_clearsky_t0"]
    wz = art["wind_zero_diagnosis_train"]
    print(
        f"3. Artefatti Sensore & Dataset:\n"
        f"   - Campioni con nubi/ombre residue a t0 (>=20%): {rc['pct_samples_with_clouds_t0_ge_20']:.2f}% "
        f"(rimbalzo medio ΔNDVI_s1 = {rc['cloudy_ge20_t0_mean_d_ndvi_s1']:+.4f} vs {rc['pure_clear_t0_mean_d_ndvi_s1']:+.4f})\n"
        f"   - Aree train con wind==0 quasi ovunque (>95%): {wz['n_areas_almost_always_zero_gt95pct']}/{wz['total_train_areas']}"
    )
    print(f"\nFigure e summary salvati in: {out_dir}")


if __name__ == "__main__":
    main()
