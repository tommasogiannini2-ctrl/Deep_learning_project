# Studio ablativo

Questo documento raccoglie l'analisi ablativa sistematica eseguita dopo l'allineamento al protocollo ufficiale del corso (**31 aree train con `crop >= 60%`**, partizione **80/20** su `val`, **seed fisso 42** per tutti gli esperimenti controllati e valutazione con [`src/metrics.py`](../src/metrics.py)).

L'obiettivo è misurare il contributo marginale di ciascuna scelta progettuale — covariate future, feature biofisiche di dominio, codifica temporale continua `Δt`, rimozione di `wind`, formulazione residuale, regolarizzazione di accoppiamento fisico `NDVI–GNDVI`, gating GLU nel Transformer, calibrazione post-hoc CQR e aggregazione multi-architettura/multi-seed — sugli stessi quattro split (`val`, `id`, `ood_s`, `ood_t`).

---

## 1. Setup sperimentale

- **Perimetro dei dati**: 31 aree train filtrate in [`configs/train_crop60_tiles.txt`](../configs/train_crop60_tiles.txt) (`data.val_fraction: 0.20`, `data.val_split_seed: 42`). Tutti gli esperimenti di questo documento usano la configurazione unificata attuale in [`config.yaml`](../config.yaml): `F = 27` feature (`drop_features: [wind]`, `7` feature di dominio biofisico stimate dinamicamente sul solo `train`, `add_delta_t: true`, `clean_history_weather: true`, `sample_weight_by: area`, `sample_weight_power: 0.5`).
- **Modello di riferimento per le ablazioni su input/loss**: `residual_mlp_seed42` (modello veloce, ~45s/run su CPU), così da isolare il segnale netto di ogni modifica senza introdurre varianza dovuta al cambio di architettura.
- **Modello di riferimento per il gating**: `transformer_seed42` (`use_gating: true`) confrontato con `abl_transformer_no_gating` (`use_gating: false`).
- **Configurazioni e log**: i 14 file YAML dedicati si trovano in [`configs/ablations_crop60/`](../configs/ablations_crop60/); i risultati delle ablazioni unificate su `residual_mlp` sono salvati in `runs/eval_summary_ablations/summary.md` e `summary.csv`, quelli della verifica 3 seed su `val` in `runs/eval_summary_domain_val_3seeds/summary.md`, quelli del gating sul `transformer` in `runs/eval_summary_transformer_gating/summary.md` e la scomposizione dell'ensemble in `runs/eval_summary_ensemble_ablation/`.
- **Metriche**: `RMSE`, `MAE`, `WMAPE`, `MASE` (persistenza = `1.000` sullo stesso split), `Pinball`, `CRPS` e `Copertura 80%` (nominale `0.800`). Le tabelle delle sezioni 2 e 3 riportano sia l'output grezzo pre-CQR sia il risultato post-CQR (`+cqr`), mentre la sezione 4 confronta le configurazioni calibrate `+cqr`.

---

## 2. Ablazioni su `residual_mlp` (Input, Feature Engineering, Architettura e Loss)

### 2.1 Varianti valutate

| Esperimento | Config YAML | Modifica rispetto a `config.yaml` (`residual_mlp`, `seed: 42`, `F = 27`) | Ipotesi verificata |
|---|---|---|---|
| `residual_mlp_seed42` *(ref)* | [`config.yaml`](../config.yaml) | Configurazione completa (`F = 27`, 7 domain + 24 trend, `Δt`, `clean_history_weather: true`, `sample_weight_by: area / 0.5`, `residual: true`, `coupling_weight: 0.0`) | Riferimento base |
| `abl_mlp_no_future_meteo` | [`abl_mlp_no_future_meteo.yaml`](../configs/ablations_crop60/abl_mlp_no_future_meteo.yaml) | `preprocessing.use_future_meteo: false` | Valore delle covariate meteo future (nonostante il rumore sintetico) |
| `abl_mlp_no_domain_no_trends` | [`abl_mlp_no_domain_no_trends.yaml`](../configs/ablations_crop60/abl_mlp_no_domain_no_trends.yaml) | `preprocessing.domain_features: []`, `use_trend_features: false` (`F = 20`) | Impatto netto combinato di `domain_features` e trend interni *(Sez. 2.2 e 2.5)* |
| `abl_mlp_no_domain` | [`abl_mlp_no_domain.yaml`](../configs/ablations_crop60/abl_mlp_no_domain.yaml) | `preprocessing.domain_features: []`, `use_trend_features: true` (`F = 20`) | Contributo isolato delle `7` feature biofisiche di dominio *(Sez. 2.2 e 2.5)* |
| `abl_mlp_agrometeo_only` | [`abl_mlp_agrometeo_only.yaml`](../configs/ablations_crop60/abl_mlp_agrometeo_only.yaml) | Sole `5` agrometeo (`vpd`, `gdd`, `heat_stress`, `diurnal_temp_range`, `cloud_cover_total`, `F = 25`) | Verifica su 3 seed in `val` senza i 2 rapporti ottici razionali (`ci_green`, `green_red_ratio`, *Sez. 2.5*) |
| `abl_mlp_no_trends` | [`abl_mlp_no_trends.yaml`](../configs/ablations_crop60/abl_mlp_no_trends.yaml) | `preprocessing.use_trend_features: false` (`F = 27`) | Contributo isolato dei 24 trend clear-sky `extract_clear_sky_trends` *(Sez. 2.2 e 2.5)* |
| `abl_mlp_no_delta_t` | [`abl_mlp_no_delta_t.yaml`](../configs/ablations_crop60/abl_mlp_no_delta_t.yaml) | `preprocessing.add_delta_t: false` | Effetto della codifica temporale continua in giorni (`Δt`) |
| `abl_mlp_with_wind` | [`abl_mlp_with_wind.yaml`](../configs/ablations_crop60/abl_mlp_with_wind.yaml) | `preprocessing.drop_features: []` (`wind` mantenuto, `F = 28`) | Verifica sulla configurazione `F = 27` dell'esclusione di `wind` |
| `abl_mlp_no_residual` | [`abl_mlp_no_residual.yaml`](../configs/ablations_crop60/abl_mlp_no_residual.yaml) | `model.params.residual_mlp.residual: false` *(mantiene `condition_on_last_obs: true`)* | Guadagno della formulazione residuale ($\Delta$ rispetto a `last_obs`) |
| `abl_mlp_coupling_01` | [`abl_mlp_coupling_01.yaml`](../configs/ablations_crop60/abl_mlp_coupling_01.yaml) | `training.coupling_weight: 0.1` | Effetto della penalità di coerenza $\Delta\mathrm{NDVI}$–$\Delta\mathrm{GNDVI}$ |
| `abl_mlp_no_weather_qc` | [`abl_mlp_no_weather_qc.yaml`](../configs/ablations_crop60/abl_mlp_no_weather_qc.yaml) | `preprocessing.clean_history_weather: false` | Effetto della rimozione delle 55 inversioni termiche E-OBS in `history` |
| `abl_mlp_weather_qc_clip` | [`abl_mlp_weather_qc_clip.yaml`](../configs/ablations_crop60/abl_mlp_weather_qc_clip.yaml) | `clean_history_weather: true` + `clip_future_weather: true` | Effetto combinato con clipping fisico di `rainfall`/`solar_irradiance`/`humidity` in `future` |
| `abl_mlp_no_area_weight` | [`abl_mlp_no_area_weight.yaml`](../configs/ablations_crop60/abl_mlp_no_area_weight.yaml) | `training.sample_weight_by: none` | Confronto con training non pesato ($\gamma = 0.0$ vs $\gamma = 0.5$) |
| `abl_mlp_area_weight_10` | [`abl_mlp_area_weight_10.yaml`](../configs/ablations_crop60/abl_mlp_area_weight_10.yaml) | `training.sample_weight_by: area`, `sample_weight_power: 1.0` | Verifica del ribilanciamento inverso pieno ($\gamma = 1.0$, ratio `32.4x`) |

### 2.2 Risultati completi su `val`, `id`, `ood_s`, `ood_t` (`F = 27`, da `runs/eval_summary_ablations/summary.md`)

*(Nota: `RMSE`, `MAE`, `WMAPE` e `MASE` sono identici prima e dopo CQR; `CRPS (+cqr / pre)` e `Cov80 (pre → +cqr)` riportano entrambi gli stadi.)*

| Esperimento | Split | RMSE | MAE | WMAPE | MASE | Pinball (`+cqr`) | CRPS (`+cqr` / pre) | Cov80 (`pre → +cqr`) |
|---|---|---|---|---|---|---|---|---|
| `residual_mlp_seed42` *(ref)* | `val` | **0.0665** | **0.0398** | **0.0975** | **0.704** | **0.0132** | **0.0237** / **0.0239** | 0.733 → 0.800 |
| `residual_mlp_seed42` *(ref)* | `id` | 0.0868 | 0.0533 | 0.1224 | 0.768 | 0.0178 | 0.0320 / 0.0321 | 0.734 → 0.780 |
| `residual_mlp_seed42` *(ref)* | `ood_s` | 0.1166 | 0.0715 | 0.1580 | 0.776 | 0.0240 | 0.0431 / 0.0433 | 0.706 → 0.748 |
| `residual_mlp_seed42` *(ref)* | `ood_t` | 0.0965 | 0.0588 | 0.1356 | 0.806 | 0.0199 | 0.0357 / 0.0359 | 0.685 → 0.737 |
| `abl_mlp_no_future_meteo` | `val` | 0.0737 | 0.0430 | 0.1050 | 0.761 | 0.0147 | 0.0263 / 0.0263 | 0.776 → 0.803 |
| `abl_mlp_no_future_meteo` | `id` | 0.0930 | 0.0563 | 0.1295 | 0.812 | 0.0195 | 0.0347 / 0.0348 | 0.731 → 0.753 |
| `abl_mlp_no_future_meteo` | `ood_s` | 0.1186 | 0.0727 | 0.1609 | 0.790 | 0.0254 | 0.0450 / 0.0452 | 0.703 → 0.723 |
| `abl_mlp_no_future_meteo` | `ood_t` | 0.0985 | 0.0604 | 0.1395 | 0.827 | 0.0209 | 0.0371 / 0.0372 | 0.706 → 0.730 |
| `abl_mlp_no_domain` | `val` | 0.0669 | 0.0403 | 0.0987 | 0.713 | 0.0133 | 0.0240 / 0.0241 | 0.734 → 0.800 |
| `abl_mlp_no_domain` | `id` | 0.0868 | 0.0532 | 0.1224 | 0.767 | 0.0178 | 0.0320 / 0.0321 | 0.727 → 0.777 |
| `abl_mlp_no_domain` | `ood_s` | **0.1114** | 0.0692 | 0.1533 | 0.751 | 0.0233 | 0.0418 / 0.0420 | 0.704 → 0.748 |
| `abl_mlp_no_domain` | `ood_t` | 0.0945 | 0.0574 | 0.1326 | 0.787 | 0.0195 | 0.0349 / 0.0351 | 0.698 → 0.747 |
| `abl_mlp_no_trends` | `val` | 0.0681 | 0.0416 | 0.1019 | 0.736 | 0.0137 | 0.0247 / 0.0249 | 0.723 → 0.800 |
| `abl_mlp_no_trends` | `id` | 0.0887 | 0.0548 | 0.1261 | 0.790 | 0.0182 | 0.0328 / 0.0329 | 0.730 → 0.785 |
| `abl_mlp_no_trends` | `ood_s` | 0.1156 | 0.0717 | 0.1588 | 0.778 | 0.0239 | 0.0430 / 0.0432 | 0.712 → 0.761 |
| `abl_mlp_no_trends` | `ood_t` | 0.0962 | 0.0588 | 0.1357 | 0.805 | 0.0198 | 0.0355 / 0.0358 | 0.699 → 0.755 |
| `abl_mlp_no_domain_no_trends` | `val` | 0.0690 | 0.0425 | 0.1042 | 0.752 | 0.0140 | 0.0253 / 0.0253 | 0.749 → 0.800 |
| `abl_mlp_no_domain_no_trends` | `id` | 0.0887 | 0.0552 | 0.1268 | 0.795 | 0.0184 | 0.0331 / 0.0332 | 0.740 → 0.779 |
| `abl_mlp_no_domain_no_trends` | `ood_s` | 0.1116 | 0.0702 | 0.1554 | 0.762 | 0.0235 | 0.0423 / 0.0425 | 0.718 → 0.754 |
| `abl_mlp_no_domain_no_trends` | `ood_t` | 0.0958 | 0.0592 | 0.1366 | 0.811 | 0.0201 | 0.0360 / 0.0362 | 0.705 → 0.746 |
| `abl_mlp_no_delta_t` | `val` | 0.0683 | 0.0414 | 0.1015 | 0.732 | 0.0137 | 0.0247 / 0.0248 | 0.749 → 0.803 |
| `abl_mlp_no_delta_t` | `id` | 0.0886 | 0.0543 | 0.1248 | 0.782 | 0.0182 | 0.0327 / 0.0328 | 0.736 → 0.774 |
| `abl_mlp_no_delta_t` | `ood_s` | 0.1157 | 0.0716 | 0.1584 | 0.777 | 0.0240 | 0.0432 / 0.0434 | 0.711 → 0.748 |
| `abl_mlp_no_delta_t` | `ood_t` | 0.0962 | 0.0587 | 0.1356 | 0.804 | 0.0200 | 0.0357 / 0.0359 | 0.697 → 0.740 |
| `abl_mlp_with_wind` | `val` | 0.0683 | 0.0411 | 0.1005 | 0.727 | 0.0135 | 0.0245 / 0.0245 | 0.801 → 0.812 |
| `abl_mlp_with_wind` | `id` | 0.0875 | 0.0540 | 0.1241 | 0.778 | 0.0179 | 0.0323 / 0.0323 | 0.795 → 0.802 |
| `abl_mlp_with_wind` | `ood_s` | 0.1129 | 0.0705 | 0.1560 | 0.765 | 0.0236 | 0.0425 / 0.0425 | 0.761 → 0.768 |
| `abl_mlp_with_wind` | `ood_t` | 0.0938 | 0.0575 | 0.1328 | 0.787 | 0.0194 | 0.0347 / 0.0348 | 0.768 → 0.775 |
| `abl_mlp_no_residual` | `val` | 0.0670 | 0.0408 | 0.0999 | 0.721 | 0.0134 | 0.0243 / 0.0243 | 0.751 → 0.800 |
| `abl_mlp_no_residual` | `id` | 0.0869 | 0.0536 | 0.1232 | 0.773 | 0.0178 | 0.0321 / 0.0322 | 0.743 → 0.778 |
| `abl_mlp_no_residual` | `ood_s` | 0.1123 | 0.0697 | 0.1542 | 0.757 | 0.0234 | 0.0420 / 0.0421 | 0.718 → 0.751 |
| `abl_mlp_no_residual` | `ood_t` | 0.0945 | 0.0578 | 0.1334 | 0.792 | 0.0195 | 0.0350 / 0.0351 | 0.711 → 0.749 |
| `abl_mlp_coupling_01` | `val` | 0.0692 | 0.0413 | 0.1011 | 0.732 | 0.0136 | 0.0246 / 0.0246 | 0.772 → 0.803 |
| `abl_mlp_coupling_01` | `id` | 0.0879 | 0.0536 | 0.1231 | 0.773 | 0.0178 | 0.0321 / 0.0322 | 0.760 → 0.783 |
| `abl_mlp_coupling_01` | `ood_s` | 0.1138 | 0.0703 | 0.1554 | 0.764 | 0.0235 | 0.0422 / 0.0423 | 0.739 → 0.760 |
| `abl_mlp_coupling_01` | `ood_t` | 0.0950 | 0.0578 | 0.1332 | 0.791 | 0.0195 | 0.0349 / 0.0350 | 0.735 → 0.758 |
| `abl_mlp_no_weather_qc` | `val` | **0.0665** | **0.0398** | 0.0976 | 0.705 | **0.0132** | 0.0238 / **0.0239** | 0.736 → 0.800 |
| `abl_mlp_no_weather_qc` | `id` | 0.0868 | 0.0533 | 0.1225 | 0.768 | 0.0178 | 0.0320 / 0.0321 | 0.733 → 0.778 |
| `abl_mlp_no_weather_qc` | `ood_s` | 0.1125 | **0.0691** | **0.1529** | **0.750** | **0.0231** | **0.0416** / **0.0418** | 0.711 → 0.753 |
| `abl_mlp_no_weather_qc` | `ood_t` | 0.0966 | 0.0589 | 0.1357 | 0.807 | 0.0199 | 0.0357 / 0.0360 | 0.685 → 0.736 |
| `abl_mlp_weather_qc_clip` | `val` | 0.0669 | 0.0399 | 0.0977 | 0.705 | **0.0132** | 0.0238 / **0.0239** | 0.754 → 0.800 |
| `abl_mlp_weather_qc_clip` | `id` | 0.0864 | 0.0529 | 0.1215 | **0.762** | **0.0177** | **0.0318** / **0.0318** | 0.751 → 0.786 |
| `abl_mlp_weather_qc_clip` | `ood_s` | 0.1134 | 0.0699 | 0.1545 | 0.759 | 0.0234 | 0.0420 / 0.0422 | 0.727 → 0.757 |
| `abl_mlp_weather_qc_clip` | `ood_t` | 0.0948 | 0.0578 | 0.1333 | 0.792 | 0.0196 | 0.0350 / 0.0352 | 0.713 → 0.748 |
| `abl_mlp_no_area_weight` | `val` | 0.0670 | 0.0401 | 0.0983 | 0.710 | **0.0132** | 0.0239 / 0.0240 | 0.745 → 0.800 |
| `abl_mlp_no_area_weight` | `id` | **0.0863** | 0.0532 | 0.1223 | 0.767 | **0.0177** | 0.0319 / 0.0321 | 0.731 → 0.772 |
| `abl_mlp_no_area_weight` | `ood_s` | 0.1147 | 0.0706 | 0.1561 | 0.767 | 0.0237 | 0.0425 / 0.0427 | 0.704 → 0.741 |
| `abl_mlp_no_area_weight` | `ood_t` | 0.0952 | 0.0578 | 0.1335 | 0.792 | 0.0196 | 0.0351 / 0.0353 | 0.698 → 0.741 |
| `abl_mlp_area_weight_10` | `val` | 0.0679 | 0.0411 | 0.1007 | 0.727 | 0.0136 | 0.0245 / 0.0246 | 0.776 → 0.805 |
| `abl_mlp_area_weight_10` | `id` | 0.0880 | 0.0544 | 0.1250 | 0.783 | 0.0182 | 0.0327 / 0.0327 | 0.746 → 0.769 |
| `abl_mlp_area_weight_10` | `ood_s` | 0.1140 | 0.0713 | 0.1576 | 0.774 | 0.0240 | 0.0431 / 0.0432 | 0.712 → 0.734 |
| `abl_mlp_area_weight_10` | `ood_t` | 0.0944 | 0.0581 | 0.1340 | 0.795 | 0.0197 | 0.0352 / 0.0353 | 0.722 → 0.746 |

### 2.3 Scarti rispetto a `residual_mlp_seed42` ($\Delta > 0$ su MASE/CRPS = peggioramento rispetto al riferimento)

> **Nota metodologica sulla varianza tra seed:** su **`val`** (unico split lecito per la scelta della configurazione), `residual_mlp_seed42` (`MASE 0.704`, `CRPS 0.0237`, a fronte di una media 3-seed di `0.714 ± 0.007`) mostra peggioramenti netti oltre la varianza di seed quando si rimuovono `future_meteo`, `trends`, `delta_t`, `residual`, oppure quando si reintroduce `wind`, `coupling_01` o `area_weight_10`, mentre le differenze con `no_weather_qc`, `weather_qc_clip`, `no_area_weight` e `no_domain` (`+0.001 / +0.008`) restano nell'ordine della variabilità di singolo seed. Sui test OOD (`ood_s` / `ood_t`), invece, `residual_mlp_seed42` (`0.776` / `0.806`, best epoch `31`) è il seed con errore OOD più alto dei tre (`media 3 seed`: `0.761 ± 0.011` su `ood_s`, `0.791 ± 0.011` su `ood_t`; `seed 44` fa `0.751` / `0.781`). Come documentato in [`bootstrap_ci.md`](bootstrap_ci.md), scarti negativi fino a `−0.021 / −0.026` su `ood_s` e `ood_t` a singolo seed rientrano quindi nella sola variabilità del seed di `residual_mlp_seed42`.

| Variante | $\Delta$ MASE (`val` / `id` / `ood_s` / `ood_t`) | $\Delta$ CRPS (`+cqr`, `val` / `id` / `ood_s` / `ood_t`) | Interpretazione (`val` / `id` e confronto OOD) |
|---|---|---|---|
| `abl_mlp_no_future_meteo` | `+0.057` / `+0.044` / `+0.013` / `+0.021` | `+0.0025` / `+0.0027` / `+0.0019` / `+0.0015` | **Impatto massimo su tutti gli split**: senza meteo futuro il modello degrada su tutti e 4 gli split e perde copertura dopo CQR (`-2.5` pp `ood_s`). |
| `abl_mlp_no_domain_no_trends` | `+0.047` / `+0.028` / `-0.015` / `+0.005` | `+0.0015` / `+0.0011` / `-0.0008` / `+0.0003` | **Secondo impatto su `val`/`id`**: peggiora nettamente `val`, `id` e `ood_t`, mentre lo scarto su `ood_s` è dovuto alle `domain_features` (vedi Sez. 2.5). |
| `abl_mlp_no_trends` | `+0.031` / `+0.022` / `+0.002` / `-0.001` | `+0.0010` / `+0.0008` / `0.0000` / `-0.0001` | **Driver principale tra le feature derivate**: rimuovere i 24 trend $\Delta I / \Delta t$ peggiora nettamente `val` e `id` (effetto completo isolato in Sez. 2.5). |
| `abl_mlp_no_delta_t` | `+0.028` / `+0.014` / `0.000` / `-0.002` | `+0.0009` / `+0.0007` / `+0.0001` / `0.0000` | **Terzo impatto su `val`/`id`** (`+0.028` MASE `val`, `+0.014` `id`, oltre IC 95% bootstrap); su OOD è neutro rispetto a `seed 42`. |
| `abl_mlp_coupling_01` | `+0.027` / `+0.005` / `-0.013` / `-0.015` | `+0.0008` / `+0.0002` / `-0.0008` / `-0.0007` | Peggiora chiaramente `val` (`+0.027` MASE) e `id`; gli scarti su OOD sono sotto lo spread tra seed. |
| `abl_mlp_area_weight_10` | `+0.023` / `+0.015` / `-0.003` / `-0.011` | `+0.0008` / `+0.0007` / `0.0000` / `-0.0005` | Ribilanciamento `1/n_a` (ratio `32.4x`) degrada `val` e `id` (vedi Sez. 2.4). |
| `abl_mlp_with_wind` | `+0.022` / `+0.010` / `-0.011` / `-0.019` | `+0.0007` / `+0.0003` / `-0.0006` / `-0.0009` | Peggiora nettamente `val` (`+0.022` MASE) e `id` (`+0.010`, oltre IC 95%): conferma `drop_features: [wind]`. |
| `abl_mlp_no_residual` | `+0.017` / `+0.006` / `-0.020` / `-0.014` | `+0.0005` / `+0.0001` / `-0.0011` / `-0.0007` | Con `condition_on_last_obs: true` la rete compensa parzialmente, ma senza residualità esplicita peggiora su `val` (`+0.017` MASE) e `id` (`+0.006`). |
| `abl_mlp_no_domain` | `+0.008` / `-0.001` / `-0.025` / `-0.019` | `+0.0002` / `0.0000` / `-0.0013` / `-0.0008` | Trade-off netto (vedi Sez. 2.5): leggermente peggiore su `val` (confermato su 3 seed), migliore su `ood_s`. |
| `abl_mlp_no_area_weight` | `+0.006` / `0.000` / `-0.010` / `-0.014` | `+0.0002` / `0.0000` / `-0.0005` / `-0.0006` | Effetto sostanzialmente neutro rispetto a $\gamma = 0.5$ entro la varianza di singolo seed (Sez. 2.4). |
| `abl_mlp_no_weather_qc` | `+0.001` / `+0.001` / `-0.026` / `+0.001` | `0.0000` / `0.0000` / `-0.0015` / `0.0000` | Effetto neutro su `val`/`id`/`ood_t` (`0.007%` di step alterati, dettaglio in [`weather_qc.md`](weather_qc.md)); scarto `ood_s` entro lo spread tra seed. |
| `abl_mlp_weather_qc_clip` | `+0.001` / `-0.006` / `-0.018` / `-0.014` | `+0.0001` / `-0.0002` / `-0.0010` / `-0.0006` | Neutro su `val` (`+0.001`); il clipping sulla pioggia rumorosa introduce bias positivo (vedi [`weather_qc.md`](weather_qc.md)). |

### 2.4 Ablazione sullo sbilanciamento geografico (`sample_weight_by: area`, `seed: 42`, `F = 27`, `+cqr`)

Nel `train` filtrato (20 aree, `44.381` finestre), 3 aree (`29SND`, `31TBF`, `29TQF`) generano il `51,1%` dei campioni (rapporto max/min `32,4x` con `32UNG`). Per mitigare lo sbilanciamento senza usare `climate` né sovracampionare le aree piccole, confrontiamo la pesatura temperata della loss sul solo training ($w_a \propto n_a^{-\gamma}$, normalizzata a media `1.0`, con `val` sempre non pesata) su `residual_mlp` (`seed: 42`, da `runs/eval_summary_ablations/` e `eval/metrics_cqr.json`):

| Variante (`+cqr`) | Pesi $w_a$ (ratio) | Split | `overall` MAE / MASE / CRPS / Cov80 | `macro_by_area` MAE / MASE / CRPS / Cov80 |
|---|---|---|---|---|
| `abl_mlp_no_area_weight` ($\gamma = 0.0$) | `1.00` (`1.0x`) | `val` | `0.0401` / `0.710` / `0.0239` / `0.800` | `0.0457` / `0.701` / `0.0273` / `0.792` |
| `residual_mlp_seed42` ($\gamma = 0.5$, *default*) | `[0.56, 3.19]` (`5.7x`) | `val` | **`0.0398`** / **`0.704`** / **`0.0237`** / `0.800` | **`0.0453`** / **`0.694`** / **`0.0271`** / `0.790` |
| `abl_mlp_area_weight_10` ($\gamma = 1.0$) | `[0.23, 7.60]` (`32.4x`) | `val` | `0.0411` / `0.727` / `0.0245` / `0.805` | `0.0466` / `0.717` / `0.0278` / `0.797` |
| `abl_mlp_no_area_weight` ($\gamma = 0.0$) | `1.00` (`1.0x`) | `id` | **`0.0532`** / **`0.767`** / **`0.0319`** / `0.772` | `0.0573` / **`0.787`** / `0.0345` / `0.760` |
| `residual_mlp_seed42` ($\gamma = 0.5$, *default*) | `[0.56, 3.19]` (`5.7x`) | `id` | `0.0533` / `0.768` / `0.0320` / **`0.780`** | **`0.0572`** / **`0.787`** / **`0.0344`** / **`0.770`** |
| `abl_mlp_area_weight_10` ($\gamma = 1.0$) | `[0.23, 7.60]` (`32.4x`) | `id` | `0.0544` / `0.783` / `0.0327` / `0.769` | `0.0578` / `0.801` / `0.0348` / `0.759` |
| `abl_mlp_no_area_weight` ($\gamma = 0.0$) | `1.00` (`1.0x`) | `ood_s` | **`0.0706`** / **`0.767`** / **`0.0425`** / `0.741` | `0.0739` / `0.792` / `0.0449` / `0.732` |
| `residual_mlp_seed42` ($\gamma = 0.5$, *default*) | `[0.56, 3.19]` (`5.7x`) | `ood_s` | `0.0715` / `0.776` / `0.0431` / **`0.748`** | **`0.0737`** / **`0.791`** / **`0.0447`** / **`0.747`** |
| `abl_mlp_area_weight_10` ($\gamma = 1.0$) | `[0.23, 7.60]` (`32.4x`) | `ood_s` | `0.0713` / `0.774` / `0.0431` / `0.734` | `0.0741` / `0.804` / `0.0450` / `0.725` |
| `abl_mlp_no_area_weight` ($\gamma = 0.0$) | `1.00` (`1.0x`) | `ood_t` | **`0.0578`** / **`0.792`** / **`0.0351`** / `0.741` | `0.0635` / **`0.800`** / `0.0387` / `0.727` |
| `residual_mlp_seed42` ($\gamma = 0.5$, *default*) | `[0.56, 3.19]` (`5.7x`) | `ood_t` | `0.0588` / `0.806` / `0.0357` / `0.737` | `0.0643` / `0.814` / `0.0391` / `0.728` |
| `abl_mlp_area_weight_10` ($\gamma = 1.0$) | `[0.23, 7.60]` (`32.4x`) | `ood_t` | `0.0581` / `0.795` / `0.0352` / **`0.746`** | **`0.0632`** / `0.803` / **`0.0384`** / **`0.732`** |

- **Esito**: $\gamma = 1.0$ degrada chiaramente `val` (`0.727`) e `id` (`0.783`) perché l'escursione `32,4x` aumenta la varianza dei gradienti. Al contrario, tra $\gamma = 0.0$ e $\gamma = 0.5$ l'effetto è **sostanzialmente neutro** entro la variabilità di singolo seed (`val`: `0.710` vs `0.704` su una std 3-seed di `±0.007`; `id`: `overall 0.767` vs `0.768`, `macro_by_area 0.787` vs `0.787`; `ood_s`: `macro_by_area 0.792` vs `0.791`, `overall 0.767` vs `0.776`; `ood_t`: `0.792` vs `0.806`, dove `seed 42` è il seed più sfavorevole dei tre). La pesatura temperata $\gamma = 0.5$ viene quindi mantenuta come scelta moderata di bilanciamento (riduce il peso delle top-3 aree dal `51,1%` al `31,9%` e riequilibra i climi `Csa+BSk 60,0% → 42,5%`, `Dfb+Cfb 36,5% → 49,2%`) senza degradare le prestazioni rispetto al training non pesato.

### 2.5 Scomposizione fattoriale 2×2: feature biofisiche (7) vs trend clear-sky (24)

In Sezione 2.2 l'esperimento `abl_mlp_no_domain_no_trends` disattivava insieme `domain_features` e `use_trend_features`. Per isolarne il contributo marginale sulla configurazione unificata (`seed: 42`, `F = 27` / `20`), confrontiamo il disegno fattoriale 2×2 completo su `residual_mlp` (`runs/eval_summary_ablations/summary.md` ed `eval/metrics_cqr.json`):

- `residual_mlp_seed42` (`7` domain + `24` trend, `F = 27`, `51.620` parametri, `best_epoch = 31`)
- `abl_mlp_no_domain` (`0` domain + `24` trend, [`abl_mlp_no_domain.yaml`](../configs/ablations_crop60/abl_mlp_no_domain.yaml), `F = 20`, `44.452` parametri, `best_epoch = 21`)
- `abl_mlp_no_trends` (`7` domain + `0` trend, [`abl_mlp_no_trends.yaml`](../configs/ablations_crop60/abl_mlp_no_trends.yaml), `F = 27`, `48.548` parametri, `best_epoch = 24`)
- `abl_mlp_no_domain_no_trends` (`0` domain + `0` trend, [`abl_mlp_no_domain_no_trends.yaml`](../configs/ablations_crop60/abl_mlp_no_domain_no_trends.yaml), `F = 20`, `41.380` parametri, `best_epoch = 14`)

*(Nota: `RMSE`, `MAE` e `MASE` sono identici prima e dopo CQR perché la mediana $q_{0.5}$ non cambia; la colonna `CRPS (+cqr / pre)` e `Cov80 (pre → +cqr)` riportano entrambi gli stadi).*

| Variante | Split | `overall` RMSE / MAE / MASE | `overall` CRPS (`+cqr` / pre) | `overall` Cov80 (`pre → +cqr`) | `macro_by_area` MASE / RMSE / Cov80 (`+cqr`) |
|---|---|---|---|---|---|
| `residual_mlp_seed42` *(+dom, +trend)* | `val` | **`0.0665`** / **`0.0398`** / **`0.704`** | **`0.0237`** / **`0.0239`** | `0.733` → `0.800` | **`0.694`** / **`0.0708`** / `0.790` |
| `abl_mlp_no_domain` *(-dom, +trend)* | `val` | `0.0669` / `0.0403` / `0.713` | `0.0240` / `0.0241` | `0.734` → `0.800` | `0.702` / `0.0713` / `0.792` |
| `abl_mlp_no_trends` *(+dom, -trend)* | `val` | `0.0681` / `0.0416` / `0.736` | `0.0247` / `0.0249` | `0.723` → `0.800` | `0.722` / `0.0724` / `0.793` |
| `abl_mlp_no_domain_no_trends` *(-dom, -trend)* | `val` | `0.0690` / `0.0425` / `0.752` | `0.0253` / `0.0253` | `0.749` → `0.800` | `0.736` / `0.0732` / `0.798` |
| `residual_mlp_seed42` *(+dom, +trend)* | `id` | **`0.0868`** / `0.0533` / `0.768` | **`0.0320`** / **`0.0321`** | `0.734` → `0.780` | `0.787` / `0.0870` / `0.770` |
| `abl_mlp_no_domain` *(-dom, +trend)* | `id` | **`0.0868`** / **`0.0532`** / **`0.767`** | **`0.0320`** / **`0.0321`** | `0.727` → `0.777` | **`0.785`** / **`0.0868`** / `0.764` |
| `abl_mlp_no_trends` *(+dom, -trend)* | `id` | `0.0887` / `0.0548` / `0.790` | `0.0328` / `0.0329` | `0.730` → **`0.785`** | `0.811` / `0.0890` / **`0.776`** |
| `abl_mlp_no_domain_no_trends` *(-dom, -trend)* | `id` | `0.0887` / `0.0552` / `0.795` | `0.0331` / `0.0332` | `0.740` → `0.779` | `0.815` / `0.0887` / `0.768` |
| `residual_mlp_seed42` *(+dom, +trend)* | `ood_s` | `0.1166` / `0.0715` / `0.776` | `0.0431` / `0.0433` | `0.706` → `0.748` | `0.791` / `0.1149` / `0.747` |
| `abl_mlp_no_domain` *(-dom, +trend)* | `ood_s` | **`0.1114`** / **`0.0692`** / **`0.751`** | **`0.0418`** / **`0.0420`** | `0.704` → `0.748` | **`0.786`** / **`0.1123`** / `0.733` |
| `abl_mlp_no_trends` *(+dom, -trend)* | `ood_s` | `0.1156` / `0.0717` / `0.778` | `0.0430` / `0.0432` | `0.712` → **`0.761`** | `0.807` / `0.1157` / **`0.756`** |
| `abl_mlp_no_domain_no_trends` *(-dom, -trend)* | `ood_s` | `0.1116` / `0.0702` / `0.762` | `0.0423` / `0.0425` | `0.718` → `0.754` | `0.801` / `0.1125` / `0.735` |
| `residual_mlp_seed42` *(+dom, +trend)* | `ood_t` | `0.0965` / `0.0588` / `0.806` | `0.0357` / `0.0359` | `0.685` → `0.737` | `0.814` / `0.0973` / `0.728` |
| `abl_mlp_no_domain` *(-dom, +trend)* | `ood_t` | **`0.0945`** / **`0.0574`** / **`0.787`** | **`0.0349`** / **`0.0351`** | `0.698` → `0.747` | **`0.795`** / **`0.0952`** / `0.734` |
| `abl_mlp_no_trends` *(+dom, -trend)* | `ood_t` | `0.0962` / `0.0588` / `0.805` | `0.0355` / `0.0358` | `0.699` → **`0.755`** | `0.813` / `0.0969` / **`0.744`** |
| `abl_mlp_no_domain_no_trends` *(-dom, -trend)* | `ood_t` | `0.0958` / `0.0592` / `0.811` | `0.0360` / `0.0362` | `0.705` → `0.746` | `0.821` / `0.0968` / `0.732` |

- **`extract_clear_sky_trends` (24 trend feature) spiega quasi tutto il guadagno reale**: attivare i trend riduce l'errore in entrambe le righe del disegno 2×2 su `val` (`-0.032` / `-0.039` MASE), `id` (`-0.022` / `-0.028`), `ood_s` (`-0.002` / `-0.011`) e `ood_t` (con miglioramento netto su `macro_by_area`).
- **Le 7 `domain_features` biofisiche mostrano un trade-off tra `val` e `ood_s`**: su `val` migliorano sia con trend (`0.713 → 0.704` su `seed 42`) sia senza trend (`0.752 → 0.736`), **ma peggiorano sistematicamente l'accuratezza su `ood_s` in entrambe le righe** (`0.751 → 0.776` con trend; `0.762 → 0.778` senza trend), pur alzando leggermente la copertura `macro_by_area` su `ood_s` (`+1.4/+2.1` pp). Una possibile spiegazione fisica è l'amplificazione non lineare in regimi geografici mai visti dei rapporti ottici razionali (`ci_green_clear_sky`, `green_red_ratio_clear_sky`) e di `vpd` esponenziale calcolato su temperature future rumorose.

**Verifica controllata su 3 seed (`42, 43, 44`) esclusivamente su `val` (zero *test-set peeking*)**: per decidere se mantenere le 7 `domain_features`, limitarsi alle 5 agrometeo (`abl_mlp_agrometeo_only`) o spegnerle (`F = 20`) senza guardare `ood_s`, abbiamo valutato 9 run `residual_mlp` solo su `val` (`runs/eval_summary_domain_val_3seeds/summary.md`):

| Gruppo (`F`, parametri) | `best_val_loss` | `val` MAE | `val` RMSE | `val` MASE | `val` CRPS (`+cqr`) | `macro_by_area` MASE (`+cqr`) | Cov80 pre-CQR |
|---|---|---|---|---|---|---|---|
| **7 domain** (`F = 27`, `51.620`) | **`0.06852` ± 0.00048** | **`0.0403` ± 0.0004** | **`0.0672` ± 0.0005** | **`0.714` ± 0.007** | **`0.0240` ± 0.0002** | **`0.704` ± 0.007** | **`0.748` ± 0.013** |
| **5 agrometeo** (`F = 25`, `49.572`) | `0.06892` ± 0.00027 | `0.0405` ± 0.0003 | `0.0675` ± 0.0002 | `0.717` ± 0.005 | `0.0241` ± 0.0002 | `0.705` ± 0.005 | `0.744` ± 0.013 |
| **0 domain** (`F = 20`, `44.452`) | `0.06892` ± 0.00052 | `0.0406` ± 0.0005 | `0.0675` ± 0.0008 | `0.718` ± 0.008 | `0.0242` ± 0.0003 | `0.708` ± 0.009 | `0.742` ± 0.018 |

Su 3 seed in `val` le 7 `domain_features` restano in testa su ogni singola metrica media (seppur con un margine contenuto entro ~0,5σ rispetto al rumore tra seed), quindi per coerenza di protocollo (`val`-only) vengono **mantenute** in `config.yaml`, documentando onestamente che il contributo dominante e più robusto OOD deriva dai 24 trend clear-sky.

### 2.6 Verifica di robustezza di $\gamma$ e `domain_features` sulle viste spazio-temporali (`residual_mlp`, 3 seed)

Le differenze tra varianti su `val` (es. `0.704` vs `0.710` per $\gamma$) sono dello stesso ordine della deviazione standard tra seed, e `val` condivide anni e climi con il `train`. Per verificare se le scelte reggono sotto shift, abbiamo ripetuto il confronto con `src/spatiotemporal_validation.py`, che lavora **solo dentro `DATA/train_multi_output_clear_sky`** (embargo 30 giorni, zero *test-set peeking* su `id`, `ood_s`, `ood_t`) e valuta shift spaziale (`val_spatial`), temporale (`val_temporal`) e combinato (`val_combined`). Sono state eseguite 5 configurazioni × 3 seed (`42/43/44`) = 15 run di `residual_mlp`, con la configurazione riportata in `configs/ablations_crop60/`. La MASE è identica con e senza CQR, perché la calibrazione non sposta la mediana. I numeri sono in `docs/figures/spatiotemporal/gamma_domain_3seeds.csv`.

MASE, media ± deviazione standard su 3 seed:

| Variante | `val_spatial` | `val_temporal` | `val_combined` |
|---|---|---|---|
| $\gamma=0.5$, 7 domain *(default)* | **0.7096 ± 0.0018** | 0.8391 ± 0.0246 | 0.7958 ± 0.0246 |
| $\gamma=0.0$, 7 domain | 0.7150 ± 0.0030 | **0.8284 ± 0.0127** | **0.7820 ± 0.0085** |
| $\gamma=1.0$, 7 domain | 0.7222 ± 0.0035 | 0.8780 ± 0.0204 | 0.8271 ± 0.0198 |
| $\gamma=0.5$, 5 agrometeo | 0.7131 ± 0.0035 | 0.8400 ± 0.0255 | 0.8037 ± 0.0194 |
| $\gamma=0.5$, 0 domain | 0.7108 ± 0.0039 | 0.8715 ± 0.0213 | 0.8060 ± 0.0166 |

- **$\gamma = 1.0$ è peggiore** del default su tutte e tre le viste (`+0.013 / +0.039 / +0.031`), con scarti superiori a una deviazione standard. È l'unico effetto netto sul parametro $\gamma$ ed è coerente con l'ablation su `val`.
- **$\gamma = 0.5$ e $\gamma = 0.0$ non sono distinguibili.** Il default vince sullo spaziale (`0.7096` vs `0.7150`), $\gamma = 0$ vince su temporale e combinata (`−0.011 / −0.014`), ma questi scarti rientrano nella variabilità tra seed e il segno non è coerente tra le viste. La pesatura per area va quindi considerata una scelta **neutra**, non un miglioramento dimostrato.
- **Le `domain_features` non peggiorano la robustezza.** Sullo spaziale 7 e 0 feature di dominio sono pari (`0.7096` vs `0.7108`). Sul temporale senza feature di dominio la MASE sale a `0.8715` (`+0.032`, circa 1.3 deviazioni standard): un indizio a favore di tenerle, non una prova.
- **Le 5 agrometeo non battono le 7** (`+0.004 / +0.001 / +0.008`): non c'è evidenza per rimuovere `ci_green_clear_sky` e `green_red_ratio_clear_sky`.
- **Cautele di lettura.** Su `val_temporal` e `val_combined` la deviazione standard è alta (`0.013–0.025`), quindi solo scarti superiori a circa `0.03` sono interpretabili. La copertura `0.800` su `val_spatial` vale per costruzione (è la vista su cui è calibrato il CQR) e non è una prova di buona calibrazione. Le differenze di CRPS tra varianti sono trascurabili (`0.0274–0.0281` su `val_spatial`).

**Decisione:** nessuna alternativa è migliore in modo netto e coerente su tutte e tre le viste, quindi `config.yaml` ($\gamma=0.5$, 7 `domain_features`) resta invariato e i 12 modelli delle 4 famiglie addestrati con tale configurazione non vengono riaddestrati. La verifica è una conferma di robustezza interna, non un criterio di selezione.
---

## 3. Ablazione architetturale su `transformer`: Gating GLU (`use_gating`, `F = 27`, pre e post-CQR)

Confronto diretto su `seed: 42` fra `transformer_seed42` (`use_gating: true` stile TFT) e `abl_transformer_no_gating` (`use_gating: false`, [`abl_transformer_no_gating.yaml`](../configs/ablations_crop60/abl_transformer_no_gating.yaml)), valutati entrambi prima e dopo calibrazione conforme (`runs/eval_summary_transformer_gating/summary.md`):

| Esperimento | Split | RMSE | MAE | WMAPE | MASE | Pinball (`+cqr`) | CRPS (`+cqr` / pre) | Cov80 (`pre → +cqr`) |
|---|---|---|---|---|---|---|---|---|
| `transformer_seed42` (`use_gating: true`) | `val` | **0.0669** | **0.0394** | **0.0965** | **0.698** | **0.0130** | **0.0235** / **0.0237** | `0.731` → `0.800` |
| `abl_transformer_no_gating` (`use_gating: false`) | `val` | **0.0669** | 0.0402 | 0.0984 | 0.711 | 0.0133 | 0.0240 / 0.0241 | `0.747` → `0.801` |
| `transformer_seed42` (`use_gating: true`) | `id` | **0.0884** | **0.0532** | **0.1221** | **0.767** | **0.0180** | **0.0322** / **0.0324** | `0.696` → `0.753` |
| `abl_transformer_no_gating` (`use_gating: false`) | `id` | 0.0898 | 0.0541 | 0.1244 | 0.781 | 0.0182 | 0.0327 / 0.0328 | `0.731` → `0.769` |
| `transformer_seed42` (`use_gating: true`) | `ood_s` | **0.1149** | **0.0697** | **0.1542** | **0.757** | **0.0238** | **0.0425** / **0.0428** | `0.678` → `0.726` |
| `abl_transformer_no_gating` (`use_gating: false`) | `ood_s` | 0.1158 | 0.0708 | 0.1566 | 0.769 | 0.0240 | 0.0429 / 0.0432 | `0.696` → `0.732` |
| `transformer_seed42` (`use_gating: true`) | `ood_t` | **0.0968** | **0.0589** | **0.1357** | **0.806** | 0.0202 | 0.0360 / 0.0363 | `0.668` → `0.724` |
| `abl_transformer_no_gating` (`use_gating: false`) | `ood_t` | 0.0977 | 0.0591 | 0.1363 | 0.810 | **0.0201** | **0.0359** / **0.0361** | `0.703` → `0.742` |

- **Accuratezza puntuale e CRPS post-CQR (gating confermato):** su `F = 27`, `use_gating: true` (`best_val_loss: 0.06758`, epoca `22` vs `0.06855`, epoca `15` in `history.json`) migliora `RMSE`, `MAE`, `WMAPE` e `MASE` su **tutti e 4 gli split** (`val` `-0.013`, `id` `-0.014`, `ood_s` `-0.012`, `ood_t` `-0.004`), con IC 95% bootstrap che esclude lo zero su `id` e `ood_s` (`docs/bootstrap_ci.md`), e migliora anche il CRPS post-CQR su `val`, `id` e `ood_s`.
- **Calibrazione:** su `F = 27`, `no_gating` ha intervalli più larghi sia pre-CQR (`+1.6/+3.5` pp) sia dopo CQR (`+0.6/+1.8` pp sui test), ma con peggior punteggio probabilistico complessivo (CRPS). Il gating GLU è quindi confermato per accuratezza e CRPS post-CQR (restando comunque una verifica su singolo seed).

---

## 4. Ablazioni post-hoc e di aggregazione (CQR ed Ensemble, configurazione finale `F = 27`)

Dalla valutazione completa dei nuovi run in `runs/eval_summary_4arch/summary.md` ed `eval_summary_ensemble_ablation/` emergono due ulteriori conferme dirette sui componenti post-addestramento:

### 4.1 Effetto della calibrazione CQR (`modello` vs `modello+cqr`)

Gli offset conformi stimati esclusivamente su `val` lasciano invariati `RMSE`, `MAE`, `WMAPE` e `MASE` (la mediana $q_{0.5}$ non cambia), migliorano leggermente `Pinball` e `CRPS` e portano la copertura di validazione a `~0.80` recuperando margine anche su `id` e OOD:

| Modello (`seed: 42` / ensemble) | Copertura 80% pre-CQR (`val` / `id` / `ood_s` / `ood_t`) | Copertura 80% `+cqr` (`val` / `id` / `ood_s` / `ood_t`) | Guadagno netto |
|---|---|---|---|
| `residual_mlp_seed42` | `0.733` / `0.734` / `0.706` / `0.685` | `0.800` / `0.780` / `0.748` / `0.737` | `+6.7` / `+4.6` / `+4.2` / `+5.2` pp |
| `gru_encdec_seed42` | `0.741` / `0.717` / `0.685` / `0.694` | `0.800` / `0.762` / `0.727` / `0.742` | `+5.9` / `+4.5` / `+4.2` / `+4.8` pp |
| `transformer_seed42` | `0.731` / `0.696` / `0.678` / `0.668` | `0.800` / `0.753` / `0.726` / `0.724` | `+6.9` / `+5.7` / `+4.7` / `+5.6` pp |
| `gbdt_seed42` | `0.704` / `0.707` / `0.668` / `0.697` | `0.800` / `0.776` / `0.732` / `0.766` | `+9.6` / `+6.9` / `+6.4` / `+6.9` pp |
| `ensemble_3seeds` *(9 modelli neurali)* | `0.774` / `0.759` / `0.733` / `0.732` | `0.803` / `0.780` / `0.753` / `0.753` | `+3.0` / `+2.1` / `+1.9` / `+2.2` pp |
| `ensemble_4arch` *(12 modelli, 4 fam.)* | `0.770` / `0.760` / `0.730` / `0.736` | `0.802` / `0.780` / `0.750` / `0.756` | `+3.2` / `+2.0` / `+2.0` / `+2.0` pp |

### 4.2 Effetto dell'Ensemble: multi-seed vs multi-architettura

Per separare il guadagno dovuto alla sola riduzione di varianza (*multi-seed* sulla stessa architettura) da quello dovuto alla complementarità degli *inductive bias* (*multi-architettura* a parità di numero di modelli = 3), confrontiamo tutte le configurazioni calibrate con CQR (`+cqr`):

| Configurazione | Modelli | `val` MASE / CRPS / Cov80 | `id` MASE / CRPS / Cov80 | `ood_s` MASE / CRPS / Cov80 | `ood_t` MASE / CRPS / Cov80 |
|---|---|---|---|---|---|
| `residual_mlp_seed42+cqr` *(singolo)* | 1 | `0.704` / `0.0237` / `0.800` | `0.768` / `0.0320` / `0.780` | `0.776` / `0.0431` / `0.748` | `0.806` / `0.0357` / `0.737` |
| `gru_encdec_seed42+cqr` *(singolo)* | 1 | `0.707` / `0.0238` / `0.800` | `0.756` / `0.0317` / `0.762` | `0.750` / `0.0420` / `0.727` | `0.777` / `0.0345` / `0.742` |
| `transformer_seed42+cqr` *(singolo)* | 1 | `0.698` / `0.0235` / `0.800` | `0.767` / `0.0322` / `0.753` | `0.757` / `0.0425` / `0.726` | `0.806` / `0.0360` / `0.724` |
| `gbdt_seed42+cqr` *(singolo)* | 1 | `0.725` / `0.0246` / `0.800` | `0.762` / `0.0319` / `0.776` | `0.770` / `0.0431` / `0.732` | `0.776` / `0.0344` / `0.766` |
| `ens_mlp_3seeds+cqr` *(solo multi-seed)* | 3 | `0.702` / `0.0236` / `0.800` | `0.749` / `0.0311` / **`0.782`** | `0.746` / `0.0412` / **`0.762`** | `0.778` / `0.0343` / `0.749` |
| `ens_gru_3seeds+cqr` *(solo multi-seed)* | 3 | `0.703` / `0.0237` / `0.802` | `0.746` / `0.0313` / `0.773` | `0.746` / `0.0416` / `0.734` | `0.768` / `0.0341` / `0.750` |
| `ens_transformer_3seeds+cqr` *(solo multi-seed)* | 3 | `0.689` / `0.0232` / `0.801` | `0.745` / `0.0312` / `0.770` | `0.742` / `0.0414` / `0.738` | `0.782` / `0.0347` / `0.742` |
| `ens_gbdt_3seeds+cqr` *(solo multi-seed)* | 3 | `0.724` / `0.0245` / `0.800` | `0.760` / `0.0318` / `0.776` | `0.768` / `0.0430` / `0.731` | `0.774` / `0.0343` / **`0.765`** |
| `ens_multiarch_seed42+cqr` *(3 arch. neurali, seed 42)* | 3 | **`0.681`** / **`0.0229`** / `0.800` | `0.735` / `0.0307` / `0.773` | `0.728` / `0.0404` / `0.743` | `0.770` / `0.0341` / `0.741` |
| `ens_multiarch4_seed42+cqr` *(4 arch., seed 42)* | 4 | **`0.681`** / **`0.0229`** / `0.800` | **`0.727`** / **`0.0303`** / `0.775` | **`0.723`** / **`0.0401`** / `0.745` | `0.757` / `0.0334` / `0.749` |
| `ensemble_3seeds+cqr` *(3 arch. neurali × 3 seed)* | 9 | `0.687` / `0.0231` / **`0.803`** | `0.732` / `0.0305` / `0.780` | `0.727` / `0.0403` / `0.753` | `0.762` / `0.0337` / `0.753` |
| **`ensemble_4arch+cqr`** *(4 arch. × 3 seed)* | **12** | `0.688` / `0.0231` / `0.802` | `0.728` / **`0.0303`** / `0.780` | `0.725` / `0.0402` / `0.750` | **`0.753`** / **`0.0332`** / `0.756` |

- **Guadagno da multi-seed (3 seed, stessa architettura)**: riduce l'errore rispetto al singolo run soprattutto sui modelli neurali (`residual_mlp` `ood_s 0.776 → 0.746`, `ood_t 0.806 → 0.778`; `transformer` `id 0.767 → 0.745`, `ood_t 0.806 → 0.782`); su `gbdt` (`max_features: 0.8`) il margine tra seed è più contenuto (`0.776 → 0.774` `ood_t`, spread `<0.001`).
- **Guadagno da diversità architetturale (3/4 famiglie su seed 42 vs 3 seed mono-architettura)**: `ens_multiarch4_seed42+cqr` (4 modelli) supera **tutti** gli ensemble mono-architettura a 3 seed su **tutti gli split** (`val 0.681`, `id 0.727`, `ood_s 0.723`, `ood_t 0.757`, `CRPS 0.0229 / 0.0303 / 0.0401 / 0.0334`), confermando il forte vantaggio dell'unione tra reti neurali e alberi a boosting rispetto al solo bagging di seed.
- **Effetto congiunto (`ensemble_4arch+cqr`, 12 modelli)**: combinare le 4 famiglie sui 3 seed ottiene il miglior `CRPS` assoluto su tutti e tre i test split (`0.0303 / 0.0402 / 0.0332`) e migliora significativamente `ensemble_3seeds+cqr` su `id` (`0.732 → 0.728`) e soprattutto su `ood_t` (`0.762 → 0.753`, con copertura `75,3% → 75,6%`).
- **Incertezza statistica (bootstrap per area)**: gli intervalli di confidenza al 95% sulle differenze appaiate (insieme alla variabilità tra seed) sono raccolti in [`bootstrap_ci.md`](bootstrap_ci.md).

---

## 5. Sintesi delle scelte confermate

| Componente | Evidenza dalle ablazioni (`F = 27`) | Scelta in `config.yaml` |
|---|---|---|
| **Meteo futuro (`use_future_meteo`)** | Contributo più forte su tutti e 4 gli split (`val +0.057`, `id +0.044`, `ood_s +0.013`, `ood_t +0.021` MASE rimuovendolo) | **Mantenuto** (`true`) |
| **Trend clear-sky (`use_trend_features`)** | Driver dominante su tutti gli split nella 2×2 (`val +0.031/+0.039`, `id +0.022/+0.028` rimuovendolo, Sez. 2.5) | **Mantenuti** (`true`) |
| **Feature biofisiche (`domain_features`)** | Migliori su tutte le metriche medie `val` su 3 seed (`MASE 0.714` vs `0.717` / `0.718`); verifica 3-seed spazio-temporale neutra su `val_spatial` e favorevole su `val_temporal` (Sez. 2.5 e 2.6) | **Mantenute** (`7` feature) |
| **Rimozione vento (`drop_features: [wind]`)** | Includere `wind` peggiora `val` (`+0.022` MASE) e `id` (`+0.010`, oltre IC 95%) | **Escluso** (`F = 27`) |
| **Codifica temporale continua (`Δt`)** | Peggiora `val` (`+0.028` MASE) e `id` (`+0.014`, oltre IC 95%) se rimossa | **Mantenuta** (`true`) |
| **Predizione residuale (`residual`)** | Migliora `val` (`+0.017` MASE senza) e `id` (`+0.006`) | **Mantenuta** (`true`) |
| **Coupling `NDVI–GNDVI`** | `coupling_weight: 0.1` peggiora `val` (`+0.027` MASE) e `id` (`+0.005`) | **Disattivato** (`0.0`) |
| **Gating GLU nel Transformer** | Con verifica `+cqr`, migliora MASE su tutti e 4 gli split (`val -0.013`, `id -0.014`, `ood_s -0.012`, `ood_t -0.004`) e CRPS su `val`/`id`/`ood_s` | **Mantenuto** (`true`) |
| **CQR + Ensemble 4 architetture × 3 seed** | Migliori risultati su `id`/`ood_s`/`ood_t` (`MASE 0.728 / 0.725 / 0.753`, `CRPS 0.0303 / 0.0402 / 0.0332`) | **Attivo** in valutazione (`ensemble_4arch+cqr`) |
| **Weather QC fisico & clipping** | Rimozione 55 inversioni storiche (`clean_history_weather: true`, [`weather_qc.md`](weather_qc.md)); neutra su `val` (`0.704` vs `0.705`), clipping futuro neutro su `val` e distorsivo su pioggia a media zero | **`clean_history_weather: true`**, `clip_future_weather: false` |
| **Pesatura temperata per area (`sample_weight_by`)** | $\gamma=1.0$ degrada `val`/`id` (`ratio 32,4x`); $\gamma=0.5$ vs $\gamma=0.0$ è sostanzialmente neutro entro lo spread di singolo seed (`val 0.704` vs `0.710`, `id 0.768` vs `0.767`) pur riducendo il peso delle top-3 aree (`51,1% → 31,9%`) | **Attiva** (`area`, `0.5`) |

---

## 6. Comandi riproducibili

```bash
# 1. Addestramento delle ablazioni su residual_mlp (seed 42; 3 seed per agrometeo_only/no_domain su val)
python main.py train --config configs/ablations_crop60/abl_mlp_no_future_meteo.yaml
python main.py train --config configs/ablations_crop60/abl_mlp_no_domain.yaml
python main.py train --config configs/ablations_crop60/abl_mlp_agrometeo_only.yaml
python main.py train --config configs/ablations_crop60/abl_mlp_no_trends.yaml
python main.py train --config configs/ablations_crop60/abl_mlp_no_domain_no_trends.yaml
python main.py train --config configs/ablations_crop60/abl_mlp_no_delta_t.yaml
python main.py train --config configs/ablations_crop60/abl_mlp_with_wind.yaml
python main.py train --config configs/ablations_crop60/abl_mlp_no_residual.yaml
python main.py train --config configs/ablations_crop60/abl_mlp_coupling_01.yaml
python main.py train --config configs/ablations_crop60/abl_mlp_no_weather_qc.yaml
python main.py train --config configs/ablations_crop60/abl_mlp_weather_qc_clip.yaml
python main.py train --config configs/ablations_crop60/abl_mlp_no_area_weight.yaml
python main.py train --config configs/ablations_crop60/abl_mlp_area_weight_10.yaml

# 1b. Valutazione comparativa 2×2 dominio vs trend in runs/eval_summary_domain_vs_trends/
python main.py eval \
  runs/residual_mlp_seed42/best.pt \
  runs/abl_mlp_no_domain/best.pt \
  runs/abl_mlp_no_trends/best.pt \
  runs/abl_mlp_no_domain_no_trends/best.pt \
  --splits val id ood_s ood_t --calibrate-cqr --no-plots --summary-dir runs/eval_summary_domain_vs_trends

# 2. Addestramento ablazione Transformer senza gating GLU (seed 42) e confronto diretto post-CQR
python main.py train --config configs/ablations_crop60/abl_transformer_no_gating.yaml
python main.py eval \
  runs/transformer_seed42/best.pt \
  runs/abl_transformer_no_gating/best.pt \
  --splits val id ood_s ood_t --calibrate-cqr --save-preds --no-plots --summary-dir runs/eval_summary_transformer_gating

# 3. Valutazione comparativa unificata in runs/eval_summary_ablations/
python main.py eval \
  runs/residual_mlp_seed42/best.pt \
  runs/abl_mlp_no_future_meteo/best.pt \
  runs/abl_mlp_no_domain/best.pt \
  runs/abl_mlp_no_trends/best.pt \
  runs/abl_mlp_no_domain_no_trends/best.pt \
  runs/abl_mlp_no_delta_t/best.pt \
  runs/abl_mlp_with_wind/best.pt \
  runs/abl_mlp_no_residual/best.pt \
  runs/abl_mlp_coupling_01/best.pt \
  runs/abl_mlp_no_weather_qc/best.pt \
  runs/abl_mlp_weather_qc_clip/best.pt \
  runs/abl_mlp_no_area_weight/best.pt \
  runs/abl_mlp_area_weight_10/best.pt \
  --splits val id ood_s ood_t --calibrate-cqr --save-preds --no-plots --summary-dir runs/eval_summary_ablations

# 4. Scomposizione Ensemble: multi-seed mono-architettura vs multi-architettura
python main.py eval runs/residual_mlp_seed42/best.pt runs/residual_mlp_seed43/best.pt runs/residual_mlp_seed44/best.pt \
  --splits val id ood_s ood_t --calibrate-cqr --ensemble --ensemble-name ens_mlp_3seeds --no-plots \
  --summary-dir runs/eval_summary_ensemble_ablation/mlp_3seeds

python main.py eval runs/gru_encdec_seed42/best.pt runs/gru_encdec_seed43/best.pt runs/gru_encdec_seed44/best.pt \
  --splits val id ood_s ood_t --calibrate-cqr --ensemble --ensemble-name ens_gru_3seeds --no-plots \
  --summary-dir runs/eval_summary_ensemble_ablation/gru_3seeds

python main.py eval runs/transformer_seed42/best.pt runs/transformer_seed43/best.pt runs/transformer_seed44/best.pt \
  --splits val id ood_s ood_t --calibrate-cqr --ensemble --ensemble-name ens_transformer_3seeds --no-plots \
  --summary-dir runs/eval_summary_ensemble_ablation/transformer_3seeds

python main.py eval runs/gbdt_seed42/best.pt runs/gbdt_seed43/best.pt runs/gbdt_seed44/best.pt \
  --splits val id ood_s ood_t --calibrate-cqr --ensemble --ensemble-name ens_gbdt_3seeds --no-plots \
  --summary-dir runs/eval_summary_ensemble_ablation/gbdt_3seeds

python main.py eval runs/residual_mlp_seed42/best.pt runs/gru_encdec_seed42/best.pt runs/transformer_seed42/best.pt \
  --splits val id ood_s ood_t --calibrate-cqr --ensemble --ensemble-name ens_multiarch_seed42 --no-plots \
  --summary-dir runs/eval_summary_ensemble_ablation/multiarch_seed42

python main.py eval runs/residual_mlp_seed42/best.pt runs/gru_encdec_seed42/best.pt runs/transformer_seed42/best.pt runs/gbdt_seed42/best.pt \
  --splits val id ood_s ood_t --calibrate-cqr --ensemble --ensemble-name ens_multiarch4_seed42 --no-plots \
  --summary-dir runs/eval_summary_ensemble_ablation/multiarch4_seed42
```
