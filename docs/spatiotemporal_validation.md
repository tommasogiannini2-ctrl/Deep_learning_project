# Validazione Interna Spazio-Temporale e Audit Anti-Leakage

Analisi e verifica secondaria di robustezza spazio-temporale eseguite **esclusivamente dentro lo split `train` ufficiale** (`DATA/train_multi_output_clear_sky`, 31 aree `crop >= 60%`, **zero *test-set peeking*** su `id`, `ood_s` e `ood_t`) tramite [`src/spatiotemporal_validation.py`](../src/spatiotemporal_validation.py).

---

## 1. Perché affiancare una vista spazio-temporale senza sostituire lo split 80/20 principale

Il protocollo principale del progetto divide le 31 aree `crop >= 60%` (`55.298` finestre) in `train` (`20` aree, `44.381` finestre) e `val` (`11` aree, `10.917` finestre) tramite partizione geografica bilanciata per clima (`val_split_by: area`, `val_split_seed: 42`). Questo garantisce l'assenza di overlap spaziale e di `source_csv` tra addestramento e validazione, ma non isola uno shift **temporale** interno prima di `ood_t`.

Per verificare la tenuta sia nello spazio sia nel tempo **senza toccare i test set**, abbiamo costruito una partizione interna a **4 viste attive** con `cutoff = 2019-01-01`, **embargo di 30 giorni** (`2019-01-01`–`2019-01-30`) e fine finestra di validazione `2020-01-01`:

| Partizione | Aree attive | Finestre | Intervallo date | Ruolo |
|---|---:|---:|---|---|
| `fitting` | 19 *(su 20 train)* | **24.567** | `2017-06-14` … `2018-12-31` | Solo addestramento (`-44,6%` rispetto a `44.381`) |
| `val_spatial` | 11 *(val)* | **5.750** | `2017-07-02` … `2018-12-31` | Shift **spaziale** puro (e calibrazione CQR / early stopping) |
| `val_temporal` | 19 *(train con fitting)* | **14.828** | `2019-01-31` … `2019-12-31` | Shift **temporale** puro sugli stessi tile del fitting |
| `val_combined` | 8 *(val con 2019)* | **4.557** | `2019-02-04` … `2019-12-31` | Shift **combinato** spazio + tempo |
| `reserve` | 8 | 618 | `2020-01-01` … `2020-05-30` | Finestre interamente nel 2020 |
| `excluded` | 12 | 4.978 | `2018-10-24` … `2020-02-19` | Escluse: `cutoff_or_embargo` (`4.108`), `crosses_validation_end` (`281`), `no_eligible_fitting_history` (`589` di `34TFP`) |

**Perché manteniamo lo split 80/20 (`44.381` / `10.917`) per l'ensemble finale a 12 modelli (4 famiglie × 3 seed):**
- La partizione a 4 viste taglia il training del **44,6%** (`44.381 → 24.567` finestre), scartando l'intero 2019 (`14.828` finestre di `val_temporal`) e il `9%` di finestre a cavallo del cutoff (`4.978`).
- Inoltre la tile `34TFP` — unica area di classe climatica **`Dfa`** nelle 31 aree ufficiali — contiene esclusivamente finestre del 2019 (`589` righe): viene esclusa da `val_temporal` per rispettare la regola di holdout temporale puro (`no_eligible_fitting_history`), privando il training del 100% della rappresentazione `Dfa`.
- La partizione a 4 viste è quindi usata come **benchmark secondario indipendente di verifica spazio-temporale**, non come sostituto dello split principale.

---

## 2. Audit anti-leakage (`docs/figures/spatiotemporal/leakage_audit.json`)

L'audit indipendente ([`leakage_audit.json`](figures/spatiotemporal/leakage_audit.json)) verifica con esito **`PASS`** sia lo split principale `80/20` sia la partizione a 4 viste:

1. **Split principale `spatial_80_20`**:
   - `20` aree di train (`44.381` finestre) vs `11` aree di val (`10.917` finestre);
   - **`0` tile condivise** e **`0` identificativi `csv` condivisi**.
2. **Partizione `spatiotemporal_4view`** (`manifest_sha256`: `f71ad68c99e3c8ad09ffa9f2dc5f591f62aa60a4f807cd0dc48a3862de62aab8`):
   - `55.298` finestre totali assegnate esattamente una volta, `31` hash SHA-256 sui timestamp verificati, `11.587` `csv` distinti, **`0` `csv` condivisi tra tile diverse**;
   - **Embargo effettivo verificato**: ultima data dei periodi *early* `2018-12-31`, prima data dei periodi *late* `2019-01-31` → **`30` giorni di calendario liberi** tra i due periodi (durata massima osservata di una finestra: `96` giorni, controllata sull'intero supporto `[t_start, t_end]`);
   - **Tutte e 6 le coppie di partizioni attive**:
     - Le 4 coppie geograficamente disgiunte (`fitting__val_spatial`, `fitting__val_combined`, `val_spatial__val_temporal`, `val_temporal__val_combined`) hanno `0` tile condivise, `0` `csv` condivisi e `0` intervalli sovrapposti;
     - Le 2 coppie sugli stessi tile (`fitting__val_temporal`: `19` tile / `261` `csv` condivisi; `val_spatial__val_combined`: `8` tile / `37` `csv` condivisi) hanno **`0` intervalli `[t_start, t_end]` sovrapposti**.

**Limiti espliciti dell'audit:**
- L'audit certifica la separazione rispetto a tile, identificativi `csv` dei metadati JSON e supporti temporali completi `[t_start, t_end]`; non verifica l'eventuale correlazione spaziale tra tile geograficamente adiacenti né duplicati di contenuto sotto identificativi `csv` diversi.
- Lo split temporale consente intenzionalmente la stessa area e gli stessi `csv` in anni distinti (`2017–2018` vs `2019`), separati dall'embargo di 30 giorni.
- Per le 21 feature grezze e i 3 target il training su `fitting` riutilizza lo `scaler.json` ufficiale fornito dai docenti (come previsto dalla traccia), mentre le statistiche di standardizzazione delle `7` feature di dominio derivate sono stimate dinamicamente **sul solo sottoinsieme `fitting`** (`24.567` finestre, 2017–2018).

---

## 3. Verifica sperimentale reale (`fitting` → `val_spatial` / `val_temporal` / `val_combined`)

Tutti i modelli (`seed: 42`, configurazione unificata `F = 27`, `drop_features: [wind]`, `7` feature di dominio, `clean_history_weather: true`, `sample_weight_by: area / 0.5`) sono stati addestrati esclusivamente su `fitting` (`24.567` finestre) con early stopping su `val_spatial` (`5.750` finestre), senza mai toccare `val_temporal` né `val_combined` in training o calibrazione. Le varianti `+cqr` stimano gli offset conformi **solo su `val_spatial`**.

Valori completi da [`spatiotemporal_metrics.csv`](figures/spatiotemporal/spatiotemporal_metrics.csv) (metriche ufficiali [`src/metrics.py`](../src/metrics.py) sulla scala originale):

| Modello | Split | RMSE | MAE | WMAPE | MASE | Pinball | CRPS | Copertura 80% |
|---|---|---|---|---|---|---|---|---|
| `persistence_seed42` | `val_spatial` | 0.1052 | 0.0646 | 0.1500 | 1.000 | 0.0323 | 0.0517 | 0.000 |
| `persistence_seed42` | `val_temporal` | 0.0869 | 0.0527 | 0.1315 | 1.000 | 0.0264 | 0.0422 | 0.000 |
| `persistence_seed42` | `val_combined` | 0.0789 | 0.0454 | 0.1200 | 1.000 | 0.0227 | 0.0363 | 0.000 |
| `probabilistic_persistence_seed42` | `val_spatial` | 0.1049 | 0.0642 | 0.1490 | 0.993 | 0.0231 | 0.0406 | 0.789 |
| `probabilistic_persistence_seed42` | `val_temporal` | 0.0865 | 0.0522 | 0.1302 | 0.991 | 0.0195 | 0.0339 | 0.829 |
| `probabilistic_persistence_seed42` | `val_combined` | 0.0788 | 0.0452 | 0.1196 | 0.996 | 0.0172 | 0.0297 | 0.868 |
| `residual_mlp_seed42` | `val_spatial` | 0.0743 | 0.0463 | 0.1079 | 0.714 | 0.0154 | 0.0277 | 0.753 |
| `residual_mlp_seed42` | `val_temporal` | 0.0702 | 0.0449 | 0.1122 | 0.849 | 0.0152 | 0.0272 | 0.723 |
| `residual_mlp_seed42` | `val_combined` | 0.0580 | 0.0360 | 0.0952 | 0.791 | 0.0120 | 0.0216 | 0.725 |
| `residual_mlp_seed42+cqr` | `val_spatial` | 0.0743 | 0.0463 | 0.1079 | 0.714 | 0.0153 | 0.0276 | 0.800 |
| `residual_mlp_seed42+cqr` | `val_temporal` | 0.0702 | 0.0449 | 0.1122 | 0.849 | 0.0150 | 0.0270 | 0.777 |
| `residual_mlp_seed42+cqr` | `val_combined` | 0.0580 | 0.0360 | 0.0952 | 0.791 | 0.0119 | 0.0214 | 0.792 |
| `gru_encdec_seed42` | `val_spatial` | 0.0761 | 0.0468 | 0.1094 | 0.723 | 0.0155 | 0.0280 | 0.768 |
| `gru_encdec_seed42` | `val_temporal` | 0.0702 | 0.0445 | 0.1115 | 0.841 | 0.0149 | 0.0268 | 0.745 |
| `gru_encdec_seed42` | `val_combined` | 0.0590 | 0.0351 | 0.0931 | 0.772 | 0.0117 | 0.0211 | 0.773 |
| `gru_encdec_seed42+cqr` | `val_spatial` | 0.0761 | 0.0468 | 0.1094 | 0.723 | 0.0155 | 0.0279 | 0.802 |
| `gru_encdec_seed42+cqr` | `val_temporal` | 0.0702 | 0.0445 | 0.1115 | 0.841 | 0.0148 | 0.0267 | 0.781 |
| `gru_encdec_seed42+cqr` | `val_combined` | 0.0590 | 0.0351 | 0.0931 | 0.772 | 0.0117 | 0.0210 | 0.813 |
| `transformer_seed42` | `val_spatial` | 0.0734 | 0.0458 | 0.1069 | 0.707 | 0.0152 | 0.0274 | 0.747 |
| `transformer_seed42` | `val_temporal` | 0.0718 | 0.0464 | 0.1161 | 0.878 | 0.0154 | 0.0278 | 0.720 |
| `transformer_seed42` | `val_combined` | 0.0593 | 0.0368 | 0.0972 | 0.809 | 0.0122 | 0.0220 | 0.736 |
| `transformer_seed42+cqr` | `val_spatial` | 0.0734 | 0.0458 | 0.1069 | 0.707 | 0.0151 | 0.0273 | 0.800 |
| `transformer_seed42+cqr` | `val_temporal` | 0.0718 | 0.0464 | 0.1161 | 0.878 | 0.0153 | 0.0276 | 0.776 |
| `transformer_seed42+cqr` | `val_combined` | 0.0593 | 0.0368 | 0.0972 | 0.809 | 0.0121 | 0.0218 | 0.802 |
| `gbdt_seed42` | `val_spatial` | 0.0776 | 0.0468 | 0.1092 | 0.723 | 0.0159 | 0.0284 | 0.692 |
| `gbdt_seed42` | `val_temporal` | **0.0694** | **0.0434** | **0.1088** | **0.820** | **0.0146** | **0.0262** | 0.717 |
| `gbdt_seed42` | `val_combined` | 0.0594 | **0.0350** | **0.0930** | **0.770** | 0.0118 | 0.0212 | 0.708 |
| `gbdt_seed42+cqr` | `val_spatial` | 0.0776 | 0.0468 | 0.1092 | 0.723 | 0.0156 | 0.0281 | 0.800 |
| `gbdt_seed42+cqr` | `val_temporal` | **0.0694** | **0.0434** | **0.1088** | **0.820** | **0.0145** | **0.0260** | 0.824 |
| `gbdt_seed42+cqr` | `val_combined` | 0.0594 | **0.0350** | **0.0930** | **0.770** | 0.0117 | 0.0211 | 0.840 |
| **`ens_multiarch_st`** *(4 arch.)* | `val_spatial` | **0.0731** | **0.0447** | **0.1044** | **0.690** | 0.0147 | 0.0266 | 0.771 |
| **`ens_multiarch_st`** *(4 arch.)* | `val_temporal` | **0.0683** | **0.0431** | **0.1080** | **0.816** | 0.0144 | 0.0259 | 0.756 |
| **`ens_multiarch_st`** *(4 arch.)* | `val_combined` | **0.0569** | **0.0343** | **0.0909** | **0.754** | 0.0113 | 0.0204 | 0.768 |
| **`ens_multiarch_st+cqr`** *(4 arch.)* | **`val_spatial`** | **0.0731** | **0.0447** | **0.1044** | **0.690** | **0.0147** | **0.0265** | **0.801** |
| **`ens_multiarch_st+cqr`** *(4 arch.)* | **`val_temporal`** | **0.0683** | **0.0431** | **0.1080** | **0.816** | **0.0143** | **0.0258** | **0.786** |
| **`ens_multiarch_st+cqr`** *(4 arch.)* | **`val_combined`** | **0.0569** | **0.0343** | **0.0909** | **0.754** | **0.0113** | **0.0204** | **0.804** |

**Osservazioni chiave:**
- **Generalizzazione confermata su tutte e tre le viste interne**: `ens_multiarch_st+cqr` (4 architetture: MLP + GRU + Transformer + GBDT) riduce la MASE del **31,0%** su `val_spatial` (`0.690`), del **18,4%** su `val_temporal` (`0.816`) e del **24,6%** su `val_combined` (`0.754`), migliorando il CRPS rispetto a `probabilistic_persistence` del **31,3–34,7%** (`0.0265`, `0.0258`, `0.0204`) con copertura 80% ben calibrata (`80,1%` / `78,6%` / `80,4%`) e `crossing_rate = 0.000`.
- **Complementarità tra 4 paradigmi sotto regime ridotto**: con sole `24.567` finestre di `fitting`, `transformer_seed42` è il migliore singolo su `val_spatial` (`MASE 0.707`), `gru_encdec_seed42` è forte su `val_temporal`/`val_combined` (`0.841` / `0.772`), mentre **`gbdt_seed42` domina lo shift temporale puro e combinato** (`0.820` su `val_temporal`, `0.770` su `val_combined`, pur restando dietro su `val_spatial` `0.723`). Combinare le 4 famiglie (`ens_multiarch_st+cqr`) supera ogni singolo modello e l'ensemble a 3 architetture (`0.692 / 0.829 / 0.764`) su **tutte e tre le viste**.

---

## 4. Comandi riproducibili

```bash
# 1. Solo partizione 4 viste + audit anti-leakage (80/20 e spazio-temporale)
python3 -m src.spatiotemporal_validation --audit-only

# 2. Addestramento su fitting (early stopping su val_spatial) e valutazione completa
python3 -m src.spatiotemporal_validation

# 3. Solo valutazione dai checkpoint già salvati in runs/spatiotemporal/
python3 -m src.spatiotemporal_validation --eval-only
```
