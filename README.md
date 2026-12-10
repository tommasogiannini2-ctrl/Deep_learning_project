# Deep_learning_project

Progetto del corso di **Deep Learning** – Laurea Magistrale in Ingegneria dei Sistemi Intelligenti, Università Campus Bio-Medico di Roma.

**Autori:** Flavia Romito, Tommaso Giannini, Erika Oliveri

---

## Indice

1. [La traccia del progetto](#1-la-traccia-del-progetto)
   - [1.1 Obiettivo](#11-obiettivo)
   - [1.2 Indici di vegetazione da prevedere](#12-indici-di-vegetazione-da-prevedere)
   - [1.3 Dataset](#13-dataset)
   - [1.4 Nuvole e campionamento irregolare](#14-nuvole-e-campionamento-irregolare)
   - [1.5 Split dei dati e generalizzazione](#15-split-dei-dati-e-generalizzazione)
   - [1.6 Parametri fissati e scelte libere](#16-parametri-fissati-e-scelte-libere)
   - [1.7 Output probabilistico e funzione di perdita](#17-output-probabilistico-e-funzione-di-perdita)
   - [1.8 Metriche di valutazione](#18-metriche-di-valutazione)
   - [1.9 Consegna](#19-consegna)
2. [Configurazione e iperparametri](#2-configurazione-e-iperparametri)
3. [Setup](#3-setup)
4. [Struttura del repository e stato dei lavori](#4-struttura-del-repository-e-stato-dei-lavori)
5. [Pipeline dati e contratto del batch](#5-pipeline-dati-e-contratto-del-batch)
6. [Risultati dell'EDA](#6-risultati-delleda)
7. [Addestramento e valutazione](#7-addestramento-e-valutazione)
8. [Risultati](#8-risultati)
9. [Punti aperti](#9-punti-aperti)

---

## 1. La traccia del progetto

### 1.1 Obiettivo

Il progetto riguarda la **previsione dello stato di salute della vegetazione** in Europa a partire da serie temporali satellitari e da dati meteorologici.

Bisogna prevedere **tre indici di vegetazione** (NDVI, GNDVI, EVI) **circa 14 giorni in avanti**, cioè per le **prossime 3 acquisizioni a cielo sereno** del satellite. Come input si usano le osservazioni passate a cielo sereno e le covariate meteo giornaliere (passate e future).

```
  storia (3 acquisizioni clear-sky passate) + meteo giornaliero
                          │
                          ▼
                    [ nostro modello ]
                          │
                          ▼
  3 indici × 3 passi futuri × 3 quantili (0.1, 0.5, 0.9)
```

### 1.2 Indici di vegetazione da prevedere

Gli indici si calcolano dalle bande spettrali di Sentinel-2 (Blue, Green, Red, Near-Infrared):

| Indice | Formula | Significato |
|---|---|---|
| **NDVI** – Normalized Difference Vegetation Index | $\dfrac{NIR - Red}{NIR + Red}$ | Indicatore standard del verde della chioma (*canopy greenness*) |
| **GNDVI** – Green NDVI | $\dfrac{NIR - Green}{NIR + Green}$ | Più sensibile al contenuto di clorofilla |
| **EVI** – Enhanced Vegetation Index | $2.5 \cdot \dfrac{NIR - Red}{NIR + 6\,Red - 7.5\,Blue + 1}$ | Satura meno sulla vegetazione densa e riduce le interferenze atmosferiche |

I valori stanno nell'intervallo $[-1, 1]$: valori vicini a $-1$ indicano suolo nudo, acqua, rocce o vegetazione morta, mentre valori che crescono verso $1$ indicano vegetazione viva, sana e in crescita.

### 1.3 Dataset

I dati provengono da **GreenEarthNet**:

- **Minicubi Sentinel-2**: 128 × 128 pixel a 20 m di risoluzione (circa 2.56 km di lato), con bande Blue, Green, Red e NIR, anni **2017–2022**.
- **Target clear-sky**: gli indici sono mediati sui pixel di coltura validi. Esistono solo per le date senza nuvole, quindi la serie è campionata in modo irregolare.
- **Meteo giornaliero (E-OBS)**: vento, umidità, radiazione solare, pioggia, pressione al livello del mare, temperatura (minima, media, massima).
- **Area geografica**: tutta Europa, dai climi mediterranei a quelli continentali e boreali (classi di Köppen-Geiger diverse). Prevalgono frumento, mais e altri cereali.

Le **21 feature** di input comprendono: meteo (8), copertura nuvolosa (3), calendario/termini di Fourier del giorno dell'anno (7) e i valori clear-sky di NDVI, GNDVI ed EVI (3).

### 1.4 Nuvole e campionamento irregolare

Quando passa sopra un'area nuvolosa il satellite non vede il suolo, e gli indici calcolati vengono sbagliati (vicini a $-1$). Se la copertura è parziale, la media sui pixel risulta falsata verso il basso. Per questo:

- **Vanno usati solo i target clear-sky**, sia in addestramento sia in valutazione. Nel dataset ci sono anche target calcolati su tutte le date (es. `NDVI all`), ma **non vanno usati**.
- Sentinel-2 passa nominalmente ogni 5 giorni, ma nella pratica ogni 3–7 giorni. Togliendo le date nuvolose, la serie dei target diventa **sparsa e irregolare**. Il meteo invece è **giornaliero e regolare**.

**Vincoli sul preprocessing:**

1. **Niente interpolazione**: i buchi restano `NaN`. Il modello li deve gestire con un **masking** o con un'architettura che accetta valori mancanti.
2. **Finestre già tagliate**: 3 acquisizioni passate (*lookback* = 3) → 3 acquisizioni future (*horizon* = 3, circa 14 giorni), con **stride 4**.
3. **Meteo futuro rumoroso**: alle covariate meteo future è già stato aggiunto rumore, per simulare una vera previsione meteo.
4. **Normalizzazione calcolata solo sul train**: viene fornito uno `scaler.json` (media, varianza, trasformazione `arcsinh`) stimato sul train ma **non ancora applicato**. Possiamo usarlo oppure definirne uno nostro, ma va sempre stimato solo sul train e poi applicato senza modifiche agli altri split.

### 1.5 Split dei dati e generalizzazione

Si addestra **una sola volta** e poi si misura quanto il modello generalizza nello **spazio** e nel **tempo**.

| Split | Ruolo | Dove | Quando | Campioni (traccia) | Campioni (nostra EDA su `DATA/`) |
|---|---|---|---|---|---|
| `train` | Addestramento | Regioni di training (`crop >= 60%`) | 2017–2020 (fino al 30/05/2020) | 55.338 | **55.298** (31 aree selezionate su 84; 80% train = 44.381 / 20% val = 10.917) |
| `id` | Test in-distribution (`val_chopped_multi_output_clear_sky`) | Vicino alle località di training | 2020 | 3.336 | 3.336 (80 aree) |
| `ood-s` | Test con spostamento spaziale | **Regioni mai viste** (celle latitudine) | 2017–2019 | 25.619 | 25.576 (50 aree) |
| `ood-t` | Test con spostamento temporale | Stesse località di `id` | **2021–2022** | 6.512 | 6.511 (80 aree) |
| *hidden* | Valutazione finale | Tenuto dai docenti, mai rilasciato | – | – | – |

> ℹ️ **Chiarimenti ufficiali sugli split**:
> - La cartella `DATA/train_multi_output_clear_sky/` contiene tutte le 84 aree disponibili (`104.699` finestre fino al `30/05/2020`), ma per rendere i risultati comparabili con il modello di riferimento dei docenti il **solo split di training** viene filtrato alle **31 aree con terreno coltivabile $\ge 60\%$** elencate in [`configs/train_crop60_tiles.txt`](configs/train_crop60_tiles.txt) (**55.298 finestre**, in linea con il numero della traccia), divise **80/20** in addestramento (`44.381` finestre, 20 aree) e validazione interna (`10.917` finestre, 11 aree). Gli split di test (`id`, `ood_s`, `ood_t` e il test finale nascosto) **non vanno filtrati**.
> - La presenza di dati del **2020** nel `train` (fino al `30/05/2020`) è valida e non va rimossa; la cache `val_chopped_multi_output_clear_sky` corrisponde allo split **`id`** (non alla validazione interna).
> - Il futuro **test set nascosto** avrà lo stesso formato `.npz`/`.json` per area (incluse `target` e `target_mask`), con nomi area a celle di latitudine come in `ood_s`.
> - Poiché il `train` si estende fino al `30/05/2020`, alcune finestre di `id` condividono il periodo primaverile 2020 su minicubi `.csv` disgiunti, mentre **`ood_t`** (`2021–2022`) è il test temporale rigorosamente disgiunto e **`ood_s`** il test spaziale su regioni inedite.

Regole:
- Si addestra **solo sullo split `train`**.
- `id`, `ood-s` e `ood-t` servono **solo per la valutazione**.
- Gli iperparametri si scelgono su un **sottoinsieme di validazione ricavato dal `train`**.

> Conta soprattutto **quanto il modello generalizza a regioni e anni mai visti**.

### 1.6 Parametri fissati e scelte libere

| Fisso per tutti i gruppi | A nostra scelta |
|---|---|
| Finestre: 3 passi passati → 3 passi futuri clear-sky, stride 4 | **Normalizzazione**: lo scaler fornito oppure uno nostro |
| Target: NDVI, GNDVI ed EVI, tutti e tre | **Valori mancanti**: masking, o modelli che accettano `NaN` |
| 21 feature (meteo, nuvole, Fourier del giorno dell'anno, indici clear-sky) | **Feature**: selezione, embedding, feature derivate |
| Buchi lasciati come `NaN` con maschere, senza interpolazione | **Architettura**: statistica, ricorrente (RNN/LSTM), convoluzionale, Transformer, foundation model, … |
| Meteo futuro già perturbato con rumore | **Loss e training**: qualsiasi obiettivo che produca i tre quantili |
| `scaler.json` stimato sul train, non applicato | |
| Addestramento solo sullo split `train` | |
| Output: quantili 0.1, 0.5, 0.9 per ogni indice e ogni passo | |
| Valutazione su `id`, `ood-s`, `ood-t` e split nascosto | |

### 1.7 Output probabilistico e funzione di perdita

Il modello deve fare una **previsione probabilistica**: non basta una stima puntuale, servono i **quantili 0.1, 0.5 (mediana) e 0.9** per ognuno dei 3 indici e dei 3 passi futuri, quindi **3 × 3 × 3 = 27 valori** per campione.

Una scelta naturale per la loss è la **pinball loss** (o *quantile loss*), che per un quantile $\tau \in \{0.1, 0.5, 0.9\}$ vale:

$$
L_\tau(y, \hat{q}_\tau) = \max\big(\tau\,(y - \hat{q}_\tau),\; (\tau - 1)\,(y - \hat{q}_\tau)\big)
$$

In alternativa si può usare il **CRPS** (*Continuous Ranked Probability Score*).

### 1.8 Metriche di valutazione

Il modello viene confrontato con il **modello di riferimento dei docenti**, usando gli stessi split, lo stesso orizzonte e metriche calcolate sulla **scala originale degli indici** (cioè dopo aver annullato la normalizzazione).

- **Accuratezza puntuale** sulla mediana ($q = 0.5$), per ogni indice e ogni split:
  - RMSE – *Root Mean Squared Error*
  - MAE – *Mean Absolute Error*
  - WMAPE – *Weighted Mean Absolute Percentage Error*
  - MASE – *Mean Absolute Scaled Error*
- **Incertezza** sui quantili 0.1, 0.5, 0.9:
  - CRPS
  - Pinball loss media
  - **Copertura** empirica dell'intervallo all'80% $[\hat{q}_{0.1}, \hat{q}_{0.9}]$

### 1.9 Consegna

- Il progetto vale il **25% del voto finale**.
- **Presentazione**: 12 minuti esatti, seguiti da domande. I gruppi sono gli stessi della presentazione del paper.
- **Repository del codice**:
  - codice pulito, commentato ed eseguibile dall'inizio alla fine;
  - `README.md` con setup, istruzioni per addestramento e valutazione, e risultati;
  - `requirements.txt` con versioni fissate.
- **Slide**: il file `.pptx` usato nella presentazione.
- **Scadenza**: da comunicare.
- Nella valutazione contano le metriche sugli split OOD, ma anche il **rigore metodologico**, la **pulizia del codice** e la **motivazione teorica delle scelte architetturali**.

---

## 2. Configurazione e iperparametri

Tutti gli iperparametri e i percorsi del progetto sono centralizzati nel file [`config.yaml`](config.yaml) nella cartella principale. Per cambiare un parametro o fare un nuovo esperimento basta modificare quel file, senza toccare il codice Python.

### Sezioni principali di `config.yaml`

- **`seed`**: seme per la riproducibilità degli esperimenti.
- **`data`**: percorso della cartella `DATA/`, nomi degli split (`train`, `id`, `ood_s`, `ood_t`), file dello scaler del train (`scaler_file`), filtro delle 31 aree di train `crop >= 60%` (`train_areas_file: configs/train_crop60_tiles.txt`, applicato al solo train/val), frazione e criterio di validazione (`val_fraction: 0.20`, `val_split_by: area`, `val_balance_climate: true`, `val_split_seed: 42` per mantenere fissa la partizione geografica anche nei run multi-seed), `num_workers`.
- **`preprocessing`**: normalizzazione di feature e target, riempimento dei NaN, convenzione delle maschere, padding dinamico, `use_future_meteo`, `drop_features` (default attuale `["wind"]` promosso dopo validazione multi-seed su `val`, `F = 27`), `add_delta_t`, `mask_wind_zeros` (default `false` perché `wind` è già rimossa), controllo fisico meteo (`clean_history_weather: true` con `weather_temp_tolerance: 1.0` e `weather_temp_policy: mask_triplet` per rimuovere le inversioni termiche E-OBS storiche; `clip_future_weather: false` dopo verifica ablativa in [`docs/weather_qc.md`](docs/weather_qc.md)) e `domain_features` (7 feature biofisiche della clorofilla e agrometeo derivate). Il significato di ogni parametro è in [`docs/batch_contract.md`](docs/batch_contract.md), sezione 5, e lo studio fisico è in [`docs/domain_eda.md`](docs/domain_eda.md).
- **`task`**: vincoli fissati dalla traccia (`targets`, `n_past`, `n_future`, `quantiles`) — **da non modificare**.
- **`model`**: modello da usare (`name`: `persistence`, `probabilistic_persistence`, `residual_mlp`, `gru_encdec`, `transformer` oppure `gbdt`) e parametri di ciascun modello nel blocco `params.<nome>` (tra cui `condition_on_last_obs` per controllare la skip-connection di `last_obs` sulla testa indipendentemente da `residual`, e i parametri di boosting/subsampling per `gbdt`). Viene letto solo il blocco del modello scelto, quindi per cambiare modello basta cambiare `name`.
- **`training`**: epoche, `batch_size`, `learning_rate`, `weight_decay`, `optimizer` (`adam`, `adamw`, `sgd`), `scheduler` (`cosine`, `plateau`, `none`, con `plateau_factor` e `plateau_patience` per `plateau`), `gradient_clip`, `early_stopping_patience` (con `null` si disattivano clipping ed early stopping), `loss` (default `pinball`), `coupling_weight` (penalità opzionale su NDVI/GNDVI solo in training; la validazione usa sempre Pinball pura; default `0.0` = spenta), `sample_weight_by` / `sample_weight_power` (default `area` con `0.5`: pesatura temperata $w_a \propto n_a^{-0.5}$ applicata al solo `train` per attenuare il dominio delle 3 aree più grandi dal 51,1% al 31,9% senza usare `climate`; la validazione resta sempre Pinball non pesata) e `device` (`auto` = `cuda → mps → cpu`, `cpu`, `cuda`, `mps`).
- **`output`**: cartella di salvataggio (`dir`) e nome dell'esperimento (`experiment_name`).

### Lettura dal codice

Il modulo [`src/config.py`](src/config.py) espone `load_config()`, che legge `config.yaml` e lo restituisce come dizionario Python:

```python
from src.config import load_config

cfg = load_config()
lr = cfg["training"]["learning_rate"]
batch_size = cfg["training"]["batch_size"]
```

---

## 3. Setup

```bash
# creare e attivare l'ambiente virtuale (testato con Python 3.14)
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# installare le dipendenze
pip install -r requirements.txt
```

**Dati.** La cartella `DATA/` non è versionata (vedi `.gitignore`). Va copiata nella cartella principale del progetto con la struttura fornita dal professore, cioè una sottocartella per split (`train_multi_output_clear_sky`, `val_chopped_multi_output_clear_sky`, `ood-s_chopped_multi_output_clear_sky`, `ood-t_chopped_multi_output_clear_sky`) contenente i file `.npz` e `.json` per area, più `scaler.json` nella cartella del train. I nomi delle cartelle sono in `config.yaml`, sezione `data.splits`.

**Test unitari.**

```bash
python -m unittest discover tests
```

### Valutazione rapida del modello finale su un nuovo dataset (test set nascosto)

Per testare subito l'ensemble finale (`ensemble_4arch+cqr`, 12 modelli pre-addestrati) su un nuovo dataset con lo stesso formato `.npz`/`.json` è sufficiente passare **solo il percorso della cartella dati**:

```bash
python main.py test /percorso/del/dataset
```

Il repository include già il bundle auto-contenuto [`checkpoints/ensemble_4arch/`](checkpoints/ensemble_4arch/) (i 12 checkpoint + `scaler.json` + gli offset CQR congelati stimati su `val`): **non serve riaddestrare** e **non è necessario avere `DATA/train_multi_output_clear_sky/`** in locale. I report (`metrics.json`, `metrics_cqr.json`, `summary.csv`, `summary.md`) e i grafici vengono salvati in `runs/test_eval/` (opzioni facoltative: `--output-dir`, `--device`, `--save-preds`, `--no-plots`).

---

## 4. Struttura del repository e stato dei lavori

```
.
├── config.yaml                 # configurazione unica (iperparametri e percorsi)         [fatto]
├── checkpoints/
│   └── ensemble_4arch/         # bundle finale auto-contenuto (12 pesi + scaler + CQR) [fatto]
├── configs/
│   ├── train_crop60_tiles.txt  # elenco delle 31 aree train con crop >= 60%            [fatto]
│   └── ablations_crop60/       # 14 configurazioni YAML per gli studi ablativi         [fatto]
├── requirements.txt            # dipendenze con versioni fissate                         [fatto]
├── main.py                     # punto di ingresso (comandi test, train ed eval)         [fatto]
├── docs/
│   ├── Traccia.pdf             # traccia ufficiale del progetto                          [fatto]
│   ├── ablations.md            # studio ablativo completo (input, architettura, CQR, ensemble) [fatto]
│   ├── batch_contract.md       # specifica del batch e dell'interfaccia modello–pipeline [fatto]
│   ├── bootstrap_ci.md         # intervalli di confidenza bootstrap per area             [fatto]
│   ├── cqr_days.md             # calibrazione CQR per fasce di giorni effettivi          [fatto]
│   ├── domain_eda.md           # studio biofisico sulla clorofilla e driver agrometeo    [fatto]
│   ├── eda_report.pdf          # report completo dell'EDA strutturale                    [fatto]
│   ├── error_analysis.md       # analisi errori (orizzonte, id/ood_s, area, cali, stagioni) [fatto]
│   ├── spatiotemporal_validation.md  # partizione interna 4 viste, embargo 30gg e audit anti-leakage [fatto]
│   ├── weather_qc.md           # audit fisico covariate meteo E-OBS e ablazioni QC       [fatto]
│   └── figures/                # grafici e CSV versionati (error/area, cqr_days, bootstrap, weather_qc, spatiotemporal) [fatto]
├── src/
│   ├── config.py               # load_config()                                           [fatto]
│   ├── contract.py             # costanti, tipo Batch, validatori, dummy batch           [fatto]
│   ├── eda.py                  # analisi esplorativa strutturale dei 4 split             [fatto]
│   ├── domain_eda.py           # Domain EDA (spettroscopia clorofilla, VPD, fenologia)   [fatto]
│   ├── weather_qc.py           # audit fisico covariate meteo E-OBS sul solo train       [fatto]
│   ├── spatiotemporal_validation.py  # validazione interna 4 viste + audit anti-leakage  [fatto]
│   ├── preprocessing.py        # ArcsinhScaler, split train/val, QC meteo, feature di dominio [fatto]
│   ├── dataset.py              # VegetationDataset CSR, padding dinamico, DataLoader     [fatto]
│   ├── metrics.py              # script ufficiale docenti (last_observation, metrics)    [fatto]
│   ├── losses.py               # Pinball Loss e build_loss()                             [fatto]
│   ├── train.py                # ciclo di addestramento, checkpoint, load_model_from_checkpoint  [fatto]
│   ├── eval.py                 # valutazione, CQR post-hoc su val (`--cqr-by-days`), ensemble e summary [fatto]
│   ├── eval_plots.py           # grafici di training e diagnostica (incluso ensemble)   [fatto]
│   ├── error_analysis.py       # diagnostica errori per giorni, regime, cali e stagione  [fatto]
│   ├── area_analysis.py        # metriche per singola area e profilo latitudinale ood_s  [fatto]
│   ├── cqr_days.py             # confronto CQR per passo vs per fasce di giorni / scalata  [fatto]
│   ├── bootstrap_ci.py         # cluster bootstrap per area su ensemble, diversità e ablazioni [fatto]
│   └── models/                 # architetture (baseline, RNN, Transformer, GBDT)         [fatto]
│       ├── __init__.py         # registro dei modelli e build_model(cfg)                 [fatto]
│       ├── baselines.py        # persistenza, persistenza probabilistica e ResidualMLP   [fatto]
│       ├── rnn.py              # Modello A: EncoderDecoderGRU (BiGRU + GRU causale)      [fatto]
│       ├── transformer.py      # Modello B: CrossAttentionForecaster (Transformer)         [fatto]
│       ├── gbdt.py             # Modello C: QuantileGBDTModel (HistGradientBoosting NaN-nativo) [fatto]
│       └── common.py           # testa dei quantili, input mask-aware, codifica tempo    [fatto]
└── tests/
    ├── test_contract.py        # test sul contratto del batch                            [fatto]
    ├── test_preprocessing.py   # test su scaler, split per area e feature di dominio     [fatto]
    ├── test_spatiotemporal_validation.py  # test su partizione 4 viste, embargo e audit leakage [fatto]
    ├── test_weather_qc.py      # test su QC fisico meteo storico, clipping futuro e audit [fatto]
    ├── test_dataset.py         # test su Dataset, collate_fn e DataLoader reali          [fatto]
    ├── test_losses_and_common.py  # test su loss e componenti comuni dei modelli         [fatto]
    ├── test_metrics.py         # test sulle metriche di valutazione                      [fatto]
    ├── test_eval.py            # test su eval, --split-dir, CQR, --cqr-by-days, ensemble [fatto]
    ├── test_error_analysis.py  # test sull'analisi errori per gruppi e CLI               [fatto]
    ├── test_area_analysis.py   # test su metriche per area e fasce latitudinali          [fatto]
    ├── test_cqr_days.py        # test su CQR per fasce di giorni e scalatura             [fatto]
    ├── test_bootstrap_ci.py    # test su bootstrap per area e differenze appaiate        [fatto]
    ├── test_models.py          # test su baseline, GRU, Transformer, GBDT e build_model  [fatto]
    └── test_train.py           # test su training loop, checkpoint e comando train       [fatto]
```

L'EDA strutturale si lancia con `python -m src.eda` (`runs/eda/`), mentre l'analisi biofisica del dominio si lancia con `python -m src.domain_eda` (`runs/domain_eda/`).

---

## 5. Pipeline dati e contratto del batch

Tutto il team lavora sullo stesso contratto, descritto per intero in [`docs/batch_contract.md`](docs/batch_contract.md) e verificato da [`src/contract.py`](src/contract.py). Questo permette di sviluppare pipeline, modelli, loss e metriche **in parallelo**, usando `make_dummy_batch()` al posto dei file `.npz`.

**Regole principali (invarianti):**

1. **Maschere**: `True` = mancante o padding, `False` = valido. È la stessa convenzione di `np.isnan` e di `key_padding_mask` di PyTorch.
2. **Nessuna interpolazione**: dopo la normalizzazione `standardization_arcsinh` le posizioni mancanti vengono riempite con `0.0`, **sempre accompagnate dalle maschere**. Nessun tensore float del batch contiene `NaN` o `Inf`. Poiché `0.0` coincide con la media standardizzata, **ogni modello deve usare le maschere come input** (ad esempio concatenando `(~mask).float()` alle feature), altrimenti non distingue "mancante" da "valore medio".
3. **Padding a destra e dinamico**: `history` e `future` hanno lunghezze variabili. I modelli non devono assumere lunghezze fisse né usare embedding posizionali appresi; devono supportare almeno 150 giorni (in `ood-s` si arriva a 126, nel train a 70). Per il tempo si usano i `delta_t` continui.
4. **Zero leakage**: lo scaler è stimato solo sul train; `future_noise` non entra mai nel batch; le colonne degli indici in `future` sono sempre mascherate; `climate` **non è mai un input** (vale `"unknown"` nel 100% di `ood-s`) ed è esposto solo per diagnostica.
5. **Output del modello**: `preds = model(batch)` con shape `(B, 3, 3, 3)` = (batch, step futuro, indice, quantile), nella stessa scala di `batch["target"]`, con quantili monotoni per costruzione.

**Ordine delle dimensioni:** step `[1, 2, 3]`, indici `[NDVI, GNDVI, EVI]`, quantili `[0.1, 0.5, 0.9]`.

**Valutazione:** le metriche si calcolano sempre sulla scala originale, applicando l'inversa dello scaler del train alle predizioni e confrontandole con `batch["target_raw"]`.

---

## 6. Risultati dell'EDA

Riassunto dell'analisi eseguita con `python -m src.eda` sui 4 split (con il solo `train` filtrato alle 31 aree `crop >= 60%` da `configs/train_crop60_tiles.txt`). I controlli di integrità sono passati senza errori (0 mismatch tra maschere e `NaN`).

| Split | Aree | Campioni | Intervallo date | `hist_len` mediana (max) | `fut_len` mediana (max) |
|---|---|---|---|---|---|
| `train` *(crop ≥ 60%)* | 31 | 55.298 | 2017-06-14 … 2020-05-30 | 11 (46) | 20 (70) |
| `id` | 80 | 3.336 | 2020-01-11 … 2020-12-09 | 16 (71) | 20 (105) |
| `ood_s` | 50 | 25.576 | 2017-01-10 … 2019-12-09 | 16 (126) | 20 (115) |
| `ood_t` | 80 | 6.511 | 2021-01-10 … 2022-12-09 | 11 (71) | 20 (90) |

**Struttura dei dati**

- Ogni `history` contiene esattamente 3 osservazioni clear-sky, la prima al giorno 0 e la terza all'ultimo giorno; le sequenze sono giornaliere e contigue.
- L'orizzonte effettivo dei 3 target ha mediana 5, 10 e 20 giorni (step 1, 2, 3) nel train, con code molto lunghe fuori distribuzione (fino a 105–115 giorni). I 14 giorni "nominali" sono solo un'approssimazione.
- Tutte e 31 le aree di train ricadono tra le 80 aree di `id` e `ood_t`; le altre 49 aree (tra cui le classi `Csb` e `Dfc`) non sono presenti nel train filtrato. `train` e `ood_s` non hanno aree in comune (`ood_s` è raggruppato per fasce di latitudine, `36.25–60.75`).
- Le aree nel train filtrato sono sbilanciate: `29SND` da sola ha 9.467 campioni (17.1%), mentre `33VWE` ne ha 171.
  Lo sbilanciamento è mitigato con una pesatura temperata per area in training (`sample_weight_by: area`, `γ = 0.5`: le 3 aree più grandi scendono dal 51,1% al 31,9% dei campioni). Le ablation mostrano un effetto neutro in accuratezza (vedi [`docs/ablations.md`](docs/ablations.md) §2.4 e §2.6).

**Target**

- Tutti i valori sono in $[-1, 1]$, senza `NaN`.
- Correlazione molto forte tra gli indici nel train filtrato: NDVI–GNDVI `0.950`, NDVI–EVI `0.881`, GNDVI–EVI `0.791`. Questo giustifica un modello **multi-task condiviso** che preveda i tre indici insieme.
- Shift spaziale evidente in `ood_s` (NDVI medio `0.489` contro `0.430` sulle 31 aree del train; EVI medio `0.380` contro `0.317`).

**Insidie strutturali e di schema individuate**

1. **`climate` è `"unknown"` nel 100% di `ood_s`** (e `Csb`/`Dfc` risultano *unseen* rispetto alle 6 classi presenti nelle 31 aree di train): per vincolo di schema non va mai usata come input, ma solo per diagnostica e per stratificare la validazione interna.
2. **Anomalia strumentale sul vento nel `train`**: già dentro il `train` filtrato **13 aree su 31** presentano `wind == 0.0` in >95% dei giorni (`53.9%` complessivo sulle 31 aree, contro valori fisiologici positivi nelle altre aree e negli altri split), indice di stazioni anemometriche E-OBS mancanti codificate come `0.0` anziché `NaN`.
3. **`NaN` sulle variabili meteo**: i `NaN` non riguardano solo gli indici clear-sky ma anche i sensori meteo (già presenti nel `train` e 3–6 volte più frequenti nella diagnostica di `id` e `ood_t`). In linea con i vincoli della traccia, il modello riceve sempre le maschere element-wise complete (`history_mask`, `future_mask`).
4. **Rumore del meteo futuro crescente con l'orizzonte**: nel `train` il rumore sintetico sulle previsioni meteo passa da circa il 5–10% della deviazione standard al giorno +1 fino a circa il 10–21% al giorno +25.

**Baseline di persistenza** (previsione = ultima osservazione clear-sky, per tutti e 3 gli step): è il riferimento minimo da battere. L'errore cresce con lo step ed è più alto fuori distribuzione, in particolare su `ood_s`. Valori sulla scala originale (dettaglio completo in `runs/eda/eda_summary.json`):

**MAE (media sui 3 step, e per step 1 / 2 / 3)**

| Split | NDVI | GNDVI | EVI |
|---|---|---|---|
| `train` *(31 aree)* | 0.062 (0.049 / 0.062 / 0.075) | 0.052 (0.045 / 0.051 / 0.059) | 0.056 (0.045 / 0.056 / 0.068) |
| `id` | 0.074 (0.060 / 0.074 / 0.088) | 0.061 (0.054 / 0.062 / 0.069) | 0.072 (0.060 / 0.072 / 0.086) |
| `ood_s` | 0.095 (0.077 / 0.096 / 0.113) | 0.081 (0.070 / 0.081 / 0.092) | 0.100 (0.081 / 0.100 / 0.119) |
| `ood_t` | 0.077 (0.062 / 0.076 / 0.093) | 0.065 (0.057 / 0.064 / 0.074) | 0.077 (0.063 / 0.076 / 0.091) |

**RMSE (media sui 3 step)**

| Split | NDVI | GNDVI | EVI |
|---|---|---|---|
| `train` *(31 aree)* | 0.102 | 0.092 | 0.096 |
| `id` | 0.120 | 0.108 | 0.125 |
| `ood_s` | 0.152 | 0.138 | 0.162 |
| `ood_t` | 0.125 | 0.114 | 0.127 |

Un modello utile deve scendere chiaramente sotto questi valori, soprattutto su `ood_s` e agli step 2–3, dove la persistenza peggiora di più.

### Studio del dominio sulla Clorofilla (Domain EDA)

Lo studio di dominio (dettagli e formule in [`docs/domain_eda.md`](docs/domain_eda.md), generato con `python -m src.domain_eda`) ha tradotto la letteratura biofisica/agronomica e l'analisi empirica sul **solo split `train` filtrato** ($N = 55.298$ su 31 aree, zero *test-set peeking*) in un set modulare di feature derivate attivabili per ablation da `config.yaml`:

- **Saturazione di Beer-Lambert e indici spettrali derivati (*Gitelson et al., 1996, 2003*)**: nel `train`, sopra $\text{EVI} > 0.50$ la sensibilità dell'NDVI crolla del **−55.1%** per saturazione della banda Red, mentre il *Chlorophyll Index Green* $\text{CI}_{\text{green}} = \frac{2\,\text{GNDVI}}{1 - \text{GNDVI}}$ cresce linearmente (**+8.7%**) e il rapporto ricostruito $\text{Green}/\text{Red}$ individua la soglia ottica suolo/chioma verde a $\text{NDVI} \approx 0.560$.
- **Inversione fenologica Nord–Sud già interna al `train` e driver fisiologici (*FAO-56; Porter & Gawith, 1999*)**: dentro il `train` filtrato la variazione primaverile di clorofilla ha segno opposto a parità di `day_of_year` tra climi mediterranei/semi-aridi (`Csa + BSk`, 60.4% del `train`, già in senescenza ad aprile–maggio) e climi temperati/continentali (`Cfb + Dfb`, 36.8% del `train`, in pieno *green-up*). Poiché `climate` non è utilizzabile in input su regioni inedite, per disambiguare il calendario astronomico vengono affiancati gli indicatori fisiologici canonici dei cereali: **GDD** ($\max(0, T_{\text{avg}} - 5)$), **Heat Stress** ($\max(0, T_{\max} - 30)$), **DTR** e **VPD** (equazione di Tetens su $T_{\text{avg}}$ e umidità relativa, miglior predittore meteo singolo sulle colture attive del `train` con $\rho = -0.310$ su $\Delta\text{GNDVI}$ e fino a $\rho = -0.314$ valutato a $T_{\max}$).
- **Nubi residue a $t_0$ e bimodalità `wind == 0` nel `train`**: nel 37.3% delle finestre del `train` filtrato il giorno *clear-sky* $t_0$ presenta comunque nubi sottili/ombre residue (`13.43%` con somma $\ge 20\%$) che causano un rimbalzo ottico apparente a Step 1 (`+0.0151` vs `-0.0114`); inoltre **13 aree su 31** presentano `wind == 0` in >95% dei giorni (stazioni E-OBS mancanti codificate con `0.0`), gestibile tramite `mask_wind_zeros: true` ma superato dalla rimozione completa (`drop_features: [wind]`, `mask_wind_zeros: false`, `F = 27`).

> Tutte le trasformazioni e statistiche di scaling delle feature derivate sono stimate **esclusivamente sul sottoinsieme di training effettivo** (`train_areas`, salvate in `best.pt`); la configurazione attuale usa `F = 27` (20 feature grezze senza `wind` + 7 feature di dominio: 5 agrometeo/nubi + 2 bio-ottiche istantanee), mentre i trend storici clear-sky sono calcolati senza duplicazioni in `extract_clear_sky_trends`.

---

## 7. Addestramento e valutazione

La pipeline di addestramento ([`src/train.py`](src/train.py)) e valutazione ([`src/eval.py`](src/eval.py)) è completamente operativa end-to-end tramite [`main.py`](main.py):

- **Addestramento**: `python main.py train`, con parametri letti da `config.yaml` (dettagli nella sezione "Training loop" qui sotto).
- **Valutazione e metriche** ([`src/metrics.py`](src/metrics.py), [`src/eval.py`](src/eval.py)): `src/metrics.py` implementa lo script ufficiale dei docenti (`last_observation` e `metrics`), richiamato da `evaluate_split` separatamente per **NDVI**, **GNDVI** ed **EVI** dopo aver de-normalizzato `(B, 3, 3, 3)` sulla scala originale (`ArcsinhScaler.inverse_transform_predictions` in [`src/preprocessing.py`](src/preprocessing.py)) e impostato `np.nan` dove `target_mask == True` (escludendo `|target| > 1.0`):
  - **MASE** calcolata sullo **stesso split valutato** rispetto alla persistenza (`last_obs_raw`), cosicché la persistenza ha **MASE = 1.000** per costruzione;
  - **Pinball Loss** come media sui tre quantili (`[0.1, 0.5, 0.9]`);
  - **CRPS** come `2 * trapezoid(rho, [0.1, 0.5, 0.9])`;
  - riporta anche `mse`, `rmse`, `mae`, `wmape`, `coverage`, `interval_width`, `crossing_rate`, metriche per `(step, indice)` e `macro_by_area` (media non pesata per area).
- **Validazione**: sottoinsieme del train (dalle sole 31 aree filtrate) separato **per area** (`val_split_by: area`, `val_fraction: 0.20`), bilanciato per numero di campioni e classi di Köppen (`val_balance_climate: true`, con seme fisso `data.val_split_seed: 42`).
- **Riferimenti**: persistenza deterministica (`persistence`), persistenza probabilistica (`probabilistic_persistence`) e modello dei docenti.

### Loss e componenti comuni dei modelli

Questi blocchi sono condivisi da tutte le architetture e sono già implementati e testati (`tests/test_losses_and_common.py`).

- **Loss** ([`src/losses.py`](src/losses.py)): **Pinball Loss** media sui quantili 0.1, 0.5, 0.9, che esclude i target con `target_mask == True`. Supporta una penalità opzionale di accoppiamento NDVI/GNDVI (`training.coupling_weight`, attiva solo in training; la validazione usa sempre Pinball pura). Si costruisce da `config.yaml` tramite `build_loss(cfg)`.
- **Testa dei quantili** (`MonotonicQuantileHead` in [`src/models/common.py`](src/models/common.py)): per ogni step e indice prevede la mediana e due scarti positivi (`softplus`), quindi $\hat{q}_{0.1} \le \hat{q}_{0.5} \le \hat{q}_{0.9}$ vale sempre, senza *quantile crossing*. Supporta sia una proiezione lineare compatta sia 3 piccole teste non lineari dedicate a NDVI, GNDVI ed EVI (`head_hidden_dim`). Con `residual=True` (default) prevede la variazione rispetto a `last_obs`; tramite il parametro `condition_on_last_obs` è possibile mantenere `last_obs` in skip-connection in ingresso alla testa anche quando `residual=False`.
- **Input mask-aware** (`build_step_features`): per ogni giorno affianca ai valori i flag di presenza `(~mask)` e il tempo relativo `delta_t / 30`, così il modello distingue un dato mancante (riempito con `0.0`) da un valore nella media. Il numero di feature è letto dai dati, quindi funziona anche con `drop_features` e `domain_features`.
- **Codifica del tempo** (`ContinuousTimeEncoding`): codifica sinusoidale di `delta_t` (periodi da 4 a 1000 giorni), senza parametri appresi, valida per sequenze di qualsiasi lunghezza (anche oltre i 126 giorni di `ood_s`).
- **Trend storici clear-sky** (`extract_clear_sky_trends`): unico punto canonico che estrae dai 3 passaggi clear-sky di `history` le variazioni ($\Delta I$) e le velocità di crescita/decadimento ($\Delta I / \Delta t$) di NDVI, GNDVI ed EVI (eliminando la duplicazione con `domain_features`; `use_trend_features: false` li disattiva completamente).

### Baseline

Le baseline sono in [`src/models/baselines.py`](src/models/baselines.py) e si scelgono con `model.name` in `config.yaml` (test in `tests/test_models.py`).

- **Persistenza deterministica** (`persistence`): prevede per tutti e 3 gli step l'ultima osservazione clear-sky (`last_obs`), con i tre quantili coincidenti. Non ha parametri ed è il riferimento minimo per le metriche puntuali (copertura 80% = 0%).
- **Persistenza probabilistica** (`probabilistic_persistence`): 0 parametri addestrabili via gradiente; stima sul solo `train_loader` i quantili empirici `(0.1, 0.5, 0.9)` dei residui `target - last_obs` nello spazio del target e li somma a `last_obs` in inferenza (`offsets` salvati come buffer nel checkpoint `best.pt`). È il riferimento onesto per le metriche di incertezza (Pinball, CRPS e copertura 80%).
- **MLP residuo** (`residual_mlp`, 51.620 parametri con `F = 27`): per ciascuno dei 3 step costruisce un vettore di dimensione fissa con la media della history e il giorno $t_0$, la media del futuro **solo fino al giorno del target** (riassunto causale: lo step 1 non vede il meteo successivo) e il giorno del target, i trend storici clear-sky (`use_trend_features`), più la codifica dell'orizzonte `target_delta_t`. Il vettore passa in un MLP (`Linear → LayerNorm → GELU → Dropout`, 2 strati da 128 neuroni) e nella testa dei quantili con previsione residua. Pur perdendo l'ordine fine giorno-per-giorno, le medie causali approssimano gli integrali cumulati dei driver agrometeo (GDD, VPD, pioggia, radiazione), agendo da filtro passa-basso contro il rumore del meteo futuro e restando stabili al raddoppiare della lunghezza della sequenza su OOD: per questo `residual_mlp` è un'architettura compatta molto competitiva e non soltanto una baseline elementare.

### Modelli principali

Ai riassunti causali di `residual_mlp` si affiancano due architetture neurali sequenziali con *inductive bias* complementari (stato ricorrente giorno-per-giorno e cross-attention diretta tra futuro e storia, ~199–234k parametri, più sensibili alla varianza tra seed e al *length shift* sulle sequenze OOD lunghe) e una 4ª famiglia non-neurale NaN-nativa basata su alberi a soglia ortogonali alle reti:

- **Modello A — Encoder–Decoder GRU** (`gru_encdec` in [`src/models/rnn.py`](src/models/rnn.py), 199.321 parametri con `F = 27`): legge passato e futuro giorno per giorno (`BiGRU` su `history`, `GRU` causale su `future`) gestendo lunghezze variabili con `pack_padded_sequence`, comprime la storia nello stato iniziale del decoder e prevede i 3 quantili nei giorni `future_target_positions` (default aggiornati in `config.yaml`: `hidden_dim: 64`, `dropout: 0.25` per contenere l'overfitting osservato con `hidden_dim: 96`).
- **Modello B — Transformer con Cross-Attention** (`transformer` in [`src/models/transformer.py`](src/models/transformer.py), 234.329 parametri con `F = 27`): Encoder Transformer su `history` e Decoder causale su `future` con cross-attention diretta verso tutti i giorni di `history`, ingresso con gating stile TFT (`GLU`, disattivabile con `use_gating: false` per ablation) e `key_padding_mask` nativa sui giorni di padding.
- **Modello C — Gradient Boosted Trees multi-quantile** (`gbdt` in [`src/models/gbdt.py`](src/models/gbdt.py), `HistGradientBoostingRegressor(loss="quantile")` di `scikit-learn`): 4ª famiglia non-neurale con **gestione nativa dei `NaN`** (senza fill a `0.0`), riassunti causali + anomalie meteo locali (`future - history`) + trend clear-sky, previsione residua con early stopping su `val`, quantili monotoni e serializzazione sicura `weights_only=True` dentro `best.pt`.

### Training loop

Il ciclo di addestramento è in [`src/train.py`](src/train.py) e si lancia da [`main.py`](main.py) (test in `tests/test_train.py`).

```bash
python main.py train                                         # addestra il modello di config.yaml sui dati veri
python main.py train --config configs/ablations_crop60/abl_mlp_no_future_meteo.yaml  # esegue un'ablation da file YAML dedicato
python main.py train --model gru_encdec --name gru_encdec    # sceglie il modello e il nome da terminale
python main.py train --seed 43 --name residual_mlp_s43       # override del seed (partizione val fissa su val_split_seed)
python main.py train --dummy                                 # prova la pipeline con batch sintetici (senza DATA/)
python main.py train --epochs 5 --name prova                 # override di epoche e nome dell'esperimento
python main.py train --output-dir runs/mio                   # cartella esatta degli output
```

Per ogni epoca addestra sul train, misura la Pinball Loss sulla validazione (il sottoinsieme del train separato per area) e aggiorna il learning rate. Tutto è configurabile dalla sezione `training` di `config.yaml`:

- **Optimizer**: `adamw` (default), `adam` o `sgd` con momentum.
- **Scheduler**: `cosine` (default, il learning rate scende fino a 0 lungo le epoche), `plateau` (lo riduce quando la validazione non migliora) o `none`.
- **Gradient clipping** (`gradient_clip: 1.0`): limita la norma del gradiente per evitare picchi su batch estremi.
- **Early stopping** (`early_stopping_patience: 10`): ferma l'addestramento se la validazione non migliora per 10 epoche e restituisce i pesi dell'epoca migliore, non dell'ultima.
- **Riproducibilità**: `seed` fissa i generatori casuali; a parità di hardware/device, due addestramenti con lo stesso seed danno le stesse loss.

Gli output sono in `runs/<output.experiment_name>/`:

| File | Contenuto |
|---|---|
| `best.pt` | pesi dell'epoca migliore, configurazione usata, `num_features`, `best_val_loss`, `best_epoch`, `seed`, più eventuali `domain_stats` ed `extra_state` (per `gbdt`) |
| `config_used.yaml` | copia leggibile della configurazione dell'esperimento |
| `history.json` | loss di train e di validazione, learning rate e durata di ogni epoca |

**Caricare un modello addestrato** (ad esempio nella valutazione): il checkpoint contiene la propria configurazione, quindi il modello si ricrea correttamente anche se nel frattempo `config.yaml` è cambiato.

```python
from src.train import load_model_from_checkpoint

model, ckpt = load_model_from_checkpoint("runs/default/best.pt", device="cpu")
preds = model(batch)   # (B, 3, 3, 3) = (batch, step, indice, quantile), quantili ordinati
```

La `persistence`, la `probabilistic_persistence` e il `gbdt` non hanno parametri ottimizzati a gradiente: `train()` esegue il fitting dedicato (`fit_from_loader` sul solo train per `probabilistic_persistence`, `fit_from_loaders` con early stopping su `val` per `gbdt`) e salva comunque `best.pt`, così la valutazione tratta tutti i modelli allo stesso modo.

### Valutazione, Calibrazione CQR ed Ensemble

Il modulo [`src/eval.py`](src/eval.py) carica i checkpoint (`load_model_from_checkpoint`), riusa lo stesso preprocessing e scaler del train, riporta le predizioni sulla scala originale e salva i report JSON (`eval/metrics.json`) più le tabelle comparative (`summary.csv`, `summary.md`). Tutte le metriche seguono lo script ufficiale in [`src/metrics.py`](src/metrics.py) (MASE rispetto a `last_obs_raw` sullo stesso split, Pinball media sui 3 quantili, CRPS integrata su `[0.1, 0.5, 0.9]`).

```bash
# Valutazione immediata con il solo percorso del dataset (bundle pre-addestrato + scaler + CQR congelato):
python main.py test /percorso/del/dataset

# Valutazione manuale da checkpoint in runs/:
python main.py eval runs/persistence/best.pt runs/probabilistic_persistence/best.pt runs/residual_mlp_seed42/best.pt runs/gru_encdec_seed42/best.pt runs/transformer_seed42/best.pt runs/gbdt_seed42/best.pt
python main.py eval runs/*/best.pt --splits val id ood_s ood_t --save-preds --calibrate-cqr
python main.py eval runs/residual_mlp_seed*/best.pt runs/gru_encdec_seed*/best.pt runs/transformer_seed*/best.pt runs/gbdt_seed*/best.pt --ensemble --ensemble-name ensemble_4arch --calibrate-cqr --save-preds
# Valutazione su uno split esterno non visto in addestramento (es. test set nascosto dei docenti):
python main.py eval runs/residual_mlp_seed*/best.pt runs/gru_encdec_seed*/best.pt runs/transformer_seed*/best.pt runs/gbdt_seed*/best.pt --splits test --split-dir test=DATA/test_hidden --calibrate-cqr --ensemble --ensemble-name ensemble_4arch --summary-dir runs/eval_summary_test
```

Opzioni principali di `main.py eval`:
- `--split-dir NOME=PERCORSO` *(ripetibile)*: associa uno split esterno (es. il test set nascosto) a una cartella di file `.npz`/`.json`, consentendo di valutare checkpoint già salvati senza riaddestrare né modificare `config.yaml` (in alternativa `eval` eredita automaticamente eventuali nuovi split aggiunti a `data.splits` in `config.yaml`). Nota: anche valutando solo uno split esterno, `DATA/train_multi_output_clear_sky/` deve rimanere presente in `DATA/` per caricare `scaler.json` e (con `--calibrate-cqr` / `--cqr-by-days`) le 11 aree interne di `val`; i pattern wildcard sui checkpoint (es. `runs/*_seed*/best.pt`) vengono espansi direttamente in Python e funzionano anche su Windows.
- `--save-preds`: salva in `<run>/eval/predictions_<split>.npz` le predizioni sulla scala originale insieme a `target_raw`, `target_mask`, `areas`, `climates`, `sample_idx`, `last_obs_raw`, `target_delta_t`, `target_days` e `forecast_date`. `target_days` contiene i giorni effettivi da $t_0$ anche se la configurazione azzera `target_delta_t` come input del modello.
- `--calibrate-cqr`: stima gli offset conformi CQR $(H=3, C=3)$ **esclusivamente sullo split `val`** (statistica d'ordine esatta $\lceil (n+1)(1-\alpha) \rceil$ con `method="inverted_cdf"`, mediana $q_{0.5}$ invariata, offset $\ge 0$ per non restringere intervalli già calibrati su `val`) e aggiunge il report `<esperimento>+cqr` (`metrics_cqr.json`).
- `--cqr-by-days`: variante opzionale (attiva la calibrazione CQR senza alterare `--calibrate-cqr` di default) che stima su `val` gli offset $(5, C)$ per fascia di giorni effettivi da $t_0$ (`1–7`, `8–14`, `15–21`, `22–28`, `29+`) e salva `<esperimento>+cqr_days` (`metrics_cqr_days.json` e `predictions_cqr_days_<split>.npz` con `--save-preds`).
- `--ensemble` / `--ensemble-members` / `--ensemble-name`: combina le predizioni di 2 o più checkpoint mediando quantile per quantile sulla scala originale (preservando $\bar{q}_{0.1} \le \bar{q}_{0.5} \le \bar{q}_{0.9}$); salvo `--no-plots`, genera automaticamente anche i grafici diagnostici in `<summary_dir>/<ensemble_name>/plots/` (e `plots_cqr/` con `--calibrate-cqr`).
- `--splits` / `--device` / `--batch-size` / `--summary-dir` / `--no-mase` / `--no-plots`: personalizzano gli split valutati (default `id ood_s ood_t`), il device di inferenza (`auto`), il batch size, la cartella dei riepiloghi (`runs/eval_summary`) e l'eventuale esclusione di MASE o grafici diagnostici.

### Analisi degli errori

Dopo la valutazione con `--calibrate-cqr --save-preds`, esegui il comando sulla cartella che contiene i file `predictions_cqr_<split>.npz`.

```bash
python -m src.error_analysis runs/eval_summary_4arch/ensemble_4arch --output-dir docs/figures/error_analysis
```

Senza `--output-dir` i file vengono scritti in `<cartella>/error_analysis_cqr/`. Usa `--raw` per i file `predictions_<split>.npz`. Il CSV riporta metriche e conteggi per indice, passo, giorni effettivi, regime di NDVI iniziale e stagione della data $t_0$, anche per singolo anno. Evidenzia inoltre i casi in cui il NDVI osservato cala di oltre 0,20 rispetto al valore iniziale. I grafici mostrano il MAE e la copertura per fasce di giorni, il MAE per regime NDVI iniziale e la frequenza delle osservazioni sotto q10 nei cali. Il bias positivo indica sovrastima. La MASE confronta il modello e la persistenza sui medesimi target validi per entrambi. Le soglie dei regimi iniziali riprendono la [Domain EDA](docs/domain_eda.md).

Per confrontare la CQR per passo con una CQR per fascia di giorni effettivi, stimata solo su `val`, sulle predizioni senza CQR:

```bash
python -m src.cqr_days runs/eval_summary_4arch/ensemble_4arch --gammas 0.5 1.0 --output-dir docs/figures/cqr_days
```

Risultati e limiti in [docs/cqr_days.md](docs/cqr_days.md).

Per generare la vista per singola area e il profilo latitudinale su `ood_s`:

```bash
python -m src.area_analysis runs/eval_summary_4arch/ensemble_4arch --split ood_s --output-dir docs/figures/area_analysis
```

### Riproduzione completa (end-to-end)

Poiché `runs/` non è versionata in Git, i comandi seguenti permettono di ri-addestrare da zero le 2 baseline e i 12 modelli delle 4 famiglie (3 neurali + GBDT × 3 seed con `config.yaml`) e riprodurre integralmente la tabella dei risultati della Sezione 8 e l'ensemble finale `ensemble_4arch+cqr` *(se i checkpoint `best.pt` sono già presenti in `runs/`, è possibile eseguire direttamente il passo 3 o 4)*:

```bash
# 1. Baseline (0 parametri addestrabili via gradiente)
python main.py train --model persistence --name persistence
python main.py train --model probabilistic_persistence --name probabilistic_persistence

# 2. Modelli multi-seed (4 famiglie x 3 seed, validazione fissa su val_split_seed=42)
python main.py train --model residual_mlp --seed 42 --name residual_mlp_seed42
python main.py train --model residual_mlp --seed 43 --name residual_mlp_seed43
python main.py train --model residual_mlp --seed 44 --name residual_mlp_seed44

python main.py train --model gru_encdec --seed 42 --name gru_encdec_seed42
python main.py train --model gru_encdec --seed 43 --name gru_encdec_seed43
python main.py train --model gru_encdec --seed 44 --name gru_encdec_seed44

python main.py train --model transformer --seed 42 --name transformer_seed42
python main.py train --model transformer --seed 43 --name transformer_seed43
python main.py train --model transformer --seed 44 --name transformer_seed44

python main.py train --model gbdt --seed 42 --name gbdt_seed42
python main.py train --model gbdt --seed 43 --name gbdt_seed43
python main.py train --model gbdt --seed 44 --name gbdt_seed44

# 3. Valutazione completa, calibrazione CQR (solo su val) ed ensemble a 12 modelli (4 famiglie)
python main.py eval \
  runs/persistence/best.pt runs/probabilistic_persistence/best.pt \
  runs/residual_mlp_seed42/best.pt runs/residual_mlp_seed43/best.pt runs/residual_mlp_seed44/best.pt \
  runs/gru_encdec_seed42/best.pt runs/gru_encdec_seed43/best.pt runs/gru_encdec_seed44/best.pt \
  runs/transformer_seed42/best.pt runs/transformer_seed43/best.pt runs/transformer_seed44/best.pt \
  runs/gbdt_seed42/best.pt runs/gbdt_seed43/best.pt runs/gbdt_seed44/best.pt \
  --splits val id ood_s ood_t --calibrate-cqr --save-preds \
  --summary-dir runs/eval_summary_4arch \
  --ensemble-members \
    runs/residual_mlp_seed42/best.pt runs/residual_mlp_seed43/best.pt runs/residual_mlp_seed44/best.pt \
    runs/gru_encdec_seed42/best.pt runs/gru_encdec_seed43/best.pt runs/gru_encdec_seed44/best.pt \
    runs/transformer_seed42/best.pt runs/transformer_seed43/best.pt runs/transformer_seed44/best.pt \
    runs/gbdt_seed42/best.pt runs/gbdt_seed43/best.pt runs/gbdt_seed44/best.pt \
  --ensemble-name ensemble_4arch

# 4. Valutazione del modello finale (ensemble_4arch+cqr) sullo split nascosto
#    Opzione A (consigliata, richiede solo il path del dataset grazie a checkpoints/ensemble_4arch/):
python main.py test /percorso/del/dataset
#    Opzione B (da checkpoint locali in runs/; mantenere DATA/train_multi_output_clear_sky/ in DATA/
#    per scaler.json e per la calibrazione CQR su val; i pattern wildcard *_seed* funzionano anche su Windows):
python main.py eval \
  runs/residual_mlp_seed42/best.pt runs/residual_mlp_seed43/best.pt runs/residual_mlp_seed44/best.pt \
  runs/gru_encdec_seed42/best.pt runs/gru_encdec_seed43/best.pt runs/gru_encdec_seed44/best.pt \
  runs/transformer_seed42/best.pt runs/transformer_seed43/best.pt runs/transformer_seed44/best.pt \
  runs/gbdt_seed42/best.pt runs/gbdt_seed43/best.pt runs/gbdt_seed44/best.pt \
  --splits test --split-dir test=DATA/test_hidden --calibrate-cqr --ensemble \
  --ensemble-name ensemble_4arch --summary-dir runs/eval_summary_test
```

---

## 8. Risultati

### Grafici dei checkpoint

Per valutare un checkpoint già addestrato sui tre split `id`, `ood_s` e `ood_t` esegui il comando seguente.

```bash
python main.py eval runs/default/best.pt
```

Il comando accetta anche più checkpoint e li confronta in `runs/eval_summary/summary.csv` e `summary.md`. Accanto a ogni checkpoint salva `eval/metrics.json` e i grafici PNG delle predizioni di base.

| File in `eval/plots/` | Contenuto |
|---|---|
| `training_loss.png` | Loss di train e validazione per epoca, con l'epoca migliore. Richiede `history.json` |
| `<split>/coverage.png` | Copertura osservata dell'intervallo q10–q90 per indice e step, con riferimento nominale dell'80% |
| `<split>/mae_by_climate.png` | MAE della mediana per indice e classe climatica, per gli split con classi note |
| `<split>/mae_by_season.png` | MAE della mediana per indice e stagione meteorologica alla data di fine storico |
| `<split>/prediction_intervals.png` | Osservazioni, mediana prevista e banda q10–q90 nei giorni effettivi dei target, su un massimo di tre finestre campionate con seme fisso |

Il MAE per gruppo è calcolato sulla scala originale, sui target validi dei tre step. Nei grafici `n` indica il numero di finestre nel gruppo. Il JSON riporta anche il numero di target validi per indice. Per `ood_s`, il confronto tra gruppi è disponibile per stagione. Una nota nel riepilogo segnala che la classe climatica è sconosciuta per il 100% delle finestre. Gli stessi grafici per split (`coverage.png`, `mae_by_climate.png`, `mae_by_season.png`, `prediction_intervals.png`) vengono salvati automaticamente anche per l'ensemble in `<summary_dir>/<ensemble_name>/plots/` (e `plots_cqr/` con `--calibrate-cqr`).

Usa `--splits id` per valutare solo lo split ID o `--no-plots` per esportare solo le metriche e le tabelle standard.

### Risultati ufficiali su 31 aree (`crop >= 60%`, val 20%, `F = 27`, `clean_history_weather: true`, `sample_weight_by: area / 0.5`, multi-seed `42/43/44`)

Tutte le metriche seguenti sono calcolate con lo script ufficiale dei docenti ([`src/metrics.py`](src/metrics.py), dettaglio completo in `runs/eval_summary_4arch/summary.md` e `summary.csv`). Per le 4 famiglie (`residual_mlp`, `gru_encdec`, `transformer`, `gbdt`) sono riportate media ± deviazione standard su 3 seed (`42, 43, 44`) con calibrazione CQR stimata esclusivamente su `val`, confrontate con le baseline, con l'ensemble delle 3 famiglie neurali (`ensemble_3seeds+cqr`, 9 modelli) e con l'ensemble finale a 4 famiglie (`ensemble_4arch+cqr`, 12 modelli).

| Modello | Split | RMSE | MAE | WMAPE | MASE | Pinball | CRPS | Copertura 80% |
|---|---|---|---|---|---|---|---|---|
| `persistence` | `val` | 0.0951 | 0.0564 | 0.1376 | 1.000 | 0.0282 | 0.0451 | 0.000 |
| `persistence` | `id` | 0.1176 | 0.0693 | 0.1593 | 1.000 | 0.0346 | 0.0554 | 0.000 |
| `persistence` | `ood_s` | 0.1506 | 0.0920 | 0.2036 | 1.000 | 0.0460 | 0.0736 | 0.000 |
| `persistence` | `ood_t` | 0.1221 | 0.0729 | 0.1683 | 1.000 | 0.0365 | 0.0583 | 0.000 |
| `probabilistic_persistence` | `val` | 0.0948 | 0.0561 | 0.1367 | 0.994 | 0.0205 | 0.0358 | 0.805 |
| `probabilistic_persistence` | `id` | 0.1180 | 0.0692 | 0.1592 | 0.999 | 0.0256 | 0.0446 | 0.741 |
| `probabilistic_persistence` | `ood_s` | 0.1512 | 0.0920 | 0.2037 | 1.001 | 0.0345 | 0.0598 | 0.669 |
| `probabilistic_persistence` | `ood_t` | 0.1225 | 0.0729 | 0.1682 | 1.000 | 0.0270 | 0.0469 | 0.733 |
| `residual_mlp+cqr` *(3 seed)* | `val` | 0.0672±0.0005 | 0.0403±0.0004 | 0.0988±0.0009 | 0.714±0.007 | 0.0133±0.0001 | 0.0240±0.0002 | 0.800±0.000 |
| `residual_mlp+cqr` *(3 seed)* | `id` | 0.0865±0.0004 | 0.0529±0.0003 | 0.1216±0.0006 | 0.763±0.004 | 0.0176±0.0001 | 0.0317±0.0002 | 0.780±0.005 |
| `residual_mlp+cqr` *(3 seed)* | `ood_s` | 0.1138±0.0021 | 0.0701±0.0010 | 0.1550±0.0022 | 0.761±0.011 | 0.0234±0.0004 | 0.0421±0.0007 | 0.757±0.007 |
| `residual_mlp+cqr` *(3 seed)* | `ood_t` | 0.0947±0.0013 | 0.0577±0.0008 | 0.1331±0.0017 | 0.791±0.011 | 0.0195±0.0003 | 0.0349±0.0005 | 0.747±0.007 |
| `gru_encdec+cqr` *(3 seed)* | `val` | 0.0682±0.0009 | 0.0405±0.0005 | 0.0992±0.0012 | 0.716±0.008 | 0.0134±0.0001 | 0.0241±0.0002 | 0.802±0.003 |
| `gru_encdec+cqr` *(3 seed)* | `id` | 0.0878±0.0004 | 0.0528±0.0003 | 0.1214±0.0008 | 0.761±0.004 | 0.0178±0.0001 | 0.0319±0.0002 | 0.767±0.004 |
| `gru_encdec+cqr` *(3 seed)* | `ood_s` | 0.1138±0.0013 | 0.0700±0.0008 | 0.1550±0.0017 | 0.760±0.009 | 0.0238±0.0002 | 0.0425±0.0004 | 0.731±0.003 |
| `gru_encdec+cqr` *(3 seed)* | `ood_t` | 0.0940±0.0004 | 0.0571±0.0003 | 0.1317±0.0008 | 0.782±0.004 | 0.0194±0.0001 | 0.0347±0.0002 | 0.748±0.005 |
| `transformer+cqr` *(3 seed)* | `val` | 0.0672±0.0002 | 0.0398±0.0003 | 0.0975±0.0008 | 0.705±0.005 | 0.0132±0.0001 | 0.0238±0.0002 | 0.800±0.000 |
| `transformer+cqr` *(3 seed)* | `id` | 0.0883±0.0003 | 0.0531±0.0002 | 0.1221±0.0004 | 0.766±0.003 | 0.0179±0.0001 | 0.0321±0.0001 | 0.765±0.009 |
| `transformer+cqr` *(3 seed)* | `ood_s` | 0.1153±0.0004 | 0.0703±0.0004 | 0.1554±0.0009 | 0.763±0.004 | 0.0239±0.0001 | 0.0427±0.0002 | 0.732±0.006 |
| `transformer+cqr` *(3 seed)* | `ood_t` | 0.0963±0.0006 | 0.0583±0.0004 | 0.1345±0.0009 | 0.799±0.005 | 0.0199±0.0002 | 0.0355±0.0003 | 0.738±0.010 |
| `gbdt+cqr` *(3 seed)* | `val` | 0.0706±0.0000 | 0.0411±0.0000 | 0.1005±0.0001 | 0.726±0.001 | 0.0137±0.0000 | 0.0246±0.0000 | 0.800±0.000 |
| `gbdt+cqr` *(3 seed)* | `id` | 0.0885±0.0000 | 0.0529±0.0000 | 0.1217±0.0001 | 0.762±0.001 | 0.0178±0.0000 | 0.0319±0.0000 | 0.777±0.000 |
| `gbdt+cqr` *(3 seed)* | `ood_s` | 0.1171±0.0001 | 0.0709±0.0000 | 0.1571±0.0000 | 0.770±0.000 | 0.0241±0.0000 | 0.0432±0.0000 | 0.732±0.000 |
| `gbdt+cqr` *(3 seed)* | `ood_t` | 0.0949±0.0000 | 0.0567±0.0000 | 0.1310±0.0000 | 0.776±0.000 | 0.0192±0.0000 | 0.0344±0.0000 | 0.765±0.001 |
| `ensemble_3seeds+cqr` *(9 mod.)* | `val` | **0.0656** | **0.0388** | **0.0951** | **0.687** | **0.0128** | **0.0231** | **0.803** |
| `ensemble_3seeds+cqr` *(9 mod.)* | `id` | 0.0846 | 0.0508 | 0.1168 | 0.732 | 0.0170 | 0.0305 | **0.780** |
| `ensemble_3seeds+cqr` *(9 mod.)* | `ood_s` | **0.1093** | 0.0669 | 0.1481 | 0.727 | **0.0224** | 0.0403 | **0.753** |
| `ensemble_3seeds+cqr` *(9 mod.)* | `ood_t` | 0.0921 | 0.0556 | 0.1283 | 0.762 | 0.0188 | 0.0337 | 0.753 |
| **`ensemble_4arch+cqr`** *(12 mod.)* | **`val`** | 0.0661 | 0.0389 | 0.0952 | 0.688 | **0.0128** | **0.0231** | 0.802 |
| **`ensemble_4arch+cqr`** *(12 mod.)* | **`id`** | **0.0845** | **0.0505** | **0.1161** | **0.728** | **0.0168** | **0.0303** | **0.780** |
| **`ensemble_4arch+cqr`** *(12 mod.)* | **`ood_s`** | 0.1095 | **0.0668** | **0.1480** | **0.725** | **0.0224** | **0.0402** | 0.750 |
| **`ensemble_4arch+cqr`** *(12 mod.)* | **`ood_t`** | **0.0916** | **0.0550** | **0.1269** | **0.753** | **0.0185** | **0.0332** | **0.756** |

**Dettaglio per indice di `ensemble_4arch+cqr` (MAE / MASE / CRPS):**
- **`val`**: NDVI `0.0430 / 0.689 / 0.0254`, GNDVI `0.0331 / 0.663 / 0.0197`, EVI `0.0405 / 0.711 / 0.0241`
- **`id`**: NDVI `0.0554 / 0.746 / 0.0331`, GNDVI `0.0438 / 0.715 / 0.0265`, EVI `0.0524 / 0.724 / 0.0314`
- **`ood_s`**: NDVI `0.0706 / 0.741 / 0.0422`, GNDVI `0.0571 / 0.707 / 0.0346`, EVI `0.0727 / 0.728 / 0.0438`
- **`ood_t`**: NDVI `0.0593 / 0.768 / 0.0357`, GNDVI `0.0481 / 0.739 / 0.0293`, EVI `0.0575 / 0.751 / 0.0347`

**Principali evidenze:**
- **Complementarità tra 4 famiglie (3 reti neurali + GBDT):** a singolo modello, `transformer` guida su `val` (`MASE 0.705`), **`gbdt` guida su `ood_t`** (`MASE 0.776`, `CRPS 0.0344`, copertura `76,5%`, davanti a `gru_encdec` `0.782`), mentre su `id` e `ood_s` le tre famiglie neurali guidano leggermente su `gbdt` (`0.760–0.766` vs `0.762 / 0.770`) con `residual_mlp` forte in copertura (`0.780 / 0.757`). L'inclusione del 4° paradigma (`gbdt`) in `ensemble_4arch+cqr` migliora significativamente `ensemble_3seeds+cqr` su **`ood_t`** (`MASE 0.762 → 0.753`, `CRPS 0.0337 → 0.0332`, copertura `75,3% → 75,6%`, IC 95% oltre zero su tutte e tre le metriche) e su **`id`** (`MASE 0.732 → 0.728`, `CRPS 0.0305 → 0.0303`), e migliora `CRPS` anche su `ood_s` (`0.0403 → 0.0402`), battendo ogni singola famiglia di `−0,021` / `−0,043` MASE (confermato dal cluster bootstrap in [docs/bootstrap_ci.md](docs/bootstrap_ci.md)).
- `ensemble_4arch+cqr` batte la persistenza del **24,7–27,5% su MASE sui test** (`0.725–0.753`; `31,2%` su `val`), riduce Pinball (`31,5–35,1%`) e CRPS (`29,2–32,8%`) rispetto a `probabilistic_persistence`, e supera ogni singola architettura su tutti e 4 gli split.
- La calibrazione **CQR** stimata su `val` mantiene la mediana e la MASE invariate. La copertura di `ensemble_4arch+cqr` raggiunge l'80,2% su `val` e aumenta di 2,0 punti percentuali su `id`, `ood_s` e `ood_t` (`76,0%→78,0%`, `73,0%→75,0%`, `73,6%→75,6%`). La copertura resta sotto il livello nominale negli orizzonti lunghi e nei cali marcati del NDVI. L'analisi per stagione e indice è in [docs/error_analysis.md](docs/error_analysis.md).
- *Analisi a posteriori, disponibile come flag opzionale `--cqr-by-days` (non adottata nel risultato principale):* una CQR con un offset per fascia di giorni effettivi, stimata solo su `val`, porta la copertura oltre i 29 giorni da 70,9% a 76,5% su `ood_s` e da 68,8% a 74,9% su `ood_t`, con interval score e CRPS migliori su tutti gli split di test. È eseguibile in `main.py eval --cqr-by-days` (scrive `metrics_cqr_days.json` senza modificare `--calibrate-cqr`), ma poiché la variante è stata individuata guardando gli errori sui test i numeri ufficiali restano quelli della CQR per passo. Dettagli in [docs/cqr_days.md](docs/cqr_days.md).
- Le scelte `F = 27` (`drop_features: [wind]`, senza la ridondanza `*_slope_clear_sky`), `coupling_weight: 0.0`, il contributo del meteo futuro, delle feature biofisiche/trend e del gating GLU sono state valutate sulle 31 aree nella suite ablativa dedicata (con verifica 2×2 e 3-seed su `val` per `domain_features` vs `use_trend_features` in [`docs/ablations.md`](docs/ablations.md)  e verifica di robustezza a 3 seed su `val_spatial`/`val_temporal`/`val_combined` per $\gamma$ e `domain_features` in [`docs/ablations.md`](docs/ablations.md) §2.6).
- Gli intervalli di confidenza al 95% (cluster bootstrap per area sulle metriche dell'ensemble, sulla diversità architetturale e sulla variabilità tra seed) sono riportati in [docs/bootstrap_ci.md](docs/bootstrap_ci.md).

### Studio ablativo

Tutte le tabelle complete e l'analisi dettagliata sulla configurazione finale `F = 27` sono raccolte in [`docs/ablations.md`](docs/ablations.md) (configurazioni in `configs/ablations_crop60/`, valutazione unificata in `runs/eval_summary_ablations/summary.md`, verifica 3-seed `val` in `runs/eval_summary_domain_val_3seeds/summary.md`, gating in `runs/eval_summary_transformer_gating/summary.md` ed ensemble ablation in `runs/eval_summary_ensemble_ablation/`):

- **Meteo futuro (`use_future_meteo: false`)**: è il segnale singolo più importante (`MASE` `val 0.704 → 0.761`, `id 0.768 → 0.812`, `ood_s 0.776 → 0.790`, `ood_t 0.806 → 0.827`) nonostante il rumore sintetico sulle covariate future.
- **Feature biofisiche vs trend clear-sky (scomposizione 2×2 su `F = 27`)**: spegnendo separatamente `domain_features` (7) e `use_trend_features` (24), emerge che **quasi tutto il guadagno robusto su tutti gli split deriva dai trend $\Delta I / \Delta t$**, mentre le 7 feature biofisiche offrono un piccolo vantaggio medio su `val` (confermato su 3 seed: `MASE 0.714 ± 0.007` vs `0.718 ± 0.008`, `CRPS 0.0240` vs `0.0242`) e, a singolo seed, portano a un peggioramento su `ood_s` (0.776 vs 0.751). La verifica a 3 seed sulle viste spazio-temporali interne al `train` ([`docs/ablations.md`](docs/ablations.md) §2.6) non conferma il peggioramento in OOD: sullo shift spaziale 7 e 0 feature di dominio sono pari (`MASE 0.7096` vs `0.7108`), sullo shift temporale le 7 feature sono meglio (`0.839` vs `0.872`, circa 1,3 deviazioni standard), e le 5 agrometeo non battono le 7. Le feature restano nella configurazione finale.
- **Codifica temporale continua (`add_delta_t: false`)**: terzo contributo su `val` (`0.704 → 0.732`) e `id` (`0.768 → 0.782`, oltre IC 95% bootstrap), mentre su OOD a singolo seed gli scarti piccoli rientrano nella varianza tra seed di `residual_mlp_seed42`.
- **Vento, residualità, coupling, Weather QC e pesatura per area**: su `val` (unico split di model selection) reintrodurre `wind` (`0.727`), forzare `coupling_01` (`0.732`), togliere la residualità (`0.721`) o usare la pesatura piena `area_weight_10` (`0.727`) peggiora chiaramente il riferimento `residual_mlp_seed42` (`0.704`, `CRPS 0.0237`), mentre `no_area_weight` (`0.710`, pesatura temperata `γ = 0.5` sostanzialmente neutra entro la std 3-seed `±0.007`) e `no_weather_qc` / `weather_qc_clip` (`0.705`, [`docs/weather_qc.md`](docs/weather_qc.md)) risultano sostanzialmente neutri. Sui test split `γ = 0.5` non migliora la MASE rispetto a `γ = 0` (ablation a singolo seed, §2.4), e `γ = 1.0` è l'unico valore chiaramente peggiore anche sulle viste spazio-temporali (§2.6).
- **Gating GLU nel Transformer (verificato anche post-CQR)**: su `F = 27` `use_gating: true` migliora la MASE su **tutti e 4 gli split** (`val 0.698` vs `0.711`, `id 0.767` vs `0.781`, `ood_s 0.757` vs `0.769`, `ood_t 0.806` vs `0.810`, con IC 95% oltre zero su `id` e `ood_s`) e il CRPS post-CQR su `val`/`id`/`ood_s` (`0.0235/0.0322/0.0425` vs `0.0240/0.0327/0.0429`), mentre `no_gating` ha intervalli leggermente più larghi (`+0.6/+1.8` pp post-CQR).
- **Scomposizione dell'ensemble (multi-seed vs multi-architettura su `F = 27`)**: a parità di modelli su singolo seed, la diversità architetturale (`ens_multiarch_seed42+cqr` a 3 modelli e `ens_multiarch4_seed42+cqr` a 4 modelli con `gbdt`: `MASE` `0.727 / 0.723 / 0.757`, `val 0.681`) supera nettamente tutti gli ensemble mono-architettura a 3 seed su tutti e 4 gli split (`0.745–0.760` `id`, `0.742–0.768` `ood_s`, `0.768–0.782` `ood_t`); combinare i due effetti nelle 4 famiglie × 3 seed (`ensemble_4arch+cqr`, 12 modelli) produce il miglior risultato complessivo su tutti i test split (`0.728 / 0.725 / 0.753`, `CRPS 0.0303 / 0.0402 / 0.0332`).

---

## 9. Punti aperti

- [x] **Allineamento protocollo docenti (31 aree `crop >= 60%`, 80/20 val)**: implementato via `configs/train_crop60_tiles.txt` e `data.val_fraction: 0.20` in `config.yaml`, lasciando invariati `id`, `ood_s`, `ood_t` e futuri test split.
- [x] **Metriche ufficiali (`src/metrics.py`)**: integrato lo script fornito dai docenti (MASE sullo stesso split per NDVI/GNDVI/EVI con persistenza = 1.000, Pinball media sui 3 quantili, CRPS trapezoidale su `[0.1, 0.5, 0.9]`).
- [x] **EDA e Domain EDA aggiornate sul train filtrato**: `python -m src.eda` e `python -m src.domain_eda` rieseguiti sulle 31 aree (`55.298` finestre).
- [x] **Training multi-seed (`42/43/44`) e valutazione finale**: completati `persistence`, `probabilistic_persistence`, `residual_mlp`, `gru_encdec`, `transformer`, `gbdt` (12 modelli), CQR su `val` ed `ensemble_4arch+cqr`.
- [x] **Versioni di Python e delle librerie**: `requirements.txt` e suite di **202 unit test** verdi (`python -m unittest discover tests`), incluso supporto `--split-dir`, bundle pre-addestrato `main.py test <dataset_path>` e test su `QuantileGBDTModel`.
- [x] **Suite di ablation sulle 31 aree**: completate le varianti su `residual_mlp` (incluso Weather QC in [`docs/weather_qc.md`](docs/weather_qc.md)) + gating GLU su `transformer` + analisi CQR/ensemble in [`docs/ablations.md`](docs/ablations.md) (`configs/ablations_crop60/`); verifica a 3 seed di $\gamma$ e domain features in [docs/ablations.md](docs/ablations.md) §2.6.
- [x] **Validazione interna spazio-temporale e audit anti-leakage**: partizione a 4 viste con embargo di 30 giorni, verifica `PASS` su `80/20` e `4-viste`, e benchmark end-to-end su `val_spatial`/`val_temporal`/`val_combined` in [`docs/spatiotemporal_validation.md`](docs/spatiotemporal_validation.md).
- [x] **Error analysis finale** per regime, giorni effettivi, indice, stagione e vista per singola area su `ood_s` ([docs/error_analysis.md](docs/error_analysis.md)), **CQR per fasce di giorni** integrato come `--cqr-by-days` ([docs/cqr_days.md](docs/cqr_days.md)) e **intervalli di confidenza bootstrap per area** ([docs/bootstrap_ci.md](docs/bootstrap_ci.md)).
- [ ] Preparazione delle **slide `.pptx`** (12 minuti).
