# CQR condizionato sui giorni effettivi

L’[analisi degli errori](error_analysis.md) mostra che la CQR attuale, con un offset per passo e indice, lascia gli intervalli troppo stretti quando l’acquisizione cade molti giorni dopo $t_0$. Questo esperimento confronta, a posteriori e senza riaddestrare, alcune calibrazioni alternative sulle stesse predizioni grezze dell’ensemble `ensemble_4arch` (`runs/eval_summary_4arch/ensemble_4arch`). Tutti gli offset sono stimati solo su `val`.

| Metodo | Offset stimati su `val` |
|---|---|
| `grezzo` | Nessuno |
| `per_passo` | Uno per passo e indice, non negativo (CQR attuale di `main.py eval --calibrate-cqr`) |
| `per_fascia` | Uno per fascia di giorni (1–7, 8–14, 15–21, 22–28, 29+) e indice, unendo i passi; può restringere l’intervallo |
| `per_fascia_min0` | Come `per_fascia`, ma con offset non negativi |
| `scalato_gγ` | Uno per indice, moltiplicato per (giorni / 10)^γ, con γ = 0,5, 1 e γ stimato su `val` (0,53) |

L’interval score (Winkler) somma l’ampiezza dell’intervallo e una penalità 2/α = 10 volte la distanza delle osservazioni che cadono fuori. Più basso è migliore. Le metriche sono medie sui tre indici. La mediana non cambia, quindi MAE e MASE restano identici.

## Copertura q10–q90 per fascia di giorni

| Split | Metodo | Tutti | 1–7 | 8–14 | 15–21 | 22–28 | 29+ | 36+ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `val` | `per_passo` | 80,2% | 81,6% | 80,4% | 80,1% | 76,7% | 73,5% | 67,1% |
| `val` | `per_fascia_min0` | 80,4% | 81,6% | 80,0% | 80,0% | 80,1% | 80,1% | 74,3% |
| `id` | `per_passo` | 78,0% | 78,5% | 79,0% | 78,6% | 74,3% | 75,6% | 71,7% |
| `id` | `per_fascia_min0` | 79,0% | 78,5% | 78,8% | 79,3% | 77,2% | 81,0% | 77,8% |
| `ood_s` | `per_passo` | 75,0% | 75,6% | 76,4% | 75,8% | 74,2% | 70,9% | 68,2% |
| `ood_s` | `per_fascia_min0` | 76,4% | 75,6% | 76,5% | 76,5% | 77,4% | 76,5% | 73,4% |
| `ood_t` | `per_passo` | 75,6% | 76,4% | 77,5% | 76,3% | 73,0% | 68,8% | 64,3% |
| `ood_t` | `per_fascia_min0` | 76,7% | 76,4% | 77,5% | 76,8% | 76,7% | 74,9% | 70,3% |

Nella fascia 29+ la copertura sale di 5,6 punti su `ood_s` e di 6,1 su `ood_t`. Sul NDVI di `ood_s` passa da 72,1% a 78,5%. Le fasce brevi restano quasi invariate.

## Interval score, CRPS e ampiezza

| Split | Metodo | Interval score | CRPS | Ampiezza media |
|---|---|---:|---:|---:|
| `id` | `per_passo` | 0,2527 | 0,03031 | 0,1417 |
| `id` | `per_fascia_min0` | **0,2518** | **0,03028** | 0,1466 |
| `ood_s` | `per_passo` | 0,3364 | 0,04019 | 0,1740 |
| `ood_s` | `per_fascia_min0` | **0,3341** | **0,04010** | 0,1811 |
| `ood_t` | `per_passo` | 0,2810 | 0,03322 | 0,1433 |
| `ood_t` | `per_fascia_min0` | **0,2790** | **0,03314** | 0,1480 |

Gli intervalli sono più larghi del 3,3–4,1%, ma interval score e CRPS migliorano su tutti gli split di test. La copertura aggiuntiva non deriva quindi solo da intervalli più ampi: l’ampiezza viene spostata verso gli orizzonti lunghi. Le differenze di CRPS sono piccole perché la calibrazione modifica solo q10 e q90.

## Varianti scartate

- `per_fascia` consente offset negativi e restringe l’intervallo a 1–7 giorni. Su `val` raggiunge l’80,0% in ogni fascia, ma nei test la copertura a 1–7 giorni scende sotto quella attuale (74,5% contro 75,6% su `ood_s`). Le metriche complessive sono quasi uguali a `per_fascia_min0`.
- Lo scalamento continuo (`scalato_g0.50`, `scalato_g0.53`, `scalato_g1.00`) migliora poco rispetto a `per_passo`. Con γ = 1 la copertura 29+ su `ood_s` arriva al 72,5%. Gli intervalli grezzi crescono già con l’orizzonte, e un unico fattore di potenza allarga troppo a 1–7 giorni (fino all’83,9% su `val`) e troppo poco oltre i 29.

## Limiti

- Su `val` ci sono 1.320 target NDVI a 29+ giorni, ma solo 306 oltre i 35. L’offset 29+ è quindi stimato soprattutto su 29–35 giorni. Su `ood_s` 5.414 target superano i 35 giorni e lì la copertura resta al 73,4% (media sui tre indici).
- La garanzia conforme vale sotto scambiabilità tra `val` e test. Gli split OOD la violano per costruzione, quindi la copertura nominale non è garantita.
- Il numero e i confini delle fasce sono fissati a priori, uguali a quelli dell’analisi degli errori, e non sono ottimizzati sui test.
- Il metodo è valutato solo sull’ensemble finale ed è disponibile in `main.py eval` come opzione separata `--cqr-by-days` (scrive `<esperimento>+cqr_days`, `metrics_cqr_days.json` e `predictions_cqr_days_<split>.npz` con `--save-preds`, senza modificare `--calibrate-cqr`). Poiché la variante è stata scelta dopo aver analizzato gli errori sui test, i risultati ufficiali del progetto restano quelli della CQR per passo.

## Riproduzione

Servono i file `predictions_<split>.npz` senza CQR, prodotti da `main.py eval ... --ensemble --save-preds`. In alternativa è possibile applicare direttamente la variante a fascia di giorni su qualsiasi checkpoint/ensemble tramite `--cqr-by-days`.

```bash
python -m src.cqr_days runs/eval_summary_4arch/ensemble_4arch --gammas 0.5 1.0 --output-dir docs/figures/cqr_days
python main.py eval runs/residual_mlp_seed*/best.pt runs/gru_encdec_seed*/best.pt runs/transformer_seed*/best.pt runs/gbdt_seed*/best.pt --ensemble --ensemble-name ensemble_4arch --cqr-by-days --save-preds
```

Il [CSV](figures/cqr_days/cqr_per_giorni.csv) riporta, per metodo, split, indice e fascia di giorni, i conteggi, la copertura, l’ampiezza, l’interval score, il CRPS, la pinball loss e la MASE.
