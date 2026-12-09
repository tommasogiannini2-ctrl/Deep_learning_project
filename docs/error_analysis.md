# Analisi degli errori dell’ensemble finale

L’ensemble `ensemble_4arch+cqr` combina dodici modelli (4 architetture × 3 seed: `residual_mlp`, `gru_encdec`, `transformer`, `gbdt`). L’analisi usa le predizioni salvate in `runs/eval_summary_4arch/ensemble_4arch` sui tre split di test e confronta gli intervalli prima e dopo CQR, calibrata sulla validazione interna (`val`). Il MAE misura l’errore della mediana sulla scala originale. Il bias è la media della mediana prevista meno il valore osservato. I conteggi per indice rappresentano coppie finestra–acquisizione con target valido. Tutti i valori sono nel [CSV con conteggi e metriche](figures/error_analysis/metriche_per_gruppo.csv).

## Accuratezza e copertura per split

| Split | MAE NDVI | MAE GNDVI | MAE EVI | MASE media | Copertura media q10–q90 prima → dopo CQR |
|---|---:|---:|---:|---:|---:|
| `id` | 0,0554 | 0,0438 | 0,0524 | 0,728 | 76,0% → 78,0% |
| `ood_s` | 0,0706 | 0,0571 | 0,0727 | 0,725 | 73,0% → 75,0% |
| `ood_t` | 0,0593 | 0,0481 | 0,0575 | 0,753 | 73,6% → 75,6% |

Il GNDVI ha il MAE più basso su tutti gli split. Nelle regioni inedite (`ood_s`), l’EVI ha il MAE più alto (0,0727) e il GNDVI la copertura più bassa (73,1%). L’errore assoluto è maggiore su `ood_s` per tutti gli indici. La MASE, relativa alla persistenza, è invece più alta su `ood_t` (dove però migliora di −0,009 rispetto all’ensemble a 3 architetture neurali grazie all’apporto del GBDT). La copertura media su `val`, dove si stima CQR, è 80,2%.

## Giorni effettivi di anticipo

Su `ood_s`, tra 1–7 giorni e 29 giorni o più, il MAE del NDVI passa da 0,0501 a 0,1098 e la copertura dal 76,1% al 72,1%. L’errore cresce anche a parità di passo. Alla terza acquisizione passa da 0,0642 nella fascia 15–21 giorni (13.402 target, copertura 80,1%) a 0,1101 nella fascia 29+ (8.333 target, copertura 72,9%). Su `ood_t`, alla terza acquisizione, la copertura scende dal 80,0% al 71,2% nelle stesse fasce (MAE 0,0557 → 0,1025). Le fasce confrontano gruppi osservati che possono differire anche per stagione e area.

![Errore e copertura per giorni di anticipo](figures/error_analysis/errore_per_orizzonte.png)

La coda degli orizzonti è molto più lunga nei test che in `val`. Sui target NDVI validi il 95° percentile dei giorni da $t_0$ è 25 su `val`, 35 su `id` e `ood_t` e 40 su `ood_s`. Oltre i 35 giorni ci sono 306 target su `val` e 5.414 su `ood_s`. Su `val` stessa la copertura dopo CQR è 81,6% a 1–7 giorni e 73,5% a 29+ giorni (media sui 3 indici; 72,4% sul solo NDVI): l’offset unico per passo compensa le fasce brevi con quelle lunghe. Un offset per fascia di giorni porta la copertura 29+ al 76,5% su `ood_s` e al 74,9% su `ood_t` (media dei tre indici), con interval score e CRPS migliori: vedi [CQR condizionato sui giorni](cqr_days.md).

### Confronto a parità di giorni tra `id` e `ood_s`

La tabella confronta i due split nella stessa fascia di giorni effettivi (NDVI, dopo CQR). La persistenza è valutata sugli stessi target.

| Giorni da $t_0$ | MAE `id` | MAE `ood_s` | MAE persistenza `id` | MAE persistenza `ood_s` | MASE `id` | MASE `ood_s` | Copertura `id` | Copertura `ood_s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1–7 | 0,0386 | 0,0501 | 0,0506 | 0,0639 | 0,763 | 0,784 | 78,2% | 76,1% |
| 8–14 | 0,0462 | 0,0574 | 0,0636 | 0,0752 | 0,727 | 0,764 | 78,9% | 77,1% |
| 15–21 | 0,0576 | 0,0699 | 0,0757 | 0,0946 | 0,761 | 0,739 | 79,7% | 76,6% |
| 22–28 | 0,0781 | 0,0840 | 0,0979 | 0,1183 | 0,798 | 0,710 | 75,4% | 75,3% |
| 29+ | 0,0886 | 0,1098 | 0,1280 | 0,1531 | 0,692 | 0,717 | 76,2% | 72,1% |

A parità di giorni il MAE di `ood_s` resta più alto dell’8–30%, quindi l’orizzonte non spiega da solo il divario. Anche la persistenza peggiora in misura simile (+18–26%), e la MASE complessiva del NDVI è quasi uguale (0,746 su `id`, 0,741 su `ood_s`). Le regioni inedite sono più variabili, ma il vantaggio relativo sulla persistenza si mantiene. Sulla copertura, invece, il divario è piccolo fino a 28 giorni e cresce nella fascia 29+ (76,2% contro 72,1%), dove `ood_s` ha anche orizzonti più lunghi (mediana 35 giorni in entrambi, ma 2.479 target oltre i 45 giorni su `ood_s` contro 100 su `id`). GNDVI ed EVI mostrano un andamento simile, con un divario di MAE più ampio per l’EVI. Le fasce non controllano stagione, clima e copertura del suolo, che differiscono tra i due split.

## Stato iniziale e cali osservati

Su `ood_s` il MAE del NDVI va da 0,0607 quando l’ultima osservazione è sotto 0,30 a 0,0789 quando è almeno 0,72. Le quattro fasce riprendono le soglie della [Domain EDA](domain_eda.md) sul train.

I cali del NDVI superiori a 0,20 rispetto all’ultima osservazione sono selezionati a posteriori, cioè usando il valore osservato. In `ood_s` sono il 5,7% dei target NDVI (4.398 su 76.728) e contribuiscono al 19,2% della somma degli errori assoluti NDVI. In questi casi il bias è +0,2341 e il valore osservato cade sotto q10 nel 65,1% dei casi. In `ood_t` questo accade nel 73,3% di 769 target con un calo di questa entità (bias +0,2303). Poiché la selezione dipende dall’esito, queste percentuali non misurano l’accuratezza complessiva del modello. Indicano che i cali bruschi, ad esempio per sfalcio o stress improvviso, non sono anticipati dagli input e restano in gran parte fuori dall’intervallo previsto.

![Errore NDVI per stato iniziale e cali osservati](figures/error_analysis/errori_ndvi.png)

## Stagione

Le stagioni sono assegnate usando la data di fine storico $t_0$. L’inverno di `ood_s` ha il MAE stagionale più alto e la copertura più bassa per tutti e tre gli indici. Per il NDVI, il MAE è 0,1043 e la copertura 66,8% su 4.572 target. Nell’estate 2022 di `ood_t`, tutti e tre gli indici hanno MAE inferiore e copertura superiore all’estate 2021. Per il NDVI, il MAE scende da 0,0489 a 0,0425 e la copertura sale dal 78,4% all’82,1% (4.236 e 4.527 target). Il confronto è descrittivo e include finestre con diversi orizzonti effettivi.

## Vista per area su `ood_s`

Su `ood_s` le 50 aree corrispondono a fasce di latitudine da 0,5° (`36.25°N`–`60.75°N`). L’ensemble batte la persistenza in **tutte e 50 le aree** (`MASE < 1,0`, mediana tra aree `0,739`, scarto interquartile `0,715–0,790`). I dati completi sono nel [CSV per area](figures/area_analysis/metriche_per_area.csv) e nel [CSV per fascia latitudinale](figures/area_analysis/metriche_per_fascia_latitudine.csv).

![Profilo latitudinale su ood_s](figures/area_analysis/errore_per_latitudine_ood_s.png)

Aggregando le aree in cinque fasce latitudinali emergono due regimi distinti agli estremi:

| Fascia latitudinale | Aree | Finestre (%) | MAE | MAE persistenza | MASE | CRPS | Copertura 80% |
|---|---:|---:|---:|---:|---:|---:|---:|
| `36–41,75°N` (Sud) | 12 | 4.212 (16,5%) | 0,0346 | 0,0434 | 0,796 | 0,0211 | 80,2% |
| `42–47,75°N` (Centro-Sud) | 12 | 6.636 (25,9%) | 0,0641 | 0,0866 | 0,740 | 0,0390 | 75,4% |
| `48–54,75°N` (Temperata) | 14 | 12.322 (48,2%) | 0,0733 | 0,1043 | 0,701 | 0,0437 | 74,7% |
| `55–57,75°N` (Nord) | 6 | 1.829 (7,2%) | 0,0863 | 0,1194 | 0,720 | 0,0513 | 69,4% |
| `≥58°N` (Boreale) | 6 | 577 (2,3%) | 0,1342 | 0,1582 | 0,849 | 0,0827 | 55,4% |

- **Estremo boreale (`≥58°N`, solo 2,3% delle finestre):** qui si concentra il degrado OOD reale, con MAE più alto (`0,1342`), MASE `0,849` e copertura scesa al `55,4%`.
- **Estremo meridionale (`36–41,75°N`):** il MAE assoluto è il più basso (`0,0346`) e la copertura raggiunge l’`80,2%`, ma la MASE sale a `0,796` per effetto del denominatore ridotto (la persistenza ha MAE `0,0434`).
- **Fascia temperata centrale (`48–54,75°N`, 48,2% delle finestre):** ottiene la MASE migliore (`0,701`), pur con copertura al `74,7%`.

Le cinque aree con MASE peggiore e migliore confermano che il limite principale si concentra nelle alte latitudini poco rappresentate (con un contributo locale delle tile più aride meridionali a persistenza bassissima):

| Peggiori 5 aree | Fin. | MAE | Pers. | MASE | Cop. 80% | Migliori 5 aree | Fin. | MAE | Pers. | MASE | Cop. 80% |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `59.75` | 23 | 0,1106 | 0,1211 | 0,917 | 50,7% | `50.75` | 1.072 | 0,0736 | 0,1133 | 0,649 | 76,4% |
| `60.25` | 96 | 0,0982 | 0,1090 | 0,901 | 60,1% | `49.25` | 1.037 | 0,0746 | 0,1120 | 0,665 | 73,2% |
| `37.25` | 692 | 0,0386 | 0,0429 | 0,901 | 76,5% | `53.75` | 1.008 | 0,0711 | 0,1056 | 0,672 | 76,0% |
| `58.75` | 120 | 0,1488 | 0,1664 | 0,896 | 55,6% | `51.75` | 671 | 0,0665 | 0,0966 | 0,686 | 78,4% |
| `37.75` | 694 | 0,0336 | 0,0406 | 0,828 | 81,8% | `52.25` | 895 | 0,0704 | 0,1015 | 0,692 | 77,2% |

## Limiti

- I gruppi sono osservazionali: fasce di giorni, stagioni e regimi possono differire anche per area e clima.
- Gli intervalli di confidenza bootstrap sulle metriche complessive e sui confronti sono in [bootstrap_ci.md](bootstrap_ci.md).
- Su `ood_s` le aree salvate rappresentano bande latitudinali di 0,5° (`36.25`–`60.75`), non singole tile MGRS come in `train`/`val`/`id`/`ood_t`.
- L’analisi riguarda solo l’ensemble finale (`ensemble_4arch+cqr`). Il confronto tra architetture è in [ablations.md](ablations.md).

## Riproduzione

Eseguire i comandi dalla radice del progetto dopo `main.py eval ... --ensemble --calibrate-cqr --save-preds` (vedi README). Il primo comando rigenera i file in `docs/figures/error_analysis/`, il secondo la stessa analisi sulle predizioni senza CQR, il terzo la vista per singola area su `ood_s`.

```bash
python -m src.error_analysis runs/eval_summary_4arch/ensemble_4arch --output-dir docs/figures/error_analysis
python -m src.error_analysis runs/eval_summary_4arch/ensemble_4arch --raw --output-dir runs/eval_summary_4arch/ensemble_4arch/error_analysis_raw
python -m src.area_analysis runs/eval_summary_4arch/ensemble_4arch --split ood_s --output-dir docs/figures/area_analysis
```
