# Intervalli di confidenza bootstrap per area

Le finestre della stessa area geografica condividono suolo, clima e calendario fenologico, quindi non sono indipendenti. Per stimare l’incertezza sulle metriche principali e sui confronti tra modelli si usa un cluster bootstrap per area (`B = 2000` repliche, intervalli al 95% ai percentili 2,5°–97,5°): `80` aree su `id` e `ood_t`, `50` su `ood_s`. I confronti tra due modelli sono appaiati sulle stesse aree estratte in ogni replica; gli offset CQR restano fissati su `val`. I valori completi sono nel [CSV dei risultati](figures/bootstrap_ci/bootstrap_ci.csv).

## Risultati principali dell’ensemble finale

Metriche di `ensemble_4arch+cqr` (4 famiglie × 3 seed = 12 modelli, media sui tre indici) e differenza appaiata rispetto a `probabilistic_persistence` (non calibrata con CQR, come nella tabella del README):

| Split | MASE (IC 95%) | CRPS (IC 95%) | Copertura 80% (IC 95%) | Δ MASE vs persistenza | Δ CRPS vs persistenza | Δ Copertura vs persistenza |
|---|---:|---:|---:|---:|---:|---:|
| `id` *(80 aree)* | 0,728 [0,701; 0,757] | 0,0303 [0,0283; 0,0325] | 78,0% [76,5%; 79,5%] | **−0,271** [−0,299; −0,242] | **−0,0143** [−0,0163; −0,0124] | **+3,9** [+2,2; +5,7] pp |
| `ood_s` *(50 aree)* | 0,725 [0,712; 0,741] | 0,0402 [0,0374; 0,0427] | 75,0% [74,0%; 75,9%] | **−0,275** [−0,289; −0,260] | **−0,0196** [−0,0214; −0,0175] | **+8,0** [+5,3; +10,3] pp |
| `ood_t` *(80 aree)* | 0,753 [0,731; 0,776] | 0,0332 [0,0306; 0,0361] | 75,6% [74,0%; 77,1%] | **−0,247** [−0,268; −0,224] | **−0,0137** [−0,0153; −0,0123] | **+2,3** [+0,8; +4,0] pp |

Tutti gli intervalli di differenza rispetto a `probabilistic_persistence` escludono lo zero su tutti gli split e su tutte e tre le metriche.

## Guadagno da ensemble, diversità architetturale e scelta dell’architettura

Tutti i modelli in questa sezione includono la calibrazione CQR stimata su `val`. I confronti riportano Δ MASE (valori negativi favoriscono il primo modello):

| Confronto | `id` Δ MASE (IC 95%) | `ood_s` Δ MASE (IC 95%) | `ood_t` Δ MASE (IC 95%) |
|---|---:|---:|---:|
| `ensemble_4arch` − `ensemble_3seeds` | **−0,004** [−0,007; −0,001] | −0,001 [−0,003; +0,001] | **−0,009** [−0,012; −0,006] |
| `ensemble_4arch` − `ens_mlp_3seeds` | **−0,020** [−0,027; −0,014] | **−0,021** [−0,026; −0,016] | **−0,025** [−0,032; −0,019] |
| `ensemble_4arch` − `ens_gru_3seeds` | **−0,018** [−0,024; −0,012] | **−0,020** [−0,023; −0,018] | **−0,015** [−0,021; −0,010] |
| `ensemble_4arch` − `ens_transformer_3seeds` | **−0,017** [−0,024; −0,009] | **−0,017** [−0,021; −0,012] | **−0,029** [−0,034; −0,023] |
| `ensemble_4arch` − `ens_gbdt_3seeds` | **−0,031** [−0,041; −0,022] | **−0,043** [−0,049; −0,036] | **−0,021** [−0,029; −0,013] |
| `ens_multiarch4_seed42` − `ens_mlp_3seeds` | **−0,021** [−0,028; −0,015] | **−0,023** [−0,027; −0,019] | **−0,021** [−0,027; −0,016] |
| `ens_multiarch4_seed42` − `ens_gru_3seeds` | **−0,019** [−0,025; −0,012] | **−0,023** [−0,027; −0,019] | **−0,011** [−0,018; −0,005] |
| `ens_multiarch4_seed42` − `ens_transformer_3seeds` | **−0,018** [−0,025; −0,010] | **−0,019** [−0,024; −0,014] | **−0,025** [−0,031; −0,019] |
| `ens_multiarch4_seed42` − `ens_gbdt_3seeds` | **−0,032** [−0,043; −0,022] | **−0,045** [−0,051; −0,038] | **−0,017** [−0,025; −0,009] |
| `ensemble_3seeds` − `ens_mlp_3seeds` | **−0,016** [−0,023; −0,010] | **−0,019** [−0,024; −0,014] | **−0,016** [−0,022; −0,011] |
| `ensemble_3seeds` − `ens_gru_3seeds` | **−0,014** [−0,019; −0,009] | **−0,019** [−0,022; −0,016] | **−0,006** [−0,011; −0,001] |
| `ensemble_3seeds` − `ens_transformer_3seeds` | **−0,013** [−0,018; −0,007] | **−0,015** [−0,019; −0,012] | **−0,020** [−0,024; −0,016] |
| `ens_multiarch_seed42` − `ens_mlp_3seeds` | **−0,014** [−0,021; −0,007] | **−0,018** [−0,021; −0,014] | **−0,008** [−0,012; −0,003] |
| `ens_multiarch_seed42` − `ens_gru_3seeds` | **−0,011** [−0,018; −0,006] | **−0,018** [−0,023; −0,013] | +0,002 [−0,004; +0,009] |
| `ens_multiarch_seed42` − `ens_transformer_3seeds` | **−0,011** [−0,017; −0,004] | **−0,014** [−0,018; −0,010] | **−0,011** [−0,016; −0,007] |
| `ens_transformer_3seeds` − `ens_mlp_3seeds` | −0,004 [−0,014; +0,007] | −0,004 [−0,010; +0,003] | +0,004 [−0,004; +0,011] |
| `ens_gru_3seeds` − `ens_mlp_3seeds` | −0,003 [−0,012; +0,008] | −0,000 [−0,007; +0,007] | **−0,010** [−0,019; −0,000] |
| `ens_gbdt_3seeds` − `ens_mlp_3seeds` | +0,011 [−0,001; +0,023] | **+0,022** [+0,013; +0,030] | −0,004 [−0,016; +0,007] |

In grassetto i casi il cui IC al 95% esclude lo zero.

- **Contributo del 4° paradigma (`ensemble_4arch` vs `ensemble_3seeds`)**: integrare `gbdt` nell’ensemble riduce significativamente `MASE` su `id` (`−0,004`) e soprattutto su `ood_t` (`−0,009` [−0,012; −0,006], con `CRPS` `−0,0004` e copertura `+0,29` pp), riduce significativamente il `CRPS` anche su `ood_s` (`−0,0001` [−0,0002; −0,0000]), e batte significativamente tutti e 4 gli ensemble mono-architettura a 3 seed su **tutti gli split**.
- **Diversità architetturale (4 modelli vs 3 modelli)**: `ens_multiarch4_seed42+cqr` (un seed × 4 architetture) supera significativamente **ogni** ensemble mono-architettura a 3 seed su tutti e tre gli split di test, incluso `ens_gru_3seeds` su `ood_t` (`−0,011`).
- **Singole architetture a confronto**: tra le reti neurali su `id` e `ood_s` nessuna differenza in MASE esclude lo zero, mentre su `ood_t` `ens_gru_3seeds+cqr` supera `ens_mlp_3seeds+cqr` (`−0,010`); `ens_gbdt_3seeds+cqr` eguaglia le reti neurali su `ood_t` (con copertura significativamente superiore all’MLP: `+1,6` pp [+0,7; +2,6]), ma resta dietro l’MLP su `ood_s` (`+0,022` MASE, `−3,1` pp copertura).

## Ablazioni (`F = 27`) e variabilità tra seed

Il bootstrap sui test misura l’incertezza campionaria sulle aree a pesi fissati, non la varianza dovuta al seed di addestramento. Per distinguere i due effetti, la tabella affianca alle sette ablazioni (`F = 27`, `seed 42`, pre-CQR) lo scarto osservato tra i tre seed sui modelli finali (`43 − 42` e `44 − 42`, pre-CQR):

| Variante − riferimento | `id` Δ MASE (IC 95%) | `ood_s` Δ MASE (IC 95%) | `ood_t` Δ MASE (IC 95%) | Effetto principale |
|---|---|---|---|---|
| `abl_mlp_no_future_meteo` − `mlp_42` | **+0,044** [+0,029; +0,058] | +0,013 [−0,004; +0,029] | **+0,021** [+0,006; +0,033] | Peggioramento netto ovunque (`CRPS ood_s` **+0,0019** [+0,0008; +0,0029]) |
| `abl_mlp_no_domain_no_trends` − `mlp_42` | **+0,028** [+0,019; +0,037] | **−0,015** [−0,029; −0,001] | +0,005 [−0,005; +0,015] | Netto peggioramento su `id`; su `ood_s` riflette il trade-off di `domain_features` |
| `abl_mlp_no_delta_t` − `mlp_42` | **+0,014** [+0,007; +0,021] | +0,000 [−0,010; +0,011] | −0,002 [−0,012; +0,007] | Peggioramento netto su `id` (e `val` +0,028); su OOD neutro entro varianza del seed |
| `abl_mlp_with_wind` − `mlp_42` | **+0,010** [+0,001; +0,018] | −0,011 [−0,026; +0,003] | **−0,019** [−0,031; −0,007] | Peggiora `id` (e `val` +0,022); su OOD entro spread del seed `42` |
| `abl_mlp_no_residual` − `mlp_42` | +0,006 [−0,004; +0,015] | **−0,020** [−0,035; −0,005] | **−0,014** [−0,025; −0,004] | Neutro su `id`; scarto su OOD entro la varianza tra seed di `residual_mlp_seed42` |
| `abl_mlp_coupling_01` − `mlp_42` | +0,005 [−0,004; +0,015] | −0,013 [−0,027; +0,001] | **−0,015** [−0,027; −0,004] | Peggiora `val` (+0,027); su test neutro rispetto allo spread del seed |
| `abl_transformer_no_gating` − `trf_42` | **+0,014** [+0,003; +0,024] | **+0,012** [+0,007; +0,016] | +0,003 [−0,005; +0,012] | Rimuovere il gating GLU peggiora significativamente `id` e `ood_s` |
| *Riferimento seed `residual_mlp` (43/44 − 42)* | −0,006 / **−0,009** | **−0,021** / **−0,026** | **−0,020** / **−0,025** | Scarto copertura fino a `+3,7` pp |
| *Riferimento seed `gru_encdec` (43/44 − 42)* | **+0,010** / +0,007 | **+0,021** / +0,010 | **+0,010** / +0,004 | Scarto copertura fino a `+4,5` pp |
| *Riferimento seed `transformer` (43/44 − 42)* | −0,004 / +0,002 | **+0,008** / **+0,010** | **−0,013** / **−0,009** | Scarto copertura fino a `+5,2` pp |
| *Riferimento seed `gbdt` (43/44 − 42)* | +0,000 / −0,001 | +0,000 / +0,000 | +0,000 / +0,001 | Scarto copertura fino a `+0,4` pp |

- **Effetti solidi oltre l'incertezza:** su `id`, rimuovere `future_meteo` (`+0,044`), `domain+trends` (`+0,028`), `delta_t` (`+0,014`), includere `wind` (`+0,010`), o togliere il gating GLU nel Transformer (`+0,014`, e `+0,012` su `ood_s`) peggiora significativamente la MASE ben oltre la varianza campionaria sulle aree (mentre su `val` rimuovere `future_meteo`, `trends`, `delta_t`, `residual` o attivare `with_wind`/`coupling_01`/`area_weight_10` peggiora nettamente oltre la std 3-seed `±0,007`).
- **Attenzione allo spread tra seed su OOD:** poiché `residual_mlp_seed42` è il seed con errore OOD più alto dei tre (`seed 43/44 − 42` arriva a `−0,026` su `ood_s` e `−0,025` su `ood_t`), scarti negativi fino a `−0,020` su `ood_s`/`ood_t` per varianti addestrate sul solo `seed 42` rientrano nella variabilità stocastica del singolo seed.

## Limiti e riproduzione

- L’incertezza è calcolata a checkpoint e offset CQR fissati: non include la varianza del riaddestramento né la varianza della calibrazione su `val` (che ha solo `11` aree).
- Per riprodurre i file dopo aver esportato tutte le predizioni con `main.py eval ... --save-preds` (inclusi `gbdt_seed{42,43,44}` e i 7 checkpoint ablativi):

```bash
python -m src.bootstrap_ci --output-dir docs/figures/bootstrap_ci
```
