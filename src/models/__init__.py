"""Registro dei modelli e factory `build_model`.

Tutto il resto del progetto (training, valutazione) crea i modelli solo da qui:

    from src.models import build_model
    model = build_model(cfg)            # legge model.name e model.params da config.yaml
    preds = model(batch)                # (B, 3, 3, 3)

Per aggiungere un nuovo modello basta implementarlo in src/models/ e
registrarlo in MODEL_REGISTRY: training ed eval non vanno modificati.
"""

from __future__ import annotations

from typing import Any, Mapping

from torch import nn

from src.contract import (
    DOMAIN_CHLOROPHYLL_FEATURES,
    DOMAIN_FEATURE_NAMES,
    FEATURE_NAMES,
    TARGET_HISTORY_FEATURES,
)
from src.models.baselines import PersistenceModel, ProbabilisticPersistenceModel, ResidualMLPBaseline
from src.models.gbdt import QuantileGBDTModel
from src.models.rnn import EncoderDecoderGRU
from src.models.transformer import CrossAttentionForecaster

# Nome usato in config.yaml (model.name) -> classe del modello.
MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "persistence": PersistenceModel,
    "probabilistic_persistence": ProbabilisticPersistenceModel,
    "residual_mlp": ResidualMLPBaseline,
    "gru_encdec": EncoderDecoderGRU,
    "transformer": CrossAttentionForecaster,
    "gbdt": QuantileGBDTModel,
}


def infer_num_features(cfg: Mapping[str, Any]) -> int:
    """Numero di feature F che il modello riceverà dati `drop_features` e `domain_features`.

    Di default F = 21 + len(domain_features) - len(set(drop_features)).
    Un nome sconosciuto o duplicato produce un errore esplicito.
    """
    prep = cfg.get("preprocessing") or {}
    drop = list(prep.get("drop_features") or [])
    unknown = [name for name in drop if name not in FEATURE_NAMES]
    if unknown:
        raise ValueError(f"drop_features contiene feature sconosciute: {unknown}.")

    domain = list(prep.get("domain_features") or [])
    unknown_dom = [name for name in domain if name not in DOMAIN_FEATURE_NAMES]
    if unknown_dom:
        raise ValueError(f"domain_features contiene feature sconosciute: {unknown_dom}.")
    if len(set(domain)) != len(domain):
        raise ValueError(f"domain_features contiene duplicati: {domain}.")

    total = len(FEATURE_NAMES) - len(set(drop)) + len(domain)
    if total <= 0:
        raise ValueError("Il numero totale di feature F deve essere positivo.")
    return total


def infer_target_history_indices(cfg: Mapping[str, Any]) -> tuple[int, ...]:
    """Indici 0-based delle 3 colonne `[NDVI, GNDVI, EVI]` in `batch['history']`.

    Quando `preprocessing.domain_features` è attivo (F = 28 con 21 base, F = 27 senza `wind`),
    le 7 feature di dominio sono appese in fondo, quindi i 3 indici restano alle posizioni
    `(18, 19, 20)` (oppure `(17, 18, 19)` se `drop_features` rimuove `wind`).
    Restituisce `()` se una delle 3 colonne storiche è stata rimossa in ablation.
    """
    prep = cfg.get("preprocessing") or {}
    dropped = set(prep.get("drop_features") or [])
    kept_base = [name for name in FEATURE_NAMES if name not in dropped]
    indices = tuple(kept_base.index(name) for name in TARGET_HISTORY_FEATURES if name in kept_base)
    return indices if len(indices) == len(TARGET_HISTORY_FEATURES) else ()


def infer_future_feature_indices(cfg: Mapping[str, Any]) -> tuple[int, ...]:
    """Indici 0-based delle colonne potenzialmente osservate in `batch['future']`.

    Esclude le 3 colonne target storiche e le 2 feature bio-ottiche di clorofilla
    (`ci_green_clear_sky`, `green_red_ratio_clear_sky`), che per contratto sono
    sempre mascherate al 100% in `future`. Usato da `QuantileGBDTModel`.
    """
    prep = cfg.get("preprocessing") or {}
    dropped = set(prep.get("drop_features") or [])
    kept_base = [name for name in FEATURE_NAMES if name not in dropped]
    domain = [str(f) for f in (prep.get("domain_features") or [])]
    all_names = kept_base + domain
    always_masked = set(TARGET_HISTORY_FEATURES) | set(DOMAIN_CHLOROPHYLL_FEATURES)
    return tuple(i for i, name in enumerate(all_names) if name not in always_masked)


def build_model(cfg: Mapping[str, Any], num_features: int | None = None) -> nn.Module:
    """Crea il modello indicato in config.yaml.

    Legge `model.name` (chiave di MODEL_REGISTRY) e i parametri del blocco
    `model.params.<name>`: i blocchi degli altri modelli vengono ignorati, così
    per cambiare modello basta cambiare `model.name`.

    Args:
        cfg: configurazione letta con load_config().
        num_features: numero di feature del batch. Se None viene ricavato da
            `preprocessing.drop_features` con infer_num_features().
    """
    model_cfg = cfg.get("model") or {}
    name = model_cfg.get("name")
    if not name:
        raise ValueError(f"model.name non impostato in config.yaml. Disponibili: {sorted(MODEL_REGISTRY)}.")
    name = str(name).lower()
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Modello sconosciuto: {name!r}. Disponibili: {sorted(MODEL_REGISTRY)}.")

    if num_features is None:
        num_features = infer_num_features(cfg)

    params = dict((model_cfg.get("params") or {}).get(name) or {})
    if name not in ("persistence", "probabilistic_persistence") and "target_col_indices" not in params:
        params["target_col_indices"] = infer_target_history_indices(cfg)
    if name == "gbdt" and "future_col_indices" not in params:
        fut_idx = infer_future_feature_indices(cfg)
        if fut_idx and all(i < num_features for i in fut_idx):
            params["future_col_indices"] = fut_idx
    if name in ("probabilistic_persistence", "gbdt") and "quantiles" not in params:
        task_q = (cfg.get("task") or {}).get("quantiles")
        if task_q is not None:
            params["quantiles"] = tuple(task_q)
    try:
        return MODEL_REGISTRY[name](num_features=num_features, **params)
    except TypeError as exc:
        # Tipicamente un parametro scritto male in config.yaml.
        raise ValueError(f"Parametri non validi per il modello {name!r}: {exc}") from exc


__all__ = [
    "CrossAttentionForecaster",
    "EncoderDecoderGRU",
    "MODEL_REGISTRY",
    "PersistenceModel",
    "ProbabilisticPersistenceModel",
    "QuantileGBDTModel",
    "ResidualMLPBaseline",
    "build_model",
    "infer_future_feature_indices",
    "infer_num_features",
    "infer_target_history_indices",
]
