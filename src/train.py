"""Ciclo di addestramento, validazione e salvataggio dei checkpoint.

Il training è disaccoppiato dai dati: `train()` accetta qualsiasi coppia di
loader che restituiscano batch conformi al contratto (docs/batch_contract.md).
Quindi funziona sia con i DataLoader veri (src/dataset.py) sia con batch
sintetici (`make_dummy_loaders`), senza cambiare una riga del ciclo.

Cosa fa `train()`:
1. fissa i seed, sceglie il device e costruisce modello e loss da config.yaml;
2. per ogni epoca: addestra sul train, misura la loss sulla validazione,
   aggiorna il learning rate, salva il modello se la validazione migliora;
3. si ferma in anticipo se la validazione non migliora per `patience` epoche
   (early stopping) e restituisce il modello con i pesi dell'epoca migliore;
4. scrive in `runs/<experiment_name>/` tre file:
     best.pt           pesi migliori + configurazione usata (vedi load_model_from_checkpoint)
     config_used.yaml  copia leggibile della configurazione
     history.json      loss di train e validazione e learning rate per epoca

Per usare un modello già addestrato (ad esempio nella valutazione):

    model, ckpt = load_model_from_checkpoint("runs/default/best.pt")
    preds = model(batch)    # (B, 3, 3, 3), quantili ordinati
"""

from __future__ import annotations

import copy
import json
import math
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import torch
import yaml
from torch import nn
from tqdm import tqdm

from src.config import PROJECT_ROOT
from src.contract import QUANTILES, make_dummy_batch, move_batch_to_device, validate_batch
from src.losses import PinballLoss, build_loss
from src.models import build_model, infer_num_features, infer_target_history_indices

# Versione del formato del checkpoint: da incrementare se cambia la struttura di best.pt.
CHECKPOINT_FORMAT_VERSION = 1

CHECKPOINT_NAME = "best.pt"
CONFIG_USED_NAME = "config_used.yaml"
HISTORY_NAME = "history.json"
SAMPLE_WEIGHT_MODES: tuple[str, ...] = ("none", "area", "climate")


# =============================================================================
# 1. Riproducibilità e device
# =============================================================================


def set_seed(seed: int) -> None:
    """Fissa i generatori casuali di Python, NumPy e PyTorch.

    Con lo stesso seed (e gli stessi dati) due addestramenti producono le stesse
    loss: inizializzazione dei pesi e dropout dipendono dal generatore di PyTorch.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _mps_available() -> bool:
    """True se è disponibile la GPU Apple Silicon (MPS su macOS)."""
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def resolve_device(name: str = "auto") -> torch.device:
    """Traduce `training.device` di config.yaml: "auto" sceglie cuda -> mps -> cpu."""
    name = str(name).lower()
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if _mps_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("training.device = 'cuda' ma nessuna GPU CUDA è disponibile: usa 'auto' o 'cpu'.")
    if name == "mps" and not _mps_available():
        raise RuntimeError("training.device = 'mps' ma Apple MPS non è disponibile: usa 'auto' o 'cpu'.")
    if name not in ("cpu", "cuda", "mps"):
        raise ValueError(f"training.device deve essere 'auto', 'cpu', 'cuda' o 'mps', trovato {name!r}.")
    return torch.device(name)


# =============================================================================
# 2. Optimizer e scheduler
# =============================================================================


def build_optimizer(params: Iterable[nn.Parameter], tcfg: Mapping[str, Any]) -> torch.optim.Optimizer:
    """Crea l'optimizer indicato in `training.optimizer` (adam | adamw | sgd).

    - adamw (default): Adam con weight decay applicato direttamente ai pesi, separato
      dalle medie mobili dei gradienti: regolarizza meglio di Adam;
    - adam: come adamw ma il weight decay si mescola ai gradienti;
    - sgd: discesa del gradiente con momentum 0.9, più lento da tarare su serie temporali.
    """
    name = str(tcfg.get("optimizer", "adamw")).lower()
    lr = float(tcfg["learning_rate"])
    weight_decay = float(tcfg.get("weight_decay", 0.0))

    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"training.optimizer non supportato: {name!r}. Disponibili: adam, adamw, sgd.")


def build_scheduler(
    optimizer: torch.optim.Optimizer, tcfg: Mapping[str, Any], epochs: int
) -> torch.optim.lr_scheduler.LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau | None:
    """Crea lo scheduler del learning rate indicato in `training.scheduler`.

    - cosine (default): il learning rate scende con una curva a coseno da lr a 0
      lungo tutte le `epochs`: passi grandi all'inizio, piccoli per rifinire;
    - plateau: dimezza il learning rate (`plateau_factor`) quando la loss di
      validazione non migliora per `plateau_patience` epoche;
    - none: learning rate costante.
    """
    name = str(tcfg.get("scheduler", "cosine")).lower()
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(tcfg.get("plateau_factor", 0.5)),
            patience=int(tcfg.get("plateau_patience", 3)),
        )
    if name == "none":
        return None
    raise ValueError(f"training.scheduler non supportato: {name!r}. Disponibili: cosine, plateau, none.")


# =============================================================================
# 3. Una epoca di addestramento o valutazione
# =============================================================================


def compute_group_sample_weights(
    loader: Iterable[Mapping[str, Any]],
    group_by: str = "none",
    power: float = 0.5,
) -> dict[str, float] | None:
    """Calcola pesi temperati per gruppo (`w_g ∝ n_g^(-power)`) sul solo `train_loader`.

    Motivazione progettuale: nel train filtrato (20 aree), 3 aree generano il 51.1%
    delle finestre (rapporto max/min 32.4x). Pesare la loss per gruppo con
    `power in (0, 1]` invece di usare `WeightedRandomSampler` garantisce che ogni
    finestra venga vista esattamente una volta per epoca, senza scartare dati dalle
    aree grandi né ripetere decine di volte le aree piccole. I pesi sono normalizzati
    a media 1.0 sui campioni di training e applicati SOLO in training (la validazione
    resta sempre non pesata per confrontabilità).
    """
    mode = str(group_by).lower()
    if mode not in SAMPLE_WEIGHT_MODES:
        raise ValueError(
            f"training.sample_weight_by non valido: {group_by!r}. Validi: {SAMPLE_WEIGHT_MODES}."
        )
    gamma = float(power)
    if not math.isfinite(gamma) or gamma < 0.0 or gamma > 1.0:
        raise ValueError(
            f"training.sample_weight_power deve essere finito in [0.0, 1.0], trovato {power!r}."
        )
    if mode == "none" or gamma == 0.0:
        return None

    dataset = getattr(loader, "dataset", None)
    attr = "_areas" if mode == "area" else "_climates"
    labels_seq = getattr(dataset, attr, None) if dataset is not None else None
    if labels_seq is not None:
        counts = Counter(str(x) for x in labels_seq)
    else:
        counts = Counter()
        for batch in loader:
            counts.update(str(x) for x in batch[mode])

    if not counts:
        raise ValueError("Impossibile calcolare i pesi di gruppo su un train_loader vuoto.")

    raw = {g: float(cnt) ** (-gamma) for g, cnt in counts.items()}
    total = float(sum(counts.values()))
    weighted_total = sum(cnt * raw[g] for g, cnt in counts.items())
    scale = total / weighted_total
    return {g: raw[g] * scale for g in counts}


def _loader_len(loader: Iterable[Any]) -> int | None:
    """Restituisce il numero di batch del loader se noto, altrimenti None."""
    try:
        return len(loader)  # type: ignore[arg-type]
    except TypeError:
        return None


def run_epoch(
    model: nn.Module,
    loader: Iterable[Mapping[str, Any]],
    criterion: nn.Module,
    device: torch.device,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    grad_clip: float | None = None,
    group_weights: Mapping[str, float] | None = None,
    sample_weight_by: str = "none",
    check_contract: bool = False,
    check_delta_t_values: bool = True,
    show_progress: bool = False,
    progress_desc: str | None = None,
    overall_pbar: tqdm | None = None,
) -> float:
    """Percorre una volta il loader e restituisce la loss media.

    Con `optimizer` aggiorna i pesi (training); senza, calcola solo la loss
    (validazione, modello in modalità eval e senza gradienti: il dropout è spento).

    La media è pesata per il numero di target validi (ed eventualmente per
    `group_weights` sul solo training): l'ultimo batch, più piccolo, conta in
    proporzione ai suoi pesi validi, quindi il risultato non dipende da come i
    campioni sono divisi in batch.

    Args:
        grad_clip: se indicato, limita la norma globale del gradiente a questo
            valore prima di ogni aggiornamento (protegge da picchi su batch estremi).
        group_weights: dizionario `{gruppo: peso}` stimato sul solo `train_loader`.
        sample_weight_by: chiave del batch (`"area"` o `"climate"`) usata per i pesi.
        check_contract: se True controlla il primo batch con `validate_batch`,
            per scoprire subito dati non conformi invece di avere errori oscuri.
        check_delta_t_values: inoltrato a `validate_batch` (False quando
            `preprocessing.add_delta_t: false` in ablation).
        show_progress: se True mostra una barra tqdm ad alta risoluzione per i batch.
        progress_desc: etichetta della barra dell'epoca corrente.
        overall_pbar: barra tqdm complessiva dell'addestramento, aggiornata ad ogni batch.
    """
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_weight = 0.0
    n_batches = _loader_len(loader)
    epoch_pbar = (
        tqdm(
            total=n_batches,
            desc=progress_desc or ("train" if training else "val"),
            position=1 if overall_pbar is not None else 0,
            leave=False,
            dynamic_ncols=True,
            ascii=False,
            file=sys.stdout,
            mininterval=0.1,
            bar_format="{desc}: {percentage:5.1f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]{postfix}",
        )
        if show_progress
        else None
    )

    try:
        for i, batch in enumerate(loader):
            if check_contract and i == 0:
                validate_batch(batch, check_delta_t_values=check_delta_t_values)
            batch = move_batch_to_device(batch, device)

            sample_weights: torch.Tensor | None = None
            if group_weights is not None:
                sample_weights = torch.tensor(
                    [group_weights[str(g)] for g in batch[sample_weight_by]],
                    dtype=torch.float32,
                    device=device,
                )
                valid_per_sample = (~batch["target_mask"]).sum(dim=(1, 2)).to(sample_weights.dtype)
                batch_weight = float((sample_weights * valid_per_sample).sum().item())
            else:
                batch_weight = float((~batch["target_mask"]).sum().item())

            with torch.set_grad_enabled(training):
                preds = model(batch)
                if isinstance(criterion, PinballLoss):
                    last_obs_arg = batch["last_obs"] if criterion.coupling_weight > 0.0 else None
                    loss = criterion(
                        preds,
                        batch["target"],
                        batch["target_mask"],
                        last_obs=last_obs_arg,
                        sample_weights=sample_weights,
                    )
                else:
                    loss = criterion(preds, batch["target"], batch["target_mask"])

            # Una loss non finita significa dati o learning rate fuori controllo:
            # meglio fermarsi subito che proseguire con pesi corrotti.
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Loss non finita ({loss.item()}) al batch {i}: controlla i dati, il learning rate e il gradient clipping."
                )

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if grad_clip is not None:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            total_loss += loss.item() * batch_weight
            total_weight += batch_weight

            if epoch_pbar is not None:
                if total_weight > 0.0:
                    epoch_pbar.set_postfix(loss=f"{total_loss / total_weight:.5f}", refresh=False)
                epoch_pbar.update(1)
            if overall_pbar is not None:
                overall_pbar.update(1)
    finally:
        if epoch_pbar is not None:
            epoch_pbar.close()

    if total_weight <= 0.0:
        raise ValueError("Il loader non contiene target validi (vuoto, tutti mascherati o pesi nulli).")
    return total_loss / total_weight


# =============================================================================
# 4. Checkpoint
# =============================================================================


def save_checkpoint(
    path: str | Path,
    model_state: Mapping[str, torch.Tensor],
    cfg: Mapping[str, Any],
    num_features: int,
    best_val_loss: float,
    best_epoch: int,
    *,
    domain_stats: Mapping[str, Mapping[str, float]] | None = None,
    extra_state: torch.Tensor | None = None,
) -> None:
    """Salva best.pt: pesi e tutto ciò che serve per ricreare il modello.

    Salvare anche la configurazione, `num_features`, eventuali `domain_stats`
    stimate sul solo `train` ed eventuale `extra_state` (tensore `uint8` per
    modelli non-gradient come `gbdt`) permette di ricaricare e valutare il modello
    in qualsiasi momento con `weights_only=True` e zero leakage.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model_state_dict": dict(model_state),
        "config": copy.deepcopy(dict(cfg)),
        "num_features": int(num_features),
        "best_val_loss": float(best_val_loss),
        "best_epoch": int(best_epoch),
        "seed": int(cfg.get("seed", 42)),
    }
    if domain_stats is not None:
        payload["domain_stats"] = {
            "mean": {str(k): float(v) for k, v in domain_stats["mean"].items()},
            "var": {str(k): float(v) for k, v in domain_stats["var"].items()},
        }
    if extra_state is not None:
        payload["extra_state"] = extra_state.detach().cpu()
    torch.save(payload, path)


def load_model_from_checkpoint(
    path: str | Path, device: torch.device | str = "cpu"
) -> tuple[nn.Module, dict[str, Any]]:
    """Ricrea il modello salvato in un checkpoint, già in modalità eval.

    Usa la configurazione salvata nel checkpoint (non quella attuale di
    config.yaml), quindi l'architettura corrisponde sempre ai pesi.

    Returns:
        (model, ckpt): il modello pronto per l'inferenza e il dizionario del
        checkpoint con `config`, `num_features`, `best_val_loss`, `best_epoch`, `seed`.
    """
    ckpt = torch.load(Path(path), map_location=device, weights_only=True)
    version = ckpt.get("format_version")
    if version != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(f"Formato checkpoint {version!r} non supportato (atteso {CHECKPOINT_FORMAT_VERSION}).")

    model = build_model(ckpt["config"], ckpt["num_features"])
    model.load_state_dict(ckpt["model_state_dict"])
    if "extra_state" in ckpt and hasattr(model, "load_extra_state") and callable(model.load_extra_state):
        model.load_extra_state(ckpt["extra_state"])
    return model.to(device).eval(), ckpt


# =============================================================================
# 5. Dati sintetici per provare il training senza i file di DATA/
# =============================================================================


def make_dummy_loaders(
    cfg: Mapping[str, Any],
    *,
    n_train_batches: int = 8,
    n_val_batches: int = 2,
    batch_size: int = 64,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Liste di batch sintetici conformi al contratto, usabili come train e val loader.

    I target sono casuali e non legati agli input: servono a verificare che il
    ciclo di addestramento funzioni (loss finite, salvataggi, early stopping),
    non a ottenere un modello utile.
    """
    num_features = infer_num_features(cfg)
    target_cols = infer_target_history_indices(cfg)
    add_delta_t = bool((cfg.get("preprocessing") or {}).get("add_delta_t", True))
    train = [
        make_dummy_batch(
            batch_size,
            num_features=num_features,
            target_col_indices=target_cols,
            add_delta_t=add_delta_t,
            seed=seed + i,
        )
        for i in range(n_train_batches)
    ]
    val = [
        make_dummy_batch(
            batch_size,
            num_features=num_features,
            target_col_indices=target_cols,
            add_delta_t=add_delta_t,
            seed=seed + 1000 + i,
        )
        for i in range(n_val_batches)
    ]
    return train, val


# =============================================================================
# 6. Addestramento completo
# =============================================================================


@dataclass
class TrainResult:
    """Esito di `train()`: il modello con i pesi migliori e il resoconto dell'addestramento."""

    model: nn.Module
    history: list[dict[str, Any]]
    best_epoch: int
    best_val_loss: float
    stopped_early: bool
    output_dir: Path | None = None
    checkpoint_path: Path | None = field(default=None)


def default_output_dir(cfg: Mapping[str, Any]) -> Path:
    """Cartella degli output: `<output.dir>/<output.experiment_name>` dentro il progetto."""
    out = cfg.get("output", {})
    return PROJECT_ROOT / out.get("dir", "runs") / str(out.get("experiment_name", "default"))


def _write_history(path: Path, history: list[dict[str, Any]], best_epoch: int, best_val_loss: float, stopped_early: bool) -> None:
    payload = {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "stopped_early": stopped_early,
        "epochs": history,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def train(
    cfg: Mapping[str, Any],
    train_loader: Iterable[Mapping[str, Any]],
    val_loader: Iterable[Mapping[str, Any]],
    *,
    output_dir: str | Path | None = None,
    save: bool = True,
    verbose: bool = True,
) -> TrainResult:
    """Addestra il modello indicato in `cfg` e restituisce quello con la validazione migliore.

    Args:
        cfg: configurazione (config.yaml). Legge `seed`, `model`, `training`, `output`.
        train_loader, val_loader: iterabili di batch conformi al contratto
            (DataLoader veri o liste di batch sintetici). Devono poter essere
            percorsi più volte, una per epoca.
        output_dir: cartella dei file di output; se None usa `default_output_dir(cfg)`.
        save: se False non scrive nulla su disco (utile nei test).
        verbose: stampa una riga per epoca.

    I modelli senza parametri (la persistenza) non hanno nulla da ottimizzare:
    viene misurata la loss una sola volta e salvato comunque il checkpoint, così
    la valutazione può trattarli come qualsiasi altro modello.
    """
    cfg = copy.deepcopy(dict(cfg))
    tcfg = cfg["training"]

    set_seed(int(cfg.get("seed", 42)))
    device = resolve_device(tcfg.get("device", "auto"))

    sample_weight_by = str(tcfg.get("sample_weight_by", "none")).lower()
    sample_weight_power = float(tcfg.get("sample_weight_power", 0.5))
    train_group_weights = compute_group_sample_weights(
        train_loader, group_by=sample_weight_by, power=sample_weight_power
    )

    num_features = infer_num_features(cfg)
    model = build_model(cfg, num_features).to(device)
    if hasattr(model, "fit_from_loaders") and callable(model.fit_from_loaders):
        model.fit_from_loaders(
            train_loader,
            val_loader,
            group_weights=train_group_weights,
            sample_weight_by=sample_weight_by,
            seed=int(cfg.get("seed", 42)),
            verbose=verbose,
        )
    elif hasattr(model, "fit_from_loader") and callable(model.fit_from_loader):
        model.fit_from_loader(train_loader)
    train_criterion = build_loss(cfg).to(device)
    # In validazione monitoriamo SEMPRE la sola Pinball Loss pura (coupling_weight=0.0):
    # così `val_loss` ed early stopping sono 100% confrontabili anche tra esperimenti
    # con `coupling_weight = 0.0` e `coupling_weight > 0`.
    quantiles = cfg.get("task", {}).get("quantiles", QUANTILES)
    val_criterion = PinballLoss(quantiles=quantiles, coupling_weight=0.0).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    trainable = len(params) > 0
    epochs = int(tcfg["epochs"]) if trainable else 1
    if epochs < 1:
        raise ValueError("training.epochs deve essere almeno 1.")

    optimizer = build_optimizer(params, tcfg) if trainable else None
    scheduler = build_scheduler(optimizer, tcfg, epochs) if trainable else None
    grad_clip = tcfg.get("gradient_clip")
    grad_clip = float(grad_clip) if grad_clip is not None else None
    patience = tcfg.get("early_stopping_patience")
    patience = int(patience) if patience is not None and int(patience) > 0 else None

    extra_state = (
        model.export_extra_state()
        if hasattr(model, "export_extra_state") and callable(model.export_extra_state)
        else None
    )

    train_ds = getattr(train_loader, "dataset", None)
    train_scaler = getattr(train_ds, "scaler", None) if train_ds is not None else None
    domain_stats = (
        train_scaler.domain_stats_dict()
        if train_scaler is not None and hasattr(train_scaler, "domain_stats_dict")
        else None
    )

    out_dir = Path(output_dir) if output_dir is not None else default_output_dir(cfg)
    if save:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / CONFIG_USED_NAME).write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    checkpoint_path = out_dir / CHECKPOINT_NAME

    if verbose:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"Modello: {cfg['model']['name']} ({n_params:,} parametri) | device: {device} | epoche: {epochs}")
        if train_group_weights is not None:
            w_vals = list(train_group_weights.values())
            w_min, w_max = min(w_vals), max(w_vals)
            print(
                f"Pesatura train: group_by={sample_weight_by}, gamma={sample_weight_power:.2f}, "
                f"gruppi={len(w_vals)}, w=[{w_min:.2f}, {w_max:.2f}] (ratio {w_max / w_min:.1f}x)"
            )

    history: list[dict[str, Any]] = []
    best_val = math.inf
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    stopped_early = False

    check_delta_t = bool((cfg.get("preprocessing") or {}).get("add_delta_t", True))
    n_train_batches = _loader_len(train_loader)
    n_val_batches = _loader_len(val_loader)
    total_steps = (
        epochs * (n_train_batches + n_val_batches)
        if n_train_batches is not None and n_val_batches is not None
        else None
    )

    overall_pbar = (
        tqdm(
            total=total_steps,
            desc="Addestramento",
            position=0,
            leave=True,
            dynamic_ncols=True,
            ascii=False,
            file=sys.stdout,
            mininterval=0.1,
            bar_format="{desc}: {percentage:6.2f}%|{bar}| {n_fmt}/{total_fmt} batch [{elapsed}<{remaining}, {rate_fmt}]{postfix}",
        )
        if verbose
        else None
    )

    try:
        for epoch in range(1, epochs + 1):
            start = time.time()
            lr = optimizer.param_groups[0]["lr"] if optimizer is not None else 0.0

            # Training (eventualmente con coupling_weight > 0 / sample_weight_by) e validazione (sempre Pinball pura).
            train_loss = run_epoch(
                model, train_loader, train_criterion, device,
                optimizer=optimizer, grad_clip=grad_clip,
                group_weights=train_group_weights, sample_weight_by=sample_weight_by,
                check_contract=(epoch == 1), check_delta_t_values=check_delta_t,
                show_progress=verbose,
                progress_desc=f"Epoca {epoch:3d}/{epochs} [train]",
                overall_pbar=overall_pbar,
            )
            val_loss = run_epoch(
                model, val_loader, val_criterion, device,
                check_contract=(epoch == 1), check_delta_t_values=check_delta_t,
                show_progress=verbose,
                progress_desc=f"Epoca {epoch:3d}/{epochs} [val]  ",
                overall_pbar=overall_pbar,
            )

            # Salviamo il modello solo se la validazione migliora (early stopping + miglior epoca).
            if val_loss < best_val:
                best_val, best_epoch = val_loss, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_without_improvement = 0
                if save:
                    save_checkpoint(
                        checkpoint_path,
                        best_state,
                        cfg,
                        num_features,
                        best_val,
                        best_epoch,
                        domain_stats=domain_stats,
                        extra_state=extra_state,
                    )
            else:
                epochs_without_improvement += 1

            # Lo scheduler plateau guarda la validazione; gli altri avanzano di un'epoca.
            if scheduler is not None:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_loss)
                else:
                    scheduler.step()

            history.append(
                {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "lr": lr, "seconds": round(time.time() - start, 2)}
            )
            stopped_early = patience is not None and epochs_without_improvement >= patience
            if save:
                _write_history(out_dir / HISTORY_NAME, history, best_epoch, best_val, stopped_early)

            if overall_pbar is not None:
                overall_pbar.set_postfix(ep=f"{epoch}/{epochs}", best_val=f"{best_val:.5f}")
            if verbose:
                marker = " *" if best_epoch == epoch else ""
                tqdm.write(
                    f"epoca {epoch:3d}/{epochs} | train {train_loss:.5f} | val {val_loss:.5f} | "
                    f"lr {lr:.2e} | {history[-1]['seconds']:.1f}s{marker}",
                    file=sys.stdout,
                )
            if stopped_early:
                if verbose:
                    tqdm.write(
                        f"Early stopping: nessun miglioramento per {patience} epoche (migliore: epoca {best_epoch}).",
                        file=sys.stdout,
                    )
                break
    finally:
        if overall_pbar is not None:
            overall_pbar.close()

    # Il modello restituito ha i pesi dell'epoca migliore, non dell'ultima.
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    return TrainResult(
        model=model,
        history=history,
        best_epoch=best_epoch,
        best_val_loss=best_val,
        stopped_early=stopped_early,
        output_dir=out_dir if save else None,
        checkpoint_path=checkpoint_path if save else None,
    )
