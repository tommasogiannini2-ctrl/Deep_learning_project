"""Modello C (Gradient Boosted Trees): QuantileGBDTModel con gestione nativa dei NaN.

Affianca alle tre architetture neurali (`ResidualMLPBaseline`, `EncoderDecoderGRU`,
`CrossAttentionForecaster`) un quarto paradigma non-neurale basato su alberi di
decisione con boosting (`HistGradientBoostingRegressor(loss="quantile")` di
`scikit-learn`, già presente in `requirements.txt`):

1. **Gestione nativa dei valori mancanti (nessuna interpolazione)**:
   le posizioni con `mask == True` vengono ripristinate a `np.nan` prima del
   riassunto causale, senza riempimento a `0.0`: ogni split dell'albero impara
   direttamente la direzione ottimale per i `NaN`.
2. **Rappresentazione causale e invariante al clima locale**:
   per ciascuno dei 3 step futuri `h` estrae un vettore tabellare causale
   (solo `history` e i giorni `0..future_target_positions[h]` di `future`) che
   combina:
   - media storica (`history_mean`) e giorno `t0` (`history_t0`);
   - media causale del futuro (`future_mean`) e giorno del target (`future_target_day`);
   - anomalia meteo locale (`future_mean - history_mean`, più invariante tra climi);
   - integrale approssimato sull'orizzonte (`future_mean * (target_delta_t / 15)`);
   - trend clear-sky (`extract_clear_sky_trends`, 24 feature), `last_obs` e orizzonte.
3. **Robustezza OOD ed early stopping rigoroso**:
   gli alberi a soglia non estrapolano linearmente all'infinito su covariate o
   regioni fuori dominio e sono addestrati sui residui `target - last_obs` nello
   spazio di `batch["target"]`, con early stopping esclusivamente su `val_loader`
   tramite `staged_predict` (zero data leakage) e monotonicità garantita dei
   quantili (`q0.1 <= q0.5 <= q0.9`).
4. **Serializzazione sicura dentro `best.pt`**:
   gli estimatori addestrati sono serializzati (compressi con `zlib`) in un
   tensore `torch.uint8` tramite `export_extra_state` / `load_extra_state`,
   mantenendo `torch.load(..., weights_only=True)` in `src/train.py`.

Firma conforme al contratto (docs/batch_contract.md):
    preds = model(batch)    # (B, 3, 3, 3) = (batch, step, indice, quantile)
"""

from __future__ import annotations

import io
import math
import multiprocessing
import os
import pickle
import time
import warnings
import zlib
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import nn

from src.contract import N_FUTURE, N_TARGETS, QUANTILES
from src.models.common import DEFAULT_DELTA_T_SCALE, extract_clear_sky_trends

# Soglia minima di campioni di training per attivare il multiprocessing (sotto questa
# soglia — es. test unitari e --dummy — l'esecuzione in-process evita overhead di spawn).
_PARALLEL_MIN_SAMPLES: int = 1000


def _pinball_np(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    """Pinball loss media NumPy per selezionare `best_iter` su `val_loader`."""
    diff = y_true - y_pred
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


class _SklearnCompatUnpickler(pickle.Unpickler):
    """Remappa il modulo Cython `_loss` (scikit-learn 1.8.x) a `sklearn._loss._loss` (1.9.x)."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "_loss":
            from sklearn._loss import _loss as sklearn_cy_loss

            return getattr(sklearn_cy_loss, name)
        return super().find_class(module, name)


def _fit_single_estimator(
    task: tuple[int, int, int, float],
    x_train: np.ndarray,
    y_train: np.ndarray,
    w_train: np.ndarray | None,
    x_val: np.ndarray | None,
    y_val: np.ndarray | None,
    *,
    learning_rate: float,
    max_iter: int,
    max_leaf_nodes: int,
    min_samples_leaf: int,
    l2_regularization: float,
    max_features: float,
    random_state: int,
    omp_threads: int | None = None,
) -> tuple[int, int, int, HistGradientBoostingRegressor, int]:
    """Addestra un singolo `HistGradientBoostingRegressor` con early stopping su `val`."""
    if omp_threads is not None:
        os.environ["OMP_NUM_THREADS"] = str(omp_threads)
        os.environ["OPENBLAS_NUM_THREADS"] = str(omp_threads)

    h, c, qi, q = task
    n_train = int(x_train.shape[0])
    eff_min_leaf = min(int(min_samples_leaf), max(2, n_train // 5))
    eff_max_features = 1.0 if int(x_train.shape[1]) <= 1 else float(max_features)
    est = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=float(q),
        learning_rate=float(learning_rate),
        max_iter=int(max_iter),
        max_leaf_nodes=int(max_leaf_nodes),
        min_samples_leaf=eff_min_leaf,
        l2_regularization=float(l2_regularization),
        max_features=eff_max_features,
        early_stopping=False,
        random_state=int(random_state),
    )
    est.fit(x_train, y_train, sample_weight=w_train)

    best_iter = len(est._predictors)
    if x_val is not None and y_val is not None and len(y_val) > 0:
        best_loss = math.inf
        best_idx = best_iter - 1
        for it, pred_v in enumerate(est.staged_predict(x_val)):
            loss_v = _pinball_np(y_val, pred_v, float(q))
            if loss_v < best_loss:
                best_loss = loss_v
                best_idx = it
        best_iter = best_idx + 1
        est._predictors = est._predictors[:best_iter]

    return h, c, qi, est, best_iter


class QuantileGBDTModel(nn.Module):
    """Modello C: Gradient Boosted Trees multi-quantile con gestione nativa dei `NaN`.

    Addestra `3 × 3 × Q` (= 27) regressori `HistGradientBoostingRegressor(loss="quantile")`
    sui residui `target - last_obs` (nella scala di `batch["target"]`), uno per
    combinazione `(step_futuro, indice, quantile)`, con early stopping sulla
    Pinball Loss di `val_loader`. Non ha parametri addestrabili via gradiente:
    `src/train.py` invoca `fit_from_loaders(...)` una sola volta e poi salva
    `best.pt`, `config_used.yaml` e `history.json` esattamente come per gli altri modelli.
    """

    def __init__(
        self,
        num_features: int,
        quantiles: Sequence[float] = QUANTILES,
        target_col_indices: Sequence[int] | None = None,
        future_col_indices: Sequence[int] | None = None,
        use_trend_features: bool = True,
        residual: bool = True,
        learning_rate: float = 0.05,
        max_iter: int = 300,
        max_leaf_nodes: int = 31,
        min_samples_leaf: int = 50,
        l2_regularization: float = 1.0,
        max_features: float = 0.8,
        n_jobs: int = 4,
        delta_t_scale: float = DEFAULT_DELTA_T_SCALE,
    ) -> None:
        super().__init__()
        if num_features <= 0:
            raise ValueError("num_features deve essere positivo.")
        q_tuple = tuple(float(q) for q in quantiles)
        if not q_tuple or any(not 0.0 < q < 1.0 for q in q_tuple):
            raise ValueError(f"I quantili devono essere in (0, 1), trovati {q_tuple}.")
        if any(b <= a for a, b in zip(q_tuple, q_tuple[1:])):
            raise ValueError(f"I quantili devono essere strettamente crescenti, trovati {q_tuple}.")
        if learning_rate <= 0.0 or max_iter < 1:
            raise ValueError("learning_rate deve essere > 0 e max_iter >= 1.")
        if max_leaf_nodes < 2 or min_samples_leaf < 1:
            raise ValueError("max_leaf_nodes deve essere >= 2 e min_samples_leaf >= 1.")
        if l2_regularization < 0.0 or not (0.0 < max_features <= 1.0):
            raise ValueError("l2_regularization deve essere >= 0 e max_features in (0, 1].")
        if n_jobs < 1:
            raise ValueError(f"n_jobs deve essere >= 1, trovato {n_jobs}.")

        self.num_features = int(num_features)
        self.quantiles = q_tuple
        self.target_col_indices = tuple(int(i) for i in target_col_indices) if target_col_indices is not None else None
        if future_col_indices is None:
            self.future_col_indices = tuple(range(self.num_features))
        else:
            f_idx = tuple(int(i) for i in future_col_indices)
            if not f_idx or any(i < 0 or i >= self.num_features for i in f_idx):
                raise ValueError(f"future_col_indices fuori range [0, {self.num_features}): {f_idx}.")
            self.future_col_indices = f_idx

        self.use_trend_features = bool(use_trend_features)
        self.residual = bool(residual)
        self.learning_rate = float(learning_rate)
        self.max_iter = int(max_iter)
        self.max_leaf_nodes = int(max_leaf_nodes)
        self.min_samples_leaf = int(min_samples_leaf)
        self.l2_regularization = float(l2_regularization)
        self.max_features = float(max_features)
        self.n_jobs = int(n_jobs)
        self.delta_t_scale = float(delta_t_scale)

        self._estimators: dict[tuple[int, int, int], HistGradientBoostingRegressor] = {}
        self._active_cols: dict[tuple[int, int], np.ndarray] = {}
        self.best_iters_: dict[tuple[int, int, int], int] = {}
        self.register_buffer("fitted", torch.tensor(False, dtype=torch.bool))

    def _extract_batch_features(self, batch: Mapping[str, Any]) -> np.ndarray:
        """Estrae la matrice tabellare causale `(B, H=3, D)` preservando `NaN` reali."""
        history_t = batch["history"]
        F = int(history_t.shape[-1])
        if F != self.num_features:
            raise ValueError(
                f"Il batch ha {F} feature ma il modello è stato creato con num_features={self.num_features}."
            )

        hist = history_t.detach().cpu().numpy().astype(np.float32)                  # (B, T_h, F)
        h_mask = batch["history_mask"].detach().cpu().numpy().astype(bool)          # (B, T_h, F)
        h_len = batch["history_len"].detach().cpu().numpy().astype(np.int64)        # (B,)
        fut = batch["future"].detach().cpu().numpy().astype(np.float32)             # (B, T_f, F)
        f_mask = batch["future_mask"].detach().cpu().numpy().astype(bool)           # (B, T_f, F)
        pos = batch["future_target_positions"].detach().cpu().numpy().astype(np.int64)  # (B, 3)
        dt = batch["target_delta_t"].detach().cpu().numpy().astype(np.float32)      # (B, 3)
        last_obs = batch["last_obs"].detach().cpu().numpy().astype(np.float32)      # (B, 3)

        B = int(hist.shape[0])
        has_dt = np.any(dt != 0.0, axis=-1, keepdims=True)  # (B, 1): False se add_delta_t=False

        # Ripristina NaN reali sulle posizioni mascherate (gestione nativa senza fill a 0.0).
        hist_nan = np.where(h_mask, np.nan, hist)
        fut_nan = np.where(f_mask, np.nan, fut)

        # Riassunto storico: media sulle sole osservazioni valide (NaN se 0 osservazioni) + giorno t0.
        h_valid = (~h_mask).astype(np.float32)
        h_cnt = h_valid.sum(axis=1)  # (B, F)
        h_sum = np.where(h_mask, 0.0, hist).sum(axis=1)
        h_mean = np.where(h_cnt > 0.0, h_sum / np.maximum(h_cnt, 1.0), np.nan)
        h_t0 = hist_nan[np.arange(B), h_len - 1, :]  # (B, F)

        # Riassunto causale del futuro sulle sole colonne osservate in future:
        # per lo step h considera esclusivamente i giorni 0..pos[h] inclusi.
        f_cols = np.asarray(self.future_col_indices, dtype=np.int64)
        f_sub = fut_nan[:, :, f_cols]            # (B, T_f, F_fut)
        f_sub_mask = f_mask[:, :, f_cols]        # (B, T_f, F_fut)
        f_sub_zero = np.where(f_sub_mask, 0.0, f_sub)
        f_sub_val = (~f_sub_mask).astype(np.float32)
        f_csum = np.cumsum(f_sub_zero, axis=1)
        f_ccnt = np.cumsum(f_sub_val, axis=1)

        b_idx = np.arange(B)[:, None]            # (B, 1)
        win_sum = f_csum[b_idx, pos, :]          # (B, 3, F_fut)
        win_cnt = f_ccnt[b_idx, pos, :]          # (B, 3, F_fut)
        fut_mean = np.where(win_cnt > 0.0, win_sum / np.maximum(win_cnt, 1.0), np.nan)
        fut_tday = f_sub[b_idx, pos, :]          # (B, 3, F_fut)

        # Anomalia meteo locale (future_mean - history_mean) e integrale approssimato su Δt.
        h_mean_fut = h_mean[:, None, f_cols]
        fut_anom = fut_mean - h_mean_fut
        dt_scale_factor = np.where(has_dt[:, :, None], dt[:, :, None] / 15.0, 0.0)
        fut_cum = fut_mean * dt_scale_factor

        h_mean_3 = np.broadcast_to(h_mean[:, None, :], (B, N_FUTURE, F))
        h_t0_3 = np.broadcast_to(h_t0[:, None, :], (B, N_FUTURE, F))
        lo_3 = np.broadcast_to(last_obs[:, None, :], (B, N_FUTURE, N_TARGETS))
        h_len_val = np.where(has_dt, h_len[:, None].astype(np.float32) / self.delta_t_scale, 0.0)
        h_len_3 = np.broadcast_to(h_len_val[:, None, :], (B, N_FUTURE, 1))
        dt_3 = dt[:, :, None] / self.delta_t_scale

        parts = [h_mean_3, h_t0_3, fut_mean, fut_tday, fut_anom, fut_cum, lo_3, h_len_3, dt_3]
        if self.use_trend_features:
            trends = (
                extract_clear_sky_trends(
                    batch, delta_t_scale=self.delta_t_scale, target_col_indices=self.target_col_indices
                )
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            parts.append(np.broadcast_to(trends[:, None, :], (B, N_FUTURE, trends.shape[-1])))

        return np.concatenate(parts, axis=-1).astype(np.float32)

    def _collect_loader_arrays(
        self,
        loader: Iterable[Mapping[str, Any]],
        *,
        group_weights: Mapping[str, float] | None = None,
        sample_weight_by: str = "none",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        xs, ys, masks, ws = [], [], [], []
        for batch in loader:
            xs.append(self._extract_batch_features(batch))
            target = batch["target"].detach().cpu().numpy().astype(np.float64)       # (B, 3, 3)
            last_obs = batch["last_obs"].detach().cpu().numpy().astype(np.float64)   # (B, 3)
            y_fit = target - last_obs[:, None, :] if self.residual else target
            ys.append(y_fit)
            masks.append(batch["target_mask"].detach().cpu().numpy().astype(bool))
            if group_weights is not None:
                ws.append(np.array([group_weights[str(g)] for g in batch[sample_weight_by]], dtype=np.float64))

        if not xs:
            raise ValueError("Impossibile addestrare QuantileGBDTModel su un loader vuoto.")
        return (
            np.concatenate(xs, axis=0),
            np.concatenate(ys, axis=0),
            np.concatenate(masks, axis=0),
            np.concatenate(ws, axis=0) if ws else None,
        )

    @torch.no_grad()
    def fit_from_loaders(
        self,
        train_loader: Iterable[Mapping[str, Any]],
        val_loader: Iterable[Mapping[str, Any]] | None = None,
        *,
        group_weights: Mapping[str, float] | None = None,
        sample_weight_by: str = "none",
        seed: int = 42,
        verbose: bool = True,
    ) -> "QuantileGBDTModel":
        """Addestra i 27 regressori GBDT su `train_loader` con early stopping su `val_loader`."""
        t0 = time.time()
        x_tr, y_tr, m_tr, w_tr = self._collect_loader_arrays(
            train_loader, group_weights=group_weights, sample_weight_by=sample_weight_by
        )
        if val_loader is not None:
            x_va, y_va, m_va, _ = self._collect_loader_arrays(val_loader)
        else:
            x_va = y_va = m_va = None

        n_train = int(x_tr.shape[0])
        tasks = [
            (h, c, qi, q)
            for h in range(N_FUTURE)
            for c in range(N_TARGETS)
            for qi, q in enumerate(self.quantiles)
        ]
        use_parallel = self.n_jobs > 1 and n_train >= _PARALLEL_MIN_SAMPLES
        workers = min(self.n_jobs, len(tasks)) if use_parallel else 1

        if verbose:
            mode_str = f"parallelo ({workers} worker)" if use_parallel else "sequenziale"
            print(
                f"Addestramento QuantileGBDTModel ({len(tasks)} regressori, X={x_tr.shape}, "
                f"max_iter={self.max_iter}, max_features={self.max_features}, {mode_str})...",
                flush=True,
            )

        estimators: dict[tuple[int, int, int], HistGradientBoostingRegressor] = {}
        active_cols_map: dict[tuple[int, int], np.ndarray] = {}
        best_iters: dict[tuple[int, int, int], int] = {}

        def _prepare_args(task: tuple[int, int, int, float]):
            h, c, qi, _ = task
            valid_tr = (~m_tr[:, h, c]) & np.isfinite(y_tr[:, h, c])
            if not np.any(valid_tr):
                raise ValueError(f"Nessun target valido in train per GBDT a (step={h}, target={c}).")
            x_tr_hc = x_tr[valid_tr, h, :]
            y_tr_hc = y_tr[valid_tr, h, c]
            w_tr_hc = w_tr[valid_tr] if w_tr is not None else None

            # Filtra eventuali colonne 100% NaN in training (es. ablatura use_future_meteo=false
            # o colonne sempre mascherate): HistGradientBoostingRegressor in scikit-learn 1.9
            # solleva ValueError nel binning su colonne con 0 valori finiti.
            if (h, c) not in active_cols_map:
                x_check = x_tr_hc[w_tr_hc > 0.0] if w_tr_hc is not None else x_tr_hc
                active_cols_map[(h, c)] = np.flatnonzero(np.any(np.isfinite(x_check), axis=0)).astype(np.int64)
            cols = active_cols_map[(h, c)]
            if cols.size == 0:
                x_tr_in = np.zeros((x_tr_hc.shape[0], 1), dtype=np.float32)
            else:
                x_tr_in = np.ascontiguousarray(x_tr_hc[:, cols])

            x_va_in = y_va_hc = None
            if x_va is not None and y_va is not None and m_va is not None:
                valid_va = (~m_va[:, h, c]) & np.isfinite(y_va[:, h, c])
                if np.any(valid_va):
                    x_va_hc = x_va[valid_va, h, :]
                    x_va_in = (
                        np.zeros((x_va_hc.shape[0], 1), dtype=np.float32)
                        if cols.size == 0
                        else np.ascontiguousarray(x_va_hc[:, cols])
                    )
                    y_va_hc = y_va[valid_va, h, c]

            rs = int(seed) * 100 + h * 10 + c * 3 + qi
            return x_tr_in, y_tr_hc, w_tr_hc, x_va_in, y_va_hc, rs

        if use_parallel:
            env_keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
            prev_env = {k: os.environ.get(k) for k in env_keys}
            for k in env_keys:
                os.environ[k] = "2"
            try:
                ctx = multiprocessing.get_context("spawn")
                with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
                    task_iter = iter(tasks)
                    pending = set()

                    def _submit_next() -> bool:
                        try:
                            t = next(task_iter)
                        except StopIteration:
                            return False
                        x_tr_hc, y_tr_hc, w_tr_hc, x_va_hc, y_va_hc, rs = _prepare_args(t)
                        pending.add(
                            pool.submit(
                                _fit_single_estimator,
                                t,
                                x_tr_hc,
                                y_tr_hc,
                                w_tr_hc,
                                x_va_hc,
                                y_va_hc,
                                learning_rate=self.learning_rate,
                                max_iter=self.max_iter,
                                max_leaf_nodes=self.max_leaf_nodes,
                                min_samples_leaf=self.min_samples_leaf,
                                l2_regularization=self.l2_regularization,
                                max_features=self.max_features,
                                random_state=rs,
                                omp_threads=2,
                            )
                        )
                        return True

                    # Mantiene al più `workers` task in volo per contenere picchi RAM IPC (macOS/Windows spawn).
                    for _ in range(workers):
                        if not _submit_next():
                            break

                    done = 0
                    while pending:
                        finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                        for fut in finished:
                            h, c, qi, est, bi = fut.result()
                            estimators[(h, c, qi)] = est
                            best_iters[(h, c, qi)] = bi
                            done += 1
                            if verbose and (done == 1 or done % 9 == 0 or done == len(tasks)):
                                print(
                                    f"  GBDT {done:2d}/{len(tasks)} completati (best_iter={bi}, {time.time() - t0:.1f}s)",
                                    flush=True,
                                )
                            _submit_next()
            finally:
                for k, prev in prev_env.items():
                    if prev is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = prev
        else:
            for done, task in enumerate(tasks, start=1):
                x_tr_hc, y_tr_hc, w_tr_hc, x_va_hc, y_va_hc, rs = _prepare_args(task)
                h, c, qi, est, bi = _fit_single_estimator(
                    task,
                    x_tr_hc,
                    y_tr_hc,
                    w_tr_hc,
                    x_va_hc,
                    y_va_hc,
                    learning_rate=self.learning_rate,
                    max_iter=self.max_iter,
                    max_leaf_nodes=self.max_leaf_nodes,
                    min_samples_leaf=self.min_samples_leaf,
                    l2_regularization=self.l2_regularization,
                    max_features=self.max_features,
                    random_state=rs,
                )
                estimators[(h, c, qi)] = est
                best_iters[(h, c, qi)] = bi
                if verbose and (done == 1 or done % 9 == 0 or done == len(tasks)):
                    print(f"  GBDT {done:2d}/{len(tasks)} completati (best_iter={bi}, {time.time() - t0:.1f}s)", flush=True)

        self._estimators = estimators
        self._active_cols = active_cols_map
        self.best_iters_ = best_iters
        self.fitted.fill_(True)
        if verbose:
            iters = list(best_iters.values())
            print(
                f"QuantileGBDTModel addestrato in {time.time() - t0:.1f}s "
                f"(best_iter mediano={int(np.median(iters))}, min={min(iters)}, max={max(iters)}).",
                flush=True,
            )
        return self

    def export_extra_state(self) -> torch.Tensor | None:
        """Serializza gli estimatori scikit-learn in un tensore `torch.uint8` compresso (`weights_only=True` safe)."""
        if not bool(self.fitted.item()) or not self._estimators:
            return None
        raw = zlib.compress(
            pickle.dumps(
                {
                    "estimators": self._estimators,
                    "active_cols": self._active_cols,
                    "best_iters": self.best_iters_,
                },
                protocol=pickle.HIGHEST_PROTOCOL,
            ),
            level=6,
        )
        return torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone()

    def load_extra_state(self, payload: torch.Tensor) -> None:
        """Ripristina gli estimatori scikit-learn dal tensore `torch.uint8` salvato in `best.pt`."""
        raw = zlib.decompress(bytes(payload.detach().cpu().to(torch.uint8).numpy().tobytes()))
        with warnings.catch_warnings():
            try:
                from sklearn.exceptions import InconsistentVersionWarning

                warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
            except ImportError:
                pass
            data = _SklearnCompatUnpickler(io.BytesIO(raw)).load()
        self._estimators = data["estimators"]
        self._active_cols = data.get("active_cols", {})
        self.best_iters_ = data.get("best_iters", {})
        self.fitted.fill_(True)

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        last_obs = batch["last_obs"]  # (B, 3)
        B = int(last_obs.shape[0])
        n_q = len(self.quantiles)

        # Prima del fitting (es. test generici su MODEL_REGISTRY) coincide con la persistenza.
        if not bool(self.fitted.item()) or not self._estimators:
            if int(batch["history"].shape[-1]) != self.num_features:
                raise ValueError(
                    f"Il batch ha {int(batch['history'].shape[-1])} feature ma il modello attende {self.num_features}."
                )
            return last_obs[:, None, :, None].expand(B, N_FUTURE, N_TARGETS, n_q).contiguous()

        x = self._extract_batch_features(batch)  # (B, 3, D)
        preds = np.empty((B, N_FUTURE, N_TARGETS, n_q), dtype=np.float64)
        for h in range(N_FUTURE):
            x_h = x[:, h, :]
            for c in range(N_TARGETS):
                cols = self._active_cols.get((h, c))
                if cols is None:
                    x_hc = x_h
                elif cols.size == 0:
                    x_hc = np.zeros((B, 1), dtype=np.float32)
                else:
                    x_hc = x_h[:, cols]
                for qi in range(n_q):
                    preds[:, h, c, qi] = self._estimators[(h, c, qi)].predict(x_hc)

        if self.residual:
            lo_np = last_obs.detach().cpu().numpy().astype(np.float64)
            preds = preds + lo_np[:, None, :, None]

        # Monotonicità garantita q0.1 <= q0.5 <= q0.9 (zero quantile crossing).
        preds = np.sort(preds, axis=-1)
        return torch.from_numpy(preds.astype(np.float32)).to(device=last_obs.device)
