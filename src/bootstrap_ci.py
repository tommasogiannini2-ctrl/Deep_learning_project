"""Intervalli di confidenza bootstrap per area sulle metriche e sulle differenze tra modelli.

Le finestre della stessa area sono correlate, quindi si ricampionano le aree (cluster bootstrap)
con reinserimento. Le differenze tra due modelli sono appaiate: ogni replica usa le stesse aree
per entrambi. MASE e CRPS sono la media sui tre indici, come nel README.

Esempio:
    python -m src.bootstrap_ci --output-dir docs/figures/bootstrap_ci
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from src.contract import QUANTILES
from src.eval import apply_cqr_offsets, combine_ensemble_predictions, fit_cqr_offsets, load_predictions_npz

TEST_SPLITS = ("id", "ood_s", "ood_t")
METRICS = ("mase", "crps", "copertura_80")


@dataclass
class AreaSums:
    """Somme per area `(A, C)` necessarie a ricostruire MASE, CRPS e copertura su qualunque insieme di aree."""

    ae: np.ndarray
    naive_ae: np.ndarray
    n: np.ndarray
    n_naive: np.ndarray
    crps: np.ndarray
    inside: np.ndarray


def item_crps(preds: np.ndarray, target: np.ndarray, quantiles: Sequence[float] = QUANTILES) -> np.ndarray:
    """CRPS approssimato come in `src.metrics`: 2 × integrale trapezoidale della pinball sui quantili."""
    q = np.asarray(quantiles, dtype=np.float64)
    d = target[..., None] - preds
    rho = np.abs(d) * np.where(d >= 0, q, 1.0 - q)
    return 2.0 * np.sum(0.5 * (rho[..., 1:] + rho[..., :-1]) * np.diff(q), axis=-1)


def area_sums(
    preds: np.ndarray, data: dict[str, np.ndarray], areas: np.ndarray, area_index: np.ndarray
) -> AreaSums:
    target = data["target_raw"].astype(np.float64)
    valid = ~data["target_mask"] & np.isfinite(target) & (np.abs(target) <= 1.0)
    naive = np.broadcast_to(data["last_obs_raw"].astype(np.float64)[:, None, :], target.shape)
    has_naive = valid & np.isfinite(naive)
    y = np.where(valid, target, 0.0)
    p = np.where(valid[..., None], preds, 0.0)
    ae = np.abs(p[..., 1] - y)
    nae = np.where(has_naive, np.abs(y - np.nan_to_num(naive)), 0.0)
    crps = np.where(valid, item_crps(p, y), 0.0)
    inside = valid & (y >= p[..., 0]) & (y <= p[..., -1])
    n_areas = len(areas)

    def by_area(values: np.ndarray) -> np.ndarray:
        per_window = values.sum(axis=1)  # (N, C)
        out = np.zeros((n_areas, per_window.shape[1]))
        np.add.at(out, area_index, per_window)
        return out

    return AreaSums(by_area(ae), by_area(nae), by_area(valid), by_area(has_naive), by_area(crps), by_area(inside))


def metrics_from_sums(s: AreaSums, weights: np.ndarray) -> dict[str, np.ndarray]:
    """Metriche per ogni replica: `weights` `(B, A)` conta quante volte ogni area è estratta."""
    agg = {k: weights @ getattr(s, k) for k in ("ae", "naive_ae", "n", "n_naive", "crps", "inside")}
    mase = (agg["ae"] / agg["n"]) / (agg["naive_ae"] / agg["n_naive"])
    return {
        "mase": mase.mean(axis=1),
        "crps": (agg["crps"] / agg["n"]).mean(axis=1),
        "copertura_80": (agg["inside"] / agg["n"]).mean(axis=1),
    }


def bootstrap_weights(n_areas: int, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_areas, size=(n_boot, n_areas))
    weights = np.zeros((n_boot, n_areas))
    np.add.at(weights, (np.arange(n_boot)[:, None], draws), 1.0)
    return weights


def _ci(values: np.ndarray, level: float) -> tuple[float, float]:
    tail = 100 * (1 - level) / 2
    lo, hi = np.nanpercentile(values, [tail, 100 - tail])
    return float(lo), float(hi)


class ModelBank:
    """Carica le predizioni grezze, costruisce gli ensemble e applica la CQR per passo stimata su `val`."""

    def __init__(self, runs_dir: Path, splits: Sequence[str]):
        self.runs_dir = runs_dir
        self.splits = list(splits)
        self._raw: dict[tuple[str, str], np.ndarray] = {}
        self._data: dict[str, dict[str, np.ndarray]] = {}

    def _path(self, run: str, split: str) -> Path:
        for candidate in (self.runs_dir / run / "eval", self.runs_dir / "eval_summary" / run):
            path = candidate / f"predictions_{split}.npz"
            if path.is_file():
                return path
        raise FileNotFoundError(f"predizioni di {run} su {split} non trovate (eseguire main.py eval --save-preds)")

    def data(self, split: str) -> dict[str, np.ndarray]:
        return self._data[split]

    def raw(self, members: Sequence[str], split: str) -> np.ndarray:
        key = ("+".join(members), split)
        if key not in self._raw:
            loaded = [load_predictions_npz(self._path(m, split)) for m in members]
            ref = self._data.setdefault(split, loaded[0])
            for m, d in zip(members, loaded):
                if not np.array_equal(d["sample_idx"], ref["sample_idx"]):
                    raise ValueError(f"{m} su {split}: finestre non allineate con il riferimento")
            preds = [d["preds_raw"].astype(np.float64) for d in loaded]
            self._raw[key] = preds[0] if len(preds) == 1 else combine_ensemble_predictions(preds)
        return self._raw[key]

    def predictions(self, members: Sequence[str], split: str, cqr: bool) -> np.ndarray:
        preds = self.raw(members, split)
        if not cqr:
            return preds
        val_preds = self.raw(members, "val")
        val = self.data("val")
        offsets = fit_cqr_offsets(val_preds, val["target_raw"], val["target_mask"])
        return apply_cqr_offsets(preds, offsets)


SEEDS = (42, 43, 44)
NEURAL_ARCHS = {"mlp": "residual_mlp", "gru": "gru_encdec", "transformer": "transformer"}
ARCHS = {**NEURAL_ARCHS, "gbdt": "gbdt"}
MODELS: dict[str, tuple[str, ...]] = {
    "probabilistic_persistence": ("probabilistic_persistence",),
    "ensemble_4arch": tuple(f"{a}_seed{s}" for a in ARCHS.values() for s in SEEDS),
    "ensemble_3seeds": tuple(f"{a}_seed{s}" for a in NEURAL_ARCHS.values() for s in SEEDS),
    "ens_multiarch4_seed42": tuple(f"{a}_seed42" for a in ARCHS.values()),
    "ens_multiarch_seed42": tuple(f"{a}_seed42" for a in NEURAL_ARCHS.values()),
    **{f"ens_{k}_3seeds": tuple(f"{a}_seed{s}" for s in SEEDS) for k, a in ARCHS.items()},
    **{f"{a}_seed{s}": (f"{a}_seed{s}",) for a in ARCHS.values() for s in SEEDS},
}
ABLATIONS = {
    "abl_mlp_no_future_meteo": "residual_mlp_seed42",
    "abl_mlp_no_domain_no_trends": "residual_mlp_seed42",
    "abl_mlp_no_delta_t": "residual_mlp_seed42",
    "abl_mlp_with_wind": "residual_mlp_seed42",
    "abl_mlp_no_residual": "residual_mlp_seed42",
    "abl_mlp_coupling_01": "residual_mlp_seed42",
    "abl_transformer_no_gating": "transformer_seed42",
}
# (gruppo, modello A, cqr A, modello B o None, cqr B): con B la riga riporta A − B.
COMPARISONS: list[tuple[str, str, bool, str | None, bool]] = [
    ("ensemble", "ensemble_4arch", True, None, False),
    ("ensemble", "ensemble_4arch", True, "probabilistic_persistence", False),
    ("ensemble", "ensemble_4arch", True, "ensemble_3seeds", True),
    *[("ensemble", "ensemble_4arch", True, f"ens_{k}_3seeds", True) for k in ARCHS],
    ("ensemble", "ensemble_3seeds", True, None, False),
    ("ensemble", "ensemble_3seeds", True, "probabilistic_persistence", False),
    *[("ensemble", "ensemble_3seeds", True, f"ens_{k}_3seeds", True) for k in NEURAL_ARCHS],
    *[("diversita", "ens_multiarch4_seed42", True, f"ens_{k}_3seeds", True) for k in ARCHS],
    *[("diversita", "ens_multiarch_seed42", True, f"ens_{k}_3seeds", True) for k in NEURAL_ARCHS],
    ("architettura", "ens_transformer_3seeds", True, "ens_mlp_3seeds", True),
    ("architettura", "ens_gru_3seeds", True, "ens_mlp_3seeds", True),
    ("architettura", "ens_gbdt_3seeds", True, "ens_mlp_3seeds", True),
    *[("ablation", abl, False, ref, False) for abl, ref in ABLATIONS.items()],
    *[("seed", f"{a}_seed{s}", False, f"{a}_seed42", False) for a in ARCHS.values() for s in (43, 44)],
]


def run(runs_dir: Path, splits: Sequence[str], n_boot: int, level: float, seed: int) -> list[dict]:
    bank = ModelBank(runs_dir, splits)
    rows = []
    for split_i, split in enumerate(splits):
        bank.raw(MODELS["probabilistic_persistence"], split)
        data = bank.data(split)
        areas, area_index = np.unique(data["areas"], return_inverse=True)
        weights = bootstrap_weights(len(areas), n_boot, seed + split_i)
        point = np.ones((1, len(areas)))
        cache: dict[tuple[str, bool], tuple[dict, dict]] = {}

        def stats(name: str, cqr: bool):
            if (name, cqr) not in cache:
                members = MODELS.get(name, (name,))
                sums = area_sums(bank.predictions(members, split, cqr), data, areas, area_index)
                cache[(name, cqr)] = (metrics_from_sums(sums, point), metrics_from_sums(sums, weights))
            return cache[(name, cqr)]

        for group, a, cqr_a, b, cqr_b in COMPARISONS:
            try:
                pa, ba = stats(a, cqr_a)
                pb, bb = stats(b, cqr_b) if b else (None, None)
            except FileNotFoundError as error:
                print(f"salto {a} vs {b} su {split}: {error}")
                continue
            for metric in METRICS:
                est = pa[metric][0] - (pb[metric][0] if b else 0.0)
                boot = ba[metric] - (bb[metric] if b else 0.0)
                lo, hi = _ci(boot, level)
                rows.append({
                    "gruppo": group,
                    "split": split,
                    "modello": a,
                    "cqr_modello": cqr_a,
                    "riferimento": b or "",
                    "cqr_riferimento": cqr_b if b else "",
                    "metrica": metric,
                    "stima": est,
                    "ci_basso": lo,
                    "ci_alto": hi,
                    "esclude_zero": bool(b) and (lo > 0 or hi < 0),
                    "n_aree": len(areas),
                })
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--splits", nargs="+", default=list(TEST_SPLITS))
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--level", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/bootstrap_ci"))
    args = parser.parse_args(argv)
    if "val" in args.splits:
        parser.error("val serve a stimare la CQR: usare solo split di test")
    try:
        rows = run(args.runs_dir, args.splits, args.n_boot, args.level, args.seed)
    except (FileNotFoundError, KeyError, ValueError) as error:
        parser.error(str(error))
    if not rows:
        parser.error("nessun confronto calcolabile")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "bootstrap_ci.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
