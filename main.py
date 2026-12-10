"""Punto di ingresso del progetto.

Uso:
    python main.py test /percorso/del/dataset                  # valuta subito l'ensemble finale pre-addestrato

    python main.py train                                      # addestra con config.yaml sui dati veri
    python main.py train --model gru_encdec --name gru_encdec # sceglie modello e nome da terminale
    python main.py train --dummy                              # prova la pipeline con batch sintetici (senza DATA/)
    python main.py train --epochs 5 --name prova1
    python main.py train --config altra.yaml --output-dir runs/mio_esperimento

    python main.py eval runs/transformer_seed42/best.pt        # valuta su id / ood_s / ood_t
    python main.py eval runs/*/best.pt --splits val id ood_s ood_t
    python main.py eval runs/*/best.pt --splits test --split-dir test=DATA/test_hidden --calibrate-cqr --ensemble
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path
from typing import Sequence

from src.config import load_config


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Previsione degli indici di vegetazione (NDVI, GNDVI, EVI).")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="addestra il modello indicato in config.yaml")
    train.add_argument("--config", type=Path, default=None, help="file di configurazione (default: config.yaml)")
    train.add_argument("--dummy", action="store_true", help="usa batch sintetici invece dei dati in DATA/")
    train.add_argument("--model", default=None, help="sovrascrive model.name (es. persistence, probabilistic_persistence, residual_mlp, gru_encdec, transformer, gbdt)")
    train.add_argument("--name", default=None, help="sovrascrive output.experiment_name")
    train.add_argument("--epochs", type=int, default=None, help="sovrascrive training.epochs")
    train.add_argument("--seed", type=int, default=None, help="sovrascrive seed in config.yaml (la partizione train/val resta fissa a data.val_split_seed)")
    train.add_argument("--output-dir", type=Path, default=None, help="cartella esatta degli output (default: runs/<name>)")

    ev = sub.add_parser("eval", help="valuta uno o più checkpoint su id / ood_s / ood_t (scala originale)")
    ev.add_argument("checkpoints", nargs="+", type=Path, help="file best.pt da valutare (es. runs/*/best.pt)")
    ev.add_argument("--splits", nargs="+", default=None, help="split da valutare (default: id ood_s ood_t; oppure i nomi in --split-dir)")
    ev.add_argument(
        "--split-dir",
        action="append",
        default=None,
        metavar="NOME=PERCORSO",
        help="associa uno split esterno a una cartella di file .npz/.json (ripetibile, es. --split-dir test=DATA/test_hidden)",
    )
    ev.add_argument("--device", default="auto", help="auto | cpu | cuda | mps (default: auto)")
    ev.add_argument("--batch-size", type=int, default=None, help="batch size di inferenza (default: training.batch_size)")
    ev.add_argument("--summary-dir", type=Path, default=None, help="cartella del riepilogo (default: runs/eval_summary)")
    ev.add_argument("--no-mase", action="store_true", help="non calcola la MASE")
    ev.add_argument("--no-plots", action="store_true", help="salta i grafici e le metriche per clima e stagione")
    ev.add_argument("--save-preds", action="store_true", help="salva predizioni e metadati in <run>/eval/predictions_<split>.npz")
    ev.add_argument("--calibrate-cqr", action="store_true", help="aggiunge la calibrazione post-hoc CQR stimata solo su val (<exp>+cqr)")
    ev.add_argument(
        "--cqr-by-days",
        action="store_true",
        help="calibra CQR per fascia di giorni effettivi da t0 (attiva --calibrate-cqr; vedi docs/cqr_days.md)",
    )
    ev.add_argument("--ensemble", action="store_true", help="calcola anche l'ensemble (media dei quantili) dei checkpoint")
    ev.add_argument("--ensemble-members", nargs="+", type=Path, default=None, help="sottoinsieme esplicito di checkpoint da combinare nell'ensemble (attiva --ensemble)")
    ev.add_argument("--ensemble-name", default="ensemble", help="nome dell'esperimento ensemble nei report (default: ensemble)")

    tst = sub.add_parser(
        "test",
        help="valuta il modello finale pre-addestrato (ensemble_4arch+cqr) su un dataset esterno passando solo il path",
    )
    tst.add_argument("dataset_path", type=Path, help="cartella con i file .npz/.json dello split da testare")
    tst.add_argument("--bundle-dir", type=Path, default=None, help="cartella del bundle pre-addestrato (default: checkpoints/ensemble_4arch)")
    tst.add_argument("--device", default="auto", help="auto | cpu | cuda | mps (default: auto)")
    tst.add_argument("--batch-size", type=int, default=None, help="batch size di inferenza (default: training.batch_size)")
    tst.add_argument("--output-dir", type=Path, default=None, help="cartella di output dei report (default: runs/test_eval)")
    tst.add_argument("--save-preds", action="store_true", help="salva predizioni e metadati in <output-dir>/predictions_test.npz")
    tst.add_argument("--no-plots", action="store_true", help="salta la generazione dei grafici")
    tst.add_argument("--no-mase", action="store_true", help="non calcola la MASE")
    return parser


def _run_train(args: argparse.Namespace) -> int:
    # Import qui dentro: i comandi che non addestrano non caricano PyTorch/DataLoader.
    from src.train import make_dummy_loaders, train

    cfg = load_config(args.config) if args.config is not None else load_config()
    if args.model is not None:
        cfg["model"]["name"] = args.model
    if args.name is not None:
        cfg["output"]["experiment_name"] = args.name
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.seed is not None:
        cfg["seed"] = int(args.seed)

    if args.dummy:
        train_loader, val_loader = make_dummy_loaders(cfg)
        print("Modalità --dummy: batch sintetici (i risultati non hanno significato).")
    else:
        from src.dataset import build_dataloaders

        print("Costruzione dei DataLoader (lettura di DATA/)...")
        loaders = build_dataloaders(cfg, splits=("train", "val"))
        train_loader, val_loader = loaders["train"], loaders["val"]

    result = train(cfg, train_loader, val_loader, output_dir=args.output_dir)

    print(f"\nMigliore epoca: {result.best_epoch} (val loss {result.best_val_loss:.5f})")
    print(f"Output salvati in: {result.output_dir}")
    return 0


def _expand_checkpoint_args(specs: Sequence[Path]) -> list[Path]:
    """Espande eventuali wildcard (es. `runs/*_seed*/best.pt`) anche su shell Windows."""
    expanded: list[Path] = []
    for spec in specs:
        raw = str(spec)
        if glob.has_magic(raw):
            matches = sorted(Path(m) for m in glob.glob(raw, recursive=True) if Path(m).is_file())
            if matches:
                expanded.extend(matches)
                continue
        expanded.append(spec)
    return expanded


def _run_eval(args: argparse.Namespace) -> int:
    from src.eval import DEFAULT_EVAL_SPLITS, parse_split_dirs, run_evaluation

    split_dirs = parse_split_dirs(args.split_dir)
    if args.splits:
        splits = tuple(args.splits)
    elif split_dirs:
        splits = tuple(split_dirs.keys())
    else:
        splits = DEFAULT_EVAL_SPLITS

    checkpoints = _expand_checkpoint_args(args.checkpoints)
    ensemble_members = (
        _expand_checkpoint_args(args.ensemble_members) if args.ensemble_members is not None else None
    )

    run_evaluation(
        checkpoints,
        splits=splits,
        split_dirs=split_dirs or None,
        device=args.device,
        batch_size=args.batch_size,
        summary_dir=args.summary_dir,
        use_mase=not args.no_mase,
        make_plots=not args.no_plots,
        save_preds=args.save_preds,
        calibrate_cqr=args.calibrate_cqr,
        cqr_by_days=args.cqr_by_days,
        ensemble=args.ensemble,
        ensemble_members=ensemble_members,
        ensemble_name=args.ensemble_name,
    )
    return 0


def _run_test(args: argparse.Namespace) -> int:
    from src.eval import run_bundle_test

    run_bundle_test(
        args.dataset_path,
        bundle_dir=args.bundle_dir,
        device=args.device,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
        use_mase=not args.no_mase,
        make_plots=not args.no_plots,
        save_preds=args.save_preds,
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "train":
        return _run_train(args)
    if args.command == "eval":
        return _run_eval(args)
    if args.command == "test":
        return _run_test(args)
    raise AssertionError(f"Comando non gestito: {args.command}")  # argparse impedisce di arrivarci


if __name__ == "__main__":
    sys.exit(main())
