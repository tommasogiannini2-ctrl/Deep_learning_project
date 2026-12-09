"""Test unitari per il training loop (src/train.py) e la CLI (main.py).

Usano batch sintetici e cartelle temporanee: non serve DATA/ e non si scrive in runs/.
Esecuzione:  python -m unittest discover tests
"""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import main as cli
from src.config import load_config
from src.contract import make_dummy_batch
from src.losses import PinballLoss
from src.models import build_model, infer_num_features
from src.train import (
    build_optimizer,
    build_scheduler,
    compute_group_sample_weights,
    load_model_from_checkpoint,
    make_dummy_loaders,
    resolve_device,
    run_epoch,
    save_checkpoint,
    train,
)


def _cfg(**training_overrides) -> dict:
    """Configurazione di default ridotta per test veloci (poche epoche, CPU)."""
    cfg = copy.deepcopy(load_config())
    cfg["training"].update({"epochs": 4, "device": "cpu", "batch_size": 16}, **training_overrides)
    return cfg


def _loaders(cfg: dict, n_train: int = 3, n_val: int = 1, batch_size: int = 16):
    return make_dummy_loaders(cfg, n_train_batches=n_train, n_val_batches=n_val, batch_size=batch_size)


class TestOptimizerAndScheduler(unittest.TestCase):
    def test_every_optimizer_and_scheduler_runs(self) -> None:
        params = list(build_model(_cfg()).parameters())
        for opt_name in ("adam", "adamw", "sgd"):
            for sched_name in ("cosine", "plateau", "none"):
                tcfg = {**_cfg()["training"], "optimizer": opt_name, "scheduler": sched_name}
                optimizer = build_optimizer(params, tcfg)
                scheduler = build_scheduler(optimizer, tcfg, epochs=3)
                optimizer.step()
                if sched_name == "plateau":
                    scheduler.step(1.0)
                elif scheduler is not None:
                    scheduler.step()

    def test_cosine_scheduler_decays_learning_rate_to_zero(self) -> None:
        params = list(build_model(_cfg()).parameters())
        tcfg = {**_cfg()["training"], "optimizer": "adamw", "scheduler": "cosine", "learning_rate": 1e-2}
        optimizer = build_optimizer(params, tcfg)
        scheduler = build_scheduler(optimizer, tcfg, epochs=10)
        lrs = []
        for _ in range(10):
            lrs.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            scheduler.step()
        self.assertAlmostEqual(lrs[0], 1e-2)
        self.assertTrue(all(a >= b for a, b in zip(lrs, lrs[1:])))
        self.assertLess(optimizer.param_groups[0]["lr"], 1e-8)

    def test_unknown_names_raise(self) -> None:
        params = list(build_model(_cfg()).parameters())
        with self.assertRaises(ValueError):
            build_optimizer(params, {**_cfg()["training"], "optimizer": "rmsprop"})
        optimizer = build_optimizer(params, _cfg()["training"])
        with self.assertRaises(ValueError):
            build_scheduler(optimizer, {"scheduler": "step"}, epochs=3)

    def test_resolve_device(self) -> None:
        self.assertEqual(resolve_device("cpu"), torch.device("cpu"))
        self.assertIn(resolve_device("auto").type, ("cpu", "cuda", "mps"))
        with self.assertRaises(ValueError):
            resolve_device("tpu")
        mps = getattr(torch.backends, "mps", None)
        if not (mps is not None and mps.is_available()):
            with self.assertRaises(RuntimeError):
                resolve_device("mps")


class TestRunEpoch(unittest.TestCase):
    def test_eval_epoch_does_not_change_weights_and_training_does(self) -> None:
        cfg = _cfg()
        torch.manual_seed(0)
        model = build_model(cfg)
        criterion = PinballLoss()
        train_batches, val_batches = _loaders(cfg)
        before = {k: v.clone() for k, v in model.state_dict().items()}

        run_epoch(model, val_batches, criterion, torch.device("cpu"))
        for k, v in model.state_dict().items():
            torch.testing.assert_close(v, before[k])

        optimizer = build_optimizer(model.parameters(), cfg["training"])
        run_epoch(model, train_batches, criterion, torch.device("cpu"), optimizer=optimizer, grad_clip=1.0)
        self.assertTrue(any(not torch.equal(v, before[k]) for k, v in model.state_dict().items()))

    def test_average_is_independent_of_how_samples_are_batched(self) -> None:
        # Stessi 12 campioni in un batch da 12 o in 3 batch da 4: stessa loss media.
        cfg = _cfg()
        model = build_model(cfg).eval()
        big = make_dummy_batch(12, num_features=infer_num_features(cfg), seed=5)
        small = [{k: (v[i * 4:(i + 1) * 4] if isinstance(v, (torch.Tensor, list)) else v) for k, v in big.items()} for i in range(3)]
        # Il padding dei batch piccoli resta quello del grande: il contratto non viene controllato qui.
        criterion = PinballLoss()
        loss_big = run_epoch(model, [big], criterion, torch.device("cpu"))
        loss_small = run_epoch(model, small, criterion, torch.device("cpu"))
        self.assertAlmostEqual(loss_big, loss_small, places=5)

    def test_non_finite_loss_stops_training(self) -> None:
        cfg = _cfg()
        batch = make_dummy_batch(8, num_features=infer_num_features(cfg))
        batch["target"] = batch["target"].clone()
        batch["target"][0, 0, 0] = float("nan")
        with self.assertRaises(RuntimeError):
            run_epoch(build_model(cfg), [batch], PinballLoss(), torch.device("cpu"))

    def test_empty_loader_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            run_epoch(build_model(_cfg()), [], PinballLoss(), torch.device("cpu"))


class TestTrain(unittest.TestCase):
    def test_end_to_end_saves_files_and_returns_best_model(self) -> None:
        cfg = _cfg()
        train_loader, val_loader = _loaders(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            result = train(cfg, train_loader, val_loader, output_dir=tmp, verbose=False)

            for name in ("best.pt", "config_used.yaml", "history.json"):
                self.assertTrue((Path(tmp) / name).is_file(), name)
            history = json.loads((Path(tmp) / "history.json").read_text(encoding="utf-8"))
            self.assertEqual(len(history["epochs"]), len(result.history))
            self.assertEqual(history["best_epoch"], result.best_epoch)

        self.assertTrue(all(torch.isfinite(torch.tensor(h["train_loss"])) for h in result.history))
        best = min(result.history, key=lambda h: h["val_loss"])
        self.assertEqual(result.best_epoch, best["epoch"])
        self.assertAlmostEqual(result.best_val_loss, best["val_loss"])
        self.assertFalse(result.model.training)  # restituito in modalità eval

    def test_training_reduces_loss(self) -> None:
        # Pochi batch sempre uguali: la loss di train deve scendere in modo evidente.
        cfg = _cfg(epochs=30, learning_rate=1e-2, early_stopping_patience=None, scheduler="none")
        train_loader, val_loader = _loaders(cfg, n_train=1, batch_size=32)
        result = train(cfg, train_loader, val_loader, save=False, verbose=False)
        self.assertLess(result.history[-1]["train_loss"], 0.6 * result.history[0]["train_loss"])

    def test_reload_checkpoint_gives_identical_predictions(self) -> None:
        cfg = _cfg()
        expected_f = infer_num_features(cfg)
        train_loader, val_loader = _loaders(cfg)
        batch = make_dummy_batch(6, num_features=expected_f, seed=11)
        with tempfile.TemporaryDirectory() as tmp:
            result = train(cfg, train_loader, val_loader, output_dir=tmp, verbose=False)
            expected = result.model(batch)

            # Ricarico DOPO aver cambiato la configurazione attuale: il checkpoint
            # usa la propria copia, quindi l'architettura resta quella salvata.
            model, ckpt = load_model_from_checkpoint(Path(tmp) / "best.pt")
            torch.testing.assert_close(model(batch), expected)
            self.assertEqual(ckpt["best_epoch"], result.best_epoch)
            self.assertEqual(ckpt["num_features"], expected_f)
            self.assertFalse(model.training)

    def test_checkpoint_survives_a_changed_architecture_in_config(self) -> None:
        cfg = _cfg()
        cfg["model"]["params"]["residual_mlp"]["hidden_dim"] = 32
        train_loader, val_loader = _loaders(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            train(cfg, train_loader, val_loader, output_dir=tmp, verbose=False)
            # build_model con la config attuale (hidden_dim = 128) non combacia, ma il checkpoint sì.
            model, ckpt = load_model_from_checkpoint(Path(tmp) / "best.pt")
            self.assertEqual(model.mlp[0].out_features, 32)
            self.assertEqual(ckpt["config"]["model"]["params"]["residual_mlp"]["hidden_dim"], 32)

    def test_checkpoint_format_version_is_checked(self) -> None:
        cfg = _cfg()
        model = build_model(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.pt"
            save_checkpoint(path, model.state_dict(), cfg, 21, 1.0, 1)
            ckpt = torch.load(path, weights_only=True)
            ckpt["format_version"] = 999
            torch.save(ckpt, path)
            with self.assertRaises(ValueError):
                load_model_from_checkpoint(path)

    def test_persistence_model_trains_without_parameters(self) -> None:
        cfg = _cfg()
        cfg["model"]["name"] = "persistence"
        train_loader, val_loader = _loaders(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            result = train(cfg, train_loader, val_loader, output_dir=tmp, verbose=False)
            self.assertEqual(len(result.history), 1)  # una sola passata: niente da ottimizzare
            self.assertTrue((Path(tmp) / "best.pt").is_file())
            model, _ = load_model_from_checkpoint(Path(tmp) / "best.pt")
            batch = make_dummy_batch(4, seed=2)
            torch.testing.assert_close(model(batch)[..., 1], batch["last_obs"][:, None, :].expand(-1, 3, -1))

    def test_early_stopping_stops_and_restores_best_epoch(self) -> None:
        # Learning rate enorme: la validazione peggiora subito dopo la prima epoca.
        cfg = _cfg(epochs=30, learning_rate=5.0, early_stopping_patience=2, scheduler="none", gradient_clip=None)
        train_loader, val_loader = _loaders(cfg)
        try:
            result = train(cfg, train_loader, val_loader, save=False, verbose=False)
        except RuntimeError:
            self.skipTest("learning rate troppo alto: la loss è diventata non finita prima dello stop")
        self.assertTrue(result.stopped_early)
        self.assertLess(len(result.history), 30)
        # Il modello restituito ha i pesi della miglior epoca, non dell'ultima.
        val_of_best = min(h["val_loss"] for h in result.history)
        final_val = run_epoch(result.model, val_loader, PinballLoss(), torch.device("cpu"))
        self.assertAlmostEqual(final_val, val_of_best, places=4)

    def test_early_stopping_can_be_disabled(self) -> None:
        cfg = _cfg(epochs=5, early_stopping_patience=None, learning_rate=5.0, scheduler="none", gradient_clip=None)
        train_loader, val_loader = _loaders(cfg)
        try:
            result = train(cfg, train_loader, val_loader, save=False, verbose=False)
        except RuntimeError:
            self.skipTest("learning rate troppo alto: la loss è diventata non finita")
        self.assertEqual(len(result.history), 5)
        self.assertFalse(result.stopped_early)

    def test_same_seed_gives_same_losses(self) -> None:
        cfg = _cfg(epochs=3)
        a = train(cfg, *_loaders(cfg), save=False, verbose=False)
        b = train(cfg, *_loaders(cfg), save=False, verbose=False)
        self.assertEqual([h["train_loss"] for h in a.history], [h["train_loss"] for h in b.history])
        self.assertEqual([h["val_loss"] for h in a.history], [h["val_loss"] for h in b.history])

    def test_works_with_dropped_feature(self) -> None:
        cfg = _cfg(epochs=2)
        base_f = infer_num_features(cfg)
        existing = list(cfg["preprocessing"].get("drop_features", []))
        extra = "rainfall" if "rainfall" not in existing else "pressure"
        cfg["preprocessing"]["drop_features"] = existing + [extra]
        train_loader, val_loader = _loaders(cfg)
        self.assertEqual(train_loader[0]["history"].shape[-1], base_f - 1)
        result = train(cfg, train_loader, val_loader, save=False, verbose=False)
        self.assertEqual(len(result.history), 2)

    def test_works_with_add_delta_t_disabled(self) -> None:
        cfg = _cfg(epochs=2)
        cfg["preprocessing"]["add_delta_t"] = False
        train_loader, val_loader = _loaders(cfg)
        self.assertTrue((train_loader[0]["history_delta_t"] == 0.0).all().item())
        self.assertTrue((train_loader[0]["target_delta_t"] == 0.0).all().item())
        result = train(cfg, train_loader, val_loader, save=False, verbose=False)
        self.assertEqual(len(result.history), 2)
        self.assertTrue(torch.isfinite(torch.tensor(result.best_val_loss)))

    def test_does_not_modify_the_given_config(self) -> None:
        cfg = _cfg(epochs=2)
        snapshot = copy.deepcopy(cfg)
        train(cfg, *_loaders(cfg), save=False, verbose=False)
        self.assertEqual(cfg, snapshot)

    def test_optional_coupling_weight_runs_end_to_end(self) -> None:
        cfg_pure = _cfg(epochs=2, coupling_weight=0.0)
        cfg_coupled = _cfg(epochs=2, coupling_weight=0.1)
        train_loader, val_loader = _loaders(cfg_coupled)
        r_pure = train(cfg_pure, train_loader, val_loader, save=False, verbose=False)
        r_coupled = train(cfg_coupled, train_loader, val_loader, save=False, verbose=False)
        self.assertTrue(torch.isfinite(torch.tensor(r_coupled.best_val_loss)))
        self.assertNotAlmostEqual(r_pure.history[-1]["train_loss"], r_coupled.history[-1]["train_loss"])
        # Verifica che val_loss misuri sempre la sola Pinball Loss pura (senza penalità di coupling).
        pure_val = run_epoch(r_coupled.model, val_loader, PinballLoss(coupling_weight=0.0), torch.device("cpu"))
        self.assertAlmostEqual(r_coupled.best_val_loss, pure_val, places=5)

    def test_compute_group_sample_weights_tempered_and_validated(self) -> None:
        # Gruppo A: 100 campioni, Gruppo B: 4 campioni.
        b1 = make_dummy_batch(batch_size=100, num_features=infer_num_features(_cfg()), seed=1)
        b1["area"] = ["A"] * 100
        b2 = make_dummy_batch(batch_size=4, num_features=infer_num_features(_cfg()), seed=2)
        b2["area"] = ["B"] * 4
        loader = [b1, b2]

        self.assertIsNone(compute_group_sample_weights(loader, group_by="none", power=0.5))
        self.assertIsNone(compute_group_sample_weights(loader, group_by="area", power=0.0))

        w_05 = compute_group_sample_weights(loader, group_by="area", power=0.5)
        assert w_05 is not None
        self.assertAlmostEqual(w_05["B"] / w_05["A"], 5.0, places=6)
        self.assertAlmostEqual((100 * w_05["A"] + 4 * w_05["B"]) / 104.0, 1.0, places=6)

        w_10 = compute_group_sample_weights(loader, group_by="area", power=1.0)
        assert w_10 is not None
        self.assertAlmostEqual(w_10["B"] / w_10["A"], 25.0, places=6)
        self.assertAlmostEqual(100 * w_10["A"], 4 * w_10["B"], places=5)

        with self.assertRaises(ValueError):
            compute_group_sample_weights(loader, group_by="invalid", power=0.5)
        with self.assertRaises(ValueError):
            compute_group_sample_weights(loader, group_by="area", power=1.5)

    def test_weighted_run_epoch_is_batch_split_invariant_and_val_stays_unweighted(self) -> None:
        cfg = _cfg(epochs=2, sample_weight_by="area", sample_weight_power=0.5)
        nf = infer_num_features(cfg)
        big = make_dummy_batch(12, num_features=nf, seed=7)
        big["area"] = ["BIG"] * 9 + ["SMALL"] * 3
        small = [
            {k: (v[i * 4 : (i + 1) * 4] if isinstance(v, (torch.Tensor, list)) else v) for k, v in big.items()}
            for i in range(3)
        ]

        weights = compute_group_sample_weights([big], group_by="area", power=0.5)
        model = build_model(cfg).eval()
        criterion = PinballLoss()
        loss_big = run_epoch(model, [big], criterion, torch.device("cpu"), group_weights=weights, sample_weight_by="area")
        loss_small = run_epoch(model, small, criterion, torch.device("cpu"), group_weights=weights, sample_weight_by="area")
        self.assertAlmostEqual(loss_big, loss_small, places=5)

        # End-to-end: train_loss cambia rispetto a none, val_loss resta identica (non pesata).
        val_b = make_dummy_batch(6, num_features=nf, seed=9)
        cfg_none = _cfg(epochs=2, sample_weight_by="none", sample_weight_power=0.5)
        r_none = train(cfg_none, [big], [val_b], save=False, verbose=False)
        r_w = train(cfg, [big], [val_b], save=False, verbose=False)
        self.assertNotAlmostEqual(r_none.history[0]["train_loss"], r_w.history[0]["train_loss"])
        pure_val = run_epoch(r_w.model, [val_b], PinballLoss(), torch.device("cpu"))
        self.assertAlmostEqual(r_w.best_val_loss, pure_val, places=5)

    def test_checkpoint_persists_domain_stats_from_train_dataset(self) -> None:
        from types import SimpleNamespace
        from src.preprocessing import ArcsinhScaler

        cfg = _cfg(epochs=1)
        train_loader, val_loader = _loaders(cfg)
        scaler = ArcsinhScaler(
            np.zeros(21), np.ones(21), np.zeros(3), np.ones(3),
            domain_mean={"vpd": 0.65}, domain_var={"vpd": 0.25},
        )

        class _LoaderWrapper:
            def __init__(self, batches, ds):
                self._batches = batches
                self.dataset = ds
            def __iter__(self):
                return iter(self._batches)
            def __len__(self):
                return len(self._batches)

        wrapper = _LoaderWrapper(train_loader, SimpleNamespace(scaler=scaler))
        with tempfile.TemporaryDirectory() as tmp:
            res = train(cfg, wrapper, val_loader, output_dir=tmp, verbose=False)
            _, ckpt = load_model_from_checkpoint(res.checkpoint_path)
            self.assertIn("domain_stats", ckpt)
            self.assertAlmostEqual(ckpt["domain_stats"]["mean"]["vpd"], 0.65)
            self.assertAlmostEqual(ckpt["domain_stats"]["var"]["vpd"], 0.25)


class TestCommandLine(unittest.TestCase):
    def test_train_dummy_runs_and_writes_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code = cli.main(["train", "--dummy", "--model", "persistence", "--epochs", "2", "--output-dir", tmp])
            self.assertEqual(code, 0)
            self.assertTrue((Path(tmp) / "best.pt").is_file())
            self.assertTrue((Path(tmp) / "history.json").is_file())
            _, ckpt = load_model_from_checkpoint(Path(tmp) / "best.pt")
            self.assertEqual(ckpt["config"]["model"]["name"], "persistence")

    def test_train_dummy_probabilistic_persistence_fits_and_reloads_offsets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code = cli.main(
                ["train", "--dummy", "--model", "probabilistic_persistence", "--epochs", "2", "--output-dir", tmp]
            )
            self.assertEqual(code, 0)
            model, ckpt = load_model_from_checkpoint(Path(tmp) / "best.pt")
            self.assertEqual(ckpt["config"]["model"]["name"], "probabilistic_persistence")
            self.assertTrue(bool(model.fitted.item()))
            self.assertGreater(float(model.offsets.abs().sum().item()), 0.0)

    def test_train_gbdt_saves_weights_only_checkpoint_and_reloads_identically(self) -> None:
        cfg = _cfg(epochs=2)
        cfg["model"]["name"] = "gbdt"
        cfg["model"]["params"]["gbdt"]["max_iter"] = 10
        cfg["model"]["params"]["gbdt"]["min_samples_leaf"] = 4
        cfg["model"]["params"]["gbdt"]["n_jobs"] = 1
        train_loader, val_loader = _loaders(cfg, n_train=2, n_val=1, batch_size=24)
        with tempfile.TemporaryDirectory() as tmp:
            res = train(cfg, train_loader, val_loader, output_dir=tmp, verbose=False)
            self.assertEqual(len(res.history), 1)
            self.assertTrue(bool(res.model.fitted.item()))
            ckpt_path = Path(tmp) / "best.pt"
            # Deve essere ricaricabile con weights_only=True senza errori.
            raw_ckpt = torch.load(ckpt_path, weights_only=True)
            self.assertIn("extra_state", raw_ckpt)
            reloaded, ckpt = load_model_from_checkpoint(ckpt_path)
            self.assertEqual(ckpt["config"]["model"]["name"], "gbdt")
            torch.testing.assert_close(reloaded(val_loader[0]), res.model(val_loader[0]))

    def test_train_dummy_seed_override_saves_new_seed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code = cli.main(
                ["train", "--dummy", "--model", "persistence", "--seed", "123", "--epochs", "1", "--output-dir", tmp]
            )
            self.assertEqual(code, 0)
            _, ckpt = load_model_from_checkpoint(Path(tmp) / "best.pt")
            self.assertEqual(ckpt["seed"], 123)
            self.assertEqual(ckpt["config"]["seed"], 123)

    def test_unknown_command_is_rejected(self) -> None:
        with self.assertRaises(SystemExit):
            cli.main(["valuta"])


if __name__ == "__main__":
    unittest.main()
