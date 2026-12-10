"""Test unitari per la valutazione (src/eval.py) e il comando `main.py eval`.

Usano batch sintetici e cartelle temporanee: non serve DATA/ e non si scrive in runs/.
Esecuzione:  python -m unittest discover tests
"""

from __future__ import annotations

import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import main as cli
from src.config import load_config
from src.contract import FEATURE_NAMES, N_DEFAULT_FEATURES, N_FUTURE, N_TARGETS, TARGET_NAMES, make_dummy_batch
from src.dataset import build_dataloaders
from src.eval import (
    ForecastMetadata,
    PredictionSet,
    _forecast_season,
    _mae_by_group,
    _prediction_set_days,
    apply_cqr_offsets,
    combine_ensemble_predictions,
    evaluate_split,
    export_ensemble_bundle,
    fit_cqr_offsets,
    load_predictions_npz,
    parse_split_dirs,
    predict,
    run_bundle_test,
    run_evaluation,
    save_predictions_npz,
    summary_markdown,
    summary_rows,
    to_original_scale,
    write_report,
    write_summary,
)
from src.models import build_model, infer_num_features, infer_target_history_indices
from src.preprocessing import ArcsinhScaler
from src.train import train


def _cfg(model_name: str = "residual_mlp") -> dict:
    cfg = copy.deepcopy(load_config())
    cfg["model"]["name"] = model_name
    cfg["training"]["device"] = "cpu"
    return cfg


def _dummy_loader(cfg: dict, n_batches: int = 3, batch_size: int = 8) -> list[dict]:
    num_features = infer_num_features(cfg)
    target_cols = infer_target_history_indices(cfg)
    return [
        make_dummy_batch(batch_size, num_features=num_features, target_col_indices=target_cols, seed=100 + i)
        for i in range(n_batches)
    ]


def _scaler() -> ArcsinhScaler:
    return ArcsinhScaler(
        mean=np.zeros(21), var=np.ones(21),
        target_mean=[0.4, 0.3, 0.2], target_var=[0.04, 0.02, 0.03],
    )


class TestPredict(unittest.TestCase):
    def test_predict_concatenates_all_batches(self) -> None:
        cfg = _cfg()
        torch.manual_seed(0)
        model = build_model(cfg, infer_num_features(cfg))
        loader = _dummy_loader(cfg, n_batches=3, batch_size=8)
        out = predict(model, loader, "cpu")
        self.assertEqual(len(out), 24)
        self.assertEqual(out.preds.shape, (24, 3, 3, 3))
        self.assertEqual(out.target_raw.shape, (24, 3, 3))
        self.assertEqual(out.target_mask.dtype, bool)
        self.assertEqual(len(out.areas), 24)
        self.assertFalse(model.training)

    def test_empty_loader_is_an_error(self) -> None:
        cfg = _cfg()
        with self.assertRaises(ValueError):
            predict(build_model(cfg, infer_num_features(cfg)), [], "cpu")

    def test_metadata_stays_aligned_when_some_batches_have_no_dates(self) -> None:
        cfg = _cfg()
        model = build_model(cfg, infer_num_features(cfg))
        loader = _dummy_loader(cfg, n_batches=2, batch_size=2)
        loader[0]["forecast_date"] = ["2021-02-28", "2021-03-01"]
        report = predict(model, loader, include_metadata=True)
        metadata = report.metadata
        self.assertIsNotNone(metadata)
        self.assertEqual(metadata.dates, ["2021-02-28", "2021-03-01", None, None])
        np.testing.assert_array_equal(
            metadata.target_days,
            np.concatenate([batch["future_target_positions"].numpy() + 1 for batch in loader]),
        )


class TestScaleAndMase(unittest.TestCase):
    def test_inverse_scaling_matches_scaler_and_keeps_quantile_order(self) -> None:
        scaler = _scaler()
        rng = np.random.default_rng(0)
        median = rng.normal(size=(5, 3, 3))
        preds = np.stack([median - 0.3, median, median + 0.2], axis=-1)
        raw = to_original_scale(preds, scaler)
        expected = np.sinh(preds) * scaler.target_std[None, None, :, None] + scaler.target_mean[None, None, :, None]
        np.testing.assert_allclose(raw, expected, rtol=1e-10)
        self.assertTrue(np.all(np.diff(raw, axis=-1) >= 0.0))
        # Round trip: la mediana riportata in scala normalizzata torna identica.
        np.testing.assert_allclose(scaler.transform_targets(raw[..., 1]), median, rtol=1e-8, atol=1e-10)

    def test_without_scaler_is_identity(self) -> None:
        preds = np.arange(27, dtype=np.float64).reshape(1, 3, 3, 3)
        np.testing.assert_array_equal(to_original_scale(preds, None), preds)

    def test_persistence_has_mase_one_and_crps_08_mae(self) -> None:
        rng = np.random.default_rng(1)
        target = rng.uniform(0.1, 0.9, size=(50, 3, 3))
        last_obs = rng.uniform(0.1, 0.9, size=(50, 3))
        mask = np.zeros_like(target, dtype=bool)
        mask[::5, 1, 2] = True
        preds = np.repeat(np.broadcast_to(last_obs[:, None, :], target.shape)[..., None], 3, axis=-1)
        report = evaluate_split(preds, target, mask, naive=last_obs)
        for name in ("NDVI", "GNDVI", "EVI"):
            self.assertAlmostEqual(report["by_target"][name]["mase"], 1.0, places=10)
            self.assertAlmostEqual(
                report["by_target"][name]["crps"],
                0.8 * report["by_target"][name]["mae"],
                places=10,
            )
        self.assertAlmostEqual(report["overall"]["mase"], 1.0, places=10)


class TestEvaluateSplit(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(2)
        self.target = rng.uniform(0.0, 0.8, size=(40, 3, 3))
        self.mask = np.zeros_like(self.target, dtype=bool)
        self.mask[::7, 1, 0] = True
        # Mettiamo un valore fittizio 0.0 nei target mascherati per verificare che target_mask -> NaN funzioni
        self.target[self.mask] = 0.0
        self.preds = np.stack([self.target - 0.1, self.target, self.target + 0.1], axis=-1)
        self.naive = rng.uniform(0.0, 0.8, size=(40, 3))
        self.areas = [f"A{i % 4}" for i in range(40)]

    def test_report_structure_and_perfect_median(self) -> None:
        report = evaluate_split(self.preds, self.target, self.mask, self.areas, naive=self.naive)
        self.assertEqual(report["n_samples"], 40)
        self.assertEqual(report["n_valid_targets"], int((~self.mask).sum()))
        for key in ("mse", "rmse", "mae", "wmape", "mase", "pinball_loss", "crps", "coverage", "interval_width", "crossing_rate"):
            self.assertIn(key, report["overall"])
            self.assertEqual(np.asarray(report["by_horizon_target"][key]).shape, (3, 3))
        self.assertAlmostEqual(report["overall"]["mae"], 0.0)
        self.assertAlmostEqual(report["overall"]["coverage"], 1.0)
        self.assertEqual(set(report["by_target"]), {"NDVI", "GNDVI", "EVI"})
        self.assertEqual(report["macro_by_area"]["n_groups"], 4)

    def test_by_target_matches_slicing_and_missing_naive(self) -> None:
        noisy = self.preds + np.random.default_rng(3).normal(scale=0.05, size=self.preds.shape[:-1])[..., None]
        report = evaluate_split(noisy, self.target, self.mask)
        for c, name in enumerate(("NDVI", "GNDVI", "EVI")):
            valid = ~self.mask[..., c]
            expected = np.abs(noisy[..., c, 1] - self.target[..., c])[valid].mean()
            self.assertAlmostEqual(report["by_target"][name]["mae"], expected, places=12)
            self.assertTrue(np.isnan(report["by_target"][name]["mase"]))
        self.assertNotIn("macro_by_area", report)
        self.assertTrue(np.isnan(report["overall"]["mase"]))

    def test_stratified_mae_excludes_masked_targets_and_counts_observations(self) -> None:
        dates = ["2021-11-30", "2021-12-01", "2022-01-01", None]
        seasons = [_forecast_season(day) for day in dates]
        self.assertEqual(seasons, ["Autunno", "Inverno", "Inverno", "Sconosciuta"])
        target = self.target[:4]
        median = target + np.arange(4)[:, None, None]
        mask = self.mask[:4].copy()
        mask[2, :, 0] = True
        report = _mae_by_group(median, target, mask, seasons)
        self.assertEqual(report["Inverno"]["n_samples"], 2)
        self.assertEqual(report["Inverno"]["by_target"]["NDVI"]["n_valid_targets"], 3)
        self.assertAlmostEqual(report["Inverno"]["by_target"]["NDVI"]["mae"], 1.0)
        self.assertAlmostEqual(report["Inverno"]["by_target"]["GNDVI"]["mae"], 1.5)


class TestOutputs(unittest.TestCase):
    def _report(self) -> dict:
        rng = np.random.default_rng(4)
        target = rng.uniform(0.0, 0.8, size=(10, 3, 3))
        naive = rng.uniform(0.0, 0.8, size=(10, 3))
        preds = np.stack([target - 0.1, target + 0.01, target + 0.1], axis=-1)
        split = evaluate_split(preds, target, np.zeros_like(target, dtype=bool), naive=naive)
        return {"experiment": "exp", "model": "residual_mlp", "splits": {"id": split, "ood_s": split}}

    def test_summary_rows_and_markdown(self) -> None:
        rep = self._report()
        rows = summary_rows([rep])
        self.assertEqual(len(rows), 2 * 4)  # 2 split x (ALL + 3 indici)
        self.assertEqual({r["target"] for r in rows}, {"ALL", "NDVI", "GNDVI", "EVI"})
        md = summary_markdown([rep])
        self.assertIn("`exp`", md)
        self.assertEqual(md.count("\n"), 2 + 2)

    def test_summary_includes_climate_note_for_the_affected_split(self) -> None:
        report = self._report()
        note = "La classe climatica è sconosciuta per il 100% delle finestre."
        report["splits"]["ood_s"] = {**report["splits"]["ood_s"], "climate_note": note}
        self.assertIn(f"\n\n- `exp` / `ood_s`. {note}\n", summary_markdown([report]))

    def test_write_report_and_summary_are_valid_files(self) -> None:
        rep = self._report()
        with tempfile.TemporaryDirectory() as tmp:
            write_report(rep, Path(tmp) / "eval" / "metrics.json")
            loaded = json.loads((Path(tmp) / "eval" / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(len(loaded["splits"]["id"]["by_horizon_target"]["mae"]), 3)
            csv_path, md_path = write_summary([rep], Path(tmp) / "summary")
            with open(csv_path, encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 8)
            self.assertTrue(md_path.is_file())


class TestCli(unittest.TestCase):
    def test_eval_parser_accepts_arguments(self) -> None:
        args = cli._build_parser().parse_args(
            ["eval", "runs/a/best.pt", "runs/b/best.pt", "--splits", "id", "ood_s", "--device", "cpu",
             "--no-mase", "--no-plots"]
        )
        self.assertEqual(args.command, "eval")
        self.assertEqual([p.as_posix() for p in args.checkpoints], ["runs/a/best.pt", "runs/b/best.pt"])
        self.assertEqual(args.splits, ["id", "ood_s"])
        self.assertTrue(args.no_mase)
        self.assertTrue(args.no_plots)

    def test_eval_missing_checkpoint_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                cli.main(["eval", str(Path(tmp) / "missing.pt"), "--no-mase"])

    def test_eval_parser_accepts_cqr_ensemble_and_save_preds(self) -> None:
        args = cli._build_parser().parse_args(
            [
                "eval",
                "runs/a/best.pt",
                "runs/b/best.pt",
                "--save-preds",
                "--calibrate-cqr",
                "--ensemble",
                "--ensemble-members",
                "runs/a/best.pt",
                "runs/b/best.pt",
                "--ensemble-name",
                "ens_ab",
            ]
        )
        self.assertTrue(args.save_preds)
        self.assertTrue(args.calibrate_cqr)
        self.assertTrue(args.ensemble)
        self.assertEqual([p.as_posix() for p in args.ensemble_members], ["runs/a/best.pt", "runs/b/best.pt"])
        self.assertEqual(args.ensemble_name, "ens_ab")

    def test_eval_parser_and_parse_split_dirs(self) -> None:
        args = cli._build_parser().parse_args(
            [
                "eval",
                "runs/a/best.pt",
                "--splits",
                "test",
                "--split-dir",
                "test=DATA/test_hidden",
                "--split-dir",
                "extra=/abs/path/extra",
            ]
        )
        parsed = parse_split_dirs(args.split_dir)
        self.assertEqual(parsed, {"test": "DATA/test_hidden", "extra": "/abs/path/extra"})

        for bad in (["missing_equals"], ["=DATA/x"], ["test="], ["train=DATA/x"], ["val=DATA/x"]):
            with self.assertRaises(ValueError):
                parse_split_dirs(bad)

    def test_eval_parser_and_cli_forward_cqr_by_days(self) -> None:
        args = cli._build_parser().parse_args(["eval", "runs/a/best.pt", "--cqr-by-days"])
        self.assertTrue(args.cqr_by_days)
        with mock.patch("src.eval.run_evaluation", return_value=[]) as mocked:
            rc = cli.main(["eval", "runs/a/best.pt", "--cqr-by-days", "--no-plots", "--save-preds"])
        self.assertEqual(rc, 0)
        self.assertTrue(mocked.call_args.kwargs["cqr_by_days"])
        self.assertFalse(mocked.call_args.kwargs["calibrate_cqr"])

    def test_eval_expands_checkpoint_globs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p43 = root / "m_seed43" / "best.pt"
            p42 = root / "m_seed42" / "best.pt"
            other = root / "other" / "best.pt"
            for p in (p43, p42, other):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"")

            with mock.patch("src.eval.run_evaluation", return_value=[]) as mocked:
                rc = cli.main([
                    "eval",
                    str(root / "m_seed*" / "best.pt"),
                    "--ensemble-members",
                    str(root / "*" / "best.pt"),
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(mocked.call_args.args[0], [p42, p43])
            self.assertEqual(mocked.call_args.kwargs["ensemble_members"], [p42, p43, other])

            with self.assertRaises(FileNotFoundError):
                cli.main(["eval", str(root / "nonexistent*" / "best.pt"), "--no-mase"])

    def test_test_parser_accepts_only_dataset_path(self) -> None:
        args = cli._build_parser().parse_args(["test", "/path/to/hidden"])
        self.assertEqual(args.command, "test")
        self.assertEqual(args.dataset_path.as_posix(), "/path/to/hidden")
        self.assertIsNone(args.bundle_dir)
        self.assertEqual(args.device, "auto")
        self.assertIsNone(args.output_dir)
        self.assertFalse(args.save_preds)
        self.assertFalse(args.no_plots)
        self.assertFalse(args.no_mase)


class TestCqrEnsembleAndSavePreds(unittest.TestCase):
    def test_fit_and_apply_cqr_offsets(self) -> None:
        rng = np.random.default_rng(7)
        target = rng.normal(loc=0.4, scale=0.2, size=(200, 3, 3))
        # Intervalli volutamente troppo stretti (+-0.05) -> copertura molto sotto 80%.
        preds = np.stack([target - 0.05, np.full_like(target, 0.4), target + 0.05], axis=-1)
        preds[..., 0] = preds[..., 1] - 0.05
        preds[..., 2] = preds[..., 1] + 0.05
        mask = np.zeros_like(target, dtype=bool)
        mask[::10, 0, 0] = True

        offsets = fit_cqr_offsets(preds, target, mask)
        self.assertEqual(offsets.shape, (3, 3))
        self.assertTrue(np.all(offsets >= 0.0))

        calibrated = apply_cqr_offsets(preds, offsets)
        np.testing.assert_array_equal(calibrated[..., 1], preds[..., 1])  # mediana invariata
        self.assertTrue(np.all(np.diff(calibrated, axis=-1) >= 0.0))
        self.assertGreaterEqual(evaluate_split(calibrated, target, mask, threshold=None)["overall"]["coverage"], 0.80)

        # Con intervalli già larghi (100% copertura) e allow_shrink=False, offset == 0.
        wide = np.stack([target - 2.0, target, target + 2.0], axis=-1)
        offsets_wide = fit_cqr_offsets(wide, target, mask, allow_shrink=False)
        np.testing.assert_array_equal(offsets_wide, np.zeros((3, 3)))

    def test_cqr_exact_kth_order_statistic_small_n(self) -> None:
        # Con n = 9 e alpha = 0.2: k = ceil((9 + 1) * 0.8) = 8 -> 8° valore ordinato (indice 0-based = 7).
        scores = np.arange(1, 10, dtype=np.float64) * 0.1  # [0.1, 0.2, ..., 0.9]
        target = scores[:, None, None].repeat(3, axis=1).repeat(3, axis=2)
        preds = np.zeros((9, 3, 3, 3), dtype=np.float64)
        offsets = fit_cqr_offsets(preds, target, alpha=0.2)
        np.testing.assert_allclose(offsets, np.full((3, 3), 0.8), atol=1e-12)

    def test_combine_ensemble_predictions_preserves_monotonicity(self) -> None:
        rng = np.random.default_rng(11)
        med1 = rng.uniform(0.1, 0.7, size=(12, 3, 3))
        med2 = rng.uniform(0.1, 0.7, size=(12, 3, 3))
        p1 = np.stack([med1 - 0.1, med1, med1 + 0.15], axis=-1)
        p2 = np.stack([med2 - 0.2, med2, med2 + 0.05], axis=-1)

        ens = combine_ensemble_predictions([p1, p2])
        np.testing.assert_allclose(ens, 0.5 * (p1 + p2))
        self.assertTrue(np.all(np.diff(ens, axis=-1) >= 0.0))

        ens_w = combine_ensemble_predictions([p1, p2], weights=[0.25, 0.75])
        np.testing.assert_allclose(ens_w, 0.25 * p1 + 0.75 * p2)

        with self.assertRaises(ValueError):
            combine_ensemble_predictions([p1])
        with self.assertRaises(ValueError):
            combine_ensemble_predictions([p1, p2[:, :2]])

    def test_save_and_load_predictions_npz(self) -> None:
        rng = np.random.default_rng(19)
        preds_raw = rng.uniform(0.0, 0.8, size=(6, 3, 3, 3))
        ps = PredictionSet(
            preds=preds_raw,
            target_raw=rng.uniform(0.0, 0.8, size=(6, 3, 3)),
            target_mask=np.zeros((6, 3, 3), dtype=bool),
            areas=["A1"] * 6,
            climates=["Csa"] * 6,
            sample_idx=np.arange(6, dtype=np.int64),
            last_obs=rng.uniform(0.0, 0.8, size=(6, 3)),
            target_delta_t=np.tile(np.array([[5.0, 10.0, 15.0]]), (6, 1)),
            metadata=ForecastMetadata(
                climates=["Csa"] * 6,
                dates=["2021-05-01", "2021-06-15", None, "2022-07-10", "2022-08-01", "2022-09-01"],
                sample_indices=np.arange(6, dtype=np.int64),
                target_days=np.tile(np.array([[5, 10, 15]]), (6, 1)),
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = save_predictions_npz(Path(tmp) / "preds.npz", preds_raw, ps, last_obs_raw=ps.last_obs)
            loaded = load_predictions_npz(path)
            np.testing.assert_allclose(loaded["preds_raw"], preds_raw.astype(np.float32))
            np.testing.assert_array_equal(loaded["areas"], np.array(["A1"] * 6))
            np.testing.assert_array_equal(loaded["sample_idx"], np.arange(6, dtype=np.int64))
            np.testing.assert_allclose(loaded["last_obs_raw"], ps.last_obs.astype(np.float32))
            np.testing.assert_array_equal(loaded["target_days"], np.tile([5, 10, 15], (6, 1)))
            np.testing.assert_array_equal(
                loaded["forecast_date"],
                np.array(["2021-05-01", "2021-06-15", "", "2022-07-10", "2022-08-01", "2022-09-01"]),
            )

    def test_run_evaluation_end_to_end_save_preds_cqr_and_ensemble(self) -> None:
        rng = np.random.default_rng(5)

        def write_area(dir_path: Path, area_name: str, n: int) -> None:
            h_arr = np.empty(n, dtype=object)
            hm_arr = np.empty(n, dtype=object)
            f_arr = np.empty(n, dtype=object)
            fm_arr = np.empty(n, dtype=object)
            targets = rng.uniform(0.1, 0.8, size=(n, N_FUTURE, N_TARGETS)).astype(np.float32)
            target_masks = np.zeros((n, N_FUTURE, N_TARGETS), dtype=bool)
            positions = np.empty((n, N_FUTURE), dtype=np.int64)
            climates = np.array(["Csa"] * n)
            h_ts = np.empty(n, dtype=object)
            for i in range(n):
                lh, lf = 12, 16
                h = rng.normal(1.0, 0.5, size=(lh, N_DEFAULT_FEATURES)).astype(np.float32)
                hm = np.zeros((lh, N_DEFAULT_FEATURES), dtype=bool)
                hm[:, 18:21] = True
                hm[[0, 5, lh - 1], 18:21] = False
                h[[0, 5, lh - 1], 18:21] = rng.uniform(0.1, 0.8, size=(3, 3)).astype(np.float32)
                h[hm] = np.nan
                f = rng.normal(1.0, 0.5, size=(lf, N_DEFAULT_FEATURES)).astype(np.float32)
                fm = np.zeros((lf, N_DEFAULT_FEATURES), dtype=bool)
                fm[:, 18:21] = True
                f[fm] = np.nan
                positions[i] = [4, 9, 15]
                h_arr[i], hm_arr[i], f_arr[i], fm_arr[i] = h, hm, f, fm
                h_ts[i] = np.array([f"2021-06-{d + 1:02d}" for d in range(lh)])
            np.savez(
                dir_path / f"{area_name}.npz",
                history=h_arr, history_mask=hm_arr, future=f_arr, future_mask=fm_arr,
                target=targets, target_mask=target_masks, future_target_positions=positions,
                climate=climates, history_timestamps=h_ts,
            )
            meta = {
                "area": area_name,
                "feature_names": list(FEATURE_NAMES),
                "target_names": list(TARGET_NAMES),
                "metadata_records": [{"area": area_name, "climate": "Csa"} for _ in range(n)],
            }
            (dir_path / f"{area_name}.json").write_text(json.dumps(meta), encoding="utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tr_dir = root / "DATA" / "train_multi_output_clear_sky"
            id_dir = root / "DATA" / "val_chopped_multi_output_clear_sky"
            tr_dir.mkdir(parents=True)
            id_dir.mkdir(parents=True)
            write_area(tr_dir, "A1", 10)
            write_area(tr_dir, "A2", 10)
            write_area(id_dir, "A3", 8)
            scaler_payload = {
                "mode": "standardization_arcsinh",
                "eps": 1e-5,
                "mean": [0.0] * N_DEFAULT_FEATURES,
                "var": [1.0] * N_DEFAULT_FEATURES,
                "target_mean": [0.4, 0.45, 0.3],
                "target_var": [0.03, 0.02, 0.02],
            }
            (tr_dir / "scaler.json").write_text(json.dumps(scaler_payload), encoding="utf-8")

            cfg = copy.deepcopy(load_config())
            cfg["data"]["root"] = "DATA"
            cfg["data"]["splits"] = {"train": "train_multi_output_clear_sky", "id": "val_chopped_multi_output_clear_sky"}
            cfg["data"]["scaler_file"] = "train_multi_output_clear_sky/scaler.json"
            cfg["data"]["train_areas_file"] = None
            cfg["data"]["val_fraction"] = 0.5
            cfg["preprocessing"]["mask_wind_zeros"] = False
            cfg["preprocessing"]["domain_features"] = []
            cfg["training"]["epochs"] = 1
            cfg["training"]["batch_size"] = 8
            cfg["training"]["device"] = "cpu"

            loaders = build_dataloaders(cfg, splits=("train", "val"), project_root=root)
            cfg_m1 = copy.deepcopy(cfg)
            cfg_m1["model"]["name"] = "residual_mlp"
            cfg_m2 = copy.deepcopy(cfg)
            cfg_m2["model"]["name"] = "probabilistic_persistence"

            r1 = train(cfg_m1, loaders["train"], loaders["val"], output_dir=root / "runs" / "mlp_test", verbose=False)
            r2 = train(cfg_m2, loaders["train"], loaders["val"], output_dir=root / "runs" / "pp_test", verbose=False)

            sum_dir = root / "runs" / "summary"
            reports = run_evaluation(
                [r1.checkpoint_path, r2.checkpoint_path],
                splits=("id",),
                device="cpu",
                summary_dir=sum_dir,
                save_preds=True,
                calibrate_cqr=True,
                ensemble=True,
                ensemble_name="ens_test",
                project_root=root,
                verbose=False,
            )
            # 2 modelli x (raw + cqr) + ensemble x (raw + cqr) = 6 report.
            self.assertEqual([r["experiment"] for r in reports], [
                "mlp_test", "mlp_test+cqr", "pp_test", "pp_test+cqr", "ens_test", "ens_test+cqr"
            ])
            self.assertTrue((root / "runs" / "mlp_test" / "eval" / "metrics.json").is_file())
            self.assertTrue((root / "runs" / "mlp_test" / "eval" / "metrics_cqr.json").is_file())
            self.assertTrue((root / "runs" / "mlp_test" / "eval" / "predictions_id.npz").is_file())
            self.assertTrue((root / "runs" / "mlp_test" / "eval" / "predictions_val.npz").is_file())
            self.assertTrue((root / "runs" / "mlp_test" / "eval" / "predictions_cqr_id.npz").is_file())
            plots = root / "runs" / "mlp_test" / "eval" / "plots"
            self.assertTrue((plots / "training_loss.png").is_file())
            self.assertTrue((plots / "id" / "prediction_intervals.png").is_file())
            self.assertTrue((sum_dir / "ens_test" / "metrics.json").is_file())
            self.assertTrue((sum_dir / "ens_test" / "metrics_cqr.json").is_file())
            self.assertTrue((sum_dir / "ens_test" / "predictions_id.npz").is_file())
            self.assertTrue((sum_dir / "ens_test" / "plots" / "id" / "coverage.png").is_file())
            self.assertTrue((sum_dir / "ens_test" / "plots" / "id" / "prediction_intervals.png").is_file())
            self.assertTrue((sum_dir / "ens_test" / "plots_cqr" / "id" / "coverage.png").is_file())
            ens_npz = load_predictions_npz(sum_dir / "ens_test" / "predictions_id.npz")
            np.testing.assert_array_equal(ens_npz["forecast_date"], np.array(["2021-06-12"] * 8))
            with open(sum_dir / "summary.csv", encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 6 * 4)

            # Test split nascosto esterno (non presente nei checkpoint salvati), con nomi area stile latitudine.
            hidden_dir = root / "external_hidden_test"
            hidden_dir.mkdir(parents=True)
            write_area(hidden_dir, "lat_45_5", 6)
            hidden_sum = root / "runs" / "summary_hidden"
            hidden_reports = run_evaluation(
                [r1.checkpoint_path, r2.checkpoint_path],
                splits=("test",),
                split_dirs={"test": hidden_dir},
                device="cpu",
                summary_dir=hidden_sum,
                calibrate_cqr=True,
                ensemble=True,
                ensemble_name="ens_hidden",
                make_plots=False,
                project_root=root,
                verbose=False,
            )
            self.assertEqual([r["experiment"] for r in hidden_reports], [
                "mlp_test", "mlp_test+cqr", "pp_test", "pp_test+cqr", "ens_hidden", "ens_hidden+cqr"
            ])
            for rep in hidden_reports:
                self.assertIn("test", rep["splits"])
                self.assertEqual(rep["splits"]["test"]["n_samples"], 6)
                self.assertTrue(np.isfinite(rep["splits"]["test"]["overall"]["mase"]))
                self.assertTrue(np.isfinite(rep["splits"]["test"]["overall"]["crps"]))

            # CQR per fascia di giorni (--cqr-by-days): singolo modello + ensemble, senza toccare metrics_cqr.json.
            mtime_cqr = (root / "runs" / "mlp_test" / "eval" / "metrics_cqr.json").stat().st_mtime_ns
            sum_days = root / "runs" / "summary_cqr_days"
            days_reports = run_evaluation(
                [r1.checkpoint_path, r2.checkpoint_path],
                splits=("id",),
                device="cpu",
                summary_dir=sum_days,
                save_preds=True,
                cqr_by_days=True,
                ensemble=True,
                ensemble_name="ens_days",
                make_plots=False,
                project_root=root,
                verbose=False,
            )
            self.assertEqual([r["experiment"] for r in days_reports], [
                "mlp_test", "mlp_test+cqr_days", "pp_test", "pp_test+cqr_days", "ens_days", "ens_days+cqr_days"
            ])
            self.assertEqual(
                (root / "runs" / "mlp_test" / "eval" / "metrics_cqr.json").stat().st_mtime_ns,
                mtime_cqr,
            )
            mlp_days_json = json.loads(
                (root / "runs" / "mlp_test" / "eval" / "metrics_cqr_days.json").read_text(encoding="utf-8")
            )
            self.assertEqual(mlp_days_json["cqr_mode"], "by_days")
            offsets = np.asarray(mlp_days_json["cqr_offsets"])
            self.assertEqual(offsets.shape, (5, N_TARGETS))
            self.assertTrue(np.all(offsets >= 0.0))

            raw_id = load_predictions_npz(root / "runs" / "mlp_test" / "eval" / "predictions_id.npz")
            days_id = load_predictions_npz(root / "runs" / "mlp_test" / "eval" / "predictions_cqr_days_id.npz")
            np.testing.assert_allclose(days_id["preds_raw"][..., 1], raw_id["preds_raw"][..., 1])
            self.assertTrue((sum_days / "ens_days" / "metrics_cqr_days.json").is_file())
            self.assertTrue((sum_days / "ens_days" / "predictions_cqr_days_id.npz").is_file())

    def test_prediction_set_days_prefers_metadata_and_validates(self) -> None:
        base_preds = np.zeros((2, N_FUTURE, N_TARGETS, 3), dtype=np.float32)
        base_target = np.zeros((2, N_FUTURE, N_TARGETS), dtype=np.float32)
        base_mask = np.zeros((2, N_FUTURE, N_TARGETS), dtype=bool)
        meta = ForecastMetadata(
            climates=["Csa", "Csa"],
            dates=["2021-06-10", "2021-06-15"],
            sample_indices=np.array([0, 1]),
            target_days=np.array([[4, 9, 15], [5, 10, 30]], dtype=np.int64),
        )
        ps_meta = PredictionSet(
            preds=base_preds,
            target_raw=base_target,
            target_mask=base_mask,
            areas=["A1", "A1"],
            target_delta_t=np.zeros((2, N_FUTURE), dtype=np.float32),
            metadata=meta,
        )
        np.testing.assert_array_equal(_prediction_set_days(ps_meta), meta.target_days)

        ps_dt = PredictionSet(
            preds=base_preds,
            target_raw=base_target,
            target_mask=base_mask,
            areas=["A1", "A1"],
            target_delta_t=np.array([[3.0, 8.0, 14.0], [4.0, 9.0, 20.0]], dtype=np.float32),
        )
        np.testing.assert_array_equal(_prediction_set_days(ps_dt), ps_dt.target_delta_t)

        ps_empty = PredictionSet(
            preds=base_preds,
            target_raw=base_target,
            target_mask=base_mask,
            areas=["A1", "A1"],
            target_delta_t=np.zeros((2, N_FUTURE), dtype=np.float32),
        )
        with self.assertRaises(ValueError):
            _prediction_set_days(ps_empty)

    def test_eval_reuses_checkpoint_domain_stats_without_recomputing_on_train(self) -> None:
        from src.train import save_checkpoint

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tr_dir = root / "DATA" / "train_multi_output_clear_sky"
            id_dir = root / "DATA" / "val_chopped_multi_output_clear_sky"
            tr_dir.mkdir(parents=True)
            id_dir.mkdir(parents=True)

            # Scrive uno split id sintetico minimale conforme al contratto.
            rng = np.random.default_rng(1)
            n = 4
            h_list, hm_list, f_list, fm_list = [], [], [], []
            for _ in range(n):
                h = np.ones((10, N_DEFAULT_FEATURES), dtype=np.float32) * 10.0
                h[:, 1] = 50.0
                hm = np.zeros((10, N_DEFAULT_FEATURES), dtype=bool)
                hm[:, 18:21] = True
                hm[[0, 5, 9], 18:21] = False
                h[[0, 5, 9], 18:21] = 0.5
                f = np.ones((12, N_DEFAULT_FEATURES), dtype=np.float32) * 10.0
                f[:, 1] = 50.0
                fm = np.zeros((12, N_DEFAULT_FEATURES), dtype=bool)
                fm[:, 18:21] = True
                h_list.append(h); hm_list.append(hm); f_list.append(f); fm_list.append(fm)
            np.savez(
                id_dir / "A_ID.npz",
                history=np.array(h_list, dtype=object),
                history_mask=np.array(hm_list, dtype=object),
                future=np.array(f_list, dtype=object),
                future_mask=np.array(fm_list, dtype=object),
                future_target_positions=np.tile([2, 6, 11], (n, 1)).astype(np.int64),
                target=rng.uniform(0.2, 0.7, size=(n, N_FUTURE, N_TARGETS)).astype(np.float32),
                target_mask=np.zeros((n, N_FUTURE, N_TARGETS), dtype=bool),
                climate=np.array(["Csa"] * n),
            )
            (id_dir / "A_ID.json").write_text(json.dumps({
                "feature_names": list(FEATURE_NAMES),
                "target_names": list(TARGET_NAMES),
                "metadata_records": [{"climate": "Csa"}] * n,
            }), encoding="utf-8")
            (tr_dir / "scaler.json").write_text(json.dumps({
                "mode": "standardization_arcsinh",
                "eps": 1e-5,
                "mean": [0.0] * N_DEFAULT_FEATURES,
                "var": [1.0] * N_DEFAULT_FEATURES,
                "target_mean": [0.4, 0.45, 0.3],
                "target_var": [0.03, 0.02, 0.02],
            }), encoding="utf-8")

            cfg = _cfg()
            cfg["data"]["root"] = "DATA"
            cfg["data"]["splits"] = {"train": "train_multi_output_clear_sky", "id": "val_chopped_multi_output_clear_sky"}
            cfg["data"]["scaler_file"] = "train_multi_output_clear_sky/scaler.json"
            cfg["preprocessing"]["domain_features"] = ["vpd"]
            nf = infer_num_features(cfg)
            model = build_model(cfg, nf)
            ckpt_path = root / "runs" / "dom_ckpt" / "best.pt"
            save_checkpoint(
                ckpt_path, model.state_dict(), cfg, nf, 0.1, 1,
                domain_stats={"mean": {"vpd": 0.65}, "var": {"vpd": 0.25}},
            )

            with mock.patch(
                "src.preprocessing.compute_domain_feature_stats",
                side_effect=AssertionError("eval non deve ricalcolare domain_stats sul train"),
            ):
                reports = run_evaluation(
                    [ckpt_path],
                    splits=("id",),
                    device="cpu",
                    summary_dir=root / "runs" / "sum",
                    make_plots=False,
                    project_root=root,
                    verbose=False,
                )
            self.assertEqual(len(reports), 1)
            self.assertEqual(reports[0]["splits"]["id"]["n_samples"], n)

    def test_eval_gbdt_and_mixed_neural_gbdt_ensemble_with_cqr(self) -> None:
        rng = np.random.default_rng(77)

        def write_area(dir_path: Path, area_name: str, n: int) -> None:
            h_arr = np.empty(n, dtype=object)
            hm_arr = np.empty(n, dtype=object)
            f_arr = np.empty(n, dtype=object)
            fm_arr = np.empty(n, dtype=object)
            targets = rng.uniform(0.2, 0.7, size=(n, N_FUTURE, N_TARGETS)).astype(np.float32)
            target_masks = np.zeros((n, N_FUTURE, N_TARGETS), dtype=bool)
            positions = np.zeros((n, N_FUTURE), dtype=np.int64)
            climates = np.array(["Csa"] * n)
            for i in range(n):
                lh, lf = 12, 18
                h = rng.normal(1.0, 0.5, size=(lh, N_DEFAULT_FEATURES)).astype(np.float32)
                hm = np.zeros((lh, N_DEFAULT_FEATURES), dtype=bool)
                hm[:, 18:21] = True
                hm[[0, 5, lh - 1], 18:21] = False
                h[[0, 5, lh - 1], 18:21] = rng.uniform(0.1, 0.8, size=(3, 3)).astype(np.float32)
                h[hm] = np.nan
                f = rng.normal(1.0, 0.5, size=(lf, N_DEFAULT_FEATURES)).astype(np.float32)
                fm = np.zeros((lf, N_DEFAULT_FEATURES), dtype=bool)
                fm[:, 18:21] = True
                f[fm] = np.nan
                positions[i] = [4, 9, 15]
                h_arr[i], hm_arr[i], f_arr[i], fm_arr[i] = h, hm, f, fm
            np.savez(
                dir_path / f"{area_name}.npz",
                history=h_arr, history_mask=hm_arr, future=f_arr, future_mask=fm_arr,
                target=targets, target_mask=target_masks, future_target_positions=positions,
                climate=climates,
            )
            meta = {
                "area": area_name,
                "feature_names": list(FEATURE_NAMES),
                "target_names": list(TARGET_NAMES),
                "metadata_records": [{"area": area_name, "climate": "Csa"} for _ in range(n)],
            }
            (dir_path / f"{area_name}.json").write_text(json.dumps(meta), encoding="utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tr_dir = root / "DATA" / "train_multi_output_clear_sky"
            id_dir = root / "DATA" / "val_chopped_multi_output_clear_sky"
            tr_dir.mkdir(parents=True)
            id_dir.mkdir(parents=True)
            write_area(tr_dir, "A1", 12)
            write_area(tr_dir, "A2", 12)
            write_area(id_dir, "A3", 8)
            (tr_dir / "scaler.json").write_text(json.dumps({
                "mode": "standardization_arcsinh",
                "eps": 1e-5,
                "mean": [0.0] * N_DEFAULT_FEATURES,
                "var": [1.0] * N_DEFAULT_FEATURES,
                "target_mean": [0.4, 0.45, 0.3],
                "target_var": [0.03, 0.02, 0.02],
            }), encoding="utf-8")

            cfg = copy.deepcopy(load_config())
            cfg["data"]["root"] = "DATA"
            cfg["data"]["splits"] = {"train": "train_multi_output_clear_sky", "id": "val_chopped_multi_output_clear_sky"}
            cfg["data"]["scaler_file"] = "train_multi_output_clear_sky/scaler.json"
            cfg["data"]["train_areas_file"] = None
            cfg["data"]["val_fraction"] = 0.5
            cfg["preprocessing"]["mask_wind_zeros"] = False
            cfg["preprocessing"]["domain_features"] = ["vpd"]
            cfg["training"]["epochs"] = 1
            cfg["training"]["batch_size"] = 8
            cfg["training"]["device"] = "cpu"

            loaders = build_dataloaders(cfg, splits=("train", "val"), project_root=root)
            cfg_mlp = copy.deepcopy(cfg)
            cfg_mlp["model"]["name"] = "residual_mlp"
            cfg_gbdt = copy.deepcopy(cfg)
            cfg_gbdt["model"]["name"] = "gbdt"
            cfg_gbdt["model"]["params"]["gbdt"]["max_iter"] = 6
            cfg_gbdt["model"]["params"]["gbdt"]["min_samples_leaf"] = 2
            cfg_gbdt["model"]["params"]["gbdt"]["n_jobs"] = 1

            r_mlp = train(cfg_mlp, loaders["train"], loaders["val"], output_dir=root / "runs" / "mlp_mix", verbose=False)
            r_gbdt = train(cfg_gbdt, loaders["train"], loaders["val"], output_dir=root / "runs" / "gbdt_mix", verbose=False)

            sum_dir = root / "runs" / "summary_mix"
            reports = run_evaluation(
                [r_mlp.checkpoint_path, r_gbdt.checkpoint_path],
                splits=("id",),
                device="cpu",
                summary_dir=sum_dir,
                save_preds=True,
                calibrate_cqr=True,
                ensemble=True,
                ensemble_name="ens_mix",
                make_plots=False,
                project_root=root,
                verbose=False,
            )
            self.assertEqual(
                [r["experiment"] for r in reports],
                ["mlp_mix", "mlp_mix+cqr", "gbdt_mix", "gbdt_mix+cqr", "ens_mix", "ens_mix+cqr"],
            )
            for rep in reports:
                self.assertTrue(np.isfinite(rep["splits"]["id"]["overall"]["mase"]))
                self.assertTrue(np.isfinite(rep["splits"]["id"]["overall"]["crps"]))
                self.assertEqual(rep["splits"]["id"]["overall"]["crossing_rate"], 0.0)
            self.assertTrue((sum_dir / "ens_mix" / "predictions_cqr_id.npz").is_file())

    def test_export_and_run_bundle_test_without_train_data_dir(self) -> None:
        rng = np.random.default_rng(99)

        def write_area(dir_path: Path, area_name: str, n: int) -> None:
            h_arr = np.empty(n, dtype=object)
            hm_arr = np.empty(n, dtype=object)
            f_arr = np.empty(n, dtype=object)
            fm_arr = np.empty(n, dtype=object)
            targets = rng.uniform(0.2, 0.7, size=(n, N_FUTURE, N_TARGETS)).astype(np.float32)
            target_masks = np.zeros((n, N_FUTURE, N_TARGETS), dtype=bool)
            positions = np.zeros((n, N_FUTURE), dtype=np.int64)
            climates = np.array(["unknown"] * n)
            for i in range(n):
                lh, lf = 12, 18
                h = rng.normal(1.0, 0.5, size=(lh, N_DEFAULT_FEATURES)).astype(np.float32)
                hm = np.zeros((lh, N_DEFAULT_FEATURES), dtype=bool)
                hm[:, 18:21] = True
                hm[[0, 5, lh - 1], 18:21] = False
                h[[0, 5, lh - 1], 18:21] = rng.uniform(0.1, 0.8, size=(3, 3)).astype(np.float32)
                h[hm] = np.nan
                f = rng.normal(1.0, 0.5, size=(lf, N_DEFAULT_FEATURES)).astype(np.float32)
                fm = np.zeros((lf, N_DEFAULT_FEATURES), dtype=bool)
                fm[:, 18:21] = True
                f[fm] = np.nan
                positions[i] = [4, 9, 15]
                h_arr[i], hm_arr[i], f_arr[i], fm_arr[i] = h, hm, f, fm
            np.savez(
                dir_path / f"{area_name}.npz",
                history=h_arr, history_mask=hm_arr, future=f_arr, future_mask=fm_arr,
                target=targets, target_mask=target_masks, future_target_positions=positions,
                climate=climates,
            )
            meta = {
                "area": area_name,
                "feature_names": list(FEATURE_NAMES),
                "target_names": list(TARGET_NAMES),
                "metadata_records": [{"area": area_name, "climate": "unknown"} for _ in range(n)],
            }
            (dir_path / f"{area_name}.json").write_text(json.dumps(meta), encoding="utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tr_dir = root / "train_tmp"
            hidden_dir = root / "external_hidden"
            tr_dir.mkdir(parents=True)
            hidden_dir.mkdir(parents=True)
            write_area(tr_dir, "A1", 12)
            write_area(tr_dir, "A2", 12)
            write_area(hidden_dir, "H1", 8)

            scaler_src = root / "scaler_src.json"
            scaler_src.write_text(json.dumps({
                "mode": "standardization_arcsinh",
                "eps": 1e-5,
                "mean": [0.0] * N_DEFAULT_FEATURES,
                "var": [1.0] * N_DEFAULT_FEATURES,
                "target_mean": [0.4, 0.45, 0.3],
                "target_var": [0.03, 0.02, 0.02],
            }), encoding="utf-8")

            cfg = copy.deepcopy(load_config())
            cfg["data"]["root"] = "."
            cfg["data"]["splits"] = {"train": "train_tmp"}
            cfg["data"]["scaler_file"] = "scaler_src.json"
            cfg["data"]["train_areas_file"] = None
            cfg["data"]["val_fraction"] = 0.5
            cfg["preprocessing"]["mask_wind_zeros"] = False
            cfg["preprocessing"]["domain_features"] = ["vpd"]
            cfg["training"]["epochs"] = 1
            cfg["training"]["batch_size"] = 8
            cfg["training"]["device"] = "cpu"

            loaders = build_dataloaders(cfg, splits=("train", "val"), project_root=root)
            cfg_mlp = copy.deepcopy(cfg)
            cfg_mlp["model"]["name"] = "residual_mlp"
            cfg_gbdt = copy.deepcopy(cfg)
            cfg_gbdt["model"]["name"] = "gbdt"
            cfg_gbdt["model"]["params"]["gbdt"]["max_iter"] = 6
            cfg_gbdt["model"]["params"]["gbdt"]["min_samples_leaf"] = 2
            cfg_gbdt["model"]["params"]["gbdt"]["n_jobs"] = 1

            r_mlp = train(cfg_mlp, loaders["train"], loaders["val"], output_dir=root / "runs" / "mlp_b", verbose=False)
            r_gbdt = train(cfg_gbdt, loaders["train"], loaders["val"], output_dir=root / "runs" / "gbdt_b", verbose=False)

            offsets = np.full((N_FUTURE, N_TARGETS), 0.012, dtype=np.float64)
            bundle_dir = root / "bundle"
            export_ensemble_bundle(
                [r_mlp.checkpoint_path, r_gbdt.checkpoint_path],
                scaler_src,
                offsets,
                bundle_dir,
                ensemble_name="ens_bundle",
            )

            # Verifica esplicita in totale assenza di DATA/train_multi_output_clear_sky/
            isolated_root = root / "isolated_repo"
            isolated_root.mkdir()
            out_dir = isolated_root / "out"
            rc = cli.main([
                "test",
                str(hidden_dir),
                "--bundle-dir",
                str(bundle_dir),
                "--device",
                "cpu",
                "--output-dir",
                str(out_dir),
                "--save-preds",
                "--no-plots",
            ])
            self.assertEqual(rc, 0)
            for fname in (
                "metrics.json",
                "metrics_cqr.json",
                "summary.csv",
                "summary.md",
                "predictions_test.npz",
                "predictions_cqr_test.npz",
            ):
                self.assertTrue((out_dir / fname).is_file(), f"Manca {fname}")

            raw_npz = load_predictions_npz(out_dir / "predictions_test.npz")
            cqr_npz = load_predictions_npz(out_dir / "predictions_cqr_test.npz")
            expected_cqr = apply_cqr_offsets(raw_npz["preds_raw"], offsets).astype(np.float32)
            np.testing.assert_allclose(cqr_npz["preds_raw"], expected_cqr, atol=1e-6)

            res = run_bundle_test(
                hidden_dir,
                bundle_dir=bundle_dir,
                device="cpu",
                output_dir=isolated_root / "out_api",
                make_plots=False,
                project_root=isolated_root,
                verbose=False,
            )
            self.assertEqual(res["cqr"]["experiment"], "ens_bundle+cqr")
            self.assertTrue(np.isfinite(res["cqr"]["splits"]["test"]["overall"]["mase"]))


if __name__ == "__main__":
    unittest.main()
