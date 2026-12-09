"""Test unitari per baseline, modelli principali (GRU, Transformer) e factory `build_model` (src/models/).

Tutti i test usano il dummy batch del contratto: non serve DATA/.
Esecuzione:  python -m unittest discover tests
"""

from __future__ import annotations

import copy
import unittest

import torch

from src.config import load_config
from src.contract import N_DEFAULT_FEATURES, make_dummy_batch, validate_predictions
from src.losses import PinballLoss
from src.models import (
    MODEL_REGISTRY,
    CrossAttentionForecaster,
    EncoderDecoderGRU,
    PersistenceModel,
    ProbabilisticPersistenceModel,
    QuantileGBDTModel,
    ResidualMLPBaseline,
    build_model,
    infer_future_feature_indices,
    infer_num_features,
    infer_target_history_indices,
)
from src.models.common import gather_time_steps


def _randomize_head(head) -> None:
    """Inizializza casualmente i pesi finali della testa (che partono a zero = persistenza)."""
    if head.proj is not None:
        torch.nn.init.normal_(head.proj.weight, std=0.1)
    else:
        for sub_head in head.target_heads:
            torch.nn.init.normal_(sub_head[-1].weight, std=0.1)


def _make_mlp(num_features: int = N_DEFAULT_FEATURES, **kwargs) -> ResidualMLPBaseline:
    """MLP in modalità eval con testa a pesi casuali.

    La testa parte con pesi a zero (il modello coincide con la persistenza e
    non dipende dagli input): per i test che verificano DA COSA dipendono le
    predizioni le diamo pesi casuali, come dopo qualche passo di training.
    """
    torch.manual_seed(0)
    model = ResidualMLPBaseline(num_features=num_features, **kwargs)
    _randomize_head(model.head)
    return model.eval()


class TestPersistenceModel(unittest.TestCase):
    def test_repeats_last_obs_for_every_step_and_quantile(self) -> None:
        batch = make_dummy_batch(batch_size=5)
        model = PersistenceModel()
        preds = model(batch)

        validate_predictions(preds, batch_size=5, require_monotonic_quantiles=True)
        expected = batch["last_obs"][:, None, :, None].expand(-1, 3, -1, 3)
        torch.testing.assert_close(preds, expected)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 0)


class TestProbabilisticPersistenceModel(unittest.TestCase):
    def test_fit_from_loader_matches_empirical_residual_quantiles(self) -> None:
        b1 = make_dummy_batch(batch_size=12, seed=10)
        b2 = make_dummy_batch(batch_size=8, seed=11)
        model = ProbabilisticPersistenceModel().fit_from_loader([b1, b2])

        self.assertTrue(bool(model.fitted.item()))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 0)

        preds = model(b1)
        validate_predictions(preds, batch_size=12, require_monotonic_quantiles=True)

        # Verifica che gli offset coincidano con i quantili empirici dei residui validi.
        res1 = (b1["target"] - b1["last_obs"][:, None, :]).masked_fill(b1["target_mask"], float("nan"))
        res2 = (b2["target"] - b2["last_obs"][:, None, :]).masked_fill(b2["target_mask"], float("nan"))
        all_res = torch.cat([res1, res2], dim=0).numpy()
        for h in range(3):
            for c in range(3):
                valid = all_res[:, h, c]
                valid = valid[valid == valid]  # rimuove NaN
                expected_q = torch.tensor(
                    [float(torch.quantile(torch.tensor(valid, dtype=torch.float64), q)) for q in (0.1, 0.5, 0.9)],
                    dtype=torch.float32,
                )
                torch.testing.assert_close(model.offsets[h, c], expected_q, atol=1e-5, rtol=1e-5)

    def test_center_on_last_obs_keeps_median_equal_to_persistence(self) -> None:
        batch = make_dummy_batch(batch_size=16, seed=21)
        model = ProbabilisticPersistenceModel(center_on_last_obs=True).fit_from_loader([batch])
        preds = model(batch)
        validate_predictions(preds, batch_size=16, require_monotonic_quantiles=True)
        torch.testing.assert_close(preds[..., 1], PersistenceModel()(batch)[..., 1])


class TestResidualMLPBaseline(unittest.TestCase):
    def test_contract_and_monotonic_quantiles(self) -> None:
        batch = make_dummy_batch(batch_size=8)
        preds = _make_mlp()(batch)
        validate_predictions(preds, batch_size=8, require_monotonic_quantiles=True)

    def test_untrained_model_equals_persistence(self) -> None:
        # Pesi della testa a zero: mediana = last_obs, come la persistenza.
        batch = make_dummy_batch(batch_size=4)
        model = ResidualMLPBaseline(num_features=N_DEFAULT_FEATURES).eval()
        median = model(batch)[..., 1]
        torch.testing.assert_close(median, PersistenceModel()(batch)[..., 1])

    def test_default_and_ablated_feature_counts(self) -> None:
        for num_features in (N_DEFAULT_FEATURES, N_DEFAULT_FEATURES - 1):
            batch = make_dummy_batch(batch_size=4, num_features=num_features)
            preds = _make_mlp(num_features=num_features)(batch)
            validate_predictions(preds, batch_size=4, require_monotonic_quantiles=True)

        # Numero di feature del batch diverso da quello del modello -> errore chiaro.
        with self.assertRaises(ValueError):
            _make_mlp(num_features=N_DEFAULT_FEATURES)(make_dummy_batch(num_features=N_DEFAULT_FEATURES - 1))

    def test_long_sequences_160_days(self) -> None:
        batch = make_dummy_batch(
            batch_size=3, min_hist_len=150, max_hist_len=160, min_fut_len=150, max_fut_len=160
        )
        validate_predictions(_make_mlp()(batch), batch_size=3, require_monotonic_quantiles=True)

    def test_metadata_and_targets_do_not_affect_predictions(self) -> None:
        # Zero leakage: area, climate, sample_idx e i target non devono influire.
        batch = make_dummy_batch(batch_size=6)
        model = _make_mlp()
        reference = model(batch)

        altered = dict(batch)
        altered["area"] = ["ALTRA_AREA"] * 6
        altered["climate"] = ["unknown"] * 6
        altered["sample_idx"] = batch["sample_idx"] + 1000
        altered["target"] = torch.randn_like(batch["target"]) * 10.0
        altered["target_raw"] = torch.rand_like(batch["target_raw"])
        torch.testing.assert_close(model(altered), reference)

    def test_step1_ignores_future_after_its_target(self) -> None:
        # Causalità: cambiando il meteo futuro DOPO il giorno del 1° target,
        # la predizione dello step 1 non cambia, quella dello step 3 sì.
        batch = make_dummy_batch(batch_size=8, seed=1)
        model = _make_mlp()
        reference = model(batch)

        first_target = batch["future_target_positions"][:, 0]                    # (B,)
        days = torch.arange(batch["future"].shape[1]).unsqueeze(0)              # (1, T_f)
        after_first = (days > first_target.unsqueeze(1)).unsqueeze(-1)          # (B, T_f, 1)
        change = after_first & ~batch["future_mask"]                            # solo valori osservati

        altered = dict(batch)
        altered["future"] = torch.where(change, batch["future"] + 5.0, batch["future"])
        preds = model(altered)

        torch.testing.assert_close(preds[:, 0], reference[:, 0])
        self.assertFalse(torch.allclose(preds[:, 2], reference[:, 2]))

    def test_works_with_fully_masked_future(self) -> None:
        # Caso estremo (più forte dell'ablation use_future_meteo: false): nessun
        # dato futuro osservato. Le medie su finestre vuote non devono dare NaN.
        batch = make_dummy_batch(batch_size=4)
        altered = dict(batch)
        altered["future_mask"] = torch.ones_like(batch["future_mask"])
        altered["future"] = torch.zeros_like(batch["future"])
        validate_predictions(_make_mlp()(altered), batch_size=4, require_monotonic_quantiles=True)

    def test_no_delta_t_ablation_does_not_leak_history_or_horizon_lengths(self) -> None:
        # Con add_delta_t=False (tutti i tensori delta_t azzerati), due sequenze con
        # medie e frazioni osservate identiche ma lunghezze/posizioni target diverse
        # devono produrre esattamente la stessa predizione (zero leakage di Δt).
        F = N_DEFAULT_FEATURES
        b_short = make_dummy_batch(
            batch_size=1, num_features=F, min_hist_len=12, max_hist_len=12,
            min_fut_len=15, max_fut_len=15, add_delta_t=False, seed=31,
        )
        b_long = make_dummy_batch(
            batch_size=1, num_features=F, min_hist_len=24, max_hist_len=24,
            min_fut_len=30, max_fut_len=30, add_delta_t=False, seed=31,
        )
        const_h = torch.full((1, 1, F), 0.25)
        const_f = torch.full((1, 1, F), -0.15)
        for b, lh, lf, pos in ((b_short, 12, 15, [2, 6, 11]), (b_long, 24, 30, [5, 14, 29])):
            b["history"] = const_h.expand(1, lh, F).clone()
            b["history_mask"] = torch.zeros((1, lh, F), dtype=torch.bool)
            b["history_mask"][:, :, 18:21] = True
            # Stessa frazione osservata (25%) e stessi valori sui clear-sky per isolare history_len.
            if lh == 12:
                obs_idx = [0, 6, 11]
                obs_vals = torch.tensor([[0.2, 0.3, 0.1], [0.35, 0.4, 0.2], [0.5, 0.55, 0.3]])
            else:
                obs_idx = [0, 1, 10, 11, 22, 23]
                obs_vals = torch.tensor([
                    [0.2, 0.3, 0.1], [0.2, 0.3, 0.1],
                    [0.35, 0.4, 0.2], [0.35, 0.4, 0.2],
                    [0.5, 0.55, 0.3], [0.5, 0.55, 0.3],
                ])
            b["history_mask"][0, obs_idx, 18:21] = False
            b["history"][0, obs_idx, 18:21] = obs_vals
            b["history"] = b["history"].masked_fill(b["history_mask"], 0.0)
            b["future"] = const_f.expand(1, lf, F).clone()
            b["future_mask"] = torch.zeros((1, lf, F), dtype=torch.bool)
            b["future_mask"][:, :, 18:21] = True
            b["future"] = b["future"].masked_fill(b["future_mask"], 0.0)
            b["future_target_positions"] = torch.tensor([pos], dtype=torch.int64)
            b["last_obs"] = torch.tensor([[0.5, 0.55, 0.3]])

        # 1. Nessun leakage di history_len né di window_len/target_positions.
        model_no_trends = _make_mlp(num_features=F, use_trend_features=False)
        torch.testing.assert_close(model_no_trends(b_short), model_no_trends(b_long), atol=1e-6, rtol=1e-6)

        # 2. Anche con use_trend_features=True: cambiare future_target_positions a parità di feature
        #    non deve cambiare nulla quando add_delta_t=False.
        b_alt_pos = dict(b_short)
        b_alt_pos["future"] = const_f.expand(1, 30, F).clone()
        b_alt_pos["future_mask"] = torch.zeros((1, 30, F), dtype=torch.bool)
        b_alt_pos["future_mask"][:, :, 18:21] = True
        b_alt_pos["future"] = b_alt_pos["future"].masked_fill(b_alt_pos["future_mask"], 0.0)
        b_alt_pos["future_padding_mask"] = torch.zeros((1, 30), dtype=torch.bool)
        b_alt_pos["future_len"] = torch.tensor([30], dtype=torch.int64)
        b_alt_pos["future_delta_t"] = torch.zeros((1, 30), dtype=torch.float32)
        b_alt_pos["future_target_positions"] = torch.tensor([[5, 14, 29]], dtype=torch.int64)
        model_with_trends = _make_mlp(num_features=F, use_trend_features=True)
        torch.testing.assert_close(model_with_trends(b_short), model_with_trends(b_alt_pos), atol=1e-6, rtol=1e-6)

    def test_loss_decreases_when_overfitting_one_batch(self) -> None:
        # Sanity check: su un solo batch la rete deve riuscire a ridurre molto la loss.
        torch.manual_seed(0)
        batch = make_dummy_batch(batch_size=16, seed=3)
        model = ResidualMLPBaseline(num_features=N_DEFAULT_FEATURES, dropout=0.0)
        criterion = PinballLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

        with torch.no_grad():
            initial = criterion(model(batch), batch["target"], batch["target_mask"]).item()
        for _ in range(150):
            optimizer.zero_grad()
            loss = criterion(model(batch), batch["target"], batch["target_mask"])
            loss.backward()
            optimizer.step()
        self.assertLess(loss.item(), 0.5 * initial)


class TestEncoderDecoderGRU(unittest.TestCase):
    """Test per il Modello A (Encoder BiGRU su history + Decoder GRU causale su future)."""

    @staticmethod
    def _make_gru(num_features: int = N_DEFAULT_FEATURES, **kwargs) -> EncoderDecoderGRU:
        # Pesi casuali sulla testa (che di default parte a zero = persistenza) per
        # verificare da quali input dipendono davvero le predizioni.
        torch.manual_seed(0)
        params = {"hidden_dim": 32, "num_layers": 2, "dropout": 0.0, **kwargs}
        model = EncoderDecoderGRU(num_features=num_features, **params)
        _randomize_head(model.head)
        return model.eval()

    def test_contract_and_monotonic_quantiles(self) -> None:
        batch = make_dummy_batch(batch_size=8)
        for bidir in (True, False):
            preds = self._make_gru(bidirectional_encoder=bidir)(batch)
            validate_predictions(preds, batch_size=8, require_monotonic_quantiles=True)

    def test_untrained_model_equals_persistence(self) -> None:
        batch = make_dummy_batch(batch_size=4)
        model = EncoderDecoderGRU(num_features=N_DEFAULT_FEATURES, hidden_dim=32).eval()
        torch.testing.assert_close(model(batch)[..., 1], PersistenceModel()(batch)[..., 1])

    def test_default_and_ablated_feature_counts(self) -> None:
        for num_features in (N_DEFAULT_FEATURES, N_DEFAULT_FEATURES - 1):
            batch = make_dummy_batch(batch_size=4, num_features=num_features)
            preds = self._make_gru(num_features=num_features)(batch)
            validate_predictions(preds, batch_size=4, require_monotonic_quantiles=True)

        with self.assertRaises(ValueError):
            self._make_gru(num_features=N_DEFAULT_FEATURES)(make_dummy_batch(num_features=N_DEFAULT_FEATURES - 1))

    def test_long_sequences_160_days(self) -> None:
        batch = make_dummy_batch(
            batch_size=3, min_hist_len=150, max_hist_len=160, min_fut_len=150, max_fut_len=160
        )
        validate_predictions(self._make_gru()(batch), batch_size=3, require_monotonic_quantiles=True)

    def test_metadata_and_targets_do_not_affect_predictions(self) -> None:
        batch = make_dummy_batch(batch_size=6)
        model = self._make_gru()
        reference = model(batch)

        altered = dict(batch)
        altered["area"] = ["ALTRA_AREA"] * 6
        altered["climate"] = ["unknown"] * 6
        altered["sample_idx"] = batch["sample_idx"] + 1000
        altered["target"] = torch.randn_like(batch["target"]) * 10.0
        altered["target_raw"] = torch.rand_like(batch["target_raw"])
        torch.testing.assert_close(model(altered), reference)

    def test_decoder_is_strictly_causal(self) -> None:
        # Modificando il meteo futuro DOPO il 1° target, la predizione dello step 1
        # non deve cambiare di una virgola, mentre quella dello step 3 deve cambiare.
        batch = make_dummy_batch(batch_size=8, seed=7)
        model = self._make_gru()
        reference = model(batch)

        first_target = batch["future_target_positions"][:, 0]
        days = torch.arange(batch["future"].shape[1]).unsqueeze(0)
        after_first = (days > first_target.unsqueeze(1)).unsqueeze(-1)
        change = after_first & ~batch["future_mask"]

        altered = dict(batch)
        altered["future"] = torch.where(change, batch["future"] + 5.0, batch["future"])
        preds = model(altered)

        torch.testing.assert_close(preds[:, 0], reference[:, 0])
        self.assertFalse(torch.allclose(preds[:, 2], reference[:, 2]))

    def test_padding_does_not_affect_predictions(self) -> None:
        # Aggiungendo 10 giorni extra di padding a destra (sia su history che su future),
        # pack_padded_sequence deve produrre esattamente le stesse predizioni.
        batch = make_dummy_batch(batch_size=4, seed=4)
        model = self._make_gru()
        reference = model(batch)

        B, _, F = batch["history"].shape
        extra = 10
        padded = dict(batch)
        padded["history"] = torch.cat([batch["history"], torch.full((B, extra, F), 99.0)], dim=1)
        padded["history_mask"] = torch.cat([batch["history_mask"], torch.ones((B, extra, F), dtype=torch.bool)], dim=1)
        padded["history_padding_mask"] = torch.cat([batch["history_padding_mask"], torch.ones((B, extra), dtype=torch.bool)], dim=1)
        padded["history_delta_t"] = torch.cat([batch["history_delta_t"], torch.zeros((B, extra))], dim=1)

        padded["future"] = torch.cat([batch["future"], torch.full((B, extra, F), -99.0)], dim=1)
        padded["future_mask"] = torch.cat([batch["future_mask"], torch.ones((B, extra, F), dtype=torch.bool)], dim=1)
        padded["future_padding_mask"] = torch.cat([batch["future_padding_mask"], torch.ones((B, extra), dtype=torch.bool)], dim=1)
        padded["future_delta_t"] = torch.cat([batch["future_delta_t"], torch.zeros((B, extra))], dim=1)

        torch.testing.assert_close(model(padded), reference, atol=1e-5, rtol=1e-5)

    def test_works_with_fully_masked_future(self) -> None:
        batch = make_dummy_batch(batch_size=4)
        altered = dict(batch)
        altered["future_mask"] = torch.ones_like(batch["future_mask"])
        altered["future"] = torch.zeros_like(batch["future"])
        validate_predictions(self._make_gru()(altered), batch_size=4, require_monotonic_quantiles=True)

    def test_loss_decreases_when_overfitting_one_batch(self) -> None:
        torch.manual_seed(0)
        batch = make_dummy_batch(batch_size=12, seed=5)
        model = EncoderDecoderGRU(num_features=N_DEFAULT_FEATURES, hidden_dim=32, num_layers=1, dropout=0.0)
        criterion = PinballLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

        with torch.no_grad():
            initial = criterion(model(batch), batch["target"], batch["target_mask"]).item()
        for _ in range(120):
            optimizer.zero_grad()
            loss = criterion(model(batch), batch["target"], batch["target_mask"])
            loss.backward()
            optimizer.step()
        self.assertLess(loss.item(), 0.5 * initial)

    def test_odd_hidden_dim_raises(self) -> None:
        with self.assertRaises(ValueError):
            EncoderDecoderGRU(num_features=N_DEFAULT_FEATURES, hidden_dim=33)


class TestCrossAttentionForecaster(unittest.TestCase):
    """Test per il Modello B (Encoder–Decoder Transformer con Cross-Attention)."""

    @staticmethod
    def _make_transformer(num_features: int = N_DEFAULT_FEATURES, **kwargs) -> CrossAttentionForecaster:
        torch.manual_seed(0)
        params = {
            "d_model": 32,
            "nhead": 4,
            "num_encoder_layers": 2,
            "num_decoder_layers": 2,
            "dim_feedforward": 64,
            "dropout": 0.0,
            **kwargs,
        }
        model = CrossAttentionForecaster(num_features=num_features, **params)
        _randomize_head(model.head)
        return model.eval()

    def test_contract_and_monotonic_quantiles(self) -> None:
        batch = make_dummy_batch(batch_size=8)
        for gating in (True, False):
            preds = self._make_transformer(use_gating=gating)(batch)
            validate_predictions(preds, batch_size=8, require_monotonic_quantiles=True)

    def test_untrained_model_equals_persistence(self) -> None:
        batch = make_dummy_batch(batch_size=4)
        model = CrossAttentionForecaster(num_features=N_DEFAULT_FEATURES, d_model=32, nhead=4).eval()
        torch.testing.assert_close(model(batch)[..., 1], PersistenceModel()(batch)[..., 1])

    def test_default_and_ablated_feature_counts(self) -> None:
        for num_features in (N_DEFAULT_FEATURES, N_DEFAULT_FEATURES - 1):
            batch = make_dummy_batch(batch_size=4, num_features=num_features)
            preds = self._make_transformer(num_features=num_features)(batch)
            validate_predictions(preds, batch_size=4, require_monotonic_quantiles=True)

        with self.assertRaises(ValueError):
            self._make_transformer(num_features=N_DEFAULT_FEATURES)(
                make_dummy_batch(num_features=N_DEFAULT_FEATURES - 1)
            )

    def test_long_sequences_160_days(self) -> None:
        batch = make_dummy_batch(
            batch_size=3, min_hist_len=150, max_hist_len=160, min_fut_len=150, max_fut_len=160
        )
        validate_predictions(self._make_transformer()(batch), batch_size=3, require_monotonic_quantiles=True)

    def test_metadata_and_targets_do_not_affect_predictions(self) -> None:
        batch = make_dummy_batch(batch_size=6)
        model = self._make_transformer()
        reference = model(batch)

        altered = dict(batch)
        altered["area"] = ["ALTRA_AREA"] * 6
        altered["climate"] = ["unknown"] * 6
        altered["sample_idx"] = batch["sample_idx"] + 1000
        altered["target"] = torch.randn_like(batch["target"]) * 10.0
        altered["target_raw"] = torch.rand_like(batch["target_raw"])
        torch.testing.assert_close(model(altered), reference)

    def test_decoder_is_strictly_causal(self) -> None:
        # Modificando il meteo futuro DOPO il 1° target, la maschera causale del
        # Transformer Decoder deve lasciare identica la predizione dello step 1.
        batch = make_dummy_batch(batch_size=8, seed=9)
        model = self._make_transformer()
        reference = model(batch)

        first_target = batch["future_target_positions"][:, 0]
        days = torch.arange(batch["future"].shape[1]).unsqueeze(0)
        after_first = (days > first_target.unsqueeze(1)).unsqueeze(-1)
        change = after_first & ~batch["future_mask"]

        altered = dict(batch)
        altered["future"] = torch.where(change, batch["future"] + 5.0, batch["future"])
        preds = model(altered)

        torch.testing.assert_close(preds[:, 0], reference[:, 0], atol=1e-5, rtol=1e-5)
        self.assertFalse(torch.allclose(preds[:, 2], reference[:, 2]))

    def test_padding_does_not_affect_predictions(self) -> None:
        # Aggiungendo 10 giorni di padding finto (valori estremi 99/-99),
        # key_padding_mask deve bloccarli del tutto nell'attention.
        batch = make_dummy_batch(batch_size=4, seed=6)
        model = self._make_transformer()
        reference = model(batch)

        B, _, F = batch["history"].shape
        extra = 10
        padded = dict(batch)
        padded["history"] = torch.cat([batch["history"], torch.full((B, extra, F), 99.0)], dim=1)
        padded["history_mask"] = torch.cat([batch["history_mask"], torch.ones((B, extra, F), dtype=torch.bool)], dim=1)
        padded["history_padding_mask"] = torch.cat([batch["history_padding_mask"], torch.ones((B, extra), dtype=torch.bool)], dim=1)
        padded["history_delta_t"] = torch.cat([batch["history_delta_t"], torch.zeros((B, extra))], dim=1)

        padded["future"] = torch.cat([batch["future"], torch.full((B, extra, F), -99.0)], dim=1)
        padded["future_mask"] = torch.cat([batch["future_mask"], torch.ones((B, extra, F), dtype=torch.bool)], dim=1)
        padded["future_padding_mask"] = torch.cat([batch["future_padding_mask"], torch.ones((B, extra), dtype=torch.bool)], dim=1)
        padded["future_delta_t"] = torch.cat([batch["future_delta_t"], torch.zeros((B, extra))], dim=1)

        torch.testing.assert_close(model(padded), reference, atol=1e-5, rtol=1e-5)

    def test_works_with_fully_masked_future(self) -> None:
        batch = make_dummy_batch(batch_size=4)
        altered = dict(batch)
        altered["future_mask"] = torch.ones_like(batch["future_mask"])
        altered["future"] = torch.zeros_like(batch["future"])
        validate_predictions(self._make_transformer()(altered), batch_size=4, require_monotonic_quantiles=True)

    def test_loss_decreases_when_overfitting_one_batch(self) -> None:
        torch.manual_seed(0)
        batch = make_dummy_batch(batch_size=12, seed=8)
        model = CrossAttentionForecaster(
            num_features=N_DEFAULT_FEATURES,
            d_model=32,
            nhead=4,
            num_encoder_layers=1,
            num_decoder_layers=1,
            dim_feedforward=64,
            dropout=0.0,
        )
        criterion = PinballLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

        with torch.no_grad():
            initial = criterion(model(batch), batch["target"], batch["target_mask"]).item()
        for _ in range(120):
            optimizer.zero_grad()
            loss = criterion(model(batch), batch["target"], batch["target_mask"])
            loss.backward()
            optimizer.step()
        self.assertLess(loss.item(), 0.5 * initial)

    def test_invalid_dimensions_raise(self) -> None:
        with self.assertRaises(ValueError):
            CrossAttentionForecaster(num_features=N_DEFAULT_FEATURES, d_model=30, nhead=4)  # non divisibile
        with self.assertRaises(ValueError):
            CrossAttentionForecaster(num_features=N_DEFAULT_FEATURES, d_model=33, nhead=3)  # dispari


class TestQuantileGBDTModel(unittest.TestCase):
    """Test per il Modello C (`QuantileGBDTModel`, HistGradientBoosting NaN-nativo)."""

    @staticmethod
    def _make_fitted_gbdt(num_features: int = N_DEFAULT_FEATURES, **kwargs) -> QuantileGBDTModel:
        b1 = make_dummy_batch(batch_size=24, num_features=num_features, seed=10)
        b2 = make_dummy_batch(batch_size=16, num_features=num_features, seed=11)
        val_b = make_dummy_batch(batch_size=12, num_features=num_features, seed=12)
        params = {"max_iter": 12, "min_samples_leaf": 4, "n_jobs": 1, **kwargs}
        model = QuantileGBDTModel(num_features=num_features, **params)
        return model.fit_from_loaders([b1, b2], [val_b], seed=42, verbose=False)

    def test_untrained_equals_persistence_and_fitted_respects_contract(self) -> None:
        batch = make_dummy_batch(batch_size=8, seed=1)
        untrained = QuantileGBDTModel(num_features=N_DEFAULT_FEATURES, max_iter=5, n_jobs=1)
        self.assertFalse(bool(untrained.fitted.item()))
        torch.testing.assert_close(untrained(batch), PersistenceModel()(batch))

        model = self._make_fitted_gbdt()
        self.assertTrue(bool(model.fitted.item()))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 0)
        preds = model(batch)
        validate_predictions(preds, batch_size=8, require_monotonic_quantiles=True)
        self.assertFalse(torch.allclose(preds, PersistenceModel()(batch)))

    def test_strictly_causal_and_metadata_leak_free(self) -> None:
        model = self._make_fitted_gbdt()
        batch = make_dummy_batch(batch_size=8, seed=2)
        ref = model(batch)

        # Zero leakage da metadati e target.
        altered_meta = dict(batch)
        altered_meta["area"] = ["ALTRA"] * 8
        altered_meta["climate"] = ["unknown"] * 8
        altered_meta["target"] = torch.randn_like(batch["target"]) * 5.0
        altered_meta["target_raw"] = torch.rand_like(batch["target_raw"])
        torch.testing.assert_close(model(altered_meta), ref)

        # Causalità: alterando il futuro dopo il 1° target, lo step 1 resta identico.
        first_target = batch["future_target_positions"][:, 0]
        days = torch.arange(batch["future"].shape[1]).unsqueeze(0)
        after_first = (days > first_target.unsqueeze(1)).unsqueeze(-1)
        change = after_first & ~batch["future_mask"]
        altered_fut = dict(batch)
        altered_fut["future"] = torch.where(change, batch["future"] + 5.0, batch["future"])
        preds_fut = model(altered_fut)
        torch.testing.assert_close(preds_fut[:, 0], ref[:, 0])

    def test_handles_long_sequences_and_fully_masked_future_with_native_nans(self) -> None:
        model = self._make_fitted_gbdt()
        long_b = make_dummy_batch(
            batch_size=3, min_hist_len=150, max_hist_len=160, min_fut_len=150, max_fut_len=160, seed=4
        )
        validate_predictions(model(long_b), batch_size=3, require_monotonic_quantiles=True)

        masked_b = dict(long_b)
        masked_b["future_mask"] = torch.ones_like(long_b["future_mask"])
        masked_b["future"] = torch.zeros_like(long_b["future"])
        validate_predictions(model(masked_b), batch_size=3, require_monotonic_quantiles=True)

    def test_fit_with_fully_masked_future_ablation_handles_all_nan_columns(self) -> None:
        def _mask_future(b: dict) -> dict:
            out = dict(b)
            out["future_mask"] = torch.ones_like(b["future_mask"])
            out["future"] = torch.zeros_like(b["future"])
            return out

        tr = [_mask_future(make_dummy_batch(batch_size=20, seed=30)), _mask_future(make_dummy_batch(batch_size=20, seed=31))]
        va = [_mask_future(make_dummy_batch(batch_size=10, seed=32))]
        model = QuantileGBDTModel(num_features=N_DEFAULT_FEATURES, max_iter=8, min_samples_leaf=4, n_jobs=1)
        model.fit_from_loaders(tr, va, seed=42, verbose=False)
        validate_predictions(model(va[0]), batch_size=10, require_monotonic_quantiles=True)

    def test_extra_state_round_trip_gives_identical_predictions(self) -> None:
        model = self._make_fitted_gbdt()
        batch = make_dummy_batch(batch_size=6, seed=9)
        expected = model(batch)

        payload = model.export_extra_state()
        assert payload is not None
        self.assertEqual(payload.dtype, torch.uint8)

        reloaded = QuantileGBDTModel(num_features=N_DEFAULT_FEATURES, max_iter=12, min_samples_leaf=4, n_jobs=1)
        reloaded.load_extra_state(payload)
        torch.testing.assert_close(reloaded(batch), expected)

    def test_build_model_infers_future_feature_indices(self) -> None:
        cfg = copy.deepcopy(load_config())
        cfg["model"]["name"] = "gbdt"
        model = build_model(cfg)
        self.assertIsInstance(model, QuantileGBDTModel)
        self.assertEqual(model.future_col_indices, infer_future_feature_indices(cfg))
        # Con config.yaml (F=27: 20 base + 7 domain), le 3 target e le 2 clorofille sono escluse -> 22.
        self.assertEqual(len(model.future_col_indices), 22)

    def test_compat_unpickler_remaps_legacy_sklearn_loss_module(self) -> None:
        import io
        from sklearn._loss import _loss as sklearn_cy_loss
        from src.models.gbdt import _SklearnCompatUnpickler

        cls = _SklearnCompatUnpickler(io.BytesIO()).find_class("_loss", "CyPinballLoss")
        self.assertIs(cls, sklearn_cy_loss.CyPinballLoss)


class TestBuildModel(unittest.TestCase):
    def test_builds_model_from_config(self) -> None:
        cfg = load_config()
        model = build_model(cfg)
        self.assertIsInstance(model, ResidualMLPBaseline)
        self.assertEqual(model.num_features, infer_num_features(cfg))
        # I parametri del blocco model.params.residual_mlp vengono applicati.
        self.assertEqual(model.mlp[0].out_features, cfg["model"]["params"]["residual_mlp"]["hidden_dim"])

        cfg_persistence = copy.deepcopy(cfg)
        cfg_persistence["model"]["name"] = "persistence"
        self.assertIsInstance(build_model(cfg_persistence), PersistenceModel)

    def test_every_registered_model_respects_the_contract(self) -> None:
        cfg = copy.deepcopy(load_config())
        batch = make_dummy_batch(
            batch_size=4,
            num_features=infer_num_features(cfg),
            target_col_indices=infer_target_history_indices(cfg),
        )
        for name in MODEL_REGISTRY:
            cfg["model"]["name"] = name
            preds = build_model(cfg).eval()(batch)
            validate_predictions(preds, batch_size=4, require_monotonic_quantiles=True)

    def test_drop_and_domain_features_change_num_features(self) -> None:
        self.assertEqual(infer_num_features({}), N_DEFAULT_FEATURES)
        self.assertEqual(infer_num_features({"preprocessing": {"drop_features": ["wind"]}}), N_DEFAULT_FEATURES - 1)
        self.assertEqual(
            infer_num_features({"preprocessing": {"domain_features": ["vpd", "ci_green_clear_sky"]}}),
            N_DEFAULT_FEATURES + 2,
        )
        with self.assertRaises(ValueError):
            infer_num_features({"preprocessing": {"drop_features": ["vento"]}})
        with self.assertRaises(ValueError):
            infer_num_features({"preprocessing": {"domain_features": ["clorofilla_inventata"]}})
        with self.assertRaises(ValueError):
            infer_num_features({"preprocessing": {"domain_features": ["vpd", "vpd"]}})

        cfg = copy.deepcopy(load_config())
        cfg["preprocessing"]["drop_features"] = ["wind"]
        expected_f = infer_num_features(cfg)
        model = build_model(cfg).eval()
        batch = make_dummy_batch(
            batch_size=4,
            num_features=expected_f,
            target_col_indices=infer_target_history_indices(cfg),
        )
        validate_predictions(model(batch), batch_size=4)

    def test_configuration_errors_are_explicit(self) -> None:
        cfg = load_config()
        for broken in ({"model": {"name": None}}, {"model": {"name": "modello_inesistente"}}):
            with self.assertRaises(ValueError):
                build_model(broken)

        cfg_typo = copy.deepcopy(cfg)
        cfg_typo["model"]["params"]["residual_mlp"]["hiden_dim"] = 64  # refuso
        with self.assertRaises(ValueError):
            build_model(cfg_typo)

    def test_condition_on_last_obs_decoupled_from_residual_and_legacy_compatible(self) -> None:
        cfg = copy.deepcopy(load_config())
        num_features = infer_num_features(cfg)
        batch = make_dummy_batch(
            batch_size=4,
            num_features=num_features,
            target_col_indices=infer_target_history_indices(cfg),
        )

        for model_name in ("residual_mlp", "gru_encdec", "transformer"):
            # Legacy: residual=False senza condition_on_last_obs -> resta disattivato (compatibilità checkpoint).
            cfg_legacy = copy.deepcopy(cfg)
            cfg_legacy["model"]["name"] = model_name
            cfg_legacy["model"]["params"][model_name]["residual"] = False
            cfg_legacy["model"]["params"][model_name].pop("condition_on_last_obs", None)
            m_legacy = build_model(cfg_legacy, num_features).eval()
            self.assertFalse(m_legacy.head.residual)
            self.assertFalse(m_legacy.head.condition_on_last_obs)
            validate_predictions(m_legacy(batch), batch_size=4, require_monotonic_quantiles=True)

            # Disaccoppiato: residual=False + condition_on_last_obs=True.
            cfg_decoupled = copy.deepcopy(cfg)
            cfg_decoupled["model"]["name"] = model_name
            cfg_decoupled["model"]["params"][model_name]["residual"] = False
            cfg_decoupled["model"]["params"][model_name]["condition_on_last_obs"] = True
            m_dec = build_model(cfg_decoupled, num_features).eval()
            self.assertFalse(m_dec.head.residual)
            self.assertTrue(m_dec.head.condition_on_last_obs)
            validate_predictions(m_dec(batch), batch_size=4, require_monotonic_quantiles=True)


class TestGatherTimeSteps(unittest.TestCase):
    def test_picks_the_requested_day_for_each_sample(self) -> None:
        x = torch.arange(2 * 5 * 3, dtype=torch.float32).view(2, 5, 3)  # (B=2, T=5, D=3)
        positions = torch.tensor([[0, 2], [4, 1]])
        out = gather_time_steps(x, positions)
        self.assertEqual(tuple(out.shape), (2, 2, 3))
        torch.testing.assert_close(out[0, 1], x[0, 2])
        torch.testing.assert_close(out[1, 0], x[1, 4])
        with self.assertRaises(ValueError):
            gather_time_steps(x[0], positions)


if __name__ == "__main__":
    unittest.main()
