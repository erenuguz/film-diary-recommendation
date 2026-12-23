import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from film_diary_recommendation.collaborative.baselines import fit_means, smooth_movie_means
from film_diary_recommendation.data import split_per_user
from film_diary_recommendation.evaluation import make_ranking_context, ranking_metrics, top_items
from film_diary_recommendation.collaborative.model import (
    encode, initialize_model, make_mappings, predict, train_one_epoch,
)
from film_diary_recommendation.collaborative.storage import load_experiment, restore_split, save_experiment
from film_diary_recommendation.collaborative.training import fit_experiment


class ModelTests(unittest.TestCase):
    def test_unknown_ids_do_not_index_last_row(self):
        model = {"genel_ortalama": 3.0,
                 "kullanici_sapmalari": np.array([0.2, 100.0]),
                 "film_sapmalari": np.array([0.4, 200.0]),
                 "kullanici_vektorleri": np.ones((2, 2)),
                 "film_vektorleri": np.ones((2, 2))}
        actual = predict(model, np.array([0, -1, -1]), np.array([-1, 0, -1]))
        np.testing.assert_allclose(actual, [3.2, 3.4, 3.0])

    def test_single_sgd_step_moves_prediction_toward_observed_rating(self):
        train = pd.DataFrame({"kullanici_id": [70], "film_id": [900], "puan": [5.]})
        mapping = make_mappings(train)
        arrays = encode(train, mapping)
        model, rng = initialize_model(arrays, mapping, 2)
        model["genel_ortalama"] = 3.0
        before = abs(5 - predict(model, *arrays[:2])[0])
        train_one_epoch(model, arrays, rng)
        self.assertLess(abs(5 - predict(model, *arrays[:2])[0]), before)

    def test_unseen_positive_stays_in_recall_denominator(self):
        train = pd.DataFrame({"kullanici_id": [1, 2, 2],
                              "film_id": [10, 20, 30], "puan": [3, 4, 5]})
        evaluation = pd.DataFrame({"kullanici_id": [1, 1, 2],
                                   "film_id": [20, 999, 10], "puan": [5, 5, 2]})
        mapping = make_mappings(train)
        context = make_ranking_context(train, evaluation, mapping)
        result, _ = ranking_metrics(context, lambda u: np.array([0., 5., 1.]), k=1)
        self.assertEqual(result["recall_1"], 0.5)
        self.assertEqual(context["adaylarda_olmayan_begeni"], 1)
        self.assertEqual(context["begenisi_olmayan_kullanici"], 1)

    def test_ties_are_stable_and_training_movies_are_excluded(self):
        ids = np.array([2, 8, 70, 90])
        got = top_items(ids, np.ones(4), np.array([False, True, True, True]), k=2)
        np.testing.assert_array_equal(got, [8, 70])

    def test_smoothing_reduces_extreme_small_sample_mean(self):
        train = pd.DataFrame({"kullanici_id": [1, 2, 3],
                              "film_id": [10, 20, 20], "puan": [5, 3, 3]})
        means = fit_means(train)
        smoothed = smooth_movie_means(means, 20)
        self.assertLess(smoothed.loc[10], 5)
        self.assertGreater(smoothed.loc[10], means["genel_ortalama"])

    def test_save_load_preserves_model_split_and_rejects_wrong_dataset(self):
        ratings = pd.DataFrame([(u, i, float(1 + i % 5))
                                for u in [10, 30] for i in range(20)],
                               columns=["kullanici_id", "film_id", "puan"])
        split = split_per_user(ratings)
        mapping = make_mappings(split[0])
        result = fit_experiment(*split[:2], mapping, dimension=2, max_epochs=2,
                                check_every=1, selection="mae", verbose=False)
        with tempfile.TemporaryDirectory() as temp:
            path = save_experiment(Path(temp) / "model", result, mapping, split, "hash-a")
            loaded, stored, metadata = load_experiment(path)
            for key in result["en_iyi_model"]:
                np.testing.assert_array_equal(loaded[key], result["en_iyi_model"][key])
            restored = restore_split(ratings, stored, loaded, metadata, "hash-a")
            for left, right in zip(split, restored):
                pd.testing.assert_frame_equal(left, right)
            with self.assertRaisesRegex(ValueError, "ratings.dat farklı"):
                restore_split(ratings, stored, loaded, metadata, "hash-b")
            with self.assertRaises(FileExistsError):
                save_experiment(path, result, mapping, split, "hash-a")

    def test_legacy_checkpoint_without_hash_is_supported(self):
        # Önceki kullanıcının NPZ/JSON dosyalarında SHA-256 alanı bulunmuyordu.
        ratings = pd.DataFrame([(u, i, 4.) for u in [1, 2] for i in range(20)],
                               columns=["kullanici_id", "film_id", "puan"])
        split = split_per_user(ratings)
        mapping = make_mappings(split[0])
        model, _ = initialize_model(encode(split[0], mapping), mapping, 2)
        stored = {**mapping, **dict(zip(
            ["egitim_satirlari", "dogrulama_satirlari", "test_satirlari"],
            [p.index.to_numpy() for p in split],
        ))}
        restored = restore_split(ratings, stored, model, {}, "current-hash")
        self.assertEqual(len(restored[0]), len(split[0]))


if __name__ == "__main__":
    unittest.main()

