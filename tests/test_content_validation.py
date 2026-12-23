import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

from film_diary_recommendation.content_based.validation import (
    evaluate_genre_weights, merge_round_robin, ranking_measurements,
)

HAS_REQUESTS = importlib.util.find_spec("requests") is not None
if HAS_REQUESTS:
    from film_diary_recommendation.content_based.validation_data import (
        load_train_validation, prepare_validation_data, split_by_user_time,
    )


class ValidationTests(unittest.TestCase):
    def test_round_robin_keeps_interests_separate_and_removes_duplicates(self):
        self.assertEqual(merge_round_robin([[1, 2, 3], [1, 4, 5], [6, 2, 7]], 7),
                         [1, 4, 6, 2, 5, 7, 3])
        self.assertEqual(merge_round_robin([[], []]), [])

    def test_recall_includes_unavailable_likes_and_ndcg_rewards_high_rank(self):
        first = ranking_measurements([5, 6, 7], {5, 999})
        last = ranking_measurements([6, 7, 5], {5, 999})
        self.assertEqual(first["recall_10"], .5)
        self.assertEqual(first["precision_10"], .1)
        self.assertEqual(first["hit_rate_10"], 1)
        self.assertGreater(first["ndcg_10"], last["ndcg_10"])

    def test_methods_use_same_users_history_and_candidate_exclusions(self):
        n = 14
        catalog = pd.DataFrame({
            "movieId": np.arange(1, n + 1), "tmdbId": np.arange(101, 101 + n),
            "film_adi": [str(i) for i in range(n)], "movielens_adi": [str(i) for i in range(n)],
            "ozet": ["text"] * n, "turler": ["[1]"] * n,
        })
        train = pd.DataFrame({"userId": [1] * 4 + [2] * 2,
                              "movieId": [1, 2, 3, 4, 1, 2],
                              "rating": [5, 4, 5, 1, 5, 5], "timestamp": [1, 2, 3, 4, 1, 2]})
        validation = pd.DataFrame({"userId": [1, 1, 1, 2], "movieId": [5, 999, 6, 5],
                                   "rating": [5, 4, 2, 5], "timestamp": [101, 102, 103, 101]},
                                  index=[100, 101, 102, 103])
        summary, results, skipped = evaluate_genre_weights(catalog, np.eye(n), train, validation)
        self.assertTrue(summary["kullanici_sayisi"].eq(1).all())
        self.assertTrue(results["recall_10"].eq(.5).all())
        self.assertTrue(results["havuz_disinda_begeni"].eq(1).all())
        self.assertEqual(skipped["userId"].tolist(), [2])
        for items in results["onerilen_movieId"]:
            self.assertTrue(set(map(int, items.split(","))).isdisjoint({1, 2, 3, 4}))
        self.assertTrue(results["kaynak_movieId"].eq("3,2,1").all())
        future_history = train.copy()
        future_history.loc[0, "timestamp"] = 104
        with self.assertRaises(ValueError):
            evaluate_genre_weights(catalog, np.eye(n), future_history, validation)

    @unittest.skipUnless(HAS_REQUESTS, "Veri hazırlığı için requests kurulmalı.")
    def test_timestamp_groups_stay_together_and_all_rows_are_preserved(self):
        ratings = pd.DataFrame({"userId": [1] * 20, "movieId": range(20),
                                "rating": [4.] * 20, "timestamp": [1] * 10 + [2] * 5 + [3] * 5})
        parts = split_by_user_time(ratings)
        self.assertEqual(sum(map(len, parts)), len(ratings))
        self.assertTrue(pd.Index(np.concatenate([p.index for p in parts])).is_unique)
        for i in range(3):
            for j in range(i + 1, 3):
                self.assertTrue(set(parts[i]["timestamp"]).isdisjoint(parts[j]["timestamp"]))

    @unittest.skipUnless(HAS_REQUESTS, "Veri hazırlığı için requests kurulmalı.")
    def test_cohort_is_saved_and_test_scores_are_not_loaded_for_validation(self):
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            root = Path(d)
            rows = [(u, i, 4., i) for u in range(1, 6) for i in range(1, 21)]
            pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"]).to_csv(root / "ratings.csv", index=False)
            protocol = prepare_validation_data(root / "ratings.csv", root / "split", user_count=2, chunksize=17)
            repeat = prepare_validation_data(root / "ratings.csv", root / "split", user_count=2, chunksize=17)
            self.assertEqual(protocol, repeat)
            self.assertEqual(protocol["kayit_sayisi"], 40)
            train, val = load_train_validation(root / "split", protocol)
            self.assertTrue(train.index.intersection(val.index).empty)
            (root / "split/test.csv").unlink()
            train2, val2 = load_train_validation(root / "split", protocol)
            pd.testing.assert_frame_equal(train, train2)
            pd.testing.assert_frame_equal(val, val2)
            with self.assertRaises(ValueError):
                prepare_validation_data(root / "ratings.csv", root / "split", user_count=3, chunksize=17)


if __name__ == "__main__":
    unittest.main()
