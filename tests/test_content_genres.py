import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd

from film_diary_recommendation.content_based.genres import (
    jaccard_scores, parse_genres, rank_with_genres,
)

HAS_REQUESTS = importlib.util.find_spec("requests") is not None
if HAS_REQUESTS:
    from film_diary_recommendation.content_based.similarity import (
        encode_catalog, load_catalog_vectors, similar_movies,
    )


def catalog():
    return pd.DataFrame({
        "movieId": [1, 2, 3, 4], "tmdbId": [10, 20, 30, 40],
        "film_adi": ["A", "B", "C", "D"], "movielens_adi": ["A", "B", "C", "D"],
        "ozet": ["one", "two", "three", "four"],
        "turler": ["[1, 2]", "[2, 3]", "[1, 2]", "[]"],
    })


class GenreTests(unittest.TestCase):
    def test_jaccard_and_missing_genres_are_distinct(self):
        sets = [parse_genres(v) for v in ["[1, 2, 2]", "[2, 3]", "[4]", "[]"]]
        np.testing.assert_allclose(jaccard_scores(sets, sets[0])[:3], [1, 1 / 3, 0])
        self.assertTrue(np.isnan(jaccard_scores(sets, sets[0])[3]))
        self.assertTrue(np.isnan(jaccard_scores(sets, frozenset())).all())

    def test_parser_handles_missing_and_rejects_invalid_values(self):
        for value in [None, pd.NA, float("nan"), "", "[]"]:
            self.assertEqual(parse_genres(value), frozenset())
        for value in ["[true]", "[0]", "[1.5]", "{}"]:
            with self.assertRaises(ValueError):
                parse_genres(value)

    def test_missing_genre_falls_back_to_overview_without_removing_candidate(self):
        result = rank_with_genres(catalog(), [.9, .8, .7, .6], [1, 0, 1, np.nan], {10}, .25)
        by_id = result.set_index("tmdbId")
        self.assertEqual(set(by_id.index), {20, 30, 40})
        self.assertAlmostEqual(by_id.loc[40, "skor"], .6)
        self.assertFalse(by_id.loc[40, "tur_bilgisi_var"])
        self.assertAlmostEqual(by_id.loc[20, "skor"], .6)
        self.assertAlmostEqual(by_id.loc[30, "skor"], .775)

    def test_invalid_weights_and_scores_are_rejected(self):
        for weight in [-.1, 1.1, np.nan]:
            with self.assertRaises(ValueError):
                rank_with_genres(catalog(), [.9] * 4, [1.] * 4, set(), weight)
        with self.assertRaises(ValueError):
            rank_with_genres(catalog(), [.9] * 4, [1., 2., 0., np.nan], set())

    @unittest.skipUnless(HAS_REQUESTS, "Vektör testi için requests kurulmalı.")
    def test_zero_weight_preserves_original_ranking_and_all_seed_exclusions(self):
        rows = catalog()
        vectors = np.array([[1., 0.], [.8, .6], [.8, .6], [0., 1.]])
        query = vectors[0]
        excluded = {10, 40}
        original = similar_movies(rows, vectors, query, excluded)
        hybrid = rank_with_genres(rows, vectors @ query, [1, 1 / 3, 1, np.nan], excluded, 0)
        self.assertEqual(original["movieId"].tolist(), hybrid["movieId"].tolist())
        np.testing.assert_array_equal(original["benzerlik"], hybrid["skor"])

    @unittest.skipUnless(HAS_REQUESTS, "Vektör testi için requests kurulmalı.")
    def test_saved_vectors_load_without_encoding_and_detect_changed_catalog(self):
        rows = catalog()
        model = Mock(max_seq_length=256)
        model.encode.side_effect = [np.array([[1., 0.], [0., 1.]]), np.array([[.6, .8], [.8, .6]])]
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            vectors, directory = encode_catalog(rows, model, d, "fixture", chunk_size=2)
            loaded, metadata = load_catalog_vectors(rows, directory)
            np.testing.assert_array_equal(vectors, loaded)
            self.assertEqual(model.encode.call_count, 2)
            changed = rows.copy()
            changed.loc[0, "ozet"] = "changed"
            with self.assertRaises(ValueError):
                load_catalog_vectors(changed, directory)
            with self.assertRaises(ValueError):
                load_catalog_vectors(rows.iloc[::-1], directory)
            (directory / "0000002.npz").unlink()
            with self.assertRaises(FileNotFoundError):
                load_catalog_vectors(rows, directory)


if __name__ == "__main__":
    unittest.main()
