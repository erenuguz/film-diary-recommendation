import io
import importlib.util
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
HAS_REQUESTS = importlib.util.find_spec("requests") is not None
if HAS_REQUESTS:
    import requests
    from film_diary_recommendation.content_based.tmdb import (
        collect_catalog, fetch_movie, inspect_movie,
    )
    from film_diary_recommendation.content_based.similarity import encode_catalog, similar_movies


def movie_row(movie_id=1, tmdb_id=10):
    return pd.Series({"movieId": movie_id, "tmdbId": tmdb_id, "imdbId": "0000001",
                      "title": "Film (2000)", "eslestirme_durumu": "Kontrol edilmedi"})


def payload(tmdb_id=10):
    return {"id": tmdb_id, "title": "Film", "imdb_id": "tt0000001",
            "release_date": "2000-01-01", "overview": "A story.", "genres": []}


@unittest.skipUnless(HAS_REQUESTS, "İçerik testleri için requests kurulmalı.")
class ContentPipelineTests(unittest.TestCase):
    def test_cached_download_never_calls_network(self):
        with tempfile.TemporaryDirectory() as d:
            session = Mock()
            session.get.return_value.status_code = 200
            session.get.return_value.json.return_value = payload()
            fetch_movie(10, session, d, delay=0)
            fetch_movie(10, session, d, delay=0)
            self.assertEqual(session.get.call_count, 1)

    def test_404_is_cached_and_authorization_failure_stops(self):
        with tempfile.TemporaryDirectory() as d:
            session = Mock()
            session.get.return_value.status_code = 404
            self.assertEqual(fetch_movie(10, session, d, delay=0)["_http_status"], 404)
            fetch_movie(10, session, d, delay=0)
            self.assertEqual(session.get.call_count, 1)
            session.get.return_value.status_code = 401
            with self.assertRaises(PermissionError):
                fetch_movie(11, session, d, delay=0)

    def test_identity_year_and_missing_overview_are_held_out(self):
        row = movie_row()
        self.assertEqual(inspect_movie(row, payload())["durum"], "Uygun")
        for field, value, expected in [
            ("imdb_id", "tt0000002", "IMDb farklı"),
            ("release_date", "1999-01-01", "Yıl farklı"),
            ("overview", " ", "Özet eksik"),
        ]:
            data = {**payload(), field: value}
            self.assertEqual(inspect_movie(row, data)["durum"], expected)

    def test_resume_retries_transient_errors_but_preserves_downloaded_files(self):
        with tempfile.TemporaryDirectory() as d, patch(
            "film_diary_recommendation.content_based.tmdb.time.sleep"
        ), redirect_stdout(io.StringIO()):
            root = Path(d)
            catalog = pd.DataFrame([movie_row(), movie_row(2, 11)])
            session = Mock()
            response = Mock(status_code=200)
            response.json.return_value = payload()
            session.get.side_effect = [response, requests.Timeout()]
            result = collect_catalog(catalog, session, root / "cache", root / "out")
            self.assertEqual((result["durum"] == "Uygun").sum(), 1)
            response2 = Mock(status_code=200)
            response2.json.return_value = payload(11)
            session.get.side_effect = [response2]
            result = collect_catalog(catalog, session, root / "cache", root / "out")
            self.assertEqual((result["durum"] == "Uygun").sum(), 2)
            self.assertEqual(session.get.call_count, 3)

    def test_interruption_does_not_publish_partial_candidate_pool(self):
        with tempfile.TemporaryDirectory() as d, patch(
            "film_diary_recommendation.content_based.tmdb.fetch_movie",
            side_effect=[payload(), KeyboardInterrupt()],
        ), redirect_stdout(io.StringIO()):
            root = Path(d)
            collect_catalog(pd.DataFrame([movie_row(), movie_row(2, 11)]), Mock(), root, root / "out")
            state = json.loads((root / "out/toplama_durumu.json").read_text())
            self.assertFalse(state["tamamlandi"])
            self.assertTrue(pd.read_csv(root / "out/uygun_filmler.csv").empty)

    def test_auth_failure_is_not_swallowed_by_collector(self):
        with tempfile.TemporaryDirectory() as d, patch(
            "film_diary_recommendation.content_based.tmdb.fetch_movie",
            side_effect=PermissionError("denied"),
        ):
            root = Path(d)
            with self.assertRaises(PermissionError):
                collect_catalog(pd.DataFrame([movie_row()]), Mock(), root, root / "out")

    def test_duplicate_content_is_not_silently_kept(self):
        with tempfile.TemporaryDirectory() as d, patch(
            "film_diary_recommendation.content_based.tmdb.fetch_movie", return_value=payload(),
        ):
            root = Path(d)
            result = collect_catalog(pd.DataFrame([movie_row(), movie_row(2)]), Mock(), root, root / "out")
            self.assertTrue(result["durum"].eq("Tekrarlı TMDB içeriği").all())
            self.assertTrue(pd.read_csv(root / "out/uygun_filmler.csv").empty)

    def test_embedding_chunks_resume_and_similarity_excludes_all_seed_films(self):
        catalog = pd.DataFrame({"movieId": [1, 2, 3], "tmdbId": [10, 11, 12],
                                "film_adi": ["A", "B", "C"], "movielens_adi": ["A", "B", "C"],
                                "ozet": ["one", "two", "three"]})
        model = Mock(max_seq_length=256)
        model.encode.side_effect = [np.array([[1., 0.], [0., 1.]]), np.array([[0.6, 0.8]])]
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            first, _ = encode_catalog(catalog, model, d, "fixture", chunk_size=2)
            second, _ = encode_catalog(catalog, model, d, "fixture", chunk_size=2)
            np.testing.assert_array_equal(first, second)
            self.assertEqual(model.encode.call_count, 2)
            ranked = similar_movies(catalog, second, np.array([1., 0.]), {10, 11})
            self.assertEqual(ranked["tmdbId"].tolist(), [12])
            self.assertAlmostEqual(ranked["benzerlik"].iloc[0], .6)


if __name__ == "__main__":
    unittest.main()
