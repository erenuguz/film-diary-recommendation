import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import date
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd

from film_diary_recommendation.content_based.candidates import Film, FilmCandidateIndex


class FilmCandidateTests(unittest.TestCase):
    def setUp(self):
        released = date(2020, 1, 1)
        self.index = FilmCandidateIndex(
            [
                Film(9, "Reference", released), Film(3, "Overview and keyword", released),
                Film(2, "Overview only", released), Film(7, "Keyword only", released),
                Film(8, "Future", date(2027, 1, 1)), Film(6, "Unknown date", None),
                Film(5, "Missing metadata", released),
            ],
            [9, 8, 3, 2],
            np.array([[1, 0], [1, 0], [0.8, 0.6], [0.8, -0.6]]),
            {9: {10, 11}, 3: {10, 20}, 7: {10, 11}, 8: {10, 11}, 6: {10, 11}},
        )
        self.cutoff = date(2026, 1, 1)

    def test_overview_ties_follow_ids_and_exclude_future_and_reference(self):
        pool = self.index.retrieve(9, method="overview", limit=10, as_of=self.cutoff)
        self.assertEqual([candidate.film.tmdb_id for candidate in pool.candidates], [2, 3])
        self.assertEqual([candidate.sources[0].rank for candidate in pool.candidates], [1, 2])

    def test_keywords_find_films_without_vectors_and_omit_unreleased_or_undated(self):
        pool = self.index.retrieve(9, method="keywords", as_of=self.cutoff)
        self.assertEqual([candidate.film.tmdb_id for candidate in pool.candidates], [7, 3])
        self.assertEqual(pool.candidates[0].sources[0].shared_keyword_ids, (10, 11))
        self.assertEqual(pool.candidates[0].sources[0].score, 1.0)

    def test_hybrid_preserves_source_evidence_filters_and_prefix(self):
        pool = self.index.retrieve(9, exclude_tmdb_ids={2, 100}, as_of=self.cutoff)
        self.assertEqual([candidate.film.tmdb_id for candidate in pool.candidates], [3, 7])
        hits = pool.candidates[0].sources
        self.assertEqual([(hit.source, hit.rank) for hit in hits], [("overview", 1), ("keywords", 2)])
        small = self.index.retrieve(9, limit=1, exclude_tmdb_ids={2, 100}, as_of=self.cutoff)
        self.assertEqual(small.candidates, pool.candidates[:1])

    def test_missing_signals_use_available_source_or_return_empty(self):
        for tmdb_id, method in ((2, "overview"), (7, "keywords")):
            hybrid = self.index.retrieve(tmdb_id, as_of=self.cutoff)
            single = self.index.retrieve(tmdb_id, method=method, as_of=self.cutoff)
            self.assertEqual(hybrid, single)
        self.assertEqual(self.index.retrieve(5, as_of=self.cutoff).candidates, ())
        self.assertEqual(self.index.retrieve(7, method="overview", as_of=self.cutoff).candidates, ())
        with self.assertRaises(KeyError):
            self.index.retrieve(999)

    def test_rejects_mismatched_vector_ids_and_nonpositive_budget(self):
        films = [Film(1, "Film", self.cutoff)]
        with self.assertRaises(ValueError):
            FilmCandidateIndex(films, [10], np.array([[1, 0]]), {})
        with self.assertRaises(ValueError):
            self.index.retrieve(9, limit=0)

    def test_genres_can_promote_an_overview_without_changing_its_raw_score(self):
        released = self.cutoff
        index = FilmCandidateIndex(
            [Film(1, "Query", released, genre_ids=frozenset({10})),
             Film(2, "Same genre", released, genre_ids=frozenset({10})),
             Film(3, "Different genre", released, genre_ids=frozenset({20}))],
            [1, 2, 3], np.array([[1, 0], [0.8, 0.6], [0.9, np.sqrt(0.19)]]), {},
        )
        baseline = index.retrieve(1, method="overview", genre_weight=0)
        promoted = index.retrieve(1, method="overview", genre_weight=0.25)
        self.assertEqual(baseline.candidates[0].film.tmdb_id, 3)
        self.assertEqual(promoted.candidates[0].film.tmdb_id, 2)
        hit = promoted.candidates[0].sources[0]
        self.assertAlmostEqual(hit.score, 0.8)
        self.assertEqual(hit.genre_similarity, 1.0)

    def test_credit_roles_are_distinct_and_require_topic_support_for_boost(self):
        released = self.cutoff
        films = [
            Film(1, "Query", released, cast_ids=(10, 50), director_ids=frozenset({30})),
            Film(2, "Topic and cast", released, cast_ids=(10,)),
            Film(3, "Cast only", released, cast_ids=(10,)),
            Film(4, "Actor in different role", released, director_ids=frozenset({10})),
        ]
        index = FilmCandidateIndex(films, [1, 2], np.array([[1, 0], [0.8, 0.6]]), {})
        for method, ids in (("cast", [2, 3]), ("director", [])):
            pool = index.retrieve(1, method=method)
            self.assertEqual([candidate.film.tmdb_id for candidate in pool.candidates], ids)
        boosted = index.retrieve(1, cast_weight=0.12, director_weight=0.18, preserve_no_keywords=False)
        self.assertEqual([candidate.film.tmdb_id for candidate in boosted.candidates], [2])
        self.assertEqual(boosted.candidates[0].sources[-1].shared_person_ids, (10,))
        fallback = index.retrieve(3, cast_weight=0.12)
        self.assertEqual({candidate.film.tmdb_id for candidate in fallback.candidates}, {1, 2})

    def test_no_keyword_policy_uses_primary_semantic_similarity(self):
        from film_diary_recommendation.content_based.candidate_catalog import combine_overview_vectors

        films = [Film(i, str(i), self.cutoff) for i in (1, 2, 3)]
        mpnet = np.array([[1, 0], [0.8, 0.6], [0.6, 0.8]], dtype=np.float32)
        minilm = np.array([[1, 0], [0, 1], [1, 0]], dtype=np.float32)
        index = FilmCandidateIndex(
            films, [1, 2, 3], combine_overview_vectors(mpnet, minilm), {},
            primary_overview_dimensions=2,
        )
        self.assertEqual(index.retrieve(1, as_of=self.cutoff).candidates[0].film.tmdb_id, 2)
        self.assertEqual(index.retrieve(1, as_of=self.cutoff, preserve_no_keywords=False).candidates[0].film.tmdb_id, 3)

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "Metin araması için scikit-learn gerekli.")
    def test_tmdb_native_index_uses_enriched_text_without_movielens_or_vectors(self):
        from film_diary_recommendation.content_based.candidate_catalog import build_tmdb_candidate_index

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("tmdb_filmler", "tmdb_anahtar_kelimeler", "tmdb_ekip"):
                (root / name).mkdir()
            for tmdb_id, tagline in ((1, "time loop"), (2, "time loop"), (3, "family journey")):
                movie = {"id": tmdb_id, "title": str(tmdb_id), "release_date": "2020-01-01", "tagline": tagline,
                         "overview": "A time loop story" if tmdb_id == 1 else "",
                         "production_companies": [{"id": 22}]}
                (root / "tmdb_filmler" / f"{tmdb_id}_en.json").write_text(json.dumps(movie), encoding="utf-8")
                crew = {"id": tmdb_id, "cast": [{"id": 88, "order": 2}, {"id": 99, "order": 0}],
                        "crew": [{"id": 11, "job": "Producer"}, {"id": 22, "job": "Executive Producer"}]}
                (root / "tmdb_ekip" / f"{tmdb_id}.json").write_text(json.dumps(crew), encoding="utf-8")
            index = build_tmdb_candidate_index([3, 1, 2], data=root)
            self.assertEqual(index.films[1].cast_ids, (99, 88))
            self.assertEqual(index.films[1].producer_ids, {11})
            self.assertEqual(index.films[1].company_ids, {22})
            pool = index.retrieve(1, method="terms", as_of=self.cutoff)
            self.assertEqual([candidate.film.tmdb_id for candidate in pool.candidates], [2])
            encoder = Mock(return_value=np.array([[1, 0]], dtype=np.float32))
            encoded = build_tmdb_candidate_index([3, 1, 2], data=root, encode_overviews=encoder)
            encoder.assert_called_once_with(("A time loop story",))
            self.assertEqual(encoded.overview_count, 1)

    @unittest.skipUnless(importlib.util.find_spec("requests"), "Yerel katalog için requests kurulmalı.")
    def test_local_catalog_verifies_vectors_and_loads_keyword_only_film(self):
        from film_diary_recommendation.content_based.candidate_catalog import load_film_candidate_index
        from film_diary_recommendation.content_based.similarity import encode_catalog

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            audit_dir = root / "movielens32m_ozet"
            audit_dir.mkdir()
            catalog = pd.DataFrame({
                "tmdbId": [21], "movieId": [1], "film_adi": ["Reference"], "movielens_adi": ["Reference (2020)"],
                "ozet": ["A dog helps its family."], "durum": ["Uygun"],
            })
            catalog.to_csv(audit_dir / "uygun_filmler.csv", index=False)
            audit = pd.concat([catalog, pd.DataFrame([
                {"tmdbId": 22, "movieId": 2, "film_adi": "Candidate", "durum": "Özet eksik"},
                {"tmdbId": 23, "movieId": 3, "film_adi": "Unverified", "durum": "IMDb farklı"},
            ])])
            audit.to_csv(audit_dir / "katalog_kontrolu.csv", index=False)
            movie_dir = root / "tmdb_filmler"
            movie_dir.mkdir()
            keyword_dir = root / "tmdb_anahtar_kelimeler"
            keyword_dir.mkdir()
            for tmdb_id in (21, 22, 23):
                movie = {"id": tmdb_id, "release_date": "2020-01-01"}
                (movie_dir / f"{tmdb_id}_en.json").write_text(json.dumps(movie), encoding="utf-8")
                payload = {"id": tmdb_id, "keywords": [{"id": 10, "name": "dog"}]}
                (keyword_dir / f"{tmdb_id}.json").write_text(json.dumps(payload), encoding="utf-8")
            model = Mock(max_seq_length=256)
            model.encode.return_value = np.array([[1, 0]], dtype=np.float32)
            with redirect_stdout(io.StringIO()):
                encode_catalog(catalog, model, root / "ozet_vektorleri", "test")

            index = load_film_candidate_index(data=root, models=root, model_name="test", term_corpus=None)
            self.assertEqual(list(index.films), [21, 22])
            pool = index.retrieve(21, as_of=self.cutoff)
            self.assertEqual([candidate.film.tmdb_id for candidate in pool.candidates], [22])
            self.assertEqual(pool.candidates[0].sources[0].source, "keywords")
            catalog["ozet"] = "Changed overview"
            catalog.to_csv(audit_dir / "uygun_filmler.csv", index=False)
            with self.assertRaisesRegex(ValueError, "aynı değil"):
                load_film_candidate_index(data=root, models=root, model_name="test", term_corpus=None)
