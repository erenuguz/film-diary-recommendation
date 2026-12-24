from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from types import MappingProxyType
from typing import Literal

import numpy as np

from .candidate_text import SparseFilmText
from .candidate_facets import FacetIndex

Source = Literal["overview", "keywords", "terms", "cast", "director", "producer", "company", "genres"]
Method = Literal["overview", "keywords", "terms", "cast", "director", "producer", "company", "genres", "hybrid"]
CREDIT_SOURCES = ("cast", "director", "producer", "company")


@dataclass(frozen=True)
class Film:
    tmdb_id: int
    title: str
    release_date: date | None
    collection_id: int | None = None
    genre_ids: frozenset[int] = frozenset()
    cast_ids: tuple[int, ...] = ()
    director_ids: frozenset[int] = frozenset()
    producer_ids: frozenset[int] = frozenset()
    company_ids: frozenset[int] = frozenset()


@dataclass(frozen=True)
class SourceHit:
    source: Source
    rank: int
    score: float
    shared_keyword_ids: tuple[int, ...] = ()
    genre_similarity: float | None = None
    shared_person_ids: tuple[int, ...] = ()
    shared_company_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class Candidate:
    film: Film
    score: float
    sources: tuple[SourceHit, ...]


@dataclass(frozen=True)
class CandidatePool:
    reference: Film
    available_sources: tuple[Source, ...]
    candidates: tuple[Candidate, ...]


class FilmCandidateIndex:
    """Exact retrieval for one TMDB film, with reusable in-memory indices."""

    def __init__(
        self,
        films: Sequence[Film],
        overview_ids: Sequence[int],
        overview_vectors: np.ndarray,
        keywords: Mapping[int, Collection[int]],
        terms: SparseFilmText | None = None,
        term_ids: Sequence[int] | None = None,
        primary_overview_dimensions: int | None = None,
    ):
        by_id = {film.tmdb_id: film for film in films}
        if len(by_id) != len(films):
            raise ValueError("Film kataloğunda tekrarlı TMDB kimliği var.")
        self.films = MappingProxyType(by_id)
        self._ids = np.array(sorted(by_id), dtype=np.int64)
        self._positions = {film_id: i for i, film_id in enumerate(self._ids)}
        self._release_days = np.array([
            by_id[film_id].release_date.toordinal() if by_id[film_id].release_date else 0
            for film_id in self._ids
        ])
        genre_postings = defaultdict(list)
        for position, film_id in enumerate(self._ids):
            for genre in by_id[film_id].genre_ids:
                genre_postings[genre].append(position)
        self._genre_postings = {
            genre: np.array(rows, dtype=np.intp) for genre, rows in genre_postings.items()
        }
        self._genre_counts = np.array([len(by_id[film_id].genre_ids) for film_id in self._ids])

        vectors = np.asarray(overview_vectors, dtype=np.float32, order="C")
        if (
            vectors.ndim != 2 or len(vectors) != len(overview_ids)
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
        ):
            raise ValueError("Özet vektörleri kimliklerle eşleşmeli ve normalize olmalı.")
        self._overview_rows = {film_id: i for i, film_id in enumerate(overview_ids)}
        if len(self._overview_rows) != len(overview_ids) or self._overview_rows.keys() - by_id.keys():
            raise ValueError("Özet vektörleri tekil katalog kimliklerine bağlı olmalı.")
        self._vectors = vectors.view()
        self._vectors.flags.writeable = False
        if primary_overview_dimensions is not None and not 0 < primary_overview_dimensions < vectors.shape[1]:
            raise ValueError("Birleşik özet vektörünün MPNet boyutu geçersiz.")
        self._primary_dimensions = primary_overview_dimensions
        self._overview_positions = np.array(
            [self._positions[film_id] for film_id in overview_ids], dtype=np.intp
        )
        self._terms = terms
        term_ids = overview_ids if term_ids is None else term_ids
        self._term_rows = {film_id: i for i, film_id in enumerate(term_ids)} if terms is not None else {}
        if terms is not None and (
            len(terms) != len(term_ids) or len(self._term_rows) != len(term_ids)
            or self._term_rows.keys() - by_id.keys()
        ):
            raise ValueError("Özet kelimeleri tekil katalog kimliklerine bağlı olmalı.")
        self._term_positions = np.array([self._positions[film_id] for film_id in self._term_rows], dtype=np.intp)
        if keywords.keys() - by_id.keys():
            raise ValueError("Anahtar kelimelerde katalog dışı TMDB kimliği var.")
        ordered = [by_id[film_id] for film_id in self._ids]
        self._facets = {
            "keywords": FacetIndex([dict.fromkeys(keywords.get(film.tmdb_id, ()), 1.0) for film in ordered],
                                   cosine=False),
            "cast": FacetIndex([
                {person: 1 / np.sqrt(rank) for rank, person in enumerate(film.cast_ids, 1)}
                for film in ordered
            ], cosine=True),
            **{
                source: FacetIndex([dict.fromkeys(getattr(film, f"{source}_ids"), 1.0) for film in ordered],
                                   cosine=True)
                for source in ("director", "producer", "company")
            },
        }

    @property
    def overview_count(self) -> int:
        return len(self._overview_rows)

    @property
    def keyword_count(self) -> int:
        return sum(bool(row) for row in self._facets["keywords"].rows)

    def sources_for(self, tmdb_id: int) -> tuple[Source, ...]:
        if tmdb_id not in self.films:
            raise KeyError(f"TMDB filmi katalogda bulunamadı: {tmdb_id}")
        sources: list[Source] = []
        if tmdb_id in self._overview_rows:
            sources.append("overview")
        position = self._positions[tmdb_id]
        if self._terms is not None and tmdb_id in self._term_rows:
            if self._terms.has_terms(self._term_rows[tmdb_id]):
                sources.append("terms")
        sources.extend(source for source, facet in self._facets.items() if facet.rows[position])
        return tuple(sources)

    def _overview_scores(self, tmdb_id: int, *, primary_only: bool = False) -> np.ndarray:
        scores = np.zeros(len(self._ids), dtype=np.float32)
        query = self._vectors[self._overview_rows[tmdb_id]]
        if primary_only and self._primary_dimensions is not None:
            primary = np.zeros_like(query)
            primary[:self._primary_dimensions] = query[:self._primary_dimensions] / np.float32(0.7)
            query = primary
        scores[self._overview_positions] = self._vectors @ query
        return scores

    def _term_scores(self, tmdb_id: int) -> np.ndarray:
        assert self._terms is not None
        scores = np.zeros(len(self._ids), dtype=np.float32)
        scores[self._term_positions] = self._terms.scores(self._term_rows[tmdb_id])
        return scores

    def _genre_similarity(self, genres: frozenset[int]) -> np.ndarray:
        intersection = np.zeros(len(self._ids), dtype=np.int32)
        for genre in genres:
            intersection[self._genre_postings[genre]] += 1
        return intersection / (len(genres) + self._genre_counts - intersection)

    def _rank(self, scores: np.ndarray, allowed: np.ndarray) -> np.ndarray:
        positions = np.flatnonzero(allowed & (scores > 0))
        # Positions follow ascending TMDB ID, which breaks equal-score ties.
        return positions[np.argsort(-scores[positions], kind="stable")]

    def retrieve(
        self,
        tmdb_id: int,
        *,
        limit: int = 50,
        method: Method = "hybrid",
        keyword_weight: float = 0.65,
        genre_weight: float = 0.45,
        term_weight: float = 0.35,
        fusion_offset: int = 20,
        cast_weight: float = 0.12,
        director_weight: float = 0.18,
        producer_weight: float = 0.08,
        company_weight: float = 0.05,
        credit_mode: Literal["boost", "rank"] = "boost",
        preserve_no_keywords: bool = True,
        as_of: date | None = None,
        exclude_tmdb_ids: Collection[int] = (),
    ) -> CandidatePool:
        """Return unique, released films with source scores and filtered source ranks."""
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("Aday sayısı pozitif tam sayı olmalı.")
        if method not in ("overview", "keywords", "terms", "genres", "hybrid", *CREDIT_SOURCES):
            raise ValueError("Geçersiz aday getirme yöntemi.")
        if not np.isfinite(keyword_weight) or keyword_weight < 0:
            raise ValueError("Anahtar kelime ağırlığı negatif olmayan sonlu bir sayı olmalı.")
        if not np.isfinite(genre_weight) or genre_weight < 0:
            raise ValueError("Tür ağırlığı negatif olmayan sonlu bir sayı olmalı.")
        if not np.isfinite(term_weight) or term_weight < 0:
            raise ValueError("Özet kelime ağırlığı negatif olmayan sonlu bir sayı olmalı.")
        weights = {
            "overview": 1.0, "terms": term_weight, "keywords": keyword_weight,
            "cast": cast_weight, "director": director_weight, "producer": producer_weight,
            "company": company_weight,
        }
        if any(not np.isfinite(weights[source]) or weights[source] < 0 for source in CREDIT_SOURCES):
            raise ValueError("Kadro ağırlıkları negatif olmayan sonlu sayılar olmalı.")
        if credit_mode not in ("boost", "rank"):
            raise ValueError("Kadro yöntemi boost veya rank olmalı.")
        if not isinstance(fusion_offset, int) or fusion_offset < 1:
            raise ValueError("Sıra birleştirme sabiti pozitif bir tam sayı olmalı.")

        available = self.sources_for(tmdb_id)
        primary_only = (
            method == "hybrid" and preserve_no_keywords
            and "keywords" not in available and "overview" in available
        )
        if primary_only:
            method = "overview"
            genre_weight = 0.25
        cutoff = (as_of or date.today()).toordinal()
        allowed = (self._release_days > 0) & (self._release_days <= cutoff)
        allowed[self._positions[tmdb_id]] = False
        for excluded_id in exclude_tmdb_ids:
            if excluded_id in self._positions:
                allowed[self._positions[excluded_id]] = False

        scores_by_source: dict[Source, np.ndarray] = {}
        ranks_by_source: dict[Source, np.ndarray] = {}
        fused = np.zeros(len(self._ids))
        genres = self.films[tmdb_id].genre_ids
        genre_similarity = (
            self._genre_similarity(genres)
            if genres and (method == "genres" or genre_weight and method != "keywords") else None
        )
        if method == "genres":
            candidates = () if genre_similarity is None else tuple(
                Candidate(
                    self.films[int(self._ids[position])], float(genre_similarity[position]),
                    (SourceHit("genres", rank, float(genre_similarity[position]), genre_similarity=float(
                        genre_similarity[position]
                    )),),
                )
                for rank, position in enumerate(self._rank(genre_similarity, allowed)[:limit], start=1)
            )
            return CandidatePool(self.films[tmdb_id], available, candidates)

        single_source_scores = fused
        credits_fused = np.zeros(len(self._ids))
        credit_boost = np.zeros(len(self._ids))
        topical_sources = 0
        query = self._positions[tmdb_id]
        for source in available:
            if method != "hybrid" and method != source:
                continue
            weight = weights[source] if method == "hybrid" else 1.0
            if not weight:
                continue
            if source == "overview":
                raw_scores = self._overview_scores(tmdb_id, primary_only=primary_only)
            elif source == "terms":
                raw_scores = self._term_scores(tmdb_id)
            else:
                raw_scores = self._facets[source].scores(query)
            scores = raw_scores
            if source in ("overview", "terms") and genre_similarity is not None:
                scores = raw_scores * (1 + genre_weight * genre_similarity)
            positions = self._rank(scores, allowed)
            single_source_scores = scores
            ranks = np.zeros(len(self._ids), dtype=np.int32)
            ranks[positions] = np.arange(1, len(positions) + 1)
            scores_by_source[source] = raw_scores
            ranks_by_source[source] = ranks
            if method == "hybrid" and source in CREDIT_SOURCES and credit_mode == "boost":
                credits_fused[positions] += weight / (fusion_offset + ranks[positions])
                credit_boost[positions] += weight * np.clip(scores[positions], 0, 1)
            else:
                topical_sources += 1
                fused[positions] += weight / (fusion_offset + ranks[positions])

        if method == "hybrid" and credit_mode == "boost" and np.any(fused):
            base = single_source_scores if topical_sources == len(ranks_by_source) == 1 else fused
            final_scores = base * (1 + np.minimum(credit_boost, 0.25))
        elif method == "hybrid" and credit_mode == "boost" and np.any(credits_fused):
            final_scores = credits_fused
        else:
            final_scores = single_source_scores if len(ranks_by_source) == 1 else fused
        candidates = []
        for position in self._rank(final_scores, allowed)[:limit]:
            film_id = int(self._ids[position])
            hits = []
            for source, ranks in ranks_by_source.items():
                rank = int(ranks[position])
                if rank == 0:
                    continue
                shared = ()
                if source in self._facets:
                    rows = self._facets[source].rows
                    shared = tuple(sorted(rows[query].keys() & rows[position].keys()))
                genre = None
                if source in ("overview", "terms") and genre_similarity is not None:
                    genre = float(genre_similarity[position])
                hits.append(SourceHit(
                    source, rank, float(scores_by_source[source][position]),
                    shared_keyword_ids=shared if source == "keywords" else (),
                    genre_similarity=genre,
                    shared_person_ids=shared if source in ("cast", "director", "producer") else (),
                    shared_company_ids=shared if source == "company" else (),
                ))
            candidates.append(Candidate(self.films[film_id], float(final_scores[position]), tuple(hits)))
        return CandidatePool(self.films[tmdb_id], available, tuple(candidates))
