import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import CONTENT_DATA_DIR, CONTENT_MODELS_DIR
from .candidate_text import SparseFilmText
from .candidates import Film, FilmCandidateIndex
from .similarity import load_catalog_vectors


def _read_movie_json(path: Path, tmdb_id: int) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(payload, dict) or payload.get("id") != tmdb_id:
        raise ValueError(f"TMDB kaydının kimliği dosya adıyla uyuşmuyor: {path}")
    return payload


def _release_date(value: str | None) -> date | None:
    try:
        return date.fromisoformat(value) if value else None
    except (TypeError, ValueError):
        return None


def _ids(records):
    return frozenset(
        row["id"] for row in records if type(row.get("id")) is int and row["id"] > 0
    )


def _billing_order(row):
    order = row.get("order")
    return order if type(order) is int else 9999, row["id"]


def _film_metadata(data: Path, tmdb_id: int, fallback_title: str, *, require_movie: bool):
    movie = _read_movie_json(data / "tmdb_filmler" / f"{tmdb_id}_en.json", tmdb_id)
    if require_movie and (not movie or movie.get("_http_status") == 404):
        raise FileNotFoundError(f"TMDB film detayı yerel katalogda yok: {tmdb_id}")
    credits = _read_movie_json(data / "tmdb_ekip" / f"{tmdb_id}.json", tmdb_id)
    keywords = _read_movie_json(data / "tmdb_anahtar_kelimeler" / f"{tmdb_id}.json", tmdb_id)
    cast = sorted((row for row in (credits.get("cast") or []) if type(row.get("id")) is int and row["id"] > 0),
                  key=_billing_order)
    cast_ids = tuple(dict.fromkeys(row["id"] for row in cast))[:5]
    crew = credits.get("crew") or []
    terms = keywords.get("keywords") or []
    film = Film(
        tmdb_id, movie.get("title") or fallback_title, _release_date(movie.get("release_date")),
        (movie.get("belongs_to_collection") or {}).get("id"),
        _ids(movie.get("genres") or []), cast_ids,
        _ids(row for row in crew if row.get("job") == "Director"),
        _ids(row for row in crew if row.get("job") in ("Producer", "Co-Producer")),
        _ids(movie.get("production_companies") or []),
    )
    overview = movie.get("overview") or ""
    supplemental = [movie.get("tagline") or "", *(row.get("name") or "" for row in terms)]
    return film, _ids(terms), overview, " ".join(supplemental)


def _read_metadata(data, rows, *, require_movie=False):
    def read_batch(batch):
        return [
            _film_metadata(data, tmdb_id, title, require_movie=require_movie)
            for tmdb_id, title in batch
        ]

    with ThreadPoolExecutor(max_workers=8) as executor:
        batches = (rows[start:start + 512] for start in range(0, len(rows), 512))
        return [record for batch in executor.map(read_batch, batches) for record in batch]


def _verified_metadata(data: Path, catalog: pd.DataFrame):
    audit = pd.read_csv(
        data / "movielens32m_ozet" / "katalog_kontrolu.csv",
        usecols=["tmdbId", "film_adi", "movielens_adi", "durum"],
    )
    without_overview = audit.loc[audit["durum"].eq("Özet eksik")].drop_duplicates("tmdbId", keep=False)
    without_overview = without_overview.loc[~without_overview["tmdbId"].isin(catalog["tmdbId"])]
    columns = ["tmdbId", "film_adi", "movielens_adi"]
    rows = pd.concat([catalog[columns], without_overview[columns]], ignore_index=True)
    return _read_metadata(data, [
        (int(tmdb_id), str(title if pd.notna(title) else fallback))
        for tmdb_id, title, fallback in rows.itertuples(index=False, name=None)
    ])


def _overview_cache(catalog: pd.DataFrame, models: Path, model_name: str):
    caches = []
    for path in sorted((models / "ozet_vektorleri").glob("*/vektor_bilgileri.json")):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if model_name in (metadata["model"], metadata["model"].split("/")[-1]):
            caches.append(path.parent)
    if not caches:
        raise FileNotFoundError(f"Özet modeli için yerel vektör kaydı bulunamadı: {model_name}")
    if len(caches) != 1:
        raise ValueError(f"Özet modeli için birden çok yerel vektör kaydı bulundu: {model_name}")
    vectors, _ = load_catalog_vectors(catalog, caches[0])
    return vectors


def combine_overview_vectors(mpnet: np.ndarray, minilm: np.ndarray) -> np.ndarray:
    """Combine aligned normalized embeddings so cosine weights are 70% and 30%."""
    if mpnet.ndim != 2 or minilm.ndim != 2 or len(mpnet) != len(minilm):
        raise ValueError("İki özet vektörü matrisi aynı TMDB film sırasını kullanmalı.")
    split = mpnet.shape[1]
    vectors = np.empty((len(mpnet), split + minilm.shape[1]), dtype=np.float32)
    np.multiply(mpnet, np.float32(np.sqrt(0.7)), out=vectors[:, :split])
    np.multiply(minilm, np.float32(np.sqrt(0.3)), out=vectors[:, split:])
    return vectors


def _vectors_for(catalog: pd.DataFrame, models: Path, model_name: str):
    if model_name == "mpnet-minilm":
        mpnet = _overview_cache(catalog, models, "all-mpnet-base-v2")
        minilm = _overview_cache(catalog, models, "all-MiniLM-L6-v2")
        return combine_overview_vectors(mpnet, minilm), mpnet.shape[1]
    vectors = _overview_cache(catalog, models, model_name.removesuffix("-centered"))
    if model_name.endswith("-centered"):
        vectors -= vectors.mean(axis=0)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("Merkezleme sonrasında sıfır özet vektörü oluştu.")
        vectors /= norms
    return vectors, None


def _lexical_metadata(records, corpus, overrides=None):
    if corpus is None:
        return None, ()
    if corpus not in ("plot", "enriched"):
        raise ValueError("Metin kataloğu plot veya enriched olmalı.")
    overrides = overrides or {}
    ids, texts = [], []
    for film, _, overview, supplemental in records:
        text = overrides.get(film.tmdb_id, overview)
        if corpus == "enriched":
            text = f"{text} {supplemental}"
        if text.strip():
            ids.append(film.tmdb_id)
            texts.append(text)
    return (SparseFilmText(texts), ids) if texts else (None, ())


def _index(records, overview_ids, vectors, terms, term_ids, primary_dimensions=None):
    films = [film for film, *_ in records]
    keywords = {film.tmdb_id: keyword_ids for film, keyword_ids, _, _ in records if keyword_ids}
    return FilmCandidateIndex(
        films, overview_ids, vectors, keywords, terms, term_ids, primary_dimensions,
    )


def build_tmdb_candidate_index(
    tmdb_ids: Sequence[int],
    *,
    data: Path = CONTENT_DATA_DIR,
    overview_vectors_by_id: Mapping[int, np.ndarray] | None = None,
    encode_overviews: Callable[[Sequence[str]], np.ndarray] | None = None,
    primary_overview_dimensions: int | None = None,
    term_corpus: str | None = "enriched",
) -> FilmCandidateIndex:
    """Build from cached TMDB records alone; supplied normalized vectors use the same model."""
    if encode_overviews is not None and overview_vectors_by_id is not None:
        raise ValueError("Özet vektörleri veya özet kodlayıcıdan biri verilmeli.")
    if len(set(tmdb_ids)) != len(tmdb_ids) or any(type(value) is not int or value < 1 for value in tmdb_ids):
        raise ValueError("TMDB film kimlikleri tekil ve pozitif tam sayı olmalı.")
    records = _read_metadata(Path(data), [(tmdb_id, str(tmdb_id)) for tmdb_id in tmdb_ids], require_movie=True)
    vectors_by_id = overview_vectors_by_id or {}
    overview_ids = list(vectors_by_id)
    vectors = np.stack(list(vectors_by_id.values())) if overview_ids else np.empty((0, 0))
    if encode_overviews is not None:
        overviews = [(film.tmdb_id, overview) for film, _, overview, _ in records if overview.strip()]
        if overviews:
            overview_ids, texts = zip(*overviews)
            vectors = encode_overviews(texts)
    terms, term_ids = _lexical_metadata(records, term_corpus)
    primary = primary_overview_dimensions if overview_ids else None
    return _index(records, overview_ids, vectors, terms, term_ids, primary)


def load_film_candidate_index(
    *, data: Path = CONTENT_DATA_DIR, models: Path = CONTENT_MODELS_DIR,
    model_name: str = "mpnet-minilm", term_corpus: str | None = "enriched",
) -> FilmCandidateIndex:
    """Load the full verified local comparison catalog and cached overview vectors."""
    return next(iter_film_candidate_indexes([model_name], data=data, models=models, term_corpus=term_corpus))


def iter_film_candidate_indexes(
    model_names: Sequence[str], *, data: Path = CONTENT_DATA_DIR, models: Path = CONTENT_MODELS_DIR,
    term_corpus: str | None = None,
) -> Iterator[FilmCandidateIndex]:
    """Share the local metadata load across models in an experiment."""
    data, models = Path(data), Path(models)
    catalog = pd.read_csv(data / "movielens32m_ozet" / "uygun_filmler.csv")
    overview_ids = catalog["tmdbId"].astype(int).tolist()
    records = _verified_metadata(data, catalog)
    overrides = dict(zip(overview_ids, catalog["ozet"].fillna("")))
    terms, term_ids = _lexical_metadata(records, term_corpus, overrides)
    for model_name in model_names:
        vectors, primary_dimensions = _vectors_for(catalog, models, model_name)
        yield _index(records, overview_ids, vectors, terms, term_ids, primary_dimensions)
