import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .tmdb import write_json


def encode_catalog(catalog, model, directory, model_name, chunk_size=512):
    ids = catalog["tmdbId"].to_numpy(dtype=np.int64)
    texts = catalog["ozet"].fillna("").tolist()
    if not texts or not all(text.strip() for text in texts):
        raise ValueError("Vektör üretmek için dolu özetler gerekli.")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Vektör kataloğunda TMDB kimlikleri tekil olmalı.")
    settings = {"model": model_name, "max_seq_length": model.max_seq_length,
                "normalized": True, "chunk_size": chunk_size}
    serialized = json.dumps({"ayarlar": settings, "id": ids.tolist(), "ozet": texts}, ensure_ascii=False)
    fingerprint = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    directory = Path(directory) / fingerprint
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "vektor_bilgileri.json", {**settings, "veri_sha256": fingerprint,
                                                   "film_sayisi": len(ids)})
    chunks = []
    for start in range(0, len(ids), chunk_size):
        part_ids = ids[start:start + chunk_size]
        path = directory / f"{start:07d}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as stored:
                if not np.array_equal(stored["tmdbId"], part_ids):
                    raise ValueError("Vektör önbelleğinde kimlik sırası farklı.")
                vectors = stored["vektorler"].copy()
        else:
            vectors = model.encode(texts[start:start + chunk_size], batch_size=32,
                                   normalize_embeddings=True, show_progress_bar=False)
            temporary = path.with_suffix(".npz.tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, tmdbId=part_ids, vektorler=vectors)
            temporary.replace(path)
        if vectors.ndim != 2 or len(vectors) != len(part_ids) or not np.isfinite(vectors).all():
            raise ValueError("Vektör önbelleğinde geçersiz değer veya boyut var.")
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
            raise ValueError("Vektörler normalize edilmemiş.")
        chunks.append(vectors)
        print(f"Vektörü hazır: {min(start + chunk_size, len(ids))}/{len(ids)}", flush=True)
    return np.concatenate(chunks), directory


def similar_movies(catalog, vectors, query_vector, excluded_tmdb_ids, k=10):
    if vectors.shape[0] != len(catalog) or vectors.shape[1:] != query_vector.shape:
        raise ValueError("Film tablosu ve vektör boyutları uyuşmuyor.")
    scores = vectors @ query_vector
    allowed = ~catalog["tmdbId"].isin(excluded_tmdb_ids).to_numpy()
    positions = np.flatnonzero(allowed)
    positions = positions[np.argsort(-scores[positions], kind="stable")[:k]]
    result = catalog.iloc[positions][["movieId", "tmdbId", "film_adi", "movielens_adi", "ozet"]].copy()
    result["benzerlik"] = scores[positions]
    return result.reset_index(drop=True)


def load_catalog_vectors(catalog, directory):
    directory = Path(directory)
    metadata = json.loads((directory / "vektor_bilgileri.json").read_text(encoding="utf-8"))
    settings = {key: metadata[key] for key in [
        "model", "max_seq_length", "normalized", "chunk_size",
    ]}
    if settings["normalized"] is not True or settings["chunk_size"] < 1:
        raise ValueError("Vektör kayıt ayarları geçersiz.")
    ids = catalog["tmdbId"].to_numpy(dtype=np.int64)
    if len(ids) == 0 or len(np.unique(ids)) != len(ids):
        raise ValueError("Vektör kataloğu boş veya tekrarlı.")
    texts = catalog["ozet"].fillna("").tolist()
    serialized = json.dumps({"ayarlar": settings, "id": ids.tolist(), "ozet": texts}, ensure_ascii=False)
    fingerprint = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    if fingerprint != metadata["veri_sha256"] or len(ids) != metadata["film_sayisi"]:
        raise ValueError("Katalog, kayıtlı özet vektörleriyle aynı değil.")
    chunks = []
    for start in range(0, len(ids), settings["chunk_size"]):
        path = directory / f"{start:07d}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Vektör parçası eksik: {path}. Önce 04 notebook'u tamamla.")
        with np.load(path, allow_pickle=False) as stored:
            if not np.array_equal(stored["tmdbId"], ids[start:start + settings["chunk_size"]]):
                raise ValueError("Vektör parçasındaki kimlik sırası farklı.")
            vectors = stored["vektorler"].copy()
        expected_count = len(ids[start:start + settings["chunk_size"]])
        if vectors.ndim != 2 or len(vectors) != expected_count:
            raise ValueError("Vektör parçasının boyutları geçersiz.")
        if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
            raise ValueError("Vektör parçası geçersiz veya normalize edilmemiş.")
        chunks.append(vectors)
    return np.concatenate(chunks), metadata
