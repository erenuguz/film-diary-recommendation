import json

import numpy as np
import pandas as pd


def parse_genres(value):
    if value is None or value is pd.NA:
        return frozenset()
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return frozenset()
    if isinstance(value, str):
        if not value.strip():
            return frozenset()
        value = json.loads(value)
    if not isinstance(value, (list, tuple)) or any(
        not isinstance(genre, (int, np.integer)) or isinstance(genre, bool) or genre < 1
        for genre in value
    ):
        raise ValueError("Türler pozitif tam sayı kimliklerinden oluşan bir liste olmalı.")
    return frozenset(int(genre) for genre in value)


def jaccard_scores(genre_sets, query_genres):
    scores = np.full(len(genre_sets), np.nan, dtype=np.float64)
    if not query_genres:
        return scores
    for position, genres in enumerate(genre_sets):
        if genres:
            scores[position] = len(genres & query_genres) / len(genres | query_genres)
    return scores


def rank_with_genres(catalog, overview_scores, genre_scores, excluded_tmdb_ids,
                     genre_weight=0.1, k=10):
    overview_scores = np.asarray(overview_scores, dtype=np.float64)
    genre_scores = np.asarray(genre_scores, dtype=np.float64)
    if overview_scores.shape != (len(catalog),) or genre_scores.shape != overview_scores.shape:
        raise ValueError("Skorlar ve katalog boyutları uyuşmuyor.")
    if not 0 <= genre_weight <= 1 or not isinstance(k, int) or k < 1:
        raise ValueError("Tür ağırlığı 0–1 arasında, öneri sayısı pozitif tam sayı olmalı.")
    if not np.isfinite(overview_scores).all():
        raise ValueError("Özet benzerliğinde geçersiz değer var.")
    known = np.isfinite(genre_scores)
    if np.isinf(genre_scores).any() or ((genre_scores[known] < 0) | (genre_scores[known] > 1)).any():
        raise ValueError("Jaccard skorları 0–1 arasında olmalı; eksik değer NaN olmalı.")
    scores = overview_scores.copy()
    scores[known] = ((1 - genre_weight) * overview_scores[known]
                     + genre_weight * genre_scores[known])
    allowed = ~catalog["tmdbId"].isin(excluded_tmdb_ids).to_numpy()
    positions = np.flatnonzero(allowed)
    positions = positions[np.argsort(-scores[positions], kind="stable")[:k]]
    result = catalog.iloc[positions][[
        "movieId", "tmdbId", "film_adi", "movielens_adi", "ozet", "turler",
    ]].copy()
    result["ozet_benzerligi"] = overview_scores[positions]
    result["tur_benzerligi"] = genre_scores[positions]
    result["tur_bilgisi_var"] = known[positions]
    result["skor"] = scores[positions]
    return result.reset_index(drop=True)
