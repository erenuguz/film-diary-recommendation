"""Bilinen bir kullanıcıya, eğitim geçmişi dışından öneri üretir."""
import numpy as np
import pandas as pd

from .evaluation import top_items
from .model import scores_for_user


def recommend(model, mappings, train, movies, user_id, k=10):
    if user_id not in mappings["kullanici_id_to_index"]:
        raise KeyError(f"Eğitimde bulunmayan kullanıcı: {user_id}")
    u = mappings["kullanici_id_to_index"][user_id]
    film_ids = mappings["film_idleri"]
    history = train.loc[train["kullanici_id"] == user_id, "film_id"]
    mask = ~np.isin(film_ids, history)
    scores = scores_for_user(model, u)
    selected_ids = top_items(film_ids, scores, mask, k)
    movie_map = mappings["film_id_to_index"]
    indices = np.array([movie_map[int(i)] for i in selected_ids], dtype=np.int64)
    result = pd.DataFrame({
        "film_id": selected_ids,
        "film_sapmasi": model["film_sapmalari"][indices],
        "uyum_katkisi": model["film_vektorleri"][indices] @ model["kullanici_vektorleri"][u],
        "tahmin": scores[indices],
    })
    return result.merge(movies, on="film_id", how="left", validate="one_to_one")

def recommend_bpr(model, mappings, history, movies, user_id, k=10):
    from .bpr import bpr_scores_for_user

    if not 1 <= k <= 50:
        raise ValueError("Öneri sayısı 1–50 arasında olmalı.")

    if user_id not in mappings["kullanici_id_to_index"]:
        raise KeyError(f"Modelde bulunmayan kullanıcı: {user_id}")

    u = mappings["kullanici_id_to_index"][user_id]
    film_ids = mappings["film_idleri"]

    rated_movies = history.loc[
        history["kullanici_id"] == user_id,
        "film_id",
    ]

    candidate_mask = ~np.isin(film_ids, rated_movies)
    scores = bpr_scores_for_user(model, u)

    selected_ids = top_items(
        film_ids,
        scores,
        candidate_mask,
        k,
    )

    positions = np.array([
        mappings["film_id_to_index"][int(film_id)]
        for film_id in selected_ids
    ], dtype="int64")

    result = pd.DataFrame({
        "sira": np.arange(1, len(selected_ids) + 1),
        "film_id": selected_ids,
        "siralama_skoru": scores[positions],
    })

    return result.merge(
        movies[["film_id", "film_adi", "turler"]],
        on="film_id",
        how="left",
        validate="one_to_one",
    )