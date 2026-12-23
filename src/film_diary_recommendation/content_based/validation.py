from functools import lru_cache

import numpy as np
import pandas as pd

from .genres import jaccard_scores, parse_genres, rank_with_genres


def merge_round_robin(lists, k=10):
    positions = [0] * len(lists)
    result, seen = [], set()
    while len(result) < k:
        advanced = False
        for number, items in enumerate(lists):
            while positions[number] < len(items):
                item = items[positions[number]]
                positions[number] += 1
                if item not in seen:
                    seen.add(item)
                    result.append(item)
                    advanced = True
                    break
            if len(result) == k:
                break
        if not advanced:
            break
    return result


def ranking_measurements(recommendations, liked, k=10):
    liked = set(liked)
    if k < 1 or not liked or len(set(recommendations)) != len(recommendations):
        raise ValueError("Gerçek beğeniler boş olmamalı; öneriler tekil olmalı.")
    relevance = np.asarray([item in liked for item in recommendations[:k]], dtype=float)
    hits = int(relevance.sum())
    dcg = float((relevance / np.log2(np.arange(2, len(relevance) + 2))).sum())
    ideal = float((1 / np.log2(np.arange(2, min(k, len(liked)) + 2))).sum())
    return {"bulunan": hits, "precision_10": hits / k, "recall_10": hits / len(liked),
            "hit_rate_10": float(hits > 0), "ndcg_10": dcg / ideal}


def evaluate_genre_weights(catalog, vectors, train, validation, weights=(0., .1, .25),
                           seed_count=3, like_threshold=4, k=10, progress_every=25):
    if not weights or len(set(weights)) != len(weights) or any(not 0 <= w <= 1 for w in weights):
        raise ValueError("Ağırlıklar tekil ve 0–1 arasında olmalı.")
    if seed_count < 1 or k != 10:
        raise ValueError("Başlangıç beğenisi pozitif olmalı; bu deneyde k=10 kullanılıyor.")
    if catalog["movieId"].duplicated().any() or catalog["tmdbId"].duplicated().any():
        raise ValueError("Aday havuzunda film kimlikleri tekil olmalı.")
    if vectors.ndim != 2 or len(vectors) != len(catalog):
        raise ValueError("Katalog ve vektör boyutları uyuşmuyor.")
    if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
        raise ValueError("Vektörler geçerli ve normalize edilmiş olmalı.")
    if not train.index.intersection(validation.index).empty:
        raise ValueError("Eğitim ve doğrulama satırları ortak.")
    train_pairs = pd.MultiIndex.from_frame(train[["userId", "movieId"]])
    validation_pairs = pd.MultiIndex.from_frame(validation[["userId", "movieId"]])
    if not train_pairs.intersection(validation_pairs).empty:
        raise ValueError("Aynı kullanıcı-film çifti geçmişte ve doğrulamada bulunuyor.")
    latest_train = train.groupby("userId")["timestamp"].max()
    first_validation = validation.groupby("userId")["timestamp"].min()
    common = first_validation.index.intersection(latest_train.index)
    if (latest_train.loc[common] >= first_validation.loc[common]).any():
        raise ValueError("Doğrulama, kullanıcının eğitim geçmişinden sonra gelmeli.")
    positions = {int(movie_id): i for i, movie_id in enumerate(catalog["movieId"])}
    pool_ids = set(positions)
    tmdb_by_movie = catalog.set_index("movieId")["tmdbId"].to_dict()
    genre_sets = [parse_genres(value) for value in catalog["turler"]]
    validation_groups = {int(uid): group for uid, group in validation.groupby("userId")}

    @lru_cache(maxsize=32)
    def overview_scores(position):
        return vectors @ vectors[position]

    @lru_cache(maxsize=16)
    def genre_scores(signature):
        return jaccard_scores(genre_sets, frozenset(signature))

    records, skipped = [], []
    for user_id, history in train.groupby("userId", sort=True):
        heldout = validation_groups.get(int(user_id))
        liked = set() if heldout is None else set(heldout.loc[heldout["rating"] >= like_threshold, "movieId"])
        if not liked:
            skipped.append({"userId": int(user_id), "neden": "Doğrulamada beğeni yok"})
            continue
        seeds = history.loc[(history["rating"] >= like_threshold) & history["movieId"].isin(pool_ids)]
        seeds = seeds.sort_values("timestamp", ascending=False, kind="stable").head(seed_count)
        if len(seeds) < seed_count:
            skipped.append({"userId": int(user_id), "neden": "Katalogda yeterli geçmiş beğenisi yok"})
            continue
        seen = set(history["movieId"])
        excluded = {int(tmdb_by_movie[mid]) for mid in seen & pool_ids}
        if len(catalog) - len(excluded) < k:
            skipped.append({"userId": int(user_id), "neden": "Yeterli görülmemiş aday yok"})
            continue
        seed_ids = [int(mid) for mid in seeds["movieId"]]
        for weight in weights:
            lists = []
            for seed_id in seed_ids:
                position = positions[seed_id]
                ranked = rank_with_genres(
                    catalog, overview_scores(position), genre_scores(tuple(sorted(genre_sets[position]))),
                    excluded, genre_weight=weight, k=k,
                )
                lists.append(ranked["movieId"].tolist())
            recommendations = merge_round_robin(lists, k)
            records.append({
                "userId": int(user_id), "tur_agirligi": float(weight),
                "dogrulama_begenisi": len(liked), "havuz_disinda_begeni": len(liked - pool_ids),
                "aday_sayisi": len(catalog) - len(excluded),
                "kaynak_movieId": ",".join(map(str, seed_ids)),
                "onerilen_movieId": ",".join(map(str, recommendations)),
                **ranking_measurements(recommendations, liked, k),
            })
        if len(records) // len(weights) % progress_every == 0:
            print(f"Değerlendirilen kullanıcı: {len(records) // len(weights)}", flush=True)
    if not records:
        raise ValueError("Değerlendirmeye uygun kullanıcı bulunamadı.")
    results = pd.DataFrame(records)
    summary = results.groupby("tur_agirligi", sort=True).agg(
        kullanici_sayisi=("userId", "nunique"), ortalama_bulunan_begeni=("bulunan", "mean"),
        precision_10=("precision_10", "mean"), recall_10=("recall_10", "mean"),
        hit_rate_10=("hit_rate_10", "mean"), ndcg_10=("ndcg_10", "mean"),
    ).reset_index()
    return summary, results, pd.DataFrame(skipped, columns=["userId", "neden"])
