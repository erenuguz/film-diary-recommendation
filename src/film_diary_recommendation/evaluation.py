"""Aynı aday havuzu üzerinde puan ve kullanıcı başına sıralama ölçümleri."""
import numpy as np
import pandas as pd


def rating_metrics(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if actual.ndim != 1 or actual.shape != predicted.shape or len(actual) == 0:
        raise ValueError("Boş olmayan, aynı uzunlukta puan dizileri gerekli.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Hata hesabında sonlu sayılar gerekli.")
    differences = actual - predicted
    return {"mae": float(np.abs(differences).mean()),
            "rmse": float(np.sqrt((differences ** 2).mean()))}


def make_ranking_context(train, evaluation, mappings, like_threshold=4):
    histories = {int(u): rows["film_id"].to_numpy(dtype=np.int64)
                 for u, rows in train.groupby("kullanici_id")}
    film_ids = mappings["film_idleri"]
    if not np.all(film_ids[:-1] < film_ids[1:]):
        raise ValueError("Eşit puan kuralı için film ID'leri artan sırada olmalı.")
    users, excluded, missing = [], 0, 0
    for user_id, rows in evaluation.groupby("kullanici_id"):
        relevant = set(rows.loc[rows["puan"] >= like_threshold, "film_id"])
        if not relevant:
            excluded += 1
            continue
        mask = ~np.isin(film_ids, histories.get(int(user_id), []))
        missing += len(relevant.difference(film_ids[mask]))
        users.append({"kullanici_id": int(user_id),
                      "u": mappings["kullanici_id_to_index"].get(int(user_id), -1),
                      "aday_maskesi": mask, "begeniler": relevant})
    return {"film_idleri": film_ids, "kullanicilar": users,
            "begenisi_olmayan_kullanici": excluded,
            "adaylarda_olmayan_begeni": missing}


def top_items(film_ids, scores, mask, k=10):
    if k < 1 or np.count_nonzero(mask) < k:
        raise ValueError("İstenen öneri sayısı için yeterli aday yok.")
    scores = np.asarray(scores)
    if scores.shape != film_ids.shape or not np.isfinite(scores).all():
        raise ValueError("Her film için bir sonlu tahmin gerekli.")
    order = np.argsort(-scores[mask], kind="stable")[:k]
    return film_ids[mask][order]


def ranking_metrics(context, score_function, k=10):
    """score_function(u) tüm eğitim filmlerine aynı sırada puan döndürür."""
    records = []
    film_ids = context["film_idleri"]
    for row in context["kullanicilar"]:
        recommendations = top_items(film_ids, score_function(row["u"]),
                                    row["aday_maskesi"], k)
        hits = len(set(recommendations) & row["begeniler"])
        records.append({"kullanici_id": row["kullanici_id"], "bulunan": hits,
                        "precision": hits / k,
                        "recall": hits / len(row["begeniler"]),
                        "isabet": int(hits > 0)})
    if not records:
        raise ValueError("Değerlendirilecek beğenisi olan kullanıcı bulunamadı.")
    per_user = pd.DataFrame(records)
    metrics = {
        "kullanici_sayisi": len(per_user),
        "ortalama_bulunan_begeni": float(per_user["bulunan"].mean()),
        "precision_10" if k == 10 else f"precision_{k}": float(per_user["precision"].mean()),
        "recall_10" if k == 10 else f"recall_{k}": float(per_user["recall"].mean()),
        "hit_rate_10" if k == 10 else f"hit_rate_{k}": float(per_user["isabet"].mean()),
    }
    return metrics, per_user
