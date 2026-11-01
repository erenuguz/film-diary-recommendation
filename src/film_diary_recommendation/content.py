"""Film türlerinden içerik özellikleri oluşturma."""
import numpy as np

def encode_genres(movies):
    if movies["film_id"].duplicated().any():
        raise ValueError("Film ID'leri tekil olmalı.")

    genre_matrix = (
        movies
        .set_index("film_id")["turler"]
        .str.get_dummies(sep="|")
        .astype("float64")
    )

    if genre_matrix.empty or (genre_matrix.sum(axis=1) == 0).any():
        raise ValueError("Tür bilgisi bulunmayan film var.")

    return genre_matrix

def fit_genre_profiles(train, genre_matrix, smoothing=10.0):
    if smoothing < 0:
        raise ValueError("Yumuşatma negatif olamaz.")

    if train.empty or not train.index.is_unique:
        raise ValueError(
            "Eğitim verisi boş olmamalı ve satır indeksleri tekil olmalı."
        )

    # Her kullanıcının eğitim puanı ortalaması.
    user_means = train.groupby("kullanici_id")["puan"].mean()

    # Eğitim kayıtlarını aynı sıradaki tür özellikleriyle eşleştir.
    row_genres = genre_matrix.reindex(
        train["film_id"].to_numpy()
    )

    if row_genres.isna().any().any():
        raise ValueError("Eğitimde tür karşılığı bulunmayan film var.")

    row_genres.index = train.index

    # Her puanın, ilgili kullanıcının ortalamasından farkı.
    differences = (
        train["puan"]
        - train["kullanici_id"].map(user_means)
    )

    # Kullanıcı ve tür başına gözlem sayısı.
    counts = row_genres.groupby(train["kullanici_id"]).sum()

    # Kullanıcı ve tür başına puan farklarının toplamı.
    sums = (
        row_genres
        .mul(differences, axis=0)
        .groupby(train["kullanici_id"])
        .sum()
    )

    # Toplam fark / (gözlem sayısı + yumuşatma).
    profiles = (
        sums
        / (counts + smoothing).replace(0, float("nan"))
    ).fillna(0.0)

    return {
        "genel_ortalama": float(train["puan"].mean()),
        "kullanici_ortalamalari": user_means,
        "tur_profilleri": profiles,
        "tur_sayilari": counts,
        "yumusatma_m": float(smoothing),
    }

def genre_scores_for_user(model, user_id, movie_genres):
    profiles = model["tur_profilleri"]

    # Tür sütunlarını profille aynı sıraya getir.
    features = movie_genres.reindex(
        columns=profiles.columns
    ).to_numpy(dtype="float64")

    if not np.isfinite(features).all():
        raise ValueError("Film tür özelliklerinde eksik veya geçersiz değer var.")

    genre_counts = features.sum(axis=1)

    if (genre_counts <= 0).any():
        raise ValueError("Türü bulunmayan film var.")

    user_mean = float(
        model["kullanici_ortalamalari"].get(
            user_id,
            model["genel_ortalama"],
        )
    )

    if user_id not in profiles.index:
        return np.full(len(features), user_mean)

    user_profile = profiles.loc[user_id].to_numpy()

    genre_contribution = (
        features @ user_profile
    ) / genre_counts

    return user_mean + genre_contribution

def fit_genre_residuals(train_errors, genre_matrix, smoothing=10.0):
    if smoothing < 0:
        raise ValueError("Yumuşatma negatif olamaz.")

    if train_errors.empty or not train_errors.index.is_unique:
        raise ValueError(
            "Eğitim hataları boş olmamalı ve indeksler tekil olmalı."
        )

    residuals = train_errors["artik_hata"].to_numpy(
        dtype="float64"
    )

    if not np.isfinite(residuals).all():
        raise ValueError("Artık hatalarda geçersiz değer var.")

    # Her eğitim kaydının tür özellikleri.
    row_genres = genre_matrix.reindex(
        train_errors["film_id"].to_numpy()
    )

    if row_genres.isna().any().any():
        raise ValueError("Tür karşılığı bulunmayan eğitim filmi var.")

    row_genres.index = train_errors.index

    # Kullanıcı–tür başına gözlem sayısı.
    counts = row_genres.groupby(
        train_errors["kullanici_id"]
    ).sum()

    # Kullanıcı–tür başına artık hata toplamı.
    residual_sums = (
        row_genres
        .mul(residuals, axis=0)
        .groupby(train_errors["kullanici_id"])
        .sum()
    )

    corrections = (
        residual_sums
        / (counts + smoothing).replace(0, np.nan)
    ).fillna(0.0)

    return {
        "tur_duzeltmeleri": corrections,
        "tur_sayilari": counts,
        "yumusatma_m": float(smoothing),
    }

def genre_residual_scores_for_user(model, user_id, movie_genres):
    corrections = model["tur_duzeltmeleri"]

    features = movie_genres.reindex(
        columns=corrections.columns
    ).to_numpy(dtype="float64")

    if not np.isfinite(features).all():
        raise ValueError("Film türlerinde geçersiz değer var.")

    genre_counts = features.sum(axis=1)

    if (genre_counts <= 0).any():
        raise ValueError("Tür bilgisi bulunmayan film var.")

    if user_id not in corrections.index:
        return np.zeros(len(features), dtype="float64")

    user_corrections = corrections.loc[user_id].to_numpy(
        dtype="float64"
    )

    return (features @ user_corrections) / genre_counts