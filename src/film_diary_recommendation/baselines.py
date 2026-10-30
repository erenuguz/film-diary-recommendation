"""Yalnızca eğitimden öğrenilen ortalama ve ortak sapma referansları."""
import numpy as np
import pandas as pd


def fit_means(train):
    return {
        "genel_ortalama": float(train["puan"].mean()),
        "kullanici_ortalamalari": train.groupby("kullanici_id")["puan"].mean(),
        "film_ozeti": train.groupby("film_id")["puan"].agg(["count", "mean"]),
    }


def smooth_movie_means(means, m=20):
    if m < 0:
        raise ValueError("Yumuşatma ayarı negatif olamaz.")
    summary = means["film_ozeti"]
    return (summary["count"] * summary["mean"] + m * means["genel_ortalama"]) / (
        summary["count"] + m
    )


def mean_predictions(means, evaluation, method="general", m=20):
    mu = means["genel_ortalama"]
    if method == "general":
        return np.full(len(evaluation), mu, dtype=np.float64)
    if method == "user":
        values = evaluation["kullanici_id"].map(means["kullanici_ortalamalari"])
    elif method == "movie":
        values = evaluation["film_id"].map(means["film_ozeti"]["mean"])
    elif method == "smoothed":
        values = evaluation["film_id"].map(smooth_movie_means(means, m))
    else:
        raise ValueError(f"Bilinmeyen referans yöntemi: {method}")
    return values.fillna(mu).to_numpy(dtype=np.float64)


def fit_biases(train, regularization=10.0, rounds=10):
    if regularization < 0 or rounds < 1:
        raise ValueError("Geçersiz sapma modeli ayarı.")
    mu = float(train["puan"].mean())
    user_counts = train.groupby("kullanici_id").size()
    movie_counts = train.groupby("film_id").size()
    bu = pd.Series(0.0, index=user_counts.index)
    bi = pd.Series(0.0, index=movie_counts.index)
    for _ in range(rounds):
        remaining = train["puan"] - mu - train["film_id"].map(bi)
        bu = remaining.groupby(train["kullanici_id"]).sum() / (
            user_counts + regularization
        )
        remaining = train["puan"] - mu - train["kullanici_id"].map(bu)
        bi = remaining.groupby(train["film_id"]).sum() / (
            movie_counts + regularization
        )
    return {"genel_ortalama": mu, "kullanici_sapmalari": bu, "film_sapmalari": bi}


def bias_predictions(model, evaluation):
    return (
        model["genel_ortalama"]
        + evaluation["kullanici_id"].map(model["kullanici_sapmalari"]).fillna(0)
        + evaluation["film_id"].map(model["film_sapmalari"]).fillna(0)
    ).to_numpy(dtype=np.float64)
