"""MovieLens okuma, veri kontrolleri ve orijinal sırayı koruyan ayrım."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def load_movielens(directory):
    directory = Path(directory)
    ratings = pd.read_csv(
        directory / "ratings.dat", sep="::", engine="python", header=None,
        names=["kullanici_id", "film_id", "puan", "zaman"], encoding="utf-8",
    )
    movies = pd.read_csv(
        directory / "movies.dat", sep="::", engine="python", header=None,
        names=["film_id", "film_adi", "turler"], encoding="latin-1",
    )
    return ratings, movies


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_data(ratings, movies):
    """Sorunları sessizce silmek/doldurmak yerine inceleme için durdurur."""
    if ratings.empty or movies.empty:
        raise ValueError("Puan veya film tablosu boş.")
    if not ratings.index.is_unique:
        raise ValueError("Puan tablosunun satır indeksleri tekil olmalı.")
    if ratings.isna().any().any() or movies.isna().any().any():
        raise ValueError("Eksik değer bulundu; doldurma kararı inceleme gerektirir.")
    if ratings.duplicated().any():
        raise ValueError("Tam satır tekrarı bulundu.")
    if ratings.duplicated(["kullanici_id", "film_id"]).any():
        raise ValueError("Tekrarlı kullanıcı-film çifti bulundu.")
    if movies["film_id"].duplicated().any():
        raise ValueError("Film kataloğunda tekrarlı kimlik bulundu.")
    if not ratings["puan"].isin([1, 2, 3, 4, 5]).all():
        raise ValueError("MovieLens 1M puanları 1, 2, 3, 4 veya 5 olmalı.")
    missing = set(ratings["film_id"]) - set(movies["film_id"])
    if missing:
        raise ValueError(f"Katalogda karşılığı olmayan film sayısı: {len(missing)}")
    return {
        "puanlama_sayisi": len(ratings),
        "kullanici_sayisi": ratings["kullanici_id"].nunique(),
        "puanlanmis_film_sayisi": ratings["film_id"].nunique(),
        "katalog_film_sayisi": len(movies),
        "eksik_deger": 0,
        "tekrarli_kullanici_film": 0,
    }


def validate_split(ratings, train, validation, test):
    parts = [train, validation, test]
    all_indices = pd.Index(np.concatenate([p.index.to_numpy() for p in parts]))
    if len(all_indices) != len(ratings) or not all_indices.is_unique:
        raise ValueError("Ayrımda eksik, fazla veya ortak satır var.")
    if set(all_indices) != set(ratings.index):
        raise ValueError("Ayrım satırları kaynak veriyle uyuşmuyor.")
    if set(train["kullanici_id"]) != set(ratings["kullanici_id"]):
        raise ValueError("Her kullanıcı eğitimde en az bir kayıtla bulunmalı.")
    # İndekslerin doğru olması tek başına yeterli değildir: içerik de aynı olmalı.
    for part in parts:
        if not ratings.loc[part.index].equals(part):
            raise ValueError("Ayrımdaki kayıtlar kaynak satırlarla uyuşmuyor.")


def split_per_user(ratings, seed=42):
    """Raporlardaki yöntem: kullanıcı içinde rastgele %70/%15/kalan.

    Karıştırma sırası ve orijinal satır indeksleri korunur. Bu, zamansal
    bir ayrım değildir; aynı kullanıcının farklı kayıtları farklı kümelerdedir.
    """
    rng = np.random.default_rng(seed)
    train_parts, validation_parts, test_parts = [], [], []
    for _, rows in ratings.groupby("kullanici_id"):
        shuffled = rows.iloc[rng.permutation(len(rows))]
        n_train = int(len(rows) * 0.70)
        n_validation = int(len(rows) * 0.15)
        if n_train == 0:
            raise ValueError("Eğitimde kayıt bırakılamayan kullanıcı bulundu.")
        train_parts.append(shuffled.iloc[:n_train])
        validation_parts.append(shuffled.iloc[n_train:n_train + n_validation])
        test_parts.append(shuffled.iloc[n_train + n_validation:])
    parts = tuple(pd.concat(p) for p in (train_parts, validation_parts, test_parts))
    validate_split(ratings, *parts)
    return parts


def split_summary(train, validation, test):
    n = sum(map(len, (train, validation, test)))
    return pd.DataFrame([
        {"kume": name, "kayit": len(frame), "oran_yuzde": 100 * len(frame) / n}
        for name, frame in [("Eğitim", train), ("Doğrulama", validation), ("Test", test)]
    ])


def unknown_movie_summary(train, evaluation):
    unknown = evaluation.loc[~evaluation["film_id"].isin(train["film_id"])]
    return {"bilinmeyen_film_kaydi": len(unknown),
            "bilinmeyen_farkli_film": unknown["film_id"].nunique()}
