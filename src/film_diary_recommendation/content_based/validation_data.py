import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import file_sha256
from .tmdb import write_json


RATING_DTYPES = {"userId": "int64", "movieId": "int64", "rating": "float32", "timestamp": "int64"}


def split_by_user_time(ratings):
    parts = [[], [], []]
    for _, group in ratings.groupby("userId", sort=True):
        group = group.sort_values("timestamp", kind="stable")
        n = len(group)
        train_end = max(1, int(n * .70))
        validation_end = max(train_end, int(n * .70) + int(n * .15))
        train_time = group["timestamp"].iloc[train_end - 1]
        validation_time = group["timestamp"].iloc[validation_end - 1]
        parts[0].append(group.loc[group["timestamp"] <= train_time])
        parts[1].append(group.loc[(group["timestamp"] > train_time) & (group["timestamp"] <= validation_time)])
        parts[2].append(group.loc[group["timestamp"] > validation_time])
    if not parts[0]:
        raise ValueError("Puan tablosu boş.")
    return tuple(pd.concat(part).sort_index() for part in parts)


def prepare_validation_data(ratings_file, directory, user_count=1000, seed=42, chunksize=500000):
    ratings_file, directory = Path(ratings_file), Path(directory)
    if not ratings_file.is_file():
        raise FileNotFoundError(ratings_file)
    if user_count < 1:
        raise ValueError("Kullanıcı sayısı pozitif olmalı.")
    source_hash = file_sha256(ratings_file)
    protocol_path = directory / "protokol.json"
    if protocol_path.is_file():
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        if (protocol["ratings_sha256"], protocol["istenen_kullanici"], protocol["seed"]) != (source_hash, user_count, seed):
            raise ValueError("Kaydedilmiş kullanıcı örneği farklı ayarlara ait; yeni klasör kullan.")
        for name, expected in protocol["dosya_sha256"].items():
            if file_sha256(directory / name) != expected:
                raise ValueError(f"Kayıtlı veri ayrımı değişmiş: {name}")
        print("Kayıtlı kullanıcı örneği ve veri ayrımı doğrulandı.")
        return protocol

    user_ids = set()
    print("Kullanıcı kimlikleri okunuyor...", flush=True)
    for chunk in pd.read_csv(ratings_file, usecols=["userId"], dtype={"userId": "int64"}, chunksize=chunksize):
        user_ids.update(chunk["userId"].unique().tolist())
    if not user_ids:
        raise ValueError("Puan dosyası boş.")
    selected = np.random.default_rng(seed).choice(
        np.asarray(sorted(user_ids)), size=min(user_count, len(user_ids)), replace=False,
    )
    selected = np.sort(selected)
    chunks = []
    offset = 0
    print("Seçilen kullanıcıların puanları okunuyor...", flush=True)
    for chunk in pd.read_csv(ratings_file, usecols=list(RATING_DTYPES), dtype=RATING_DTYPES, chunksize=chunksize):
        chunk.index = pd.RangeIndex(offset, offset + len(chunk), name="_satir")
        offset += len(chunk)
        chosen = chunk.loc[chunk["userId"].isin(selected)]
        if not chosen.empty:
            chunks.append(chosen.copy())
    ratings = pd.concat(chunks)
    if ratings.isna().any().any() or ratings.duplicated(["userId", "movieId"]).any():
        raise ValueError("Örneklemde eksik bilgi veya tekrarlı kullanıcı-film çifti var.")
    if not ratings["rating"].isin(np.arange(.5, 5.1, .5)).all():
        raise ValueError("Puan aralığı MovieLens 32M ile uyuşmuyor.")
    splits = split_by_user_time(ratings)
    directory.mkdir(parents=True, exist_ok=True)
    names = ["egitim.csv", "dogrulama.csv", "test.csv"]
    for name, part in zip(names, splits):
        part.to_csv(directory / name, index=True)
    protocol = {
        "ratings_sha256": source_hash, "istenen_kullanici": user_count,
        "kullanici_sayisi": len(selected), "kullanici_idleri": selected.tolist(), "seed": seed,
        "kayit_sayisi": len(ratings),
        "ayrim_kayitlari": {name: len(part) for name, part in zip(names, splits)},
        "ayrim": "Kullanıcı içi zaman sırası; yaklaşık 70/15/15. Aynı zaman damgası bölünmez.",
        "bos_dogrulamali_kullanici": int(len(selected) - splits[1]["userId"].nunique()),
        "bos_testli_kullanici": int(len(selected) - splits[2]["userId"].nunique()),
        "dosya_sha256": {name: file_sha256(directory / name) for name in names},
    }
    write_json(protocol_path, protocol)
    return protocol


def load_train_validation(directory, protocol):
    directory = Path(directory)
    parts = []
    for name in ["egitim.csv", "dogrulama.csv"]:
        if file_sha256(directory / name) != protocol["dosya_sha256"][name]:
            raise ValueError(f"Kayıtlı ayrım değişmiş: {name}")
        parts.append(pd.read_csv(directory / name, index_col="_satir", dtype=RATING_DTYPES))
    return tuple(parts)
