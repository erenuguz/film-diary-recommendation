"""Model, kimlik sırası ve ayrımı birlikte saklama; eski NPZ biçimiyle uyumlu."""
import json
from datetime import datetime, timezone
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from .data import validate_split
from .model import PARAMETER_KEYS, make_mappings, validate_model


def new_run_directory(root):
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    directory = Path(root) / name
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def save_experiment(directory, experiment, mappings, split, ratings_sha256):
    directory = Path(directory)
    # Her çalıştırma yeni klasöre gider; önceki modelin üzerine yazılmaz.
    directory.mkdir(parents=True, exist_ok=False)
    model = experiment["en_iyi_model"]
    validate_model(model, mappings["kullanici_idleri"], mappings["film_idleri"])
    train, validation, test = split
    np.savez_compressed(
        directory / "parametreler.npz", **model,
        kullanici_idleri=mappings["kullanici_idleri"], film_idleri=mappings["film_idleri"],
        egitim_satirlari=train.index.to_numpy(dtype=np.int64),
        dogrulama_satirlari=validation.index.to_numpy(dtype=np.int64),
        test_satirlari=test.index.to_numpy(dtype=np.int64),
    )
    chosen = experiment["gecmis"].loc[
        experiment["gecmis"]["epoch"] == experiment["en_iyi_epoch"]
    ].iloc[0]
    metadata = {
        "model_turu": "Sapmalı matris faktörizasyonu", "veri_seti": "MovieLens 1M",
        "secilen_epoch": int(experiment["en_iyi_epoch"]),
        "vektor_boyutu": int(experiment["vektor_boyutu"]),
        "egitim_ayarlari": experiment["ayarlar"],
        "secim_olcutu": experiment["ayarlar"]["secim_olcutu"],
        "esitlikte_secim_olcutu": "dogrulama_mae",
        "oneri_sayisi": 10, "begeni_esigi": 4, "referans_yumusatma_m": 20,
        "test_basari_olcumu_yapildi": False,
        "veri_sha256": ratings_sha256,
        "ortam": {"python": platform.python_version(), "numpy": np.__version__,
                  "pandas": pd.__version__},
        "dogrulama_sonuclari": {
            "mae": float(chosen["dogrulama_mae"]),
            "rmse": float(chosen["dogrulama_rmse"]),
            **{key: float(chosen[key]) for key in
               ["precision_10", "recall_10", "hit_rate_10"] if key in chosen},
        },
        "kontrol_noktasi_gecmisi": experiment["gecmis"].to_dict(orient="records"),
    }
    (directory / "deney_bilgileri.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return directory


def load_experiment(directory):
    directory = Path(directory)
    metadata = json.loads((directory / "deney_bilgileri.json").read_text(encoding="utf-8"))
    with np.load(directory / "parametreler.npz", allow_pickle=False) as archive:
        model = {"genel_ortalama": float(archive["genel_ortalama"]),
                 **{key: archive[key].copy() for key in PARAMETER_KEYS}}
        arrays = {key: archive[key].copy() for key in [
            "kullanici_idleri", "film_idleri", "egitim_satirlari",
            "dogrulama_satirlari", "test_satirlari",
        ]}
    validate_model(model, arrays["kullanici_idleri"], arrays["film_idleri"])
    dimension = model["kullanici_vektorleri"].shape[1]
    if dimension != int(metadata["vektor_boyutu"]):
        raise ValueError("NPZ ve JSON vektör boyutları uyuşmuyor.")
    arrays["kullanici_id_to_index"] = {
        int(value): i for i, value in enumerate(arrays["kullanici_idleri"])
    }
    arrays["film_id_to_index"] = {
        int(value): i for i, value in enumerate(arrays["film_idleri"])
    }
    return model, arrays, metadata


def restore_split(ratings, stored, model, metadata, ratings_sha256):
    if metadata.get("veri_sha256") and metadata["veri_sha256"] != ratings_sha256:
        raise ValueError("Modelin eğitim dosyası ile mevcut ratings.dat farklı.")
    parts = tuple(ratings.loc[stored[key]].copy() for key in
                  ["egitim_satirlari", "dogrulama_satirlari", "test_satirlari"])
    validate_split(ratings, *parts)
    expected = make_mappings(parts[0])
    for key in ["kullanici_idleri", "film_idleri"]:
        if not np.array_equal(stored[key], expected[key]):
            raise ValueError("Kayıtlı kimlik sırası eğitim ayrımıyla uyuşmuyor.")
    if not np.isclose(model["genel_ortalama"], parts[0]["puan"].mean(), rtol=0, atol=1e-12):
        raise ValueError("Kayıtlı genel ortalama eğitim ayrımıyla uyuşmuyor.")
    return parts


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

def save_genre_model(path, model, genre_matrix):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    profiles = model["tur_profilleri"]

    features = genre_matrix.reindex(
        columns=profiles.columns
    )

    if features.isna().any().any():
        raise ValueError("Tür özelliklerinde eksik değer var.")

    # Var olan dosyanın üzerine yazmaz.
    with path.open("xb") as file:
        np.savez_compressed(
            file,
            genel_ortalama=model["genel_ortalama"],
            yumusatma_m=model["yumusatma_m"],

            kullanici_idleri=profiles.index.to_numpy(
                dtype="int64"
            ),
            tur_adlari=np.asarray(
                profiles.columns, dtype=str
            ),
            kullanici_ortalamalari=(
                model["kullanici_ortalamalari"]
                .reindex(profiles.index)
                .to_numpy(dtype="float64")
            ),
            tur_profilleri=profiles.to_numpy(
                dtype="float64"
            ),
            tur_sayilari=(
                model["tur_sayilari"]
                .reindex(
                    index=profiles.index,
                    columns=profiles.columns,
                )
                .to_numpy(dtype="float64")
            ),
            film_idleri=features.index.to_numpy(
                dtype="int64"
            ),
            film_turleri=features.to_numpy(
                dtype="float64"
            ),
        )

def load_genre_model(path):
    with np.load(path, allow_pickle=False) as archive:
        user_index = pd.Index(
            archive["kullanici_idleri"].copy(),
            name="kullanici_id",
        )
        genres = archive["tur_adlari"].astype(str)

        model = {
            "genel_ortalama": float(archive["genel_ortalama"]),
            "yumusatma_m": float(archive["yumusatma_m"]),
            "kullanici_ortalamalari": pd.Series(
                archive["kullanici_ortalamalari"].copy(),
                index=user_index,
                name="puan",
            ),
        }

        for key in ["tur_profilleri", "tur_sayilari"]:
            model[key] = pd.DataFrame(
                archive[key].copy(),
                index=user_index,
                columns=genres,
            )

        genre_matrix = pd.DataFrame(
            archive["film_turleri"].copy(),
            index=pd.Index(
                archive["film_idleri"].copy(),
                name="film_id",
            ),
            columns=genres,
        )

    return model, genre_matrix

def save_genre_residual_model(path, model, genre_matrix):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    corrections = model["tur_duzeltmeleri"]

    counts = model["tur_sayilari"].reindex(
        index=corrections.index,
        columns=corrections.columns,
    )

    features = genre_matrix.reindex(
        columns=corrections.columns
    )

    # Var olan dosyanın üzerine yazmaz.
    with path.open("xb") as file:
        np.savez_compressed(
            file,
            kullanici_idleri=corrections.index.to_numpy(
                dtype="int64"
            ),
            tur_adlari=np.asarray(
                corrections.columns,
                dtype=str,
            ),
            tur_duzeltmeleri=corrections.to_numpy(
                dtype="float64"
            ),
            tur_sayilari=counts.to_numpy(dtype="float64"),
            yumusatma_m=np.float64(model["yumusatma_m"]),
            film_idleri=features.index.to_numpy(dtype="int64"),
            film_turleri=features.to_numpy(dtype="float64"),
        )

    return path


def load_genre_residual_model(path):
    with np.load(path, allow_pickle=False) as archive:
        user_index = pd.Index(
            archive["kullanici_idleri"],
            name="kullanici_id",
        )

        genre_names = archive["tur_adlari"].tolist()

        model = {
            "tur_duzeltmeleri": pd.DataFrame(
                archive["tur_duzeltmeleri"],
                index=user_index,
                columns=genre_names,
            ),
            "tur_sayilari": pd.DataFrame(
                archive["tur_sayilari"],
                index=user_index,
                columns=genre_names,
            ),
            "yumusatma_m": float(archive["yumusatma_m"].item()),
        }

        genre_matrix = pd.DataFrame(
            archive["film_turleri"],
            index=pd.Index(
                archive["film_idleri"],
                name="film_id",
            ),
            columns=genre_names,
        )

    return model, genre_matrix

def save_bpr_model(path, model, mappings):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    for key, values in model.items():
        if not np.isfinite(values).all():
            raise ValueError(f"BPR parametrelerinde geçersiz değer: {key}")

    with path.open("xb") as file:
        np.savez_compressed(
            file,
            **model,
            kullanici_idleri=mappings["kullanici_idleri"],
            film_idleri=mappings["film_idleri"],
        )

    return path

def load_bpr_model(path):
    with np.load(path, allow_pickle=False) as archive:
        model = {
            key: archive[key].copy()
            for key in [
                "kullanici_vektorleri",
                "film_vektorleri",
                "film_sapmalari",
            ]
        }

        mappings = {
            key: archive[key].copy()
            for key in [
                "kullanici_idleri",
                "film_idleri",
            ]
        }

    users = model["kullanici_vektorleri"]
    items = model["film_vektorleri"]
    biases = model["film_sapmalari"]

    if (
        users.ndim != 2
        or items.ndim != 2
        or users.shape[0] != len(mappings["kullanici_idleri"])
        or items.shape[0] != len(mappings["film_idleri"])
        or users.shape[1] != items.shape[1]
        or biases.shape != (len(mappings["film_idleri"]),)
    ):
        raise ValueError("BPR parametre boyutları uyuşmuyor.")

    for values in model.values():
        if not np.isfinite(values).all():
            raise ValueError("BPR parametrelerinde geçersiz değer var.")

    return model, mappings

def load_genre_bpr_model(path):
    # Standart BPR parametrelerini ve ID sıralarını yükle.
    model, mappings = load_bpr_model(path)

    # Tür katkısını oluşturan ek parametreleri de yükle.
    with np.load(path, allow_pickle=False) as archive:
        for key in [
            "kullanici_tur_agirliklari",
            "film_tur_ozellikleri",
        ]:
            model[key] = archive[key].copy()

    weights = model["kullanici_tur_agirliklari"]
    features = model["film_tur_ozellikleri"]

    if (
        weights.ndim != 2
        or features.ndim != 2
        or weights.shape[0] != len(mappings["kullanici_idleri"])
        or features.shape[0] != len(mappings["film_idleri"])
        or weights.shape[1] != features.shape[1]
    ):
        raise ValueError("Tür parametrelerinin boyutları uyuşmuyor.")

    if (
        not np.isfinite(weights).all()
        or not np.isfinite(features).all()
        or (features < 0).any()
        or not np.allclose(features.sum(axis=1), 1.0)
    ):
        raise ValueError("Tür parametreleri veya özellikleri geçersiz.")

    return model, mappings