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
