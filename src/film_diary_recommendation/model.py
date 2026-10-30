"""Sapmalı matris faktörizasyonu: mu + bu + bi + P[u] @ Q[i]."""
import numpy as np


PARAMETER_KEYS = (
    "kullanici_sapmalari", "film_sapmalari",
    "kullanici_vektorleri", "film_vektorleri",
)


def make_mappings(train):
    user_ids = np.asarray(sorted(train["kullanici_id"].unique()), dtype=np.int64)
    movie_ids = np.asarray(sorted(train["film_id"].unique()), dtype=np.int64)
    return {
        "kullanici_idleri": user_ids,
        "film_idleri": movie_ids,
        "kullanici_id_to_index": {int(x): i for i, x in enumerate(user_ids)},
        "film_id_to_index": {int(x): i for i, x in enumerate(movie_ids)},
    }


def encode(frame, mappings):
    u = frame["kullanici_id"].map(mappings["kullanici_id_to_index"])
    i = frame["film_id"].map(mappings["film_id_to_index"])
    return (
        u.fillna(-1).to_numpy(dtype=np.int64),
        i.fillna(-1).to_numpy(dtype=np.int64),
        frame["puan"].to_numpy(dtype=np.float64),
    )


def initialize_model(train_arrays, mappings, dimension=8, seed=42):
    if dimension < 1:
        raise ValueError("Vektör boyutu pozitif olmalı.")
    rng = np.random.default_rng(seed)
    nu, ni = len(mappings["kullanici_idleri"]), len(mappings["film_idleri"])
    model = {
        "genel_ortalama": float(train_arrays[2].mean()),
        "kullanici_sapmalari": np.zeros(nu),
        "film_sapmalari": np.zeros(ni),
        "kullanici_vektorleri": rng.normal(0.0, 0.05, (nu, dimension)),
        "film_vektorleri": rng.normal(0.0, 0.05, (ni, dimension)),
    }
    return model, rng


def copy_model(model):
    return {"genel_ortalama": float(model["genel_ortalama"]),
            **{name: model[name].copy() for name in PARAMETER_KEYS}}


def validate_model(model, user_ids, movie_ids):
    p, q = model["kullanici_vektorleri"], model["film_vektorleri"]
    if p.ndim != 2 or q.ndim != 2 or p.shape[1] != q.shape[1] or p.shape[1] < 1:
        raise ValueError("Kullanıcı ve film vektör boyutları uyuşmuyor.")
    if p.shape[0] != len(user_ids) or q.shape[0] != len(movie_ids):
        raise ValueError("Model boyutları ID eşlemeleriyle uyuşmuyor.")
    if model["kullanici_sapmalari"].shape != (len(user_ids),):
        raise ValueError("Kullanıcı sapmalarının boyutu yanlış.")
    if model["film_sapmalari"].shape != (len(movie_ids),):
        raise ValueError("Film sapmalarının boyutu yanlış.")
    for ids in (user_ids, movie_ids):
        if ids.ndim != 1 or len(ids) == 0 or not np.all(ids[:-1] < ids[1:]):
            raise ValueError("ID dizileri boş olmayan, tekil ve artan diziler olmalı.")
    if not np.isfinite(model["genel_ortalama"]) or not all(
        np.isfinite(model[key]).all() for key in PARAMETER_KEYS
    ):
        raise ValueError("Modelde geçersiz sayısal değer var.")


def predict(model, user_indices, movie_indices):
    """Bilinmeyen kullanıcı/film -1'dir; negatif dizi konumu olarak kullanılmaz."""
    u, i = np.asarray(user_indices), np.asarray(movie_indices)
    if u.shape != i.shape or u.ndim != 1:
        raise ValueError("Kullanıcı ve film konumları aynı uzunlukta dizi olmalı.")
    if np.any(u < -1) or np.any(u >= len(model["kullanici_sapmalari"])):
        raise ValueError("Geçersiz kullanıcı konumu.")
    if np.any(i < -1) or np.any(i >= len(model["film_sapmalari"])):
        raise ValueError("Geçersiz film konumu.")
    values = np.full(len(u), model["genel_ortalama"], dtype=np.float64)
    known_u, known_i = u >= 0, i >= 0
    values[known_u] += model["kullanici_sapmalari"][u[known_u]]
    values[known_i] += model["film_sapmalari"][i[known_i]]
    both = known_u & known_i
    values[both] += (
        model["kullanici_vektorleri"][u[both]]
        * model["film_vektorleri"][i[both]]
    ).sum(axis=1)
    # Raporlardaki gibi 1–5 aralığına kırpma uygulanmaz.
    return values


def scores_for_user(model, user_index):
    if user_index == -1:
        return model["genel_ortalama"] + model["film_sapmalari"]
    if user_index < 0 or user_index >= len(model["kullanici_sapmalari"]):
        raise ValueError("Geçersiz kullanıcı konumu.")
    return (
        model["genel_ortalama"] + model["kullanici_sapmalari"][user_index]
        + model["film_sapmalari"]
        + model["film_vektorleri"] @ model["kullanici_vektorleri"][user_index]
    )


def train_one_epoch(model, arrays, rng, learning_rate=0.01, regularization=0.05):
    if learning_rate <= 0 or regularization < 0:
        raise ValueError("Geçersiz öğrenme oranı veya düzenlileştirme.")
    users, movies, ratings = arrays
    if np.any(users < 0) or np.any(movies < 0):
        raise ValueError("Eğitim kimlikleri eşlemelerde bulunmalı.")
    bu, bi = model["kullanici_sapmalari"], model["film_sapmalari"]
    p, q = model["kullanici_vektorleri"], model["film_vektorleri"]
    for row in rng.permutation(len(ratings)):
        u, i = users[row], movies[row]
        old_p, old_q = p[u].copy(), q[i].copy()
        prediction = model["genel_ortalama"] + bu[u] + bi[i] + old_p @ old_q
        error = ratings[row] - prediction
        bu[u] += learning_rate * (error - regularization * bu[u])
        bi[i] += learning_rate * (error - regularization * bi[i])
        p[u] = old_p + learning_rate * (error * old_q - regularization * old_p)
        q[i] = old_q + learning_rate * (error * old_p - regularization * old_q)
