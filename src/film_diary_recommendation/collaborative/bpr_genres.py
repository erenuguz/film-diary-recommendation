import numpy as np

from .bpr import initialize_bpr, bpr_scores_for_user


def initialize_genre_bpr(
    user_count,
    genre_features,
    dimension=16,
    seed=42,
    initial_std=0.05,
):
    features = np.array(
        genre_features,
        dtype="float64",
        copy=True,
    )

    if features.ndim != 2 or not np.isfinite(features).all():
        raise ValueError("Tür özellikleri geçersiz.")

    model, rng = initialize_bpr(
        user_count=user_count,
        item_count=len(features),
        dimension=dimension,
        seed=seed,
        initial_std=initial_std,
    )

    # Sıfırdan başlatıyoruz; ilk skorlar normal BPR ile aynı.
    model["kullanici_tur_agirliklari"] = np.zeros(
        (user_count, features.shape[1])
    )

    model["film_tur_ozellikleri"] = features

    return model, rng


def genre_bpr_scores_for_user(model, user_index):
    return (
        bpr_scores_for_user(model, user_index)
        + model["film_tur_ozellikleri"]
        @ model["kullanici_tur_agirliklari"][user_index]
    )


def train_genre_bpr_epoch(
    model,
    positive_users,
    positive_items,
    seen_items,
    rng,
    learning_rate=0.01,
    regularization=0.01,
    genre_regularization=0.01,
):
    users = model["kullanici_vektorleri"]
    items = model["film_vektorleri"]
    biases = model["film_sapmalari"]
    genre_weights = model["kullanici_tur_agirliklari"]
    features = model["film_tur_ozellikleri"]

    for row in rng.permutation(len(positive_items)):
        u = int(positive_users[row])
        i = int(positive_items[row])

        j = int(rng.integers(len(items)))

        while j in seen_items[u]:
            j = int(rng.integers(len(items)))

        old_user = users[u].copy()
        old_positive = items[i].copy()
        old_unobserved = items[j].copy()
        old_genres = genre_weights[u].copy()

        genre_difference = features[i] - features[j]

        score_difference = (
            biases[i]
            - biases[j]
            + old_user @ (old_positive - old_unobserved)
            + old_genres @ genre_difference
        )

        gradient = float(
            np.exp(-np.logaddexp(0.0, score_difference))
        )

        users[u] += learning_rate * (
            gradient * (old_positive - old_unobserved)
            - regularization * old_user
        )

        items[i] += learning_rate * (
            gradient * old_user
            - regularization * old_positive
        )

        items[j] += learning_rate * (
            -gradient * old_user
            - regularization * old_unobserved
        )

        biases[i] += learning_rate * (
            gradient - regularization * biases[i]
        )

        biases[j] += learning_rate * (
            -gradient - regularization * biases[j]
        )

        genre_weights[u] += learning_rate * (
            gradient * genre_difference
            - genre_regularization * old_genres
        )
