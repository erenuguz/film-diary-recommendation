import numpy as np


def initialize_bpr(
    user_count,
    item_count,
    dimension=16,
    seed=42,
    initial_std=0.05,
):
    rng = np.random.default_rng(seed)

    model = {
        "kullanici_vektorleri": rng.normal(
            0.0, initial_std, size=(user_count, dimension)
        ),
        "film_vektorleri": rng.normal(
            0.0, initial_std, size=(item_count, dimension)
        ),
        "film_sapmalari": np.zeros(item_count),
    }

    return model, rng


def bpr_scores_for_user(model, user_index):
    return (
        model["film_sapmalari"]
        + model["film_vektorleri"]
        @ model["kullanici_vektorleri"][user_index]
    )


def train_bpr_epoch(
    model,
    positive_users,
    positive_items,
    seen_items,
    rng,
    learning_rate=0.01,
    regularization=0.01,
):
    user_vectors = model["kullanici_vektorleri"]
    item_vectors = model["film_vektorleri"]
    item_biases = model["film_sapmalari"]

    item_count = len(item_biases)

    # Bir dönemde her pozitif kaydı bir kez ziyaret ediyoruz.
    for row in rng.permutation(len(positive_items)):
        u = int(positive_users[row])
        i = int(positive_items[row])

        # Kullanıcının eğitimde puanlamadığı bir film seç.
        j = int(rng.integers(item_count))

        while j in seen_items[u]:
            j = int(rng.integers(item_count))

        # Bütün güncellemelerde eski vektörleri kullan.
        old_user = user_vectors[u].copy()
        old_positive = item_vectors[i].copy()
        old_unobserved = item_vectors[j].copy()

        score_difference = (
            item_biases[i]
            - item_biases[j]
            + old_user @ (old_positive - old_unobserved)
        )

        # 1 / (1 + exp(score_difference)) için kararlı hesap.
        gradient = float(
            np.exp(-np.logaddexp(0.0, score_difference))
        )

        user_vectors[u] += learning_rate * (
            gradient * (old_positive - old_unobserved)
            - regularization * old_user
        )

        item_vectors[i] += learning_rate * (
            gradient * old_user
            - regularization * old_positive
        )

        item_vectors[j] += learning_rate * (
            -gradient * old_user
            - regularization * old_unobserved
        )

        item_biases[i] += learning_rate * (
            gradient - regularization * item_biases[i]
        )

        item_biases[j] += learning_rate * (
            -gradient - regularization * item_biases[j]
        )
