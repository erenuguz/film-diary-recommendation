"""Film türlerinden içerik özellikleri oluşturma."""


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