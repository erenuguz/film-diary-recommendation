from pathlib import Path

import pandas as pd


def load_catalog(directory):
    directory = Path(directory)
    for name in ["movies.csv", "links.csv", "ratings.csv", "tags.csv"]:
        if not (directory / name).is_file():
            raise FileNotFoundError(directory / name)

    movies = pd.read_csv(
        directory / "movies.csv",
        usecols=["movieId", "title", "genres"],
        dtype={"movieId": "int64", "title": "string", "genres": "string"},
    )
    links = pd.read_csv(
        directory / "links.csv",
        usecols=["movieId", "imdbId", "tmdbId"],
        dtype={"movieId": "int64", "imdbId": "string", "tmdbId": "Int64"},
    )
    if movies["movieId"].duplicated().any() or links["movieId"].duplicated().any():
        raise ValueError("Tekrarlı MovieLens film kimliği var.")
    if movies["movieId"].isna().any() or links["movieId"].isna().any():
        raise ValueError("MovieLens film kimliği eksik.")
    if set(movies["movieId"]) != set(links["movieId"]):
        raise ValueError("Film ve bağlantı tablolarındaki kimlikler farklı.")

    return movies.merge(links, on="movieId", how="left", validate="one_to_one")
