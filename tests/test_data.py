import unittest

import pandas as pd

from film_diary_recommendation.data import split_per_user, validate_data, validate_split


def fixture():
    ratings = pd.DataFrame([
        (u, i, 1 + (u + i) % 5, 1000 + i)
        for u in (10, 80, 301) for i in range(1, 21)
    ], columns=["kullanici_id", "film_id", "puan", "zaman"])
    movies = pd.DataFrame({"film_id": range(1, 26),
                           "film_adi": [f"Film {i}" for i in range(1, 26)],
                           "turler": ["Drama"] * 25})
    return ratings, movies


class DataTests(unittest.TestCase):
    def test_split_has_no_leak_and_is_reproducible(self):
        ratings, _ = fixture()
        first = split_per_user(ratings)
        second = split_per_user(ratings)
        self.assertEqual(list(map(len, first)), [42, 9, 9])
        for a, b in zip(first, second):
            pd.testing.assert_frame_equal(a, b)
        validate_split(ratings, *first)

    def test_duplicate_user_movie_is_rejected(self):
        ratings, movies = fixture()
        bad = pd.concat([ratings, ratings.iloc[[0]]], ignore_index=True)
        bad.loc[len(bad) - 1, "zaman"] += 1
        with self.assertRaisesRegex(ValueError, "kullanıcı-film"):
            validate_data(bad, movies)

    def test_missing_catalog_id_is_rejected(self):
        ratings, movies = fixture()
        with self.assertRaisesRegex(ValueError, "Katalogda"):
            validate_data(ratings, movies[movies["film_id"] != 1])

    def test_split_does_not_accept_modified_source_rows(self):
        ratings, _ = fixture()
        train, validation, test = split_per_user(ratings)
        train = train.copy()
        train.iloc[0, train.columns.get_loc("puan")] = 99
        with self.assertRaisesRegex(ValueError, "kaynak satır"):
            validate_split(ratings, train, validation, test)


if __name__ == "__main__":
    unittest.main()
