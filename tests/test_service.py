import importlib.util
import unittest

import numpy as np
import pandas as pd

from film_diary_recommendation.collaborative.model import encode, initialize_model, make_mappings


@unittest.skipUnless(importlib.util.find_spec("fastapi") and importlib.util.find_spec("httpx"),
                     "Servis testi için fastapi ve httpx kurulmalı.")
class ServiceTests(unittest.TestCase):
    def test_health_known_unknown_user_and_limit(self):
        from fastapi.testclient import TestClient
        from film_diary_recommendation.service import create_app
        train = pd.DataFrame([(1, 1, 5)] + [(2, i, 4) for i in range(2, 21)],
                             columns=["kullanici_id", "film_id", "puan"])
        mapping = make_mappings(train)
        model, _ = initialize_model(encode(train, mapping), mapping, 2)
        movies = pd.DataFrame({"film_id": np.arange(1, 21),
                               "film_adi": [f"Film {i}" for i in range(1, 21)],
                               "turler": ["Drama"] * 20})
        state = {"model": model, "mappings": mapping, "train": train,
                 "movies": movies, "metadata": {"secilen_epoch": 3}}
        with TestClient(create_app(lambda: state)) as client:
            self.assertEqual(client.get("/health").json()["selected_epoch"], 3)
            response = client.get("/recommendations/1?limit=10")
            self.assertEqual(response.status_code, 200)
            items = response.json()["items"]
            self.assertEqual(len(items), 10)
            self.assertNotIn(1, [r["film_id"] for r in items])
            self.assertEqual(client.get("/recommendations/999").status_code, 404)
            self.assertEqual(client.get("/recommendations/1?limit=0").status_code, 422)


if __name__ == "__main__":
    unittest.main()

