from collections import defaultdict
from collections.abc import Mapping, Sequence

import numpy as np


class FacetIndex:
    """Inverse-frequency weighted overlap over catalog-aligned TMDB identifiers."""

    def __init__(self, rows: Sequence[Mapping[int, float]], *, cosine: bool):
        self.rows = rows
        self._cosine = cosine
        postings = defaultdict(list)
        for position, features in enumerate(rows):
            for feature, weight in features.items():
                postings[feature].append((position, weight))
        populated = sum(bool(features) for features in rows)
        self._mass = np.zeros(len(rows))
        self._postings = {}
        for feature, entries in sorted(postings.items()):
            positions, weights = zip(*entries)
            positions = np.asarray(positions, dtype=np.intp)
            idf = 1 + np.log((1 + populated) / (1 + len(entries)))
            values = np.asarray(weights) * np.sqrt(idf) if cosine else np.full(len(entries), idf)
            self._mass[positions] += values ** 2 if cosine else values
            self._postings[feature] = (positions, values, idf)

    def scores(self, query: int) -> np.ndarray:
        intersection = np.zeros(len(self.rows))
        for feature, weight in sorted(self.rows[query].items()):
            positions, values, idf = self._postings[feature]
            intersection[positions] += values * (weight * np.sqrt(idf) if self._cosine else 1)
        denominator = (
            np.sqrt(self._mass[query] * self._mass) if self._cosine
            else self._mass[query] + self._mass - intersection
        )
        return np.divide(intersection, denominator, out=intersection, where=denominator > 0)
