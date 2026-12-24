from collections.abc import Sequence

import numpy as np


class SparseFilmText:
    """Sparse TF-IDF cosine for words and adjacent word pairs."""

    def __init__(self, texts: Sequence[str]):
        from sklearn.feature_extraction.text import TfidfVectorizer

        vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), min_df=2, max_df=0.5,
            sublinear_tf=True, dtype=np.float32,
        )
        # Tiny catalogs can have no terms satisfying both frequency thresholds.
        if len(texts) < 4:
            vectorizer.set_params(min_df=1, max_df=1.0)
        try:
            self._matrix = vectorizer.fit_transform(texts)
        except ValueError as exc:
            if not any(message in str(exc) for message in ("empty vocabulary", "After pruning")):
                raise
            self._matrix = None
        self._has_terms = (
            self._matrix.getnnz(axis=1) > 0 if self._matrix is not None
            else np.zeros(len(texts), dtype=bool)
        )

    def __len__(self):
        return len(self._has_terms)

    def has_terms(self, row: int) -> bool:
        return bool(self._has_terms[row])

    def scores(self, row: int) -> np.ndarray:
        if self._matrix is None:
            return np.zeros(len(self), dtype=np.float32)
        return (self._matrix @ self._matrix.getrow(row).T).toarray().ravel()
