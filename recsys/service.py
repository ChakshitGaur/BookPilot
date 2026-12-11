"""Serving: one object that answers recommendation requests from a saved model."""
import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from recsys.ranker import Stage2

GUEST = -1  # reader id used for someone who only sends a list of titles; real ids are positive


class Recommender:
    def __init__(self, model, meta):
        self.model, self.meta = model, meta
        inter = model.stage_one.inter
        self.items = inter.items
        self.readers = set(inter.users)
        self.popularity = np.asarray(inter.matrix.sum(axis=0)).ravel()
        self._lowered = [title.lower() for title in self.items]
        self._similarity = next(scorer for name, scorer, _ in model.stage_one.parts if name == "knn").similarity
        self._lock = threading.Lock()  # one request at a time keeps the shared model objects safe

    @classmethod
    def fit(cls, interactions, meta):
        """Train on every interaction given; `meta` (author and year per title) is cut down to the titles seen."""
        catalog = sorted(interactions["item"].unique())
        meta = meta.reindex(catalog)
        meta["author"] = meta["author"].fillna("")
        return cls(Stage2(interactions, meta), meta)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump((self.model, self.meta), path, compress=3)

    @classmethod
    def load(cls, path):
        """Only load files this project built itself: joblib files are pickles and can run code."""
        return cls(*joblib.load(path))

    # ---- lookups ----

    def resolve(self, query):
        """The catalogue title a search text means: exact, then starts with, then contains; most-read wins."""
        text = query.strip().lower()
        if not text:
            return None
        for matches in (lambda t: t == text, lambda t: t.startswith(text), lambda t: text in t):
            hits = [i for i, title in enumerate(self._lowered) if matches(title)]
            if hits:
                return self.items[max(hits, key=lambda i: self.popularity[i])]
        return None

    def describe(self, titles, similarity=None):
        books = []
        for rank, title in enumerate(titles, start=1):
            row = self.meta.loc[title]
            year = row["year"]
            book = {"rank": rank, "title": title, "author": row["author"] or None, "year": None if pd.isna(year) else int(year)}
            if similarity is not None:
                book["similarity"] = float(similarity[rank - 1])
            books.append(book)
        return books

    # ---- answers ----

    def for_reader(self, reader_id, k):
        """Recommendations for a reader in the training data. Raises KeyError for anyone else."""
        if reader_id not in self.readers:
            raise KeyError(reader_id)
        with self._lock:
            return self.describe(self.model.recommend([reader_id], k)[reader_id])

    def for_history(self, titles, k):
        """Recommendations for someone who only names a few books (or none: they get popular books).

        Returns the titles that were recognised, the ones that were not, and the books.
        """
        matched, unknown = [], []
        for query in titles:
            title = self.resolve(query)
            if title is None:
                unknown.append(query)
            elif title not in matched:
                matched.append(title)
        history = pd.DataFrame({"user": GUEST, "item": matched, "rating": 0})
        with self._lock:
            recs = self.model.recommend([GUEST], k, history=history)[GUEST]
        return matched, unknown, self.describe(recs)

    def similar(self, query, k):
        """Books whose readers overlap with the readers of the best match for `query`. None if nothing matches."""
        title = self.resolve(query)
        if title is None:
            return None
        row = self._similarity.getrow(self.items.get_loc(title))
        order = np.argsort(-row.data)[:k]
        return title, self.describe([self.items[row.indices[i]] for i in order], similarity=row.data[order])

    def popular(self, k):
        return self.describe([self.items[i] for i in np.argsort(-self.popularity, kind="stable")[:k]])
