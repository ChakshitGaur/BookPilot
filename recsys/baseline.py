"""Baselines every later phase is compared against.

* popularity: the most-interacted books the reader has not seen.
* CosineV0: today's BookPilot model (build_model.py), applied per reader. It keeps only
  readers with more than 200 books and books with at least 50 of those readers' ratings,
  mixes the 0 "no score" entries in with real scores, and compares books by cosine
  similarity. The one change is that a reader's score for a book is the sum of its
  similarity to every book the reader has, since the website only ever asked about one.
"""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

MIN_USER_RATINGS = 200  # same thresholds as build_model.py
MIN_BOOK_RATINGS = 50


def _seen(train):
    return {user: set(items) for user, items in train.groupby("user")["item"]}


def recommend_popular(train, users, k):
    ranked = train["item"].value_counts().index.tolist()
    seen = _seen(train)
    out = {}
    for user in users:
        owned = seen.get(user, ())
        out[user] = [item for item in ranked if item not in owned][:k]
    return out


class CosineV0:
    def __init__(self, train, min_user_ratings=MIN_USER_RATINGS, min_book_ratings=MIN_BOOK_RATINGS):
        per_user = train["user"].value_counts()
        heavy = train[train["user"].isin(per_user[per_user > min_user_ratings].index)]
        per_item = heavy["item"].value_counts()
        heavy = heavy[heavy["item"].isin(per_item[per_item >= min_book_ratings].index)]

        self.items = pd.Index(sorted(heavy["item"].unique()))
        readers = pd.Index(heavy["user"].unique())
        self.n_readers = len(readers)
        if len(self.items) == 0:
            self.similarity = np.zeros((0, 0))
            return
        matrix = csr_matrix(
            (heavy["rating"].to_numpy(dtype=float), (self.items.get_indexer(heavy["item"]), readers.get_indexer(heavy["user"]))),
            shape=(len(self.items), len(readers)),
        )
        self.similarity = cosine_similarity(matrix)

    def recommend(self, train, users, k):
        """Top-k books per reader. Readers with no book in the similarity matrix get none."""
        wanted = set(users)
        out = {user: [] for user in wanted}
        for user, items in _seen(train).items():
            if user not in wanted:
                continue
            idx = self.items.get_indexer(sorted(items))
            idx = idx[idx >= 0]
            if len(idx) == 0:
                continue
            scores = self.similarity[idx].sum(axis=0)
            scores[idx] = -np.inf
            top = np.argsort(-scores)[:k]
            out[user] = [self.items[i] for i in top if scores[i] > 0]
        return out
