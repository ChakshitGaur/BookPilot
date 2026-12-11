"""Baselines every later phase is compared against.

* random: books drawn at random; the floor any model must clear.
* popularity: the most-interacted books the reader has not seen.
* ItemKNN: item-item cosine over every interaction (all readers, all titles), keeping each
  title's closest neighbours. A reader's score for a book is its summed similarity to the
  reader's books.
* CosineV0: today's BookPilot model (build_model.py), applied per reader. It keeps only
  readers with more than 200 books and books with at least 50 of those readers' ratings,
  mixes the 0 "no score" entries in with real scores, and compares books by cosine
  similarity. The one change is that a reader's score for a book is the sum of its
  similarity to every book the reader has, since the website only ever asked about one.
"""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags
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


def recommend_random(train, users, k, seed=0):
    rng = np.random.default_rng(seed)
    items = np.array(sorted(train["item"].unique()), dtype=object)
    seen = _seen(train)
    out = {}
    for user in users:
        owned = seen.get(user, ())
        # k + len(owned) draws always leave at least k books the reader does not have
        picks = items[rng.choice(len(items), size=min(len(items), k + len(owned)), replace=False)]
        out[user] = [item for item in picks if item not in owned][:k]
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


class ItemKNN:
    """Item-item cosine on "has this reader touched this title" (rating 0 counts)."""

    def __init__(self, train, neighbours=100, chunk=1000):
        self.users = pd.Index(train["user"].unique())
        self.items = pd.Index(sorted(train["item"].unique()))
        n_items = len(self.items)
        history = csr_matrix(
            (np.ones(len(train), dtype=np.float32), (self.users.get_indexer(train["user"]), self.items.get_indexer(train["item"]))),
            shape=(len(self.users), n_items),
        )
        self.history = history
        counts = np.asarray(history.sum(axis=0)).ravel()
        unit = history @ diags(1 / np.sqrt(counts))  # every title as a unit vector over readers
        unit_t = unit.T.tocsr()

        rows, cols, vals = [], [], []
        width = min(neighbours, n_items - 1)
        for start in range(0, n_items, chunk):
            block = (unit_t[start:start + chunk] @ unit).toarray()
            block[np.arange(block.shape[0]), np.arange(start, start + block.shape[0])] = 0  # not its own neighbour
            if width < 1:
                continue
            best = np.argpartition(-block, width - 1, axis=1)[:, :width]
            score = np.take_along_axis(block, best, axis=1)
            keep = score > 0
            rows.append((np.arange(block.shape[0])[:, None] + start + np.zeros_like(best))[keep])
            cols.append(best[keep])
            vals.append(score[keep])
        if rows:
            self.similarity = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_items, n_items))
        else:
            self.similarity = csr_matrix((n_items, n_items), dtype=np.float32)

    def recommend(self, users, k, chunk=500):
        """Top-k titles per reader. A reader the model never saw gets none."""
        users = list(users)
        rows = self.users.get_indexer(users)
        out = {user: [] for user in users}
        for start in range(0, len(users), chunk):
            sel = rows[start:start + chunk]
            known = np.flatnonzero(sel >= 0)
            if len(known) == 0:
                continue
            owned = self.history[sel[known]]
            scores = (owned @ self.similarity).toarray()
            scores[owned.toarray() > 0] = -np.inf
            top = np.argsort(-scores, axis=1)[:, :k]
            for j, (pos, row) in enumerate(zip(known, top)):
                out[users[start + pos]] = [self.items[i] for i in row if scores[j, i] > 0]
        return out
