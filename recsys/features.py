"""Features for the ranking model: what it knows about a reader, a title, and the pair.

Everything is computed from the training interactions and the stage 1 scores only.
The hidden test books enter `label_candidates` and nowhere else.
"""
import numpy as np
import pandas as pd

GROUPS = {
    "stage1": ["fused", "pos", "knn", "svd", "pop", "knn_ratio", "svd_gap"],
    "item": ["i_pop", "i_explicit", "i_mean_rating", "i_author_pop"],
    "user": ["u_n", "u_explicit", "u_mean_rating", "u_zero_share"],
    "author_year": ["i_year", "author_affinity", "year_gap"],
}


def feature_names(groups):
    return [name for group in groups for name in GROUPS[group]]


def label_candidates(candidates, test):
    """1 where the reader's hidden books include the candidate, else 0."""
    hidden = pd.MultiIndex.from_frame(test[["user", "item"]])
    return pd.MultiIndex.from_frame(candidates[["user", "item"]]).isin(hidden).astype(np.int8)


def _reader_tables(frame, meta):
    """Per-reader statistics from a (user, item, rating) frame: activity, taste in years, author counts."""
    explicit = frame["rating"] > 0
    rated = frame.assign(explicit=explicit, score=frame["rating"].where(explicit))
    users = rated.groupby("user").agg(u_n=("item", "size"), u_explicit=("explicit", "sum"), u_mean_rating=("score", "mean"))
    users["u_zero_share"] = 1 - users["u_explicit"] / users["u_n"]
    with_meta = rated.join(meta, on="item")
    taste = with_meta.groupby("user")["year"].median().rename("user_median_year")
    affinity = with_meta[with_meta["author"] != ""].groupby(["user", "author"]).size().rename("author_affinity")
    return users, taste, affinity


class FeatureStore:
    """Statistics from the training books, computed once so a request only has to look them up."""

    def __init__(self, train, meta):
        self.meta = meta[["author", "year"]]  # other columns (the ISBN) are not features
        meta = self.meta
        total = len(train)
        explicit = train["rating"] > 0
        rated = train.assign(explicit=explicit, score=train["rating"].where(explicit))
        self.users, self.taste, self.affinity = _reader_tables(train, meta)
        self.items = rated.groupby("item").agg(i_pop=("user", "size"), i_explicit=("explicit", "sum"), i_mean_rating=("score", "mean"))
        self.items["i_pop"] = self.items["i_pop"] / total * 1e4  # share of all interactions, so it does not depend on how much history there is
        with_meta = rated.join(meta, on="item")
        self.author_pop = with_meta[with_meta["author"] != ""].groupby("author").size().rename("i_author_pop") / total * 1e4

    def add(self, candidates, history=None):
        """Add every feature column to a candidate frame (user, item and the stage 1 scores).

        `history` is a (user, item, rating) frame for readers the store has never seen; their
        reader statistics come from it, the title statistics still come from the training books.
        """
        users, taste, affinity = self.users, self.taste, self.affinity
        if history is not None and len(history):
            extra_users, extra_taste, extra_affinity = _reader_tables(history, self.meta)
            users, taste, affinity = pd.concat([users, extra_users]), pd.concat([taste, extra_taste]), pd.concat([affinity, extra_affinity])

        out = candidates.join(users, on="user").join(self.items, on="item").join(self.meta, on="item")
        out["author"] = out["author"].fillna("")
        out = out.join(self.author_pop, on="author").join(affinity, on=["user", "author"]).join(taste, on="user")
        out["i_author_pop"] = out["i_author_pop"].fillna(0)
        out["author_affinity"] = out["author_affinity"].fillna(0)
        out["i_year"] = out["year"]
        out["year_gap"] = (out["year"] - out["user_median_year"]).abs()

        by_user = out.groupby("user")
        if "knn" in out:
            top = by_user["knn"].transform("max")
            out["knn_ratio"] = np.where(top > 0, out["knn"] / top.where(top > 0, 1), 0.0)
        if "svd" in out:
            out["svd_gap"] = out["svd"] - by_user["svd"].transform("max")
        return out.drop(columns=["year", "user_median_year", "author"])


def build_features(candidates, train, meta, history=None):
    return FeatureStore(train, meta).add(candidates, history)
