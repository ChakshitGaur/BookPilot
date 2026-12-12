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


class ServingFeatures:
    """The same features as FeatureStore.add, for one new reader at a time, with numpy only.

    A request that names a few books used to spend most of its time in pandas joins. Here every
    title's statistics are plain arrays in catalogue order, so a request is array lookups. A test
    checks that the two paths give identical numbers.
    """

    def __init__(self, store, items):
        meta = store.meta.reindex(items)
        authors = meta["author"].fillna("").to_numpy(object)
        codes = pd.factorize(authors)[0]
        self.author_code = np.where(authors == "", -1, codes)
        self.n_authors = int(codes.max()) + 1 if len(codes) else 0
        self.year = meta["year"].to_numpy(float)
        stats = store.items.reindex(items)
        self.i_pop = stats["i_pop"].to_numpy(float)
        self.i_explicit = stats["i_explicit"].to_numpy(float)
        self.i_mean_rating = stats["i_mean_rating"].to_numpy(float)
        self.i_author_pop = np.nan_to_num(store.author_pop.reindex(authors).to_numpy(float))

    def matrix(self, owned, candidates, fused, raw, features):
        """Feature matrix (one row per candidate, columns in `features` order).

        `owned` are the catalogue positions of the books the reader named (rating 0 each),
        `candidates` the catalogue positions of the candidates, best first.
        """
        n = len(candidates)
        nan = np.full(n, np.nan)
        columns = {"fused": fused, "pos": np.arange(n, dtype=float)}
        for name in ("knn", "svd", "pop"):
            if name in raw:
                columns[name] = raw[name]
        if "knn" in raw:
            top = raw["knn"].max() if n else 0.0
            columns["knn_ratio"] = raw["knn"] / top if top > 0 else np.zeros(n)
        if "svd" in raw:
            columns["svd_gap"] = raw["svd"] - raw["svd"].max()

        columns.update(i_pop=self.i_pop[candidates], i_explicit=self.i_explicit[candidates],
                       i_mean_rating=self.i_mean_rating[candidates], i_author_pop=self.i_author_pop[candidates])

        if len(owned):
            columns.update(u_n=np.full(n, float(len(owned))), u_explicit=np.zeros(n), u_mean_rating=nan, u_zero_share=np.ones(n))
            years = self.year[owned]
            years = years[~np.isnan(years)]
            taste = np.median(years) if len(years) else np.nan
            counts = np.bincount(self.author_code[owned][self.author_code[owned] >= 0], minlength=self.n_authors)
            code = self.author_code[candidates]
            columns["author_affinity"] = np.where(code >= 0, counts[np.maximum(code, 0)], 0.0)
        else:  # nobody is known: reader columns stay missing, as in the pandas path
            columns.update(u_n=nan, u_explicit=nan, u_mean_rating=nan, u_zero_share=nan, author_affinity=np.zeros(n))
            taste = np.nan
        columns["i_year"] = self.year[candidates]
        columns["year_gap"] = np.abs(self.year[candidates] - taste)
        return np.column_stack([columns[name] for name in features]).astype(np.float32)
