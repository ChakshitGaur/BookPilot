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


def build_features(candidates, train, meta):
    """Add every feature column to a candidate frame (user, item and the stage 1 scores)."""
    total = len(train)
    explicit = train["rating"] > 0
    rated = train.assign(explicit=explicit, score=train["rating"].where(explicit))

    users = rated.groupby("user").agg(u_n=("item", "size"), u_explicit=("explicit", "sum"), u_mean_rating=("score", "mean"))
    users["u_zero_share"] = 1 - users["u_explicit"] / users["u_n"]
    items = rated.groupby("item").agg(i_pop=("user", "size"), i_explicit=("explicit", "sum"), i_mean_rating=("score", "mean"))
    items["i_pop"] = items["i_pop"] / total * 1e4  # share of all interactions, so it does not depend on how much history there is

    with_meta = rated.join(meta, on="item")
    taste = with_meta.groupby("user")["year"].median().rename("user_median_year")
    author_pop = with_meta[with_meta["author"] != ""].groupby("author").size().rename("i_author_pop") / total * 1e4
    affinity = with_meta[with_meta["author"] != ""].groupby(["user", "author"]).size().rename("author_affinity")

    out = candidates.join(users, on="user").join(items, on="item").join(meta, on="item")
    out["author"] = out["author"].fillna("")
    out = out.join(author_pop, on="author").join(affinity, on=["user", "author"]).join(taste, on="user")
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
