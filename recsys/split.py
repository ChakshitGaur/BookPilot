"""Per-user holdout split.

The dataset has no timestamps, so a split by time is impossible: each eligible reader
has a random share of their books hidden, and the models must find them again.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Split:
    train: pd.DataFrame
    test: pd.DataFrame
    cold_dropped: int  # held-out rows removed because no training row mentions the item
    eligible_users: int


def holdout_split(interactions, test_frac=0.2, min_interactions=10, seed=42):
    """Hide `test_frac` of each eligible user's items (at least one) as the test set.

    Users with fewer than `min_interactions` stay in training only. Held-out items that
    never appear in training are dropped, because no model could be asked to find them.
    The result depends only on the data and the seed.
    """
    df = interactions.sort_values(["user", "item"], kind="stable").reset_index(drop=True)
    rng = np.random.default_rng(seed)

    size = df.groupby("user")["item"].transform("size")
    order = pd.Series(rng.random(len(df))).groupby(df["user"]).rank(method="first")
    n_test = np.maximum(1, np.round(size * test_frac)).astype(int)
    eligible = size >= min_interactions
    is_test = eligible & (order <= n_test)

    train = df[~is_test].reset_index(drop=True)
    test = df[is_test].reset_index(drop=True)

    seen_items = set(train["item"])
    warm = test["item"].isin(seen_items)
    return Split(
        train=train,
        test=test[warm].reset_index(drop=True),
        cold_dropped=int((~warm).sum()),
        eligible_users=int(df.loc[eligible, "user"].nunique()),
    )
