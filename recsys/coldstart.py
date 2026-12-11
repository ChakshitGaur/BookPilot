"""Recommending books nobody has read yet.

Collaborative models (KNN, SVD, the ranker) only know titles that appear in the training
interactions. For a new release the one thing available is its author, so this rule ranks
new titles by how many books of that author the reader already has.
"""
import numpy as np


def author_counts(history, meta):
    """{reader: {author: number of that author's books the reader has}} from a (user, item) frame."""
    authors = history.join(meta["author"], on="item")
    authors = authors[authors["author"].notna() & (authors["author"] != "")]
    counts = authors.groupby(["user", "author"]).size()
    return {user: group.droplevel(0).to_dict() for user, group in counts.groupby(level=0)}


class AuthorRule:
    def __init__(self, titles, meta, seed=0):
        self.titles = list(titles)
        self.authors = meta["author"].reindex(self.titles).fillna("").to_numpy()
        self.rng = np.random.default_rng(seed)

    def recommend(self, counts, owned, k):
        """Top-k new titles for a reader with `counts` (author -> books) who already `owned` some titles.

        Titles by authors the reader has not read all tie at 0 and are ordered at random.
        """
        affinity = np.array([counts.get(a, 0) if a else 0 for a in self.authors], dtype=float)
        eligible = np.array([t not in owned for t in self.titles])
        score = affinity + self.rng.random(len(self.titles)) * 1e-3 - np.where(eligible, 0, 1e9)
        return [self.titles[i] for i in np.argsort(-score)[:k] if eligible[i]]
