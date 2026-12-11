"""Load the Book-Crossing files and turn them into (user, item, rating) interactions.

An item is a book *title*, so different editions of one book count as the same item.
A rating of 0 means the reader interacted with the book but gave no score (the
dataset's own convention); it is kept as an interaction, with rating 0.
"""
import html
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def _isbn(series):
    # Books.csv lost its leading zeros; padding to 10 characters lets ratings find their book.
    return series.astype(str).str.strip().str.upper().str.zfill(10)


def load_books(root=ROOT):
    books = pd.read_csv(Path(root) / "Books.csv", dtype=str, low_memory=False)
    books["ISBN"] = _isbn(books["ISBN"])
    for col in ("Book-Title", "Book-Author"):
        books[col] = books[col].fillna("").map(html.unescape).str.strip()
    return books.drop_duplicates("ISBN")


def load_ratings(root=ROOT):
    ratings = pd.read_csv(Path(root) / "Ratings.csv", dtype={"ISBN": str})
    ratings["ISBN"] = _isbn(ratings["ISBN"])
    ratings["Book-Rating"] = pd.to_numeric(ratings["Book-Rating"], errors="coerce")
    return ratings.dropna(subset=["Book-Rating"])


def build_interactions(books, ratings):
    """One row per (user, item): the highest rating the user gave any edition of the title.

    Ratings whose ISBN is not in Books.csv, and books without a title, are dropped.
    """
    matched = ratings.merge(books[["ISBN", "Book-Title"]], on="ISBN", how="inner")
    matched = matched[matched["Book-Title"] != ""]
    out = matched.rename(columns={"User-ID": "user", "Book-Title": "item", "Book-Rating": "rating"})
    out = out.groupby(["user", "item"], as_index=False)["rating"].max()
    out["rating"] = out["rating"].astype(int)
    return out


def k_core(interactions, min_user, min_item):
    """Keep users with >= min_user interactions and items with >= min_item, until stable."""
    df = interactions
    while True:
        users = df["user"].value_counts()
        df = df[df["user"].isin(users[users >= min_user].index)]
        items = df["item"].value_counts()
        keep = df["item"].isin(items[items >= min_item].index)
        if keep.all():
            return df.reset_index(drop=True)
        df = df[keep]


def item_metadata(books):
    """One row per title: the first author listed, the median publication year across editions and the first ISBN.

    Years outside 1500 to 2026 (the file has 0 and typos) count as missing. The ISBN is only used to find a cover.
    """
    year = pd.to_numeric(books["Year-Of-Publication"], errors="coerce")
    isbn = books["ISBN"] if "ISBN" in books else ""
    meta = pd.DataFrame({"item": books["Book-Title"], "author": books["Book-Author"], "year": year.where((year >= 1500) & (year <= 2026)), "isbn": isbn})
    meta = meta[meta["item"] != ""]
    authors = meta[meta["author"] != ""].drop_duplicates("item").set_index("item")["author"]
    isbns = meta[meta["isbn"] != ""].drop_duplicates("item").set_index("item")["isbn"]
    years = meta.groupby("item")["year"].median()
    out = pd.DataFrame({"year": years}).join(authors, how="left").join(isbns, how="left")
    out["author"] = out["author"].fillna("")
    out["isbn"] = out["isbn"].fillna("")
    return out[["author", "year", "isbn"]]


def extra_titles(interactions, meta, catalog, min_readers=3):
    """Titles readers have that the model does not rank (too few readers), with their statistics.

    They cannot be recommended by the learned models, but they can be shown on a book's page and
    offered as "more by this author". Titles with fewer than `min_readers` readers are left out.
    """
    explicit = interactions["rating"] > 0
    stats = interactions.assign(score=interactions["rating"].where(explicit)).groupby("item").agg(
        readers=("user", "size"), rated=("score", "count"), rating=("score", "mean"))
    stats = stats[~stats.index.isin(set(catalog)) & (stats["readers"] >= min_readers)]
    out = stats.join(meta)
    out["author"] = out["author"].fillna("")
    out["isbn"] = out["isbn"].fillna("")
    return out[["author", "year", "isbn", "readers", "rated", "rating"]]
