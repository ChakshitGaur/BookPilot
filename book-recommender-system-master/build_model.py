"""Rebuild the four data files the app loads from Books.csv, Ratings.csv.

Run:  python build_model.py

Writes popular.pkl, pt.pkl, books.pkl and similarity_scores.pkl next to this file.

Why the ISBN fix matters: Books.csv stores ISBNs without their leading zeros
(195153448 instead of 0195153448), while Ratings.csv keeps them. Merged as-is,
only about 17% of ratings found their book, so the similarity matrix was built
from a small, skewed sample and recommendations made little sense. Padding the
ISBN back to 10 characters matches about 90% of ratings, the normal rate for
this dataset.
"""
import html
import pickle
from pathlib import Path

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent

MIN_RATINGS_FOR_POPULAR = 250  # popular list: books with at least this many ratings
MIN_USER_RATINGS = 200  # similarity: only readers who rated more than this many books
MIN_BOOK_RATINGS = 50  # similarity: only books those readers rated at least this often


def load():
    books = pd.read_csv(ROOT / "Books.csv", dtype=str, low_memory=False)
    books["ISBN"] = books["ISBN"].str.strip().str.zfill(10)
    for col in ("Book-Title", "Book-Author"):
        books[col] = books[col].fillna("").map(html.unescape)  # "Angels &amp; Demons" -> "Angels & Demons"

    ratings = pd.read_csv(ROOT / "Ratings.csv", dtype={"ISBN": str}, low_memory=False)
    ratings["Book-Rating"] = pd.to_numeric(ratings["Book-Rating"], errors="coerce")
    return books, ratings


def build_popular(ratings_with_name, books):
    stats = ratings_with_name.groupby("Book-Title")["Book-Rating"].agg(num_ratings="count", avg_rating="mean").reset_index()
    top = stats[stats["num_ratings"] >= MIN_RATINGS_FOR_POPULAR].sort_values("avg_rating", ascending=False).head(50)
    top = top.merge(books, on="Book-Title").drop_duplicates("Book-Title")
    return top[["Book-Title", "Book-Author", "Image-URL-M", "num_ratings", "avg_rating"]].reset_index(drop=True)


def build_similarity(ratings_with_name):
    per_user = ratings_with_name["User-ID"].value_counts()
    rated = ratings_with_name[ratings_with_name["User-ID"].isin(per_user[per_user > MIN_USER_RATINGS].index)]

    per_book = rated["Book-Title"].value_counts()
    rated = rated[rated["Book-Title"].isin(per_book[per_book >= MIN_BOOK_RATINGS].index)]

    pt = rated.pivot_table(index="Book-Title", columns="User-ID", values="Book-Rating", aggfunc="mean", fill_value=0)
    return pt, cosine_similarity(pt)


def main():
    books, ratings = load()
    ratings_with_name = ratings.merge(books, on="ISBN")
    print(f"ratings matched to a book: {len(ratings_with_name) / len(ratings):.1%}")

    popular_df = build_popular(ratings_with_name, books)
    pt, similarity_scores = build_similarity(ratings_with_name)
    print(f"popular books: {len(popular_df)}; books in the similarity matrix: {pt.shape[0]}")

    for name, obj in [("popular", popular_df), ("pt", pt), ("books", books), ("similarity_scores", similarity_scores)]:
        with open(ROOT / f"{name}.pkl", "wb") as f:
            pickle.dump(obj, f)
    print("saved popular.pkl, pt.pkl, books.pkl, similarity_scores.pkl")


if __name__ == "__main__":
    main()
