"""Checks that recommendations make sense and the pages work.

Run:  python -m pytest -q
"""
import re

import pandas as pd
import pytest

import app as bookpilot
from build_model import ROOT


@pytest.fixture(scope="module")
def client():
    bookpilot.app.config["TESTING"] = True
    return bookpilot.app.test_client()


def recommend(client, query):
    page = client.post("/recommend_books", data={"user_input": query}).get_data(as_text=True)
    return page


def test_books_csv_isbns_are_padded_when_matching_ratings():
    # Books.csv lost the leading zeros; the build pads them so ratings find their books
    raw = pd.read_csv(ROOT / "Books.csv", dtype=str, nrows=5)["ISBN"]
    assert raw.str.len().min() < 10
    assert bookpilot.books["ISBN"].str.len().ge(10).all()  # a few rows are 13-digit ISBNs


@pytest.mark.parametrize("query,expected_title,expected_recommendation", [
    ("1984", "1984", "Animal Farm"),
    ("harry potter", "Harry Potter and the Chamber of Secrets", "Harry Potter and the Prisoner of Azkaban"),
    ("lord of the rings", "The Fellowship of the Ring", "The Two Towers"),
    ("jurassic park", "Jurassic Park", "The Lost World"),
])
def test_recommendations_are_related_books(client, query, expected_title, expected_recommendation):
    page = recommend(client, query)
    assert re.search(r"Because you liked:\s*" + re.escape(expected_title), page)
    assert expected_recommendation in page


def test_find_book_prefers_exact_then_most_rated():
    titles = list(bookpilot.pt.index)
    assert titles[bookpilot.find_book("1984")] == "1984"
    # several titles start with "harry potter"; the one most rated by the matrix's readers wins
    hp = [i for i, t in enumerate(titles) if t.lower().startswith("harry potter")]
    assert len(hp) > 1
    best = bookpilot.find_book("  HARRY POTTER ")
    assert best in hp and bookpilot.RATING_COUNTS[best] == max(bookpilot.RATING_COUNTS[i] for i in hp)
    assert bookpilot.find_book("zzz no such book") is None
    assert bookpilot.find_book("   ") is None


def test_unknown_and_empty_queries_show_a_message(client):
    assert "No book found" in recommend(client, "zzz no such book")
    assert "Please enter a book name." in recommend(client, "")


def test_titles_are_unescaped(client):
    assert "Angels & Demons" in list(bookpilot.pt.index)
    assert "&amp;amp;" not in recommend(client, "the da vinci code")


def test_home_page_lists_popular_books(client):
    page = client.get("/").get_data(as_text=True)
    assert len(bookpilot.popular_df) == 50
    assert bookpilot.popular_df["Book-Title"].iloc[0] in page
