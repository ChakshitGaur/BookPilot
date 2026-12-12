"""Books published since the reader data ends: fetching, building, and how they are found and matched (no internet needed)."""
import json

import numpy as np
import pandas as pd
import pytest

from app import create_app
from recsys import newbooks, openlibrary
from recsys.service import Recommender
from test_api import made_up_extra


def test_the_build_step_keeps_one_clean_row_per_recent_book(tmp_path):
    def doc(key, title, author="A. Writer", year=2012, shelved=100, **more):
        return {"key": key, "title": title, "author_name": [author], "first_publish_year": year, "readinglog_count": shelved, **more}

    docs = [doc("/works/OL1W", "Quiet One", shelved=50), doc("/works/OL2W", "Loud One", shelved=900, ratings_average=4.2, ratings_count=7,
                                                            cover_i=55, subject=["Fantasy", "Dragons"]),
            doc("/works/OL3W", "Loud  One", shelved=20), doc("/works/OL4W", "Old One", year=1999), doc("/works/OL5W", "The Series Box Set")]
    (tmp_path / "search.jsonl").write_text(json.dumps({"query": "q", "asked": [], "docs": docs}) + "\n", encoding="utf-8")
    table = newbooks.build(tmp_path, tmp_path / "new.csv.gz")
    assert list(table["title"]) == ["Loud One", "Quiet One"]  # most shelved first; repeats, old books and box sets are out
    loaded = newbooks.load(tmp_path / "new.csv.gz")
    assert loaded.loc[0, "genres"] == "Fantasy" and loaded.loc[0, "cover_id"] == 55 and loaded.loc[0, "rating"] == 4.2
    assert newbooks.load(tmp_path / "missing.csv.gz") is None


def test_fetching_skips_lists_already_saved(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(openlibrary, "get_json", lambda url: calls.append(url) or {"docs": []})
    newbooks.fetch(["author1"], tmp_path)
    first = len(calls)
    newbooks.fetch(["author1"], tmp_path)
    assert first == len(newbooks.queries(["author1"])) and len(calls) == first


@pytest.fixture(scope="module")
def recommender():
    rng = np.random.default_rng(3)
    rows = [(u, f"book{i}", int(rng.integers(0, 11))) for u in range(40) for i in rng.choice(60, size=15, replace=False)]
    meta = pd.DataFrame({"author": [f"author{i % 7}" for i in range(60)], "year": [1980.0 + i for i in range(60)], "isbn": [""] * 60},
                        index=[f"book{i}" for i in range(60)])
    enrich = pd.DataFrame({"genres": ["Fantasy" if i % 2 == 0 else "Mystery" for i in range(60)], "subjects": [""] * 60,
                           "pages": [None] * 60, "description": [None] * 60}, index=[f"book{i}" for i in range(60)])
    new = pd.DataFrame([
        {"title": title, "author": author, "year": year, "pages": 300, "cover_id": 7, "rating": 4.0, "ratings": 9, "shelved": shelved,
         "genres": genres, "subjects": "Things", "description": "A newer book described at a reasonable length."}
        for title, author, year, shelved, genres in [
            ("Fresh Fantasy", "Somebody New", 2015, 900, "Fantasy"), ("Fresh Mystery", "Somebody Else", 2016, 800, "Mystery"),
            ("Later Work", "Author1", 2010, 100, "Mystery"), ("Second Later Work", "author1", 2011, 90, "Mystery"),
            ("Third Later Work", "author1", 2012, 80, "Mystery"), ("book3", "author3", 2009, 70, "Mystery"),
            ("book5", "A Different Person", 2009, 60, "Romance")]])
    return Recommender.fit(pd.DataFrame(rows, columns=["user", "item", "rating"]), meta, made_up_extra(), enrich, new)


@pytest.fixture(scope="module")
def client(recommender):
    app = create_app(recommender, home_min_ratings=3)
    app.config["TESTING"] = True
    return app.test_client()


def test_newer_books_join_without_replacing_older_ones(recommender):
    assert "book3" in recommender.items and not recommender.is_new("book3")  # an edition of an old book is not new
    assert recommender.is_new("book5 (A Different Person)")  # another author's book may share a title
    assert recommender.describe(["Later Work"])[0]["author"] == "author1"  # the spelling the data uses
    book = recommender.describe(["Fresh Fantasy"])[0]
    assert book["new"] and book["rating"] == 8.0 and book["cover"].endswith("/id/7-L.jpg?default=false")


def test_newer_books_can_be_found_while_typing_and_by_search(recommender):
    found = recommender.suggest("fresh")
    assert [s["title"] for s in found] == ["Fresh Fantasy", "Fresh Mystery"] and found[0]["year"] == 2015
    assert recommender.resolve_seed("fresh fant") == "Fresh Fantasy"
    assert recommender.resolve_seed("book3") == "book3"
    assert len(recommender.suggest("book")) == 8


def test_newer_picks_put_the_same_author_first_then_shared_genres(recommender):
    picks = recommender.newer_picks(["book1"], 8)  # book1: author1, Mystery
    titles = [b["title"] for b in picks]
    assert titles[:2] == ["Later Work", "Second Later Work"] and "Third Later Work" not in titles  # two per author
    assert "Fresh Mystery" in titles and "Fresh Fantasy" not in titles
    assert picks[0]["because"] == "New from author1, 2010"
    assert "Fresh Mystery" not in [b["title"] for b in recommender.newer_picks(["book1"], 8, hide=["Fresh Mystery"])]
    assert recommender.newer_picks(["book1"], 8, genre="Fantasy") == []


def test_a_newer_book_works_as_a_starting_point_without_inventing_what_was_read(recommender):
    matched, unknown, books = recommender.for_history(["Later Work"], 8)
    assert matched == ["Later Work"] and not unknown and books
    assert all(not (b["because"] or "").startswith("Because you read book") for b in books)
    matched, _, books = recommender.for_history(["Fresh Fantasy"], 8)  # an author the data does not know
    assert books and all("Fantasy" in b["genres"] and b["because"] == "Well-liked Fantasy" for b in books)


def test_the_pages_show_newer_books(client):
    assert "Fresh Fantasy" in client.get("/").get_data(as_text=True)  # mixed into the one home list
    result = client.get("/recommend_books", query_string={"user_input": "book1; book2"}).get_data(as_text=True)
    assert "Later Work" in result and result.count('class="book-grid"') == 1  # one list, not a section per kind
    single = client.get("/recommend_books", query_string={"user_input": "Fresh Fantasy"}).get_data(as_text=True)
    assert "Because you read: Fresh Fantasy" in single
    page = client.get("/book", query_string={"title": "Later Work"}).get_data(as_text=True)
    assert "Published after the reader data ends" in page and "You might also like" in page and "readers in the data" not in page
    assert page.count('class="book-grid"') == 1
    genre = client.get("/genre", query_string={"name": "Mystery"}).get_data(as_text=True)
    assert "Later Work" in genre and genre.count('class="book-grid"') == 1


def test_the_one_list_mixes_kinds_without_repeating_a_book(recommender):
    main = recommender.describe(["book1", "book2", "book3", "book4"])
    newer = recommender.describe(["Fresh Fantasy", "Fresh Mystery"])
    same = recommender.describe(["Later Work", "book1"])
    titles = [b["title"] for b in recommender.blend(main, [newer, same], 8)]
    assert titles == ["book1", "book2", "Fresh Fantasy", "book3", "book4", "Later Work", "Fresh Mystery"]
    assert [b["rank"] for b in recommender.blend(main, [newer], 3)] == [1, 2, 3]


def test_year_limits_apply_to_the_newer_books_too(client, recommender):
    assert all(b["year"] >= 2012 for b in recommender.newer_picks(["book1"], 8, year_from=2012))
    page = client.get("/recommend_books", query_string={"user_input": "book1", "year_to": "1999"}).get_data(as_text=True)
    assert "Later Work" not in page


def test_a_saved_model_keeps_the_newer_books(recommender, tmp_path):
    recommender.save(tmp_path / "model.joblib")
    again = Recommender.load(tmp_path / "model.joblib")
    assert again.is_new("Fresh Fantasy") and again._new_titles == recommender._new_titles
    assert len(again.enrich) == len(recommender.enrich)


def test_translated_editions_are_not_offered_as_more_by_the_author():
    rec = Recommender.__new__(Recommender)
    rec._info = {"a": {"isbn": "0618002219"}, "b": {"isbn": "8445071408"}, "c": {"isbn": ""}, "d": {"isbn": "1234567890"}}
    assert [t for t in rec._info if rec._english(t)] == ["a", "c", "d"]
