"""Genres, descriptions and the Open Library enrichment, on a small made-up catalogue (no internet needed)."""
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import create_app
from recsys import openlibrary
from recsys.api import create_app as create_api
from recsys.genres import clean_description, genres_for, tidy_subjects
from recsys.service import Recommender
from test_api import made_up_extra


# ---------- subject tags to genres ----------

def test_subject_tags_become_a_few_everyday_genres():
    assert genres_for(["Horror fiction", "Vampires", "Fiction"]) == ["Horror"]
    assert genres_for(["Science fiction", "Space opera", "Time travel"]) == ["Science fiction"]  # not Science, not Travel
    assert genres_for(["Guidebooks", "Travel"]) == ["Travel"]
    assert genres_for(["World War, 1939-1945", "History"])[0] == "History"
    assert genres_for(["Fiction", "Computer viruses"]) == ["Fiction"]
    assert genres_for(["Cuentos"]) == [] and genres_for([]) == []
    assert len(genres_for(["Fantasy", "Mystery", "Romance", "Horror", "Thriller"])) == 3


def test_subjects_are_tidied_and_descriptions_are_plain_short_text():
    assert tidy_subjects(["nyt:paperback_advice=2010", "award:nebula_award=novel", "Horror fiction", "New York Times bestseller", "Vampires", "vampires", "x" * 80]) == ["Horror fiction", "Vampires"]
    raw = "Ben Mears returns to Salem's Lot to write about a house. [A link](http://example.com) and **more** words follow here.\r\n\r\n----------\r\nSource: somewhere"
    text = clean_description(raw)
    assert text == "Ben Mears returns to Salem's Lot to write about a house. A link and more words follow here."
    assert clean_description("short") is None and clean_description(None) is None
    long = clean_description("A sentence that goes on. " * 100)
    assert len(long) <= 701 and long.endswith(".")


# ---------- the fetched files become one small table ----------

def test_the_build_step_turns_the_saved_downloads_into_the_committed_table(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    doc = {"key": "/works/OL1W", "isbn": ["0000000001"], "subject": ["Horror fiction", "Vampires"], "pages": 300}
    (cache / "search.jsonl").write_text(json.dumps({"asked": ["0000000001", "0000000002"], "docs": [doc]}) + "\n", encoding="utf-8")
    (cache / "works.jsonl").write_text(json.dumps({"key": "/works/OL1W", "description": "A long enough description of a vampire book, for the test."}) + "\n", encoding="utf-8")
    meta = pd.DataFrame({"isbn": ["0000000001", "0000000002"]}, index=["Vampire Book", "Unknown Book"])
    out = tmp_path / "enrichment.csv.gz"
    table = openlibrary.build(meta, cache, out)
    assert list(table["title"]) == ["Vampire Book"]  # the title Open Library did not know is left out
    loaded = openlibrary.load(out)
    row = loaded.loc["Vampire Book"]
    assert row["genres"] == "Horror" and row["pages"] == 300 and row["description"].startswith("A long enough")
    assert openlibrary.load(tmp_path / "missing.csv.gz") is None


# ---------- serving ----------

@pytest.fixture(scope="module")
def recommender():
    rng = np.random.default_rng(3)
    rows = [(u, f"book{i}", int(rng.integers(0, 11))) for u in range(40) for i in rng.choice(60, size=15, replace=False)]
    meta = pd.DataFrame({
        "author": [f"author{i % 7}" for i in range(60)], "year": [1980.0 + i for i in range(60)],
        "isbn": [f"{i:010d}" if i % 2 == 0 else "" for i in range(60)],
    }, index=[f"book{i}" for i in range(60)])
    enrich = pd.DataFrame({
        "genres": ["Fantasy" if i % 2 == 0 else "Mystery|Thriller" for i in range(60)],
        "subjects": ["Dragons|Magic" if i % 2 == 0 else "Detectives" for i in range(60)],
        "pages": [100.0 + i for i in range(60)],
        "description": [f"The story of book {i}, told at a good length for a description." for i in range(60)],
    }, index=[f"book{i}" for i in range(60)])
    return Recommender.fit(pd.DataFrame(rows, columns=["user", "item", "rating"]), meta, made_up_extra(), enrich)


@pytest.fixture(scope="module")
def client(recommender):
    app = create_app(recommender, home_min_ratings=3)
    app.config["TESTING"] = True
    return app.test_client()


def test_genres_come_with_the_books_and_the_biggest_come_first(recommender):
    assert recommender.genre_list[0] in ("Fantasy", "Mystery")
    assert set(recommender.genre_list) == {"Fantasy", "Mystery", "Thriller"}
    book = recommender.describe(["book0", "book1"])
    assert book[0]["genres"] == ["Fantasy"] and book[1]["genres"] == ["Mystery", "Thriller"]


def test_a_genre_limits_every_kind_of_answer(recommender):
    _, _, books = recommender.for_history(["book1", "book2"], 8, genre="Fantasy")
    assert books and all("Fantasy" in b["genres"] for b in books)
    found = recommender.similar("book1", 8, genre="Mystery")[1]
    assert found and all("Mystery" in b["genres"] for b in found)
    assert all("Fantasy" in b["genres"] for b in recommender.for_reader(1, 8, genre="Fantasy"))
    best = recommender.top_in_genre("Thriller", 5)
    assert best and all("Thriller" in b["genres"] for b in best)
    assert recommender.top_in_genre("No such genre") == []


def test_a_book_page_has_its_description_pages_and_subjects(recommender):
    book = recommender.book_detail("book4")["book"]
    assert book["description"].startswith("The story of book 4") and book["pages"] == 104 and book["subjects"] == ["Dragons", "Magic"]


def test_the_book_page_and_genre_page_show_them(client):
    page = client.get("/book", query_string={"title": "book4"}).get_data(as_text=True)
    assert "The story of book 4" in page and "104 pages" in page and "/genre?name=Fantasy" in page and "Open Library" in page
    genre = client.get("/genre", query_string={"name": "Fantasy"}).get_data(as_text=True)
    assert 'class="book-title"' in genre and "Other genres" in genre
    assert client.get("/genre", query_string={"name": "Nope"}).status_code == 404
    assert "/genre?name=" in client.get("/").get_data(as_text=True)  # browse links on the home page


def test_the_search_form_has_a_genre_menu_and_keeps_the_choice(client):
    page = client.post("/recommend_books", data={"user_input": "book1; book2", "genre": "Fantasy"}).get_data(as_text=True)
    assert '<option value="Fantasy" selected>' in page and "Because you read" in page
    assert 'data-title="book' in page
    ignored = client.post("/recommend_books", data={"user_input": "book1; book2", "genre": "not a genre"})
    assert ignored.status_code == 200 and "Because you read" in ignored.get_data(as_text=True)


def test_the_api_lists_genres_and_filters_by_them(recommender):
    with TestClient(create_api(recommender)) as api:
        assert set(api.get("/genres").json()) == {"Fantasy", "Mystery", "Thriller"}
        body = api.post("/recommend/history", json={"titles": ["book1", "book2"], "k": 8, "genre": "Fantasy"}).json()
        assert body["books"] and all("Fantasy" in b["genres"] for b in body["books"]) and body["more_by_authors"] == []
        assert api.get("/book", params={"title": "book4"}).json()["book"]["description"].startswith("The story")


def test_descriptions_are_fetched_in_batches_and_a_stopped_run_can_be_resumed(tmp_path, monkeypatch):
    docs = [{"key": f"/works/OL{i}W", "isbn": [], "subject": [], "pages": None} for i in range(120)]
    (tmp_path / "search.jsonl").write_text(json.dumps({"asked": [], "docs": docs}) + "\n", encoding="utf-8")
    (tmp_path / "works.jsonl").write_text(json.dumps({"key": "/works/OL0W", "description": "saved"}) + '\n{"key": "/works/OL1W", "descr', encoding="utf-8")  # cut off
    calls = []

    def answer(url):
        calls.append(url)
        return {"docs": [{"key": "/works/OL1W", "description": "found"}]}

    monkeypatch.setattr(openlibrary, "get_json", answer)
    openlibrary.fetch_descriptions(tmp_path)
    saved = {line["key"]: line["description"] for line in openlibrary._lines(tmp_path / "works.jsonl")}
    assert len(calls) == 3 and len(saved) == 120  # 119 still to fetch, 50 at a time
    assert saved["/works/OL0W"] == "saved" and saved["/works/OL1W"] == "found" and saved["/works/OL2W"] is None
    openlibrary.fetch_descriptions(tmp_path)
    assert len(calls) == 3  # nothing left to ask for


def test_one_stray_tag_among_many_is_not_a_genre():
    tags = ["Fantasy", "Dragons", "Wizards", "Magic", "Elves", "Fantasy fiction", "Quests", "Maps", "Mystery", "Rings", "Kings"]
    assert genres_for(tags) == ["Fantasy"]
