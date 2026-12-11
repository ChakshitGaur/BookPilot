"""Checks for the recommender service and its HTTP API, on a small made-up catalogue."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from recsys.api import create_app
from recsys.service import Recommender


@pytest.fixture(scope="module")
def interactions():
    rng = np.random.default_rng(3)
    rows = [(u, f"book{i}", int(rng.integers(0, 11))) for u in range(40) for i in rng.choice(60, size=15, replace=False)]
    return pd.DataFrame(rows, columns=["user", "item", "rating"])


@pytest.fixture(scope="module")
def recommender(interactions):
    meta = pd.DataFrame({"author": [f"author{i % 7}" for i in range(60)], "year": [1980.0 + i for i in range(60)],
                         "isbn": [f"{i:010d}" for i in range(60)]}, index=[f"book{i}" for i in range(60)])
    return Recommender.fit(interactions, meta)


@pytest.fixture(scope="module")
def client(recommender):
    with TestClient(create_app(recommender)) as client:
        yield client


def test_health_reports_what_was_loaded(client):
    assert client.get("/health").json() == {"status": "ok", "readers": 40, "titles": 60}


def test_a_known_reader_gets_ranked_books_they_do_not_own(client, interactions):
    body = client.get("/recommend/user/3", params={"k": 5}).json()["books"]
    owned = set(interactions.loc[interactions["user"] == 3, "item"])
    assert 0 < len(body) <= 5
    assert [b["rank"] for b in body] == list(range(1, len(body) + 1))
    assert not {b["title"] for b in body} & owned
    assert all(b["author"].startswith("author") and b["year"] >= 1980 for b in body)


def test_an_unknown_reader_is_a_404_that_points_to_the_history_endpoint(client):
    response = client.get("/recommend/user/99999")
    assert response.status_code == 404 and "/recommend/history" in response.json()["detail"]


def test_k_is_limited(client):
    assert client.get("/recommend/user/3", params={"k": 0}).status_code == 422
    assert client.get("/popular", params={"k": 51}).status_code == 422


def test_a_list_of_titles_replaces_a_reader_and_reports_what_it_could_not_find(client):
    body = client.post("/recommend/history", json={"titles": ["BOOK1", "no such book", "book1"], "k": 5}).json()
    assert body["matched"] == ["book1"] and body["unrecognised"] == ["no such book"]
    assert body["books"] and "book1" not in {b["title"] for b in body["books"]}


def test_nobody_in_particular_gets_popular_books(client):
    body = client.post("/recommend/history", json={"titles": [], "k": 5}).json()
    assert body["matched"] == [] and len(body["books"]) == 5


def test_similar_books_exclude_the_book_itself_and_are_sorted_by_similarity(client):
    body = client.get("/similar", params={"title": "book12", "k": 5}).json()
    assert body["title"] == "book12"
    sims = [b["similarity"] for b in body["books"]]
    assert "book12" not in {b["title"] for b in body["books"]} and sims == sorted(sims, reverse=True) and sims[0] > 0
    assert client.get("/similar", params={"title": "zzz nothing"}).status_code == 404


def test_search_text_picks_exact_then_prefix_then_contains(recommender):
    assert recommender.resolve("BOOK7") == "book7"  # exact, not book70-style prefix matches
    assert recommender.resolve("ook12") == "book12"
    assert recommender.resolve("   ") is None


def test_top_rated_books_need_enough_scores_and_are_sorted_by_average(recommender):
    books = recommender.top_rated(5, min_scored=5)
    assert books and all(b["rated"] >= 5 for b in books)
    ratings = [b["rating"] for b in books]
    assert ratings == sorted(ratings, reverse=True)
    assert recommender.top_rated(5, min_scored=10**6) == []


def test_popular_books_are_sorted_by_how_many_readers_have_them(client, interactions):
    counts = interactions["item"].value_counts()
    titles = [b["title"] for b in client.get("/popular", params={"k": 3}).json()["books"]]
    assert [counts[t] for t in titles] == sorted((counts[t] for t in titles), reverse=True)
    assert counts[titles[0]] == counts.max()


def test_a_saved_model_answers_the_same_after_loading(recommender, tmp_path):
    path = tmp_path / "model" / "recommender.joblib"
    recommender.save(path)
    loaded = Recommender.load(path)
    assert loaded.for_reader(5, 5) == recommender.for_reader(5, 5)
    assert loaded.similar("book3", 4) == recommender.similar("book3", 4)


def test_the_root_address_leads_to_the_interactive_docs(client):
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307 and response.headers["location"] == "/docs"


def test_books_carry_a_cover_link_a_reader_count_and_a_rating(client):
    book = client.get("/popular", params={"k": 1}).json()["books"][0]
    assert book["cover"].startswith("https://covers.openlibrary.org/b/isbn/") and book["cover"].endswith("-L.jpg?default=false")
    assert isinstance(book["readers"], int) and book["readers"] > 0 and isinstance(book["rated"], int)
    assert book["rating"] is None or 1 <= book["rating"] <= 10
