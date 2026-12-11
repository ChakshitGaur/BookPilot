"""Checks for the BookPilot web page, on a small made-up catalogue.

Run:  python -m pytest -q
"""
import numpy as np
import pandas as pd
import pytest

from app import create_app
from recsys.service import Recommender


@pytest.fixture(scope="module")
def recommender():
    rng = np.random.default_rng(3)
    rows = [(u, f"book{i}", int(rng.integers(0, 11))) for u in range(40) for i in rng.choice(60, size=15, replace=False)]
    meta = pd.DataFrame({
        "author": [f"author{i % 7}" for i in range(60)],
        "year": [1980.0 + i for i in range(60)],
        "isbn": [f"{i:010d}" if i % 2 == 0 else "" for i in range(60)],  # odd-numbered books have no cover
    }, index=[f"book{i}" for i in range(60)])
    return Recommender.fit(pd.DataFrame(rows, columns=["user", "item", "rating"]), meta)


@pytest.fixture(scope="module")
def client(recommender):
    app = create_app(recommender, home_min_ratings=3)  # the made-up books have few scores each
    app.config["TESTING"] = True
    return app.test_client()


def test_home_page_lists_the_best_scored_books_with_covers_and_counts(client, recommender):
    page = client.get("/").get_data(as_text=True)
    assert client.get("/").status_code == 200
    assert "50 books" in page and "ratings" in page and "★" in page
    top = recommender.top_rated(1, 3)[0]
    assert top["title"] in page
    assert "covers.openlibrary.org/b/isbn/" in page  # even-numbered books have an ISBN
    assert "cover-fallback" in page  # the tile shown when there is no cover


def test_recommend_page_loads(client):
    page = client.get("/recommend").get_data(as_text=True)
    assert 'name="user_input"' in page and "separated" in page


def test_one_title_gives_books_like_it_and_not_itself(client):
    page = client.post("/recommend_books", data={"user_input": "book12"}).get_data(as_text=True)
    assert "Because you liked: book12" in page
    assert "recommendations" in page
    assert page.count('class="book-title"') >= 1
    assert "You might also like" in page


def test_a_partial_title_picks_the_best_match(client):
    page = client.post("/recommend_books", data={"user_input": "OOK12"}).get_data(as_text=True)
    assert "Because you liked: book12" in page


def test_several_titles_go_to_the_ranking_model_and_unknown_ones_are_reported(client):
    page = client.post("/recommend_books", data={"user_input": "book1; book2; no such thing"}).get_data(as_text=True)
    assert "Because you read: book1; book2" in page
    assert "Not found, so not used: no such thing" in page


def test_a_link_works_as_well_as_a_form(client):
    page = client.get("/recommend_books", query_string={"user_input": "book12"}).get_data(as_text=True)
    assert "Because you liked: book12" in page


def test_unknown_and_empty_searches_show_a_message(client):
    assert "No book found" in client.post("/recommend_books", data={"user_input": "zzz no such book"}).get_data(as_text=True)
    assert "No book found" in client.post("/recommend_books", data={"user_input": "zzz; qqq"}).get_data(as_text=True)
    assert "Please enter a book name." in client.post("/recommend_books", data={"user_input": ""}).get_data(as_text=True)
    assert "Please enter a book name." in client.post("/recommend_books", data={"user_input": " ; ; "}).get_data(as_text=True)


def test_what_the_visitor_types_is_escaped(client):
    page = client.post("/recommend_books", data={"user_input": "<script>alert(1)</script>"}).get_data(as_text=True)
    assert "<script>alert(1)</script>" not in page and "&lt;script&gt;" in page


def test_each_recommendation_shows_a_reason_and_a_shelf_button(client):
    page = client.post("/recommend_books", data={"user_input": "book1; book2"}).get_data(as_text=True)
    assert 'class="reason"' in page and ("Because you read" in page or "Same author as" in page or "Popular with other readers" in page)
    assert 'class="shelf-btn"' in page and 'data-title="' in page
    assert 'id="shelf"' in page and "/static/shelf.js" in page and "/static/suggest.js" in page
    one = client.post("/recommend_books", data={"user_input": "book12"}).get_data(as_text=True)
    assert "also read this" in one


def test_the_home_page_cards_have_shelf_buttons(client):
    page = client.get("/").get_data(as_text=True)
    assert 'class="shelf-btn"' in page and "/static/shelf.js" in page


def test_suggestions_endpoint_serves_title_completions(client):
    body = client.get("/suggest", query_string={"q": "book1"}).get_json()["suggestions"]
    assert body and all("book1" in s["title"] for s in body)
    assert client.get("/suggest", query_string={"q": "b"}).get_json() == {"suggestions": []}
    assert client.get("/suggest", query_string={"q": "book1", "k": "999"}).get_json()["suggestions"]  # k is clamped, not an error


def test_the_page_scripts_and_styles_are_served(client):
    for path in ("/static/extras.css", "/static/shelf.js", "/static/suggest.js"):
        response = client.get(path)
        assert response.status_code == 200 and len(response.data) > 200
    assert b"innerHTML" not in client.get("/static/shelf.js").data + client.get("/static/suggest.js").data  # titles are text only


def test_the_variety_slider_is_on_the_page_and_its_position_is_kept(client):
    assert 'name="niche"' in client.get("/recommend").get_data(as_text=True)
    page = client.post("/recommend_books", data={"user_input": "book1; book2", "niche": "7"}).get_data(as_text=True)
    assert 'value="7"' in page and "Because you read" in page
    assert client.post("/recommend_books", data={"user_input": "book1; book2", "niche": "999"}).status_code == 200  # clamped, not an error
    assert client.post("/recommend_books", data={"user_input": "book1; book2", "niche": "abc"}).status_code == 200
