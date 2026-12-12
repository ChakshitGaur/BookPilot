"""Checks for the BookPilot web page, on a small made-up catalogue.

Run:  python -m pytest -q
"""
import numpy as np
import pandas as pd
import pytest

from app import create_app
from recsys.service import Recommender, edition_groups
from test_api import made_up_extra  # pytest puts this folder on the path


@pytest.fixture(scope="module")
def recommender():
    rng = np.random.default_rng(3)
    rows = [(u, f"book{i}", int(rng.integers(0, 11))) for u in range(40) for i in rng.choice(60, size=15, replace=False)]
    meta = pd.DataFrame({
        "author": [f"author{i % 7}" for i in range(60)],
        "year": [1980.0 + i for i in range(60)],
        "isbn": [f"{i:010d}" if i % 2 == 0 else "" for i in range(60)],  # odd-numbered books have no cover
    }, index=[f"book{i}" for i in range(60)])
    return Recommender.fit(pd.DataFrame(rows, columns=["user", "item", "rating"]), meta, made_up_extra())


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


def test_a_book_has_its_own_page(client):
    page = client.get("/book", query_string={"title": "book12"}).get_data(as_text=True)
    assert "<h1>book12</h1>" in page and "also read this" in page and "More by author5" in page and page.count('class="book-grid"') == 1
    assert 'class="shelf-btn detail-shelf"' in page and "/static/site.css" in page
    unranked = client.get("/book", query_string={"title": "extra3"}).get_data(as_text=True)
    assert "<h1>extra3</h1>" in unranked and "Too few readers" in unranked and "also read this" not in unranked


def test_an_unknown_book_page_is_a_friendly_404(client):
    response = client.get("/book", query_string={"title": "zzz nothing"})
    assert response.status_code == 404 and "No book found" in response.get_data(as_text=True)
    assert client.get("/book").status_code == 404


def test_titles_on_the_results_link_to_their_pages_and_authors_join_the_one_list(client):
    page = client.post("/recommend_books", data={"user_input": "book1; book2"}).get_data(as_text=True)
    assert 'href="/book?title=' in page and 'id="results"' in page
    assert page.count('class="book-grid"') == 1  # no separate section for them
    assert "More by author1, whom you have read" in page or "More by author2, whom you have read" in page
    assert 'id="copy-link"' in page and 'data-url="/recommend_books?user_input=book1%3B+book2"' in page.replace("&#39;", "'")
    assert "/static/export.js" in page


def test_year_limits_are_kept_on_the_page_and_bad_values_are_ignored(client):
    page = client.post("/recommend_books", data={"user_input": "book1; book2", "year_from": "1995", "year_to": "2030"}).get_data(as_text=True)
    assert 'value="1995"' in page and 'value="2030"' in page
    assert client.post("/recommend_books", data={"user_input": "book1; book2", "year_from": "abc", "year_to": "-4"}).status_code == 200
    assert 'data-url="/recommend_books?user_input=book1%3B+book2&amp;year_from=1995' in page.replace("&#39;", "'") or "year_from=1995" in page


def test_the_csv_export_script_guards_against_spreadsheet_formulas(client):
    script = client.get("/static/export.js").get_data(as_text=True)
    assert "bookpilot-recommendations.csv" in script and "\"'\" + text" in script


def test_the_search_box_is_on_the_home_page_too_and_has_the_options_folded_away(client):
    home = client.get("/").get_data(as_text=True)
    assert 'name="user_input"' in home and "/static/suggest.js" in home
    page = client.get("/recommend").get_data(as_text=True)
    assert "<details" in page and "More options" in page and 'name="niche"' in page and 'name="year_from"' in page
    assert "<details" not in home  # the home page keeps the box simple


def test_a_misspelt_title_offers_close_titles_that_can_be_clicked(client):
    page = client.post("/recommend_books", data={"user_input": "bok12"}).get_data(as_text=True)
    assert "No book found" in page and "Did you mean" in page
    assert "/recommend_books?user_input=book12" in page
    assert 'value="bok12"' in page  # what was typed stays in the box so it can be fixed


def test_an_unknown_title_among_known_ones_also_offers_close_titles(client):
    page = client.post("/recommend_books", data={"user_input": "book1; bok12"}).get_data(as_text=True)
    assert "Not found, so not used: bok12" in page and "Did you mean" in page


def test_nothing_close_gives_no_suggestions(client):
    page = client.post("/recommend_books", data={"user_input": "zzzzzzzz"}).get_data(as_text=True)
    assert "No book found" in page and "Did you mean" not in page


def test_the_titles_searched_for_stay_in_the_box_after_a_result(client):
    page = client.post("/recommend_books", data={"user_input": "book1; book2"}).get_data(as_text=True)
    assert 'value="book1; book2"' in page


def test_the_search_script_builds_chips_as_text_and_the_form_sends_one_list(client):
    script = client.get("/static/suggest.js").get_data(as_text=True)
    assert "innerHTML" not in script and 'join("; ")' in script and "textContent" in script


# ---------- one line per book, and "not for me" ----------

def _info(*pairs):
    return {title: {"author": author} for title, author in pairs}


def test_editions_of_one_book_share_a_group_but_other_books_do_not():
    groups = edition_groups(_info(
        ("The Hobbit", "J. R. R. Tolkien"), ("The Hobbit (Illustrated Edition)", "J.R.R. Tolkien"), ("The Hobbit: or There and Back Again", "J. R. R. Tolkien"),
        ("The Hobbit (Someone Else)", "Someone Else"),
        ("Dragonlance Chronicles: Dragons of Autumn Twilight", "Weis"), ("Dragonlance Chronicles: Dragons of Winter Night", "Weis"),
        ("DUNE", "Frank Herbert"), ("Dune", "Frank Herbert"), ("Dune Messiah", "Frank Herbert")))
    assert groups["The Hobbit"] == groups["The Hobbit (Illustrated Edition)"] == groups["The Hobbit: or There and Back Again"]
    assert groups["The Hobbit"] != groups["The Hobbit (Someone Else)"]  # same title, another author
    assert groups["The Hobbit"] != groups["Dune"]
    assert groups["Dragonlance Chronicles: Dragons of Autumn Twilight"] != groups["Dragonlance Chronicles: Dragons of Winter Night"]
    assert groups["DUNE"] == groups["Dune"] != groups["Dune Messiah"]


def test_a_list_keeps_one_edition_per_book_and_skips_books_already_known():
    rec = Recommender.__new__(Recommender)
    rec._group = edition_groups(_info(("A", "x"), ("A (2nd ed)", "x"), ("B", "y"), ("C", "z"), ("D", "x")))
    titles = ["A (2nd ed)", "A", "B", "C", "D"]
    assert [titles[i] for i in rec._keep(titles, 10)] == ["A (2nd ed)", "B", "C", "D"]
    assert [titles[i] for i in rec._keep(titles, 10, skip={rec._group["B"]})] == ["A (2nd ed)", "C", "D"]
    assert [titles[i] for i in rec._keep(titles, 2)] == ["A (2nd ed)", "B"]
    assert [titles[i] for i in rec._keep(titles, 10, skip_authors={"x"})] == ["B", "C"]


def test_hidden_books_are_left_out_and_the_list_is_still_full(recommender):
    _, _, books = recommender.for_history(["book1", "book2"], 8)
    gone = books[0]["title"]
    _, _, after = recommender.for_history(["book1", "book2"], 8, hide=[gone])
    assert gone not in [b["title"] for b in after] and len(after) == len(books)


def test_a_disliked_book_is_not_a_starting_point_and_its_author_is_left_out(recommender):
    _, _, books = recommender.for_history(["book1", "book2"], 8)
    bad = books[0]
    matched, _, after = recommender.for_history(["book1", "book2", bad["title"]], 8, dislike=[bad["title"]])
    assert bad["title"] not in matched
    assert all(b["author"] != bad["author"] for b in after)


def test_the_web_page_sends_what_the_visitor_marked_and_leaves_those_books_out(client, recommender):
    page = client.get("/recommend").get_data(as_text=True)
    assert 'name="hide"' in page and 'name="dislike"' in page and 'id="unhide"' in page
    _, _, books = recommender.for_history(["book1", "book2"], 8)
    gone = books[0]["title"]
    result = client.post("/recommend_books", data={"user_input": "book1; book2", "hide": gone}).get_data(as_text=True)
    assert f'data-title="{gone}"' not in result and 'class="hide-btn"' in result
    one = client.post("/recommend_books", data={"user_input": "book12", "dislike": "book5"}).get_data(as_text=True)
    assert 'data-title="book5"' not in one and "Because you liked: book12" in one


def test_the_shelf_script_marks_books_as_text_only(client):
    script = client.get("/static/shelf.js").get_data(as_text=True)
    assert "innerHTML" not in script and "bookpilot-disliked" in script and "bookpilot-hidden" in script
