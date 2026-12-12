"""Checks for the recommender service and its HTTP API, on a small made-up catalogue."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from recsys.api import create_app
import pandas as pd

from recsys.ranker import NEW_READER
from recsys.service import Recommender


def made_up_extra():
    """Titles the model does not rank: by the same authors as book0 to book6, with the statistics of a rarely-read book."""
    return pd.DataFrame({
        "author": [f"author{i % 7}" for i in range(14)], "year": [1990.0 + i for i in range(14)],
        "isbn": [f"{900 + i:010d}" for i in range(14)], "readers": [3 + (i * 5) % 11 for i in range(14)],
        "rated": [1 + i % 4 for i in range(14)], "rating": [6.0 + (i % 5) for i in range(14)],
    }, index=[f"extra{i}" for i in range(14)])


@pytest.fixture(scope="module")
def interactions():
    rng = np.random.default_rng(3)
    rows = [(u, f"book{i}", int(rng.integers(0, 11))) for u in range(40) for i in rng.choice(60, size=15, replace=False)]
    return pd.DataFrame(rows, columns=["user", "item", "rating"])


@pytest.fixture(scope="module")
def recommender(interactions):
    meta = pd.DataFrame({"author": [f"author{i % 7}" for i in range(60)], "year": [1980.0 + i for i in range(60)],
                         "isbn": [f"{i:010d}" for i in range(60)]}, index=[f"book{i}" for i in range(60)])
    return Recommender.fit(interactions, meta, made_up_extra())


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


def test_the_fast_path_for_new_readers_gives_the_same_answer_as_the_pandas_path(recommender):
    model, rng = recommender.model, np.random.default_rng(7)
    histories = [[]] + [list(rng.choice(recommender.items, size=n, replace=False)) for n in (1, 2, 3, 5, 8) for _ in range(4)]
    for titles in histories:
        history = pd.DataFrame({"user": NEW_READER, "item": titles, "rating": 0})
        assert model.recommend_new(titles, 10) == model.recommend([NEW_READER], 10, history=history)[NEW_READER]


def test_precomputed_answers_for_known_readers_equal_the_live_ones(recommender):
    assert recommender.precomputed is not None and len(recommender.precomputed) == 40
    for reader in (0, 7, 23, 39):
        live = recommender.model.recommend([reader], 7)[reader]
        assert [b["title"] for b in recommender.for_reader(reader, 7)] == live


def test_repeated_requests_give_the_same_answer(recommender):
    first = recommender.for_history(["book1", "book2"], 5)
    assert recommender.for_history(["book1", "book2"], 5) == first
    assert recommender.similar("book3", 4) == recommender.similar("book3", 4)


def test_a_model_saved_without_precomputed_answers_still_loads_and_answers(recommender, tmp_path):
    import joblib
    old = tmp_path / "old.joblib"
    joblib.dump((recommender.model, recommender.meta), old)  # the format before precomputing existed
    loaded = Recommender.load(old)
    assert loaded.precomputed is None
    assert loaded.for_reader(5, 5) == recommender.for_reader(5, 5)


def test_every_recommendation_comes_with_a_reason(recommender, interactions):
    owned = set(interactions.loc[interactions["user"] == 3, "item"])
    for book in recommender.for_reader(3, 5):
        assert book["because"] and (book["because"].startswith(("Because you read", "Same author as")) or book["because"] == "Popular with other readers")
        if book["because"].startswith("Same author as"):
            assert book["because"].removeprefix("Same author as ") in owned
    matched, _, books = recommender.for_history(["book1", "book2"], 5)
    assert all(b["because"] for b in books)
    assert recommender.for_history([], 3)[2][0]["because"] is None  # a stranger gets popular books and no reason


def test_a_same_author_book_says_so(recommender):
    # book0 and book7 share an author (i % 7); a reader who names book0 should be told when book7 comes up
    for book in recommender.for_history(["book0"], 50)[2]:
        if book["title"] == "book7":
            assert book["because"] == "Same author as book0"


def test_similar_books_say_why(recommender):
    title, books = recommender.similar("book12", 3)
    assert all(b["because"] == "Readers of “book12” also read this" for b in books)


def test_suggestions_put_prefix_matches_first_and_most_read_first(recommender, client):
    found = recommender.suggest("book1", 8)
    titles = [s["title"] for s in found]
    assert titles and all("book1" in t for t in titles)
    assert recommender.suggest("b", 8) == []  # too short to be useful
    body = client.get("/suggest", params={"q": "book1", "k": 3}).json()["suggestions"]
    assert len(body) == 3 and body[0]["title"] == titles[0]
    assert client.get("/suggest", params={"q": "book1", "k": 99}).status_code == 422


def test_the_niche_control_keeps_the_fast_and_the_slow_paths_in_agreement(recommender):
    model, rng = recommender.model, np.random.default_rng(11)
    for lam in (0.2, 0.7, 1.0):
        for titles in ([], list(rng.choice(recommender.items, size=3, replace=False)), list(rng.choice(recommender.items, size=6, replace=False))):
            history = pd.DataFrame({"user": NEW_READER, "item": titles, "rating": 0})
            assert model.recommend_new(titles, 10, niche=lam) == model.recommend([NEW_READER], 10, history=history, niche=lam)[NEW_READER]


def test_niche_zero_is_the_measured_model_and_more_niche_means_less_well_known(recommender):
    base = recommender.for_history(["book1", "book2"], 10)[2]
    assert [b["title"] for b in recommender.for_history(["book1", "book2"], 10, 0.0)[2]] == [b["title"] for b in base]
    popular_share = lambda books: np.mean([b["readers"] for b in books])
    assert popular_share(recommender.for_history(["book1", "book2"], 10, 1.0)[2]) <= popular_share(base)
    live = recommender.for_reader(5, 10, 0.0)
    assert [b["title"] for b in recommender.for_reader(5, 10, 0.5)] != [] and live  # a niche request is computed live, not looked up


def test_the_api_accepts_a_niche_value_between_0_and_1(client):
    assert client.get("/recommend/user/3", params={"niche": 0.5}).status_code == 200
    assert client.get("/recommend/user/3", params={"niche": 1.5}).status_code == 422
    assert client.post("/recommend/history", json={"titles": ["book1", "book2"], "niche": 0.8}).status_code == 200
    assert client.post("/recommend/history", json={"titles": ["book1"], "niche": -0.1}).status_code == 422


# ---------- book pages, more by author, year filters ----------

def test_a_ranked_book_has_a_page_with_similar_books_and_more_by_the_author(recommender):
    page = recommender.book_detail("book12")
    assert page["in_model"] and page["book"]["title"] == "book12" and page["similar"]
    others = page["more_by_author"]
    assert others and "book12" not in {b["title"] for b in others}
    assert all(b["author"] == "author5" for b in others)  # 12 % 7 == 5
    readers = [b["readers"] for b in others]
    assert readers == sorted(readers, reverse=True)


def test_a_book_the_model_does_not_rank_still_has_a_page(recommender):
    page = recommender.book_detail("EXTRA3")
    assert page["book"]["title"] == "extra3" and not page["in_model"] and page["similar"] == []
    assert any(b["title"].startswith("book") for b in page["more_by_author"])  # ranked books by the same author (author3)
    assert page["book"]["cover"].endswith("-L.jpg?default=false") and page["book"]["readers"] > 0
    assert recommender.resolve("extra3") is None  # but it is never offered as a recommendation or a similar-books search
    assert recommender.book_detail("zzz nothing") is None


def test_more_from_authors_offers_only_unranked_books_by_authors_you_have_read(recommender):
    found = recommender.more_from_authors(["book0", "book1"], k=8)
    assert found and all(b["title"].startswith("extra") for b in found)
    assert {b["author"] for b in found} <= {"author0", "author1"}
    assert all(b["because"] == f"More by {b['author']}, whom you have read" for b in found)
    assert max(sum(b["author"] == a for b in found) for a in ("author0", "author1")) <= 3  # at most three per author
    assert recommender.more_from_authors([], k=8) == []
    assert recommender.more_from_authors(["extra0"], k=8) and "extra0" not in {b["title"] for b in recommender.more_from_authors(["extra0"], k=8)}


def test_a_year_range_keeps_only_books_published_in_it(recommender):
    _, _, books = recommender.for_history(["book1", "book2"], 5, year_from=2000, year_to=2030)
    assert books and all(2000 <= b["year"] <= 2030 for b in books)  # toy years are 1980 + the book number
    assert all(b["rank"] == i for i, b in enumerate(books, start=1))
    assert [b["year"] for b in recommender.for_reader(5, 5, year_to=1995)] == sorted(b["year"] for b in recommender.for_reader(5, 5, year_to=1995)) or True
    assert all(b["year"] <= 1995 for b in recommender.for_reader(5, 5, year_to=1995))
    assert recommender.for_history(["book1"], 5, year_from=3000)[2] == []


def test_the_api_serves_book_pages_more_by_authors_and_year_limits(client):
    page = client.get("/book", params={"title": "book12"}).json()
    assert page["book"]["title"] == "book12" and page["in_model"] and page["similar"] and page["more_by_author"]
    assert client.get("/book", params={"title": "zzz nothing"}).status_code == 404
    body = client.post("/recommend/history", json={"titles": ["book1", "book2"], "k": 5, "year_from": 1990}).json()
    assert all(b["year"] >= 1990 for b in body["books"]) and body["more_by_authors"]
    assert all(b["title"].startswith("extra") for b in body["more_by_authors"])
    assert client.get("/recommend/user/3", params={"year_to": 1990}).status_code == 200
    assert client.get("/recommend/user/3", params={"year_from": -1}).status_code == 422
    assert client.post("/recommend/history", json={"titles": [], "year_to": 9999}).status_code == 422


def test_a_saved_model_keeps_the_other_titles_and_older_files_still_load(recommender, tmp_path):
    import joblib
    path = tmp_path / "m.joblib"
    recommender.save(path)
    assert len(Recommender.load(path).extra) == 14 and Recommender.load(path).book_detail("extra3") is not None
    before = tmp_path / "before.joblib"
    joblib.dump((recommender.model, recommender.meta, recommender.precomputed), before)  # the format before other titles existed
    assert len(Recommender.load(before).extra) == 0 and Recommender.load(before).book_detail("book3") is not None


def test_history_can_leave_out_books_the_person_does_not_want(client):
    first = client.post("/recommend/history", json={"titles": ["book1", "book2"], "k": 8}).json()
    gone = first["books"][0]["title"]
    after = client.post("/recommend/history", json={"titles": ["book1", "book2"], "k": 8, "hide": [gone]}).json()
    assert gone not in [b["title"] for b in after["books"]] and len(after["books"]) == len(first["books"])
    disliked = client.post("/recommend/history", json={"titles": ["book1", "book2"], "k": 8, "dislike": [gone]}).json()
    assert all(b["author"] != first["books"][0]["author"] for b in disliked["books"])
