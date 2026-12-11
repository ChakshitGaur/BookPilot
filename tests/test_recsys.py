"""Checks for the recommender's data loading, split, metrics and baselines.

Everything here uses tiny hand-made data, so it runs in well under a second.
"""
import math

import numpy as np
import pandas as pd
import pytest

from recsys.baseline import CosineV0, recommend_popular
from recsys.data import build_interactions, k_core, load_books, load_ratings
from recsys.metrics import evaluate, truth_by_user
from recsys.split import holdout_split


def frame(rows):
    return pd.DataFrame(rows, columns=["user", "item", "rating"])


# ---------- data ----------

def test_isbns_are_padded_so_ratings_find_their_book(tmp_path):
    (tmp_path / "Books.csv").write_text(
        "ISBN,Book-Title,Book-Author\n195153448,Classical Mythology,A\n0155061224,Rites &amp; Wrongs,B\n", encoding="utf-8")
    (tmp_path / "Ratings.csv").write_text(
        "User-ID,ISBN,Book-Rating\n1,0195153448,7\n1,0155061224,0\n2,034545104X,5\n", encoding="utf-8")
    books, ratings = load_books(tmp_path), load_ratings(tmp_path)
    assert set(books["ISBN"]) == {"0195153448", "0155061224"}
    assert "Rites & Wrongs" in set(books["Book-Title"])
    inter = build_interactions(books, ratings)
    assert len(inter) == 2  # the rating for the unknown ISBN is dropped
    assert dict(zip(inter["item"], inter["rating"])) == {"Classical Mythology": 7, "Rites & Wrongs": 0}


def test_editions_of_one_title_merge_and_keep_the_best_rating():
    books = pd.DataFrame({"ISBN": ["a", "b"], "Book-Title": ["Dune", "Dune"]})
    ratings = pd.DataFrame({"User-ID": [1, 1], "ISBN": ["a", "b"], "Book-Rating": [0, 8]})
    inter = build_interactions(books, ratings)
    assert inter.to_dict("records") == [{"user": 1, "item": "Dune", "rating": 8}]


def test_k_core_repeats_until_every_user_and_item_qualifies():
    rows = [(u, i, 1) for u in range(3) for i in "abc"]  # a full 3x3 block
    rows += [(9, "a", 1), (9, "z", 1)]  # reader 9 has 2 items; "z" has 1 reader
    core = k_core(frame(rows), min_user=3, min_item=3)
    assert set(core["user"]) == {0, 1, 2}
    assert set(core["item"]) == {"a", "b", "c"}


# ---------- split ----------

def toy_interactions(n_users=30, n_items=40, per_user=12, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_users):
        for i in rng.choice(n_items, size=per_user, replace=False):
            rows.append((u, f"book{i}", int(rng.integers(0, 11))))
    return frame(rows)


def test_split_hides_a_fifth_of_each_reader_without_overlap():
    data = toy_interactions()
    s = holdout_split(data, test_frac=0.2, min_interactions=10)
    assert len(s.train) + len(s.test) + s.cold_dropped == len(data)
    assert not set(zip(s.train["user"], s.train["item"])) & set(zip(s.test["user"], s.test["item"]))
    counts = s.test.groupby("user").size()
    assert counts.max() <= 3 and counts.min() >= 1  # 12 titles -> about 2 hidden each


def test_split_is_repeatable_and_depends_on_the_seed():
    data = toy_interactions()
    a, b, c = (holdout_split(data, seed=s) for s in (1, 1, 2))
    assert a.test.equals(b.test)
    assert not a.test.equals(c.test)


def test_light_readers_stay_in_training_and_cold_titles_are_dropped():
    data = frame([(1, "x", 1), (1, "y", 1), (2, "q", 1)])  # nobody reaches 10 items
    s = holdout_split(data, min_interactions=10)
    assert s.test.empty and len(s.train) == 3 and s.eligible_users == 0

    # reader 1 has 10 items; "rare" is held out but nobody else has it, so it is dropped
    rows = [(1, f"t{i}", 1) for i in range(10)] + [(2, f"t{i}", 1) for i in range(10)]
    s = holdout_split(frame(rows), test_frac=0.2, seed=3)
    assert set(s.test["item"]) <= set(s.train["item"])


def test_no_test_title_is_missing_from_training():
    s = holdout_split(toy_interactions(), seed=5)
    assert set(s.test["item"]) <= set(s.train["item"])


# ---------- metrics ----------

def test_metrics_match_hand_calculation():
    truth = {"u": {"a", "c"}}
    recs = {"u": ["a", "b", "c"]}
    s = evaluate(recs, truth, ks=(2, 3))
    assert s["recall@2"] == 0.5 and s["hit_rate@2"] == 1.0
    assert s["ndcg@2"] == pytest.approx(1 / (1 + 1 / math.log2(3)))
    assert s["recall@3"] == 1.0
    assert s["ndcg@3"] == pytest.approx((1 + 1 / 2) / (1 + 1 / math.log2(3)))


def test_a_reader_without_recommendations_scores_zero_and_counts():
    truth = {"u1": {"a"}, "u2": {"b"}}
    s = evaluate({"u1": ["a"]}, truth, ks=(1,))
    assert s["recall@1"] == 0.5 and s["hit_rate@1"] == 0.5 and s["ndcg@1"] == 0.5


def test_truth_by_user_groups_hidden_titles():
    assert truth_by_user(frame([(1, "a", 1), (1, "b", 1), (2, "c", 1)])) == {1: {"a", "b"}, 2: {"c"}}


# ---------- baselines ----------

def test_popularity_skips_books_the_reader_already_has():
    train = frame([(1, "a", 1), (2, "a", 1), (3, "a", 1), (1, "b", 1), (2, "b", 1), (3, "c", 1)])
    recs = recommend_popular(train, [1, 3], k=2)
    assert recs[1] == ["c"]  # reader 1 has a and b
    assert recs[3] == ["b"]  # reader 3 has a and c


def test_cosine_v0_recommends_books_that_readers_pair_up():
    # five heavy readers rate x with y; one rates z alone, so y is x's neighbour and z is not
    rows = [(u, "x", 5) for u in range(5)] + [(u, "y", 5) for u in range(5)] + [(5, "z", 5), (5, "w", 5)]
    train = frame(rows + [(99, "x", 5)])
    model = CosineV0(train, min_user_ratings=1, min_book_ratings=2)
    assert list(model.items) == ["x", "y"]  # z and w fail the 2-reader rule
    recs = model.recommend(train, [99, 5], k=3)
    assert recs[99] == ["y"]
    assert recs[5] == []  # reader 5 owns nothing in the matrix, so no answer


def test_cosine_v0_with_nothing_above_the_thresholds_answers_nobody():
    train = frame([(1, "a", 1), (2, "b", 1)])
    model = CosineV0(train)  # the real thresholds: nobody has 200 books
    assert len(model.items) == 0
    assert model.recommend(train, [1, 2], k=5) == {1: [], 2: []}
