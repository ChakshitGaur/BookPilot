"""Checks for the recommender's data loading, split, metrics and baselines.

Everything here uses tiny hand-made data, so it runs in well under a second.
"""
import math

import numpy as np
import pandas as pd
import pytest

from recsys.analysis import activity_table, cold_start, new_titles, popularity_table
from recsys.baseline import CosineV0, ItemKNN, recommend_popular, recommend_random
from recsys.coldstart import AuthorRule, author_counts
from recsys.data import build_interactions, item_metadata, k_core, load_books, load_ratings
from recsys.features import build_features, label_candidates
from recsys.metrics import coverage, evaluate, head_items, head_share, paired_bootstrap, per_user_recall, truth_by_user
from recsys.pipeline import prepare
from recsys.ranker import PARAMS, Stage2, debias, debiased_scores, rank_frame, train_ranker
from recsys.retrieval import Interactions, StageOne, SVDScorer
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


# ---------- coverage and popularity bias ----------

def test_head_items_are_the_most_popular_titles():
    train = frame([(1, "a", 1), (2, "a", 1), (3, "a", 1), (1, "b", 1), (2, "b", 1), (3, "c", 1)])
    assert head_items(train, frac=0.01) == {"a"}  # always at least one
    assert head_items(train, frac=0.7) == {"a", "b"}


def test_coverage_counts_distinct_titles_in_the_top_k():
    recs = {1: ["a", "b"], 2: ["a", "c"]}
    assert coverage(recs, catalog_size=4, k=2) == 0.75
    assert coverage(recs, catalog_size=4, k=1) == 0.25


def test_head_share_is_the_share_of_slots_taken_by_head_titles():
    recs = {1: ["a", "b"], 2: ["a", "c"]}
    assert head_share(recs, {"a"}, k=2) == 0.5
    assert head_share({}, {"a"}, k=2) == 0.0


# ---------- more baselines ----------

def test_random_baseline_skips_owned_titles_and_repeats_with_the_same_seed():
    rows = [(1, f"t{i}", 1) for i in range(12)] + [(2, f"t{i}", 1) for i in range(4)] + [(3, f"t{i}", 1) for i in range(8, 12)]
    train = frame(rows)
    recs = recommend_random(train, [2, 3], k=5, seed=7)
    assert all(len(r) == 5 and len(set(r)) == 5 for r in recs.values())
    assert not set(recs[2]) & {f"t{i}" for i in range(4)}  # reader 2 owns t0 to t3
    assert not set(recs[3]) & {f"t{i}" for i in range(8, 12)}  # reader 3 owns t8 to t11
    assert recs == recommend_random(train, [2, 3], k=5, seed=7)

    owned = frame([(1, "a", 1), (1, "b", 1), (2, "c", 1), (2, "d", 1)])
    assert set(recommend_random(owned, [1], k=2, seed=0)[1]) == {"c", "d"}  # the only titles left


def knn_train():
    # a and b go together twice, a and c once; d is read by one reader alone
    rows = [(1, "a", 1), (1, "b", 1), (2, "a", 1), (2, "b", 1), (3, "a", 1), (3, "c", 1), (4, "d", 1), (5, "a", 1)]
    return frame(rows)


def test_item_knn_ranks_by_co_occurrence_and_skips_owned_titles():
    model = ItemKNN(knn_train())
    recs = model.recommend([5, 1, 4, 99], k=5)
    assert recs[5] == ["b", "c"]  # cos(a,b)=2/sqrt(8)=0.71 beats cos(a,c)=1/sqrt(4)=0.5
    assert recs[1] == ["c"]  # owns a and b; c comes from a
    assert recs[4] == []  # d never appears with another title
    assert recs[99] == []  # a reader the model never saw


def test_item_knn_keeps_only_the_requested_number_of_neighbours():
    recs = ItemKNN(knn_train(), neighbours=1).recommend([5], k=5)
    assert recs[5] == ["b"]


def test_prepare_builds_a_split_from_the_csv_files(tmp_path):
    books = "ISBN,Book-Title,Book-Author\n" + "".join(f"{i:010d},Title {i},Author\n" for i in range(1, 13))
    ratings = "User-ID,ISBN,Book-Rating\n" + "".join(f"{u},{i:010d},{(u + i) % 2 * 5}\n" for u in range(1, 13) for i in range(1, 13))
    (tmp_path / "Books.csv").write_text(books, encoding="utf-8")
    (tmp_path / "Ratings.csv").write_text(ratings, encoding="utf-8")
    split = prepare(root=tmp_path)
    assert len(split.train) + len(split.test) + split.cold_dropped == 144
    assert split.test["user"].nunique() == 12


# ---------- stage 1 ----------

def block_train():
    """Two groups of readers and books that never mix; each reader owns 3 of their group's 4 books."""
    rows = []
    for u in range(5):
        rows += [(u, f"a{i}", 1) for i in range(4) if i != u % 4]
    for u in range(5, 10):
        rows += [(u, f"b{i}", 1) for i in range(4) if i != u % 4]
    return frame(rows)


def test_unknown_readers_get_an_empty_history():
    inter = Interactions(block_train())
    assert inter.owned([0, 123456]).sum(axis=1).tolist() == [[3.0], [0.0]]


def test_svd_scorer_puts_the_readers_own_group_first():
    inter = Interactions(block_train())
    scorer = SVDScorer(inter, components=2)
    scores = scorer.score(inter.owned([0]))[0]  # reader 0 owns a1, a2, a3
    ranked = [inter.items[i] for i in np.argsort(-scores)]
    assert ranked[0] in {"a0", "a1", "a2", "a3"}
    assert max(scores[inter.items.get_indexer(["b0", "b1", "b2", "b3"])]) < scores[inter.items.get_loc("a0")]


def test_stage_one_returns_unowned_titles_from_the_readers_group():
    train = block_train()
    model = StageOne(train, neighbours=3, components=2, weights={"knn": 1.0, "svd": 0.5})
    recs = model.recommend([0, 7], n=2)
    assert recs[0][0] == "a0"  # the one a-book reader 0 does not have
    assert not set(recs[0]) & {"a1", "a2", "a3"}
    assert len(recs[7]) <= 2 and recs[7][0].startswith("b")


def test_stage_one_gives_a_new_reader_the_popular_books_only_if_popularity_is_on():
    train = block_train()
    with_pop = StageOne(train, neighbours=3, components=2, weights={"knn": 1.0, "pop": 0.1})
    without = StageOne(train, neighbours=3, components=2, weights={"knn": 1.0})
    assert with_pop.recommend(["stranger"], n=3)["stranger"]
    assert without.recommend(["stranger"], n=3)["stranger"] == []


def test_stage_one_respects_n_and_never_repeats_a_title():
    model = StageOne(block_train(), neighbours=3, components=2, weights={"knn": 1.0, "svd": 1.0, "pop": 0.5})
    recs = model.recommend(list(range(10)), n=4)
    assert all(len(r) <= 4 and len(set(r)) == len(r) for r in recs.values())


# ---------- stage 2 ----------

def test_item_metadata_cleans_years_and_takes_the_first_author():
    books = pd.DataFrame({
        "Book-Title": ["Dune", "Dune", "Odd", "Odd", ""],
        "Book-Author": ["", "Frank Herbert", "", "", "Nobody"],
        "Year-Of-Publication": ["1965", "1975", "0", "abc", "2000"],
    })
    meta = item_metadata(books)
    assert meta.loc["Dune", "author"] == "Frank Herbert" and meta.loc["Dune", "year"] == 1970
    assert meta.loc["Odd", "author"] == "" and np.isnan(meta.loc["Odd", "year"])
    assert "" not in meta.index


def feature_fixture():
    train = frame([(1, "a", 8), (1, "b", 0), (2, "a", 6), (2, "c", 0)])
    meta = pd.DataFrame({"author": ["X", "X", "Y", ""], "year": [2000.0, 1990.0, 2010.0, np.nan]}, index=["a", "b", "c", "d"])
    cands = pd.DataFrame({
        "user": [1, 1, 2], "item": ["c", "d", "b"], "fused": [0.3, 0.2, 0.3], "pos": [0, 1, 0],
        "knn": [0.5, 0.25, 0.4], "svd": [0.1, -0.2, 0.3], "pop": [1.0, 1.0, 1.0],
    })
    return cands, train, meta


def test_features_are_computed_from_the_training_books_only():
    cands, train, meta = feature_fixture()
    out = build_features(cands, train, meta)
    c, d, b = out.iloc[0], out.iloc[1], out.iloc[2]
    assert (c["u_n"], c["u_explicit"], c["u_mean_rating"], c["u_zero_share"]) == (2, 1, 8.0, 0.5)
    assert c["i_pop"] == 2500 and c["i_explicit"] == 0 and np.isnan(c["i_mean_rating"])
    assert c["i_year"] == 2010 and c["year_gap"] == 15  # reader 1's books are from 2000 and 1990
    assert c["i_author_pop"] == 2500 and c["author_affinity"] == 0
    assert b["author_affinity"] == 1 and b["i_author_pop"] == 7500  # reader 2 has "a", also by X
    assert c["knn_ratio"] == 1.0 and d["knn_ratio"] == 0.5
    assert c["svd_gap"] == 0 and d["svd_gap"] == pytest.approx(-0.3)
    assert np.isnan(d["i_year"]) and d["author_affinity"] == 0  # no metadata for d


def test_labels_mark_only_the_hidden_books():
    cands, _, _ = feature_fixture()
    test = frame([(1, "c", 5), (2, "z", 5)])
    assert label_candidates(cands, test).tolist() == [1, 0, 0]


def test_ranker_learns_a_planted_signal():
    rng = np.random.default_rng(0)

    def make(n_users):
        rows = pd.DataFrame({"user": np.repeat(np.arange(n_users), 20), "item": [f"t{i}" for i in range(20)] * n_users,
                             "signal": rng.random(n_users * 20), "noise": rng.random(n_users * 20)})
        rows["label"] = (rows["signal"] > 0.85).astype(int)
        return rows

    params = {**PARAMS, "learning_rate": 0.3, "n_estimators": 60, "early_stopping_rounds": 10}
    model = train_ranker(make(80), ["signal", "noise"], params=params)
    fresh = make(40)
    ranked = fresh.assign(score=model.predict(fresh[["signal", "noise"]].to_numpy(dtype=np.float32)))
    top = ranked.sort_values("score", ascending=False).groupby("user").head(1)
    has_positive = fresh.groupby("user")["label"].max() > 0
    assert top.set_index("user")["label"][has_positive].mean() > 0.9


def test_rank_frame_orders_by_score_and_keeps_k_per_reader():
    cands = pd.DataFrame({"user": [1, 1, 1, 2, 2], "item": list("abcde")})
    assert rank_frame(cands, [0.1, 0.9, 0.5, 0.2, 0.3], k=2) == {1: ["b", "c"], 2: ["e", "d"]}


def test_two_stage_model_runs_end_to_end_and_never_repeats_an_owned_title():
    train = toy_interactions(n_users=40, n_items=60, per_user=15, seed=3)
    meta = pd.DataFrame({"author": [f"author{i % 7}" for i in range(60)], "year": [1980.0 + i for i in range(60)]},
                        index=[f"book{i}" for i in range(60)])
    model = Stage2(train, meta)
    recs = model.recommend([0, 1, 2, "stranger"], k=5)
    owned = train.groupby("user")["item"].agg(set)
    for user in (0, 1, 2):
        assert 0 < len(recs[user]) <= 5 and not set(recs[user]) & owned[user]
    assert isinstance(recs["stranger"], list)


def test_per_reader_recall_and_paired_bootstrap():
    truth = {1: {"a", "b"}, 2: {"c"}}
    recs = {1: ["a", "x"], 2: ["y"]}
    assert per_user_recall(recs, truth, 2).tolist() == [0.5, 0.0]
    mean, low, high = paired_bootstrap([1, 1, 1, 1], [0, 0, 0, 0])
    assert (mean, low, high) == (1.0, 1.0, 1.0)
    mean, low, high = paired_bootstrap([1, 0, 1, 0], [0, 0, 0, 0])
    assert mean == 0.5 and low < 0.5 < high


# ---------- failure analysis and new readers ----------

def test_a_new_readers_few_books_replace_what_the_model_knows():
    inter = Interactions(knn_train())
    history = frame([("new", "a", 1)])
    assert inter.owned_from(history, ["new", "other"]).toarray().tolist() == [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
    assert inter.owned_from(frame([("new", "never seen", 1)]), ["new"]).sum() == 0  # unknown titles are ignored


def test_models_use_the_history_they_are_given_for_a_stranger():
    train = knn_train()
    history = frame([("new", "a", 1)])
    assert ItemKNN(train).recommend(["new"], k=5, history=history)["new"] == ["b", "c"]
    assert recommend_popular(train, ["new"], k=2, history=history)["new"] == ["b", "c"]  # a is owned; b has 2 readers, c 1
    one = StageOne(block_train(), neighbours=3, components=2, weights={"knn": 1.0})
    assert one.recommend(["new"], n=3, history=frame([("new", "a1", 1), ("new", "a2", 1)]))["new"][0] in {"a0", "a3"}


def test_activity_table_groups_readers_by_training_books():
    train = frame([(1, f"t{i}", 1) for i in range(10)] + [(2, f"t{i}", 1) for i in range(20)])
    truth = {1: {"x"}, 2: {"y"}}
    rows = activity_table(train, truth, {"m": {1: ["x"], 2: ["z"]}})
    assert [(label, n, s["m"]) for label, n, s in rows] == [("8 to 15 books", 1, 1.0), ("16 to 30 books", 1, 0.0)]


def test_popularity_table_splits_hidden_books_by_how_common_they_are():
    train = frame([(1, "a", 1), (2, "a", 1), (3, "a", 1), (1, "b", 1), (2, "b", 1), (3, "c", 1)])
    test = frame([(1, "a", 1), (1, "c", 1)])
    rows = {label.split()[0]: (n, s["m"]) for label, n, s in popularity_table(train, test, {"m": {1: ["a"]}})}
    assert rows["head"] == (1, 1.0) and rows["tail"] == (1, 0.0) and rows["middle"][0] == 0


def analysis_fixture():
    train = toy_interactions(n_users=60, n_items=60, per_user=15, seed=4)
    meta = pd.DataFrame({"author": [f"author{i % 7}" for i in range(60)], "year": [1980.0 + i for i in range(60)]},
                        index=[f"book{i}" for i in range(60)])
    return holdout_split(train, seed=4), meta


def test_cold_start_returns_a_score_for_every_history_size():
    split, meta = analysis_fixture()
    n_new, rows = cold_start(split, meta)
    assert n_new == 12 and [row[0] for row in rows] == ["0", "1", "2", "3", "5", "10", "all"]
    assert all(0 <= v <= 1 for row in rows for v in row[1].values())
    assert all(len(row[2]) == 3 for row in rows)  # mean gap to popularity and its interval
    zero = {row[0]: row[1] for row in rows}["0"]
    assert zero["Item-item KNN"] == 0.0  # a stranger has no books for KNN to work from


def test_new_title_experiment_reports_the_author_rule_and_random():
    split, meta = analysis_fixture()
    out = new_titles(split, meta)
    assert out["cold_titles"] == 3 and 0 <= out["author_rule"] <= 1 and 0 <= out["random"] <= 1


def test_author_rule_ranks_new_titles_by_the_authors_a_reader_already_has():
    meta = pd.DataFrame({"author": ["X", "X", "Y", "", "Z"], "year": [2000.0] * 5}, index=["a", "b", "c", "d", "e"])
    history = frame([(1, "a", 1), (1, "b", 1), (1, "c", 1), (2, "c", 1)])
    counts = author_counts(history, meta)
    assert counts == {1: {"X": 2, "Y": 1}, 2: {"Y": 1}}
    rule = AuthorRule(["a", "c", "e"], meta)
    assert rule.recommend(counts[1], owned={"a"}, k=2)[0] == "c"  # a is owned; c's author Y is next
    assert rule.recommend({}, owned={"a", "c", "e"}, k=2) == []  # nothing left to recommend


# ---------- the niche control ----------

def test_debias_moves_well_known_books_down_by_a_hand_checked_amount():
    scores = np.array([1.0, 1.1])  # the second is a little better ...
    pop = np.expm1(np.array([0.0, 3.0]))  # ... and far better known (log popularity 0 and 3)
    assert debias(scores, pop, 0.0) is scores  # lambda 0 changes nothing
    assert np.allclose(debias(scores, pop, 0.5), [-0.5, 0.5])  # standardised scores [-1, 1] minus 0.5 * [-1, 1]
    assert debias(scores, pop, 0.5).argmax() == 1  # still the better-known book
    assert debias(scores, pop, 2.0).argmax() == 0  # a strong control puts the niche book first
    assert np.allclose(debias(np.array([5.0]), np.array([3.0]), 1.0), [5.0])  # one candidate: nothing to compare


def test_debias_works_reader_by_reader():
    frame = pd.DataFrame({"user": [1, 1, 2, 2], "i_pop": np.expm1([0.0, 3.0, 3.0, 0.0])})
    scores = np.array([1.0, 1.1, 1.0, 1.1])
    out = debiased_scores(frame, scores, 2.0)
    assert out[0] > out[1]  # reader 1: the niche book now beats the slightly better-scored, well-known one
    assert out[3] > out[2]  # reader 2: the better-scored book is also the niche one, so it stays first
    assert np.array_equal(debiased_scores(frame, scores, 0.0), scores)
