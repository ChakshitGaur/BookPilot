"""Train the ranker, score it once on the real test books, and run the feature ablation.

Run:  python -m recsys.stage2        (writes docs/stage2.md)

Each ablation row adds one group of features and trains a fresh model on the same
training frame, so the rows differ only in what the ranker is allowed to see.
"""
import time

import numpy as np

from recsys.data import ROOT, item_metadata, load_books
from recsys.evaluate import score
from recsys.features import FeatureStore, feature_names, label_candidates
from recsys.baseline import ItemKNN
from recsys.metrics import head_items, paired_bootstrap, per_user_recall, truth_by_user
from recsys.pipeline import prepare
from recsys.ranker import N, rank_frame, scoring_frame, train_ranker, training_frame
from recsys.retrieval import StageOne

ABLATION = [
    ("Stage 1 scores only", ("stage1",)),
    ("+ title popularity and ratings", ("stage1", "item")),
    ("+ reader activity", ("stage1", "item", "user")),
    ("+ author and year", ("stage1", "item", "user", "author_year")),
]


def row(label, s):
    return (f"| {label} | {s['recall@10']:.4f} | {s['ndcg@10']:.4f} | {s['hit_rate@10']:.1%} | {s['recall@20']:.4f} | "
            f"{s['ndcg@20']:.4f} | {s['coverage@10']:.1%} | {s['head_share@10']:.1%} |")


def main():
    split = prepare()
    meta = item_metadata(load_books())
    truth = truth_by_user(split.test)
    users = list(truth)
    catalog, head = split.train["item"].nunique(), head_items(split.train)

    started = time.time()
    train_frame = training_frame(split.train, meta)
    stage_one = StageOne(split.train)
    test_frame = scoring_frame(stage_one, users, FeatureStore(split.train, meta))
    test_frame["label"] = label_candidates(test_frame, split.test)
    prep_seconds = time.time() - started

    # the best possible order of the same 200 candidates: hidden books first
    hits = test_frame.groupby("user")["label"].sum().reindex(users).fillna(0)
    hidden = np.array([len(truth[u]) for u in users])
    oracle = {k: float(np.mean(np.minimum(hits.to_numpy(), k) / hidden)) for k in (10, 20)}

    rows = [("Stage 1 order (no ranker)", score(stage_one.recommend(users, 20), truth, catalog, head))]
    fits, importance, per_reader = [], None, {}
    for label, groups in ABLATION:
        features = feature_names(groups)
        fit_started = time.time()
        model = train_ranker(train_frame, features)
        scores = model.predict(test_frame[features].to_numpy(dtype=np.float32))
        recs = rank_frame(test_frame, scores, 20)
        rows.append((label, score(recs, truth, catalog, head)))
        per_reader[label] = per_user_recall(recs, truth, 10)
        fits.append((label, model.best_iteration + 1, time.time() - fit_started))
        importance = (features, model.get_booster().get_score(importance_type="gain"))

    knn_recall = per_user_recall(ItemKNN(split.train).recommend(users, 20), truth, 10)
    final, previous = per_reader[ABLATION[-1][0]], per_reader[ABLATION[-2][0]]
    vs_knn = paired_bootstrap(final, knn_recall)
    vs_previous = paired_bootstrap(final, previous)
    vs_stage1_only = paired_bootstrap(final, per_reader[ABLATION[0][0]])
    vs_knn_without_meta = paired_bootstrap(previous, knn_recall)

    names, gains = importance
    ranked_gain = sorted(((gains.get(f"f{i}", 0.0), name) for i, name in enumerate(names)), reverse=True)
    total_gain = sum(g for g, _ in ranked_gain) or 1

    lines = ["# Stage 2: the ranking model", "",
             f"Stage 1 hands over {N} candidates per reader. An XGBoost ranking model (objective `rank:ndcg`) re-orders them. "
             "It is trained on a second hold-out cut from the training books, never on the test books, and scored once on them "
             f"({len(users):,} readers).", "",
             "| Model | recall@10 | ndcg@10 | hit rate@10 | recall@20 | ndcg@20 | catalog coverage@10 | head share@10 |",
             "|---|---|---|---|---|---|---|---|"]
    lines += [row(label, s) for label, s in rows]
    def interval(label, result):
        mean, low, high = result
        return f"- {label}: {mean:+.4f} recall@10 (95% interval {low:+.4f} to {high:+.4f})"

    lines += ["", "How sure are the differences? Paired bootstrap over the same readers:",
              interval("Full ranker vs item-item KNN (the Phase 1 baseline)", vs_knn),
              interval("Full ranker vs ranker with stage 1 scores only", vs_stage1_only),
              interval("Adding author and year (last step)", vs_previous),
              interval("Ranker WITHOUT author and year vs item-item KNN", vs_knn_without_meta),
              "", "An interval that excludes 0 means the gain is unlikely to be noise from which books happened to be hidden.", "",
              "Reading it: most of the gain over KNN comes from the author and year features, chiefly `author_affinity` "
              "(readers keep reading authors and series they already read). That is information the earlier models never saw, "
              "so part of the improvement is better inputs, not only a better algorithm. The last bullet above shows what the two-stage "
              "design achieves without it.", ""]
    lines += [f"Upper limit with these {N} candidates (hidden books put first): recall@10 {oracle[10]:.4f}, recall@20 {oracle[20]:.4f}.",
              "",
              "## What the final model relies on", "",
              "Share of the model's total split gain (a rough guide, not a causal effect):", ""]
    lines += [f"- `{name}`: {gain / total_gain:.1%}" for gain, name in ranked_gain[:8]]
    lines += ["", "## Cost", "",
              f"Building candidates and features for training and test readers: {prep_seconds:.0f}s. Ranker fits: "
              + ", ".join(f"{label} {n_trees} trees in {sec:.0f}s" for label, n_trees, sec in fits) + ".", ""]
    report = "\n".join(lines)
    (ROOT / "docs" / "stage2.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
