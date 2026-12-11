"""Does a familiar-to-niche control help the books the ranker misses?

Run:  python -m recsys.niche        (writes docs/niche.md)

The failure analysis found the ranker leans on popular books and finds fewer niche ones than
plain KNN. `debias` moves well-known books down by a chosen amount (lambda). This script
measures what that costs and gains.

The default lambda is chosen on readers the ranker never trained on, by a rule fixed before
looking: the largest lambda whose recall@10 stays within 5% of lambda 0. The real test books
are scored once, afterwards.
"""
import time

import numpy as np

from recsys.analysis import popularity_table
from recsys.baseline import ItemKNN
from recsys.data import ROOT, item_metadata, load_books
from recsys.features import FeatureStore, feature_names
from recsys.metrics import coverage, evaluate, head_items, head_share, paired_bootstrap, per_user_recall, truth_by_user
from recsys.pipeline import SEED, prepare
from recsys.ranker import ALL_GROUPS, debiased_scores, rank_frame, scoring_frame, train_ranker, training_frame
from recsys.retrieval import StageOne
from recsys.split import holdout_split

LAMBDAS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
KEEP = 0.95  # the rule: the largest lambda whose validation recall@10 is at least this share of lambda 0's


def measure(frame, scores, lam, truth, train, test):
    recs = rank_frame(frame, debiased_scores(frame, scores, lam), 20)
    result = evaluate(recs, truth, ks=(10,))
    groups = {label.split()[0]: share["x"] for label, _, share in popularity_table(train, test, {"x": recs}, k=20)}
    result.update(head_recall=groups["head"], middle_recall=groups["middle"], tail_recall=groups["tail"],
                  coverage=coverage(recs, train["item"].nunique(), 10), head_share=head_share(recs, head_items(train), 10))
    return result, recs


def main():
    started = time.time()
    split = prepare()
    meta = item_metadata(load_books())
    features = feature_names(ALL_GROUPS)

    # choose lambda on readers the ranker never trained on (hold-out of the inner split)
    inner = holdout_split(split.train, min_interactions=8, seed=SEED + 1)
    train_frame = training_frame(split.train, meta)
    model = train_ranker(train_frame, features)
    val_users = set(model.validation_users_)
    val_frame = train_frame[train_frame["user"].isin(val_users)]
    val_scores = model.predict(val_frame[features].to_numpy(dtype=np.float32))
    val_test = inner.test[inner.test["user"].isin(val_users)]
    val_truth = truth_by_user(val_test)
    validation = {lam: measure(val_frame, val_scores, lam, val_truth, inner.train, val_test)[0] for lam in LAMBDAS}
    base = validation[0.0]["recall@10"]
    chosen = max(lam for lam in LAMBDAS if validation[lam]["recall@10"] >= KEEP * base)

    # the real test books, once
    truth = truth_by_user(split.test)
    users = list(truth)
    frame = scoring_frame(StageOne(split.train), users, FeatureStore(split.train, meta))
    scores = model.predict(frame[features].to_numpy(dtype=np.float32))
    test, recs_by_lambda = {}, {}
    for lam in LAMBDAS:
        test[lam], recs_by_lambda[lam] = measure(frame, scores, lam, truth, split.train, split.test)
    gap = paired_bootstrap(per_user_recall(recs_by_lambda[chosen], truth, 10), per_user_recall(recs_by_lambda[0.0], truth, 10))
    tail_pairs = int(sum(n for label, n, _ in popularity_table(split.train, split.test, {"x": recs_by_lambda[0.0]}) if label.startswith("tail")))

    def row(lam, r):
        flag = " (default)" if lam == chosen else ""
        return (f"| {lam:g}{flag} | {r['recall@10']:.4f} | {r['ndcg@10']:.4f} | {r['head_recall']:.1%} | {r['middle_recall']:.1%} | "
                f"{r['tail_recall']:.1%} | {r['coverage']:.1%} | {r['head_share']:.1%} |")

    lines = ["# Familiar to niche: a popularity control for the ranker", "",
             "The failure analysis found the ranker leans on popular books. `lambda` subtracts a share of each title's standardised log popularity "
             "from the ranker's standardised score within one reader's 200 candidates (`recsys.ranker.debias`). 0 is the ranker as it was.", "",
             f"## Choosing the default ({len(val_truth):,} readers the ranker never trained on)", "",
             f"Rule, fixed before looking: the largest lambda whose recall@10 stays within {1 - KEEP:.0%} of lambda 0.", "",
             "| lambda | recall@10 | niche (bottom 80%) books found in top 20 |", "|---|---|---|"]
    lines += [f"| {lam:g}{' (default)' if lam == chosen else ''} | {validation[lam]['recall@10']:.4f} | {validation[lam]['tail_recall']:.1%} |" for lam in LAMBDAS]
    lines += ["", f"## Test ({len(users):,} readers, scored once)", "",
              "| lambda | recall@10 | ndcg@10 | popular books found (top 1%) | middle (next 19%) | niche (bottom 80%) | catalog coverage@10 | head share@10 |",
              "|---|---|---|---|---|---|---|---|"]
    lines += [row(lam, test[lam]) for lam in LAMBDAS]
    se = 1.96 * np.sqrt(test[0.0]["tail_recall"] * (1 - test[0.0]["tail_recall"]) / max(tail_pairs, 1))
    lines += ["", f"Default lambda {chosen:g} against 0: recall@10 {gap[0]:+.4f} (95% interval {gap[1]:+.4f} to {gap[2]:+.4f}, paired bootstrap over readers). "
              f"The niche column is a share of {tail_pairs:,} hidden (reader, book) pairs; its approximate 95% margin is about ±{se:.1%} (treating pairs as independent).", "",
              "## Reading it", ""]
    best_tail = max(LAMBDAS, key=lambda lam: test[lam]["tail_recall"])
    knn_tail = next(share["x"] for label, _, share in popularity_table(split.train, split.test, {"x": ItemKNN(split.train).recommend(users, 20)}) if label.startswith("tail"))
    lines += [
        f"- At lambda 0 the ranker finds {test[0.0]['tail_recall']:.1%} of niche books; at the default {chosen:g} it finds {test[chosen]['tail_recall']:.1%}; "
        f"the best value in the grid is lambda {best_tail:g} ({test[best_tail]['tail_recall']:.1%}). Plain item-item KNN finds {knn_tail:.1%}, so the control "
        + ("closes that gap." if test[best_tail]["tail_recall"] >= knn_tail else "narrows that gap but does not close it."),
        f"- The cost: recall@10 goes from {test[0.0]['recall@10']:.4f} to {test[chosen]['recall@10']:.4f}, and the share of popular books found falls from "
        f"{test[0.0]['head_recall']:.1%} to {test[chosen]['head_recall']:.1%}.",
        f"- Catalog coverage@10 rises from {test[0.0]['coverage']:.1%} to {test[chosen]['coverage']:.1%} and head share falls from "
        f"{test[0.0]['head_share']:.1%} to {test[chosen]['head_share']:.1%}: readers are shown a wider range of books.",
        "- It is a control, not a free gain: accuracy on the books readers most often picked goes down as niche books go up. The page exposes it as a slider so the reader chooses.",
        "", f"_Generated by `python -m recsys.niche` in {time.time() - started:.0f}s._", ""]
    report = "\n".join(lines)
    (ROOT / "docs" / "niche.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
