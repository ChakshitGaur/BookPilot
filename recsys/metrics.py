"""Ranking metrics with binary relevance: a recommended book is a hit if it was held out."""
import math


def truth_by_user(test):
    return {user: set(items) for user, items in test.groupby("user")["item"]}


def _ndcg(recommended, relevant, k):
    gain = sum(1 / math.log2(rank + 2) for rank, item in enumerate(recommended[:k]) if item in relevant)
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(k, len(relevant))))
    return gain / ideal


def evaluate(recs, truth, ks=(10, 20)):
    """Mean over every user in `truth`; a user with no recommendations scores 0.

    recall@k = hits in the top k / books held out; hit_rate@k = share of users with >= 1 hit.
    """
    scores = {}
    for k in ks:
        recall = ndcg = hit = 0.0
        for user, relevant in truth.items():
            top = recs.get(user, [])[:k]
            hits = sum(item in relevant for item in top)
            recall += hits / len(relevant)
            hit += hits > 0
            ndcg += _ndcg(top, relevant, k)
        n = len(truth)
        scores[f"recall@{k}"] = recall / n
        scores[f"ndcg@{k}"] = ndcg / n
        scores[f"hit_rate@{k}"] = hit / n
    return scores
