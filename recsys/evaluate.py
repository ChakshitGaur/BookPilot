"""Score every model on the same hidden books and write the shared results table.

Run:  python -m recsys.evaluate        (writes docs/results.md)

Later phases add their model to `models()`; the table, the split and the metrics stay
the same, so every row is comparable.
"""
import time

from recsys.baseline import CosineV0, ItemKNN, recommend_popular, recommend_random
from recsys.data import ROOT, item_metadata, load_books
from recsys.metrics import coverage, evaluate, head_items, head_share, truth_by_user
from recsys.pipeline import MIN_ITEM, MIN_USER, SEED, prepare
from recsys.ranker import Stage2
from recsys.retrieval import StageOne

K = 20
COLUMNS = ("recall@10", "ndcg@10", "hit_rate@10", "recall@20", "ndcg@20")


def models(train):
    """name -> function(users, k) returning {user: [titles, best first]}."""
    cosine_v0 = CosineV0(train)
    item_knn = ItemKNN(train)
    stage_one = StageOne(train)
    two_stage = Stage2(train, item_metadata(load_books()))
    return {
        "Random": lambda users, k: recommend_random(train, users, k),
        "Popularity": lambda users, k: recommend_popular(train, users, k),
        "Original BookPilot (cosine v0)": lambda users, k: cosine_v0.recommend(train, users, k),
        "Item-item KNN (all data)": item_knn.recommend,
        "Stage 1 blend (top 10 of its candidates)": stage_one.recommend,
        "Two-stage (stage 1 + ranker)": two_stage.recommend,
    }


def score(recs, truth, catalog_size, head):
    row = evaluate(recs, truth, ks=(10, 20))
    row["coverage@10"] = coverage(recs, catalog_size, 10)
    row["head_share@10"] = head_share(recs, head, 10)
    row["answered"] = sum(bool(recs.get(user)) for user in truth) / len(truth)
    return row


def run(split):
    truth = truth_by_user(split.test)
    users = list(truth)
    catalog = split.train["item"].nunique()
    head = head_items(split.train)
    rows = {}
    for name, recommend in models(split.train).items():
        started = time.time()
        rows[name] = score(recommend(users, K), truth, catalog, head)
        rows[name]["seconds"] = time.time() - started
    hidden_head = split.test["item"].isin(head).mean()
    return rows, {"readers": len(users), "catalog": catalog, "head": len(head), "hidden_head": hidden_head}


def to_markdown(rows, info):
    header = ["Model", "recall@10", "ndcg@10", "hit rate@10", "recall@20", "ndcg@20", "catalog coverage@10", "head share@10", "readers answered"]
    out = ["# Results", "",
           f"{info['readers']:,} readers, 20% of each reader's books hidden (seed {SEED}); {info['catalog']:,} titles; "
           f"{MIN_USER}-core (readers with at least {MIN_USER} interactions, titles with at least {MIN_ITEM}). "
           "Higher is better for every column except head share.", "",
           "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name, r in rows.items():
        cells = [f"{r[c]:.4f}" for c in COLUMNS[:3]] + [f"{r[c]:.4f}" for c in COLUMNS[3:]]
        cells += [f"{r['coverage@10']:.1%}", f"{r['head_share@10']:.1%}", f"{r['answered']:.1%}"]
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    out += ["",
            "How to read the extra columns:",
            f"- **Catalog coverage@10**: share of all {info['catalog']:,} titles that appear in at least one reader's top 10. Low means the same few books are shown to everyone.",
            f"- **Head share@10**: share of recommended slots filled by the {info['head']} most popular titles (the top 1%). "
            f"For comparison, {info['hidden_head']:.1%} of the books readers actually picked are in that group, so a model far above that is leaning on popularity.",
            "- **Readers answered**: share of readers who got at least one recommendation; a reader with none scores 0.",
            "",
            "A reader's score is the mean over all test readers. Hidden books are chosen at random per reader because the data has no timestamps.",
            ""]
    return "\n".join(out)


def main():
    split = prepare()
    rows, info = run(split)
    report = to_markdown(rows, info)
    (ROOT / "docs" / "results.md").write_text(report, encoding="utf-8")
    print(report)
    for name, r in rows.items():
        print(f"{name}: {r['seconds']:.0f}s")


if __name__ == "__main__":
    main()
