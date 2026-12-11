"""Tune stage 1 on a validation split, then score it once on the real test books.

Run:  python -m recsys.stage1        (writes docs/stage1.md)

The test books are never used to choose anything. Settings are picked on a second
hold-out cut from the *training* data alone, then refitted on all training data.
The measure that matters for stage 1 is candidate recall: how often a hidden book is
somewhere in the reader's 200 candidates, because stage 2 can only reorder what it is given.
"""
import itertools
import time

from recsys.data import ROOT
from recsys.metrics import evaluate, truth_by_user
from recsys.pipeline import SEED, prepare
from recsys.retrieval import CONFIG, StageOne
from recsys.split import holdout_split

N = 200  # candidates per reader
KNN_GRID = (50, 100, 200, 400)
SVD_GRID = (8, 16, 32, 64, 128)
BLEND_SVD = (0.0, 0.5, 1.0, 2.0)
BLEND_POP = (0.0, 0.3, 1.0, 2.0)
NOTES = (
    "The grid ends at 400 neighbours, SVD weight 2.0 and popularity weight 2.0, and the best blends sit near those edges. "
    "The top settings differ by less than 0.01 recall@200, so read them as a plateau, not a sharp optimum.",
    "A first run with a narrower grid chose different settings (200 neighbours, SVD weight 1.0, popularity weight 0.3), "
    "which scored recall@200 0.2748 on the test books against 0.2658 here. The settings were kept as chosen by validation "
    "under the wider grid; the test books were not used to pick between them.",
    "The blend is tuned for recall@200, so its own top 10 is worse than KNN alone. Putting the right books at the top is stage 2's job.",
)


def measure(train, truth, **kwargs):
    started = time.time()
    model = StageOne(train, **kwargs)
    recs = model.recommend(list(truth), N)
    scores = evaluate(recs, truth, ks=(10, N))
    scores["seconds"] = time.time() - started
    return scores


def pick(rows):
    """Best by candidate recall, then by recall@10."""
    return max(rows, key=lambda item: (round(item[1][f"recall@{N}"], 4), item[1]["recall@10"]))


def table(rows, label):
    out = [f"| {label} | recall@10 | recall@{N} | hit rate@{N} |", "|---|---|---|---|"]
    out += [f"| {name} | {s['recall@10']:.4f} | {s[f'recall@{N}']:.4f} | {s[f'hit_rate@{N}']:.1%} |" for name, s in rows]
    return out


def main():
    split = prepare()
    inner = holdout_split(split.train, min_interactions=8, seed=SEED + 1)
    val_truth = truth_by_user(inner.test)

    knn_rows = [(f"{n} neighbours", measure(inner.train, val_truth, weights={"knn": 1.0}, neighbours=n)) for n in KNN_GRID]
    svd_rows = [(f"{c} components", measure(inner.train, val_truth, weights={"svd": 1.0}, components=c)) for c in SVD_GRID]
    best_n = int(pick(knn_rows)[0].split()[0])
    best_c = int(pick(svd_rows)[0].split()[0])

    blend_rows = []
    for w_svd, w_pop in itertools.product(BLEND_SVD, BLEND_POP):
        weights = {"knn": 1.0, "svd": w_svd, "pop": w_pop}
        blend_rows.append(((w_svd, w_pop), measure(inner.train, val_truth, neighbours=best_n, components=best_c, weights=weights)))
    (best_svd, best_pop), _ = pick(blend_rows)
    chosen = {"neighbours": best_n, "components": best_c, "weights": {"knn": 1.0, "svd": best_svd, "pop": best_pop}}

    test_truth = truth_by_user(split.test)
    parts = [
        ("KNN alone", {"weights": {"knn": 1.0}, "neighbours": best_n}),
        ("SVD alone", {"weights": {"svd": 1.0}, "components": best_c}),
        ("Popularity alone", {"weights": {"pop": 1.0}}),
        ("**Stage 1 blend**", chosen),
    ]
    test_rows = [(name, measure(split.train, test_truth, **kw)) for name, kw in parts]

    lines = ["# Stage 1: candidate retrieval", "",
             f"Goal: put as many of a reader's hidden books as possible among {N} candidates. "
             f"Settings were chosen on a validation split cut from the training data ({len(val_truth):,} readers); "
             f"the final table below is the first and only time the real test books ({len(test_truth):,} readers) are used.", "",
             "## Validation (choosing settings)", ""]
    lines += table(knn_rows, "KNN neighbours") + [""]
    lines += table(svd_rows, "SVD components") + [""]
    lines += table([(f"SVD weight {a}, popularity weight {b}", s) for (a, b), s in blend_rows], "Blend (KNN weight 1)") + [""]
    lines += [f"Chosen: {chosen}", ""]
    if chosen != CONFIG:
        print(f"WARNING: retrieval.CONFIG is {CONFIG}; update it to the chosen settings.")
    lines += ["## Test (final)", ""] + table(test_rows, "Retriever") + [""]
    lines += [f"Time for one retriever including fitting, over {len(test_truth):,} readers: "
              + ", ".join(f"{name.strip('*')} {s['seconds']:.0f}s" for name, s in test_rows) + ".", "",
              f"Reading it: recall@{N} is the ceiling for stage 2. If the blend finds a hidden book for "
              f"{test_rows[-1][1][f'hit_rate@{N}']:.0%} of readers, the ranker cannot help the other "
              f"{1 - test_rows[-1][1][f'hit_rate@{N}']:.0%}.", "", "## Notes", ""] + [f"- {note}" for note in NOTES] + [""]
    report = "\n".join(lines)
    (ROOT / "docs" / "stage1.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
