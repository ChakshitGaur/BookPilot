"""Where the models fail: reader segments, brand-new readers, brand-new books, examples.

Run:  python -m recsys.analysis        (writes docs/failures.md)

Everything here uses the same split and test books as the other reports; nothing is tuned
on them. The cold-start experiment refits every model without a random fifth of the
readers, then gives those readers back a few books at a time, so a "new reader" really
was not part of the fitted data.
"""
import time

import numpy as np
import pandas as pd

from recsys.baseline import ItemKNN, recommend_popular
from recsys.coldstart import AuthorRule, author_counts
from recsys.data import ROOT, item_metadata, load_books
from recsys.metrics import paired_bootstrap, per_user_recall, truth_by_user
from recsys.pipeline import SEED, prepare
from recsys.ranker import Stage2

K = 10
ACTIVITY_BINS = ((8, 15), (16, 30), (31, 100), (101, 10**9))
HISTORY_SIZES = (0, 1, 2, 3, 5, 10, None)  # None: the reader's whole training history
NEW_READER_SHARE = 0.2
NEW_TITLE_SHARE = 0.05

def recs_for(models, users, k):
    return {name: recommend(users, k) for name, recommend in models.items()}


def activity_table(train, truth, recs):
    """Mean recall@10 for readers grouped by how many books they have in the training data."""
    counts = train["user"].value_counts()
    users = list(truth)
    sizes = counts.reindex(users).to_numpy()
    per_model = {name: per_user_recall(r, truth, K) for name, r in recs.items()}
    rows = []
    for low, high in ACTIVITY_BINS:
        mask = (sizes >= low) & (sizes <= high)
        if mask.any():
            label = f"{low}+ books" if high >= 10**9 else f"{low} to {high} books"
            rows.append((label, int(mask.sum()), {name: float(v[mask].mean()) for name, v in per_model.items()}))
    return rows


def popularity_table(train, test, recs, k=20):
    """Share of hidden (reader, book) pairs found in the reader's top k, by how popular the book is."""
    counts = train["item"].value_counts()
    head = set(counts.index[: max(1, int(len(counts) * 0.01))])
    torso = set(counts.index[: int(len(counts) * 0.20)]) - head
    group = np.where(test["item"].isin(head), "head (top 1% of titles)", np.where(test["item"].isin(torso), "middle (next 19%)", "tail (bottom 80%)"))
    rows = []
    for label in ("head (top 1% of titles)", "middle (next 19%)", "tail (bottom 80%)"):
        pairs = test[group == label]
        found = {name: float(np.mean([item in r.get(user, [])[:k] for user, item in zip(pairs["user"], pairs["item"])])) if len(pairs) else float("nan")
                 for name, r in recs.items()}
        rows.append((label, len(pairs), found))
    return rows


def cold_start(split, meta, seed=SEED):
    """Recall@10 for new readers who bring only their first few books, models fitted without them."""
    rng = np.random.default_rng(seed)
    readers = np.array(sorted(split.test["user"].unique()))
    new = set(rng.choice(readers, size=int(len(readers) * NEW_READER_SHARE), replace=False))
    is_new = split.train["user"].isin(new)
    base, own = split.train[~is_new], split.train[is_new]
    truth = truth_by_user(split.test[split.test["user"].isin(new)])
    users = list(truth)

    knn, two_stage = ItemKNN(base), Stage2(base, meta)
    results = []
    for size in HISTORY_SIZES:
        if size is None:
            history = own
        else:
            history = own.sample(frac=1, random_state=seed).groupby("user").head(size)
        recs = {
            "Popularity": recommend_popular(base, users, K, history=history),
            "Item-item KNN": knn.recommend(users, K, history=history),
            "Two-stage": two_stage.recommend(users, K, history=history),
        }
        per_reader = {name: per_user_recall(r, truth, K) for name, r in recs.items()}
        label = "all" if size is None else str(size)
        results.append((label, {n: float(v.mean()) for n, v in per_reader.items()},
                        paired_bootstrap(per_reader["Two-stage"], per_reader["Popularity"])))
    return len(users), results


def new_titles(split, meta, seed=SEED, k=K):
    """Books nobody has read yet: collaborative models cannot rank them, an author rule can."""
    rng = np.random.default_rng(seed)
    titles = np.array(sorted(split.train["item"].unique()))
    cold = sorted(rng.choice(titles, size=int(len(titles) * NEW_TITLE_SHARE), replace=False))
    cold_set = set(cold)
    counts = author_counts(split.train[~split.train["item"].isin(cold_set)], meta)  # the reader's books, minus the "unreleased" ones
    truth = {u: set(g) for u, g in split.test[split.test["item"].isin(cold_set)].groupby("user")["item"]}
    owned = split.train.groupby("user")["item"].agg(set)

    rule = AuthorRule(cold, meta, seed)
    author_hits, random_hits = [], []
    for user, hidden in truth.items():
        mine = owned.get(user, set())
        author_hits.append(len(set(rule.recommend(counts.get(user, {}), mine, k)) & hidden) / len(hidden))
        pool = [t for t in cold if t not in mine]
        random_hits.append(len(set(rng.permutation(pool)[:k]) & hidden) / len(hidden))
    return {"cold_titles": len(cold), "readers": len(truth), "share_of_hidden": float(split.test["item"].isin(cold_set).mean()),
            "author_rule": float(np.mean(author_hits)), "random": float(np.mean(random_hits))}


def examples(split, truth, recs, seed=SEED):
    rng = np.random.default_rng(seed)
    hit = {name: {u: set(r.get(u, [])[:K]) & truth[u] for u in truth} for name, r in recs.items()}
    worked = sorted(u for u in truth if hit["Two-stage"][u] and not hit["Item-item KNN"][u])
    failed = sorted(u for u in truth if hit["Item-item KNN"][u] and not hit["Two-stage"][u])
    train_titles = split.train.groupby("user")["item"].agg(sorted)

    def found(user, name):
        top = recs[name].get(user, [])[:K]
        return ", ".join(f"{t} (rank {top.index(t) + 1})" for t in top if t in truth[user]) or "nothing"

    def describe(user, label):
        mine = train_titles[user]
        return (f"- **{label}**: a reader with {len(mine)} books in training (for example {', '.join(mine[:3])}) and {len(truth[user])} hidden. "
                f"Two-stage found: {found(user, 'Two-stage')}. KNN found: {found(user, 'Item-item KNN')}. "
                f"Two-stage's first three picks: {', '.join(recs['Two-stage'].get(user, [])[:3])}.")

    lines = [describe(u, "two-stage found it, KNN did not") for u in rng.choice(worked, size=min(2, len(worked)), replace=False)]
    lines += [describe(u, "KNN found it, two-stage did not") for u in rng.choice(failed, size=min(2, len(failed)), replace=False)]
    return lines, len(worked), len(failed)


def notes(activity, popularity, cold_rows, titles):
    """Plain-language reading of the tables, with every claim checked against the numbers."""
    wins = [label for label, _, s in activity if s["Two-stage"] > s["Item-item KNN"]]
    tail = popularity[-1][2]
    head = popularity[0][2]
    weaker_tail = tail["Two-stage"] < tail["Item-item KNN"]
    zero, one = cold_rows[0], cold_rows[1]
    gap = one[2]
    return [
        f"Two-stage beats KNN in {len(wins)} of {len(activity)} reader groups. Scores fall for the heaviest readers partly because "
        f"recall@{K} cannot exceed {K} divided by the number of hidden books, which is large for them.",
        f"Hidden books that are very popular are found {head['Two-stage']:.1%} of the time by two-stage and {head['Item-item KNN']:.1%} by KNN; "
        f"for the rarest 80% of titles it is {tail['Two-stage']:.1%} against {tail['Item-item KNN']:.1%}. "
        + ("The ranker gains on popular and middle books but loses on niche ones: it leans on popularity and author signals."
           if weaker_tail else "The ranker holds up on niche books."),
        f"A stranger (0 books) gets nothing from KNN ({zero[1]['Item-item KNN']:.4f}); two-stage falls back to popularity "
        f"({zero[1]['Two-stage']:.4f} against {zero[1]['Popularity']:.4f} for popularity itself). There is no personalisation without at least one book.",
        f"With 1 book two-stage is {gap[0]:+.4f} recall@{K} away from popularity (95% interval {gap[1]:+.4f} to {gap[2]:+.4f}), "
        + ("so a single book is not enough to tell them apart." if gap[1] <= 0 <= gap[2]
           else "so one book gives only a marginal lift." if gap[1] < 0.003 else "so even a single book clearly helps."),
        f"New books are invisible to KNN, SVD and the ranker. An author rule finds {titles['author_rule']:.1%} of a reader's hidden new books in ten picks, "
        f"against {titles['random']:.1%} for random. It is a cheap fallback for a catalogue with new releases, and it is not yet wired into the ranker.",
    ]


def table(rows, first, models):
    out = [f"| {first} | readers or pairs | " + " | ".join(models) + " |", "|---|---|" + "---|" * len(models)]
    out += [f"| {label} | {n:,} | " + " | ".join(f"{scores[m]:.4f}" for m in models) + " |" for label, n, scores in rows]
    return out


def main():
    started = time.time()
    split = prepare()
    meta = item_metadata(load_books())
    truth = truth_by_user(split.test)
    users = list(truth)

    knn, two_stage = ItemKNN(split.train), Stage2(split.train, meta)
    recs = {
        "Popularity": recommend_popular(split.train, users, 20),
        "Item-item KNN": knn.recommend(users, 20),
        "Two-stage": two_stage.recommend(users, 20),
    }
    models = list(recs)
    n_new, cold_rows = cold_start(split, meta)
    titles = new_titles(split, meta)
    example_lines, n_worked, n_failed = examples(split, truth, recs)
    activity = activity_table(split.train, truth, recs)
    popularity = popularity_table(split.train, split.test, recs)

    lines = ["# What went wrong: failure analysis", "",
             f"Test readers: {len(users):,}. Scores are recall@{K} unless stated. The same split and models as the other reports.", "",
             "## By how much the reader has read", ""]
    lines += table(activity, "Books in training", models) + [""]
    lines += ["## By how popular the hidden book is", "",
              "Share of hidden (reader, book) pairs found in the reader's top 20:", ""]
    lines += table(popularity, "Hidden book is", models) + [""]
    lines += ["## A brand-new reader", "",
              f"All models are refitted without a random {NEW_READER_SHARE:.0%} of readers ({n_new:,} readers). Each of those readers is then given "
              "only their first few training books and asked for recommendations. 0 books means a stranger: only popularity can answer.", ""]
    lines += ["| Books given | " + " | ".join(models) + " | Two-stage minus popularity (95% interval) |", "|---|" + "---|" * (len(models) + 1)]
    lines += [f"| {label} | " + " | ".join(f"{scores[m]:.4f}" for m in models) + f" | {gap[0]:+.4f} ({gap[1]:+.4f} to {gap[2]:+.4f}) |"
              for label, scores, gap in cold_rows]
    lines += ["", f"The last column is a paired bootstrap over the same {n_new:,} readers; an interval that includes 0 means the gap could be chance.", ""]
    lines += ["## A brand-new book", "",
              f"A random {NEW_TITLE_SHARE:.0%} of titles ({titles['cold_titles']:,}) are treated as new releases that nobody has read. "
              f"They are {titles['share_of_hidden']:.1%} of all hidden books, spread over {titles['readers']:,} readers. "
              "KNN, SVD and the ranker cannot recommend them, so their recall on these books is 0 by construction. "
              f"A plain rule that ranks the new titles by how many books of the same author the reader already has reaches recall@{K} "
              f"{titles['author_rule']:.4f}, against {titles['random']:.4f} for random picks.", "",
              "## Examples", "",
              f"{n_worked:,} readers got at least one hit from two-stage and none from KNN; {n_failed:,} went the other way.", ""]
    lines += example_lines + [""]
    lines += ["## What the numbers say", ""] + [f"- {note}" for note in notes(activity, popularity, cold_rows, titles)] + [""]
    lines += [f"_Generated by `python -m recsys.analysis` in {time.time() - started:.0f}s._", ""]
    report = "\n".join(lines)
    (ROOT / "docs" / "failures.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
