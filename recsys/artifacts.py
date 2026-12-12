"""Train the recommender on every interaction and save it for the API.

Run:  python -m recsys.artifacts [--root .] [--out artifacts]

Writes recommender.joblib and manifest.json. Takes a few minutes: it fits the candidate
scorers and the ranking model. The files are build outputs and are not committed.
"""
import argparse
import json
import platform
import time
from pathlib import Path

from recsys import newbooks, openlibrary
from recsys.data import ROOT, build_interactions, extra_titles, item_metadata, k_core, load_books, load_ratings
from recsys.pipeline import MIN_ITEM, MIN_USER
from recsys.service import Recommender


def build(root=ROOT, out="artifacts"):
    started = time.time()
    books = load_books(root)
    everything = build_interactions(books, load_ratings(root))
    interactions = k_core(everything, MIN_USER, MIN_ITEM)
    meta = item_metadata(books)
    enrich = openlibrary.load(Path(root) / "data" / "enrichment.csv.gz")  # genres and descriptions, if the file is there
    new = newbooks.load(Path(root) / "data" / "new_books.csv.gz")  # books published since the reader data ends
    recommender = Recommender.fit(interactions, meta, extra_titles(everything, meta, interactions["item"].unique()), enrich, new)
    out = Path(out)
    recommender.save(out / "recommender.joblib")
    manifest = {
        "readers": int(interactions["user"].nunique()), "titles": int(interactions["item"].nunique()),
        "interactions": len(interactions), "other_titles": len(recommender.extra), "enriched_titles": len(recommender.enrich.index.intersection(recommender.items)), "newer_books": len(recommender._new_titles), "python": platform.python_version(), "seconds": round(time.time() - started),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=str(ROOT), help="folder with Books.csv and Ratings.csv")
    parser.add_argument("--out", default="artifacts")
    args = parser.parse_args()
    print(build(Path(args.root), args.out))
