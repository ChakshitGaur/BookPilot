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

from recsys.data import ROOT, build_interactions, item_metadata, k_core, load_books, load_ratings
from recsys.pipeline import MIN_ITEM, MIN_USER
from recsys.service import Recommender


def build(root=ROOT, out="artifacts"):
    started = time.time()
    books = load_books(root)
    interactions = k_core(build_interactions(books, load_ratings(root)), MIN_USER, MIN_ITEM)
    recommender = Recommender.fit(interactions, item_metadata(books))
    out = Path(out)
    recommender.save(out / "recommender.joblib")
    manifest = {
        "readers": int(interactions["user"].nunique()), "titles": int(interactions["item"].nunique()),
        "interactions": len(interactions), "python": platform.python_version(), "seconds": round(time.time() - started),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=str(ROOT), help="folder with Books.csv and Ratings.csv")
    parser.add_argument("--out", default="artifacts")
    args = parser.parse_args()
    print(build(Path(args.root), args.out))
