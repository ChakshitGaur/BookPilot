"""Fetch well-known books published since 2005 from Open Library.

The reader data is from about 2004, so the model has never seen these. They are searchable, have their own pages and
are matched to readers by author and genre (see Recommender.newer_picks). Run once; it can be stopped and restarted:

    python -m recsys.newbooks fetch --model artifacts/recommender.joblib
    python -m recsys.newbooks build

`fetch` saves what it downloads in artifacts/openlibrary/new/ (not committed); `build` writes data/new_books.csv.gz,
which is committed. Open Library's data is CC0.
"""
import argparse
import gzip
import json
import re
import urllib.parse
from collections import Counter
from pathlib import Path

import pandas as pd

from recsys import openlibrary
from recsys.genres import GENRES, clean_description, genres_for, tidy_subjects

CACHE = openlibrary.CACHE / "new"
OUTPUT = Path("data/new_books.csv.gz")
YEARS = "first_publish_year:[2005 TO 2026] AND language:eng"
FIELDS = "key,title,author_name,first_publish_year,cover_i,number_of_pages_median,ratings_average,ratings_count,readinglog_count,subject"
MIN_SHELVED = 20  # books fewer Open Library readers than this have shelved are left out
TOP_AUTHORS = 500  # newer books by the authors most read in the old data
# the subject tag to ask for, per genre (genres without a useful single tag are covered by the author queries)
SUBJECTS = ["fantasy", "science fiction", "mystery", "thriller", "romance", "horror", "historical fiction", "classics",
            "young adult fiction", "juvenile fiction", "humor", "biography", "history", "science", "religion", "self-help",
            "business", "cooking", "travel", "health", "art", "poetry", "true crime", "fiction", "psychology"]
_OTHER_SCRIPT = re.compile(r"[^\x00-\u024f\u2000-\u206f]")  # a title in another alphabet is a translated record
_JUNK = re.compile(r"box(ed)? set|\bsummary\b|colou?ring book|workbook|sampler|\bcollection set\b|complete (collection|series)|\bomnibus\b|/[^/]+/|\bbooks? \d+ ?- ?\d+\b", re.I)


def queries(authors):
    """(name, Open Library query, how many results) for every list to fetch."""
    wanted = [(f"subject:{s}", f'{YEARS} AND subject:"{s}"', 200) for s in SUBJECTS]
    wanted += [(f"author:{a}", f'{YEARS} AND author:"{a}"', 12) for a in authors]
    return wanted


def top_authors(model_path, count=TOP_AUTHORS):
    """The most-read authors in the reader data."""
    from recsys.service import Recommender
    rec = Recommender.load(model_path)
    reads = Counter()
    for author, readers in zip(rec._authors, rec.popularity):
        if author and '"' not in author and author.lower() not in ("various", "anonymous", "unknown"):
            reads[author] += int(readers)
    return [author for author, _ in reads.most_common(count)]


def fetch(authors, cache=CACHE):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "search.jsonl"
    done = {line.get("query") for line in openlibrary._lines(path)}
    todo = [q for q in queries(authors) if q[0] not in done]
    print(f"new books: {len(todo)} lists to fetch", flush=True)
    openlibrary._end_line(path)
    with open(path, "a", encoding="utf-8") as out:
        for number, (name, query, limit) in enumerate(todo, start=1):
            answer = openlibrary.get_json(openlibrary.SEARCH + "?" + urllib.parse.urlencode(
                {"q": query, "fields": FIELDS, "sort": "readinglog", "limit": limit}))
            if answer is None:
                continue
            docs = [dict(d, subject=(d.get("subject") or [])[:60]) for d in answer.get("docs", [])
                    if d.get("key") and (d.get("readinglog_count") or 0) >= MIN_SHELVED]
            out.write(json.dumps({"query": name, "asked": [], "docs": docs}) + "\n")
            out.flush()
            if number % 50 == 0:
                print(f"new books: {number}/{len(todo)}", flush=True)
    openlibrary.fetch_descriptions(cache)


def build(cache=CACHE, output=OUTPUT):
    """One row per book, most-shelved first."""
    descriptions = {line["key"]: line["description"] for line in openlibrary._lines(cache / "works.jsonl")}
    found = {}
    for line in openlibrary._lines(cache / "search.jsonl"):
        for doc in line["docs"]:
            found.setdefault(doc["key"], doc)
    rows, seen = [], set()
    for key, doc in sorted(found.items(), key=lambda pair: (-(pair[1].get("readinglog_count") or 0), pair[0])):
        title = " ".join(str(doc.get("title") or "").split())
        author = (doc.get("author_name") or [""])[0].strip()
        year = doc.get("first_publish_year")
        same = (re.sub(r"\W+", "", title.lower()), re.sub(r"\W+", "", author.lower()))
        if not title or not author or not year or year < 2005 or len(title) > 150 or ";" in title or _OTHER_SCRIPT.search(title) or _JUNK.search(title) or same in seen:
            continue
        seen.add(same)
        subjects = doc.get("subject") or []
        rating = doc.get("ratings_average")
        rows.append({"title": title, "author": author, "year": int(year), "pages": doc.get("number_of_pages_median"),
                     "cover_id": doc.get("cover_i"), "rating": round(float(rating), 2) if rating else None,
                     "ratings": int(doc.get("ratings_count") or 0), "shelved": int(doc.get("readinglog_count") or 0),
                     "genres": "|".join(genres_for(subjects)), "subjects": "|".join(tidy_subjects(subjects)),
                     "description": clean_description(descriptions.get(key))})
    table = pd.DataFrame(rows, columns=["title", "author", "year", "pages", "cover_id", "rating", "ratings", "shelved",
                                        "genres", "subjects", "description"])
    for column in ("pages", "cover_id"):
        table[column] = table[column].astype("Int64")
    output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output, "wt", encoding="utf-8", newline="") as handle:
        table.to_csv(handle, index=False)
    return table


def load(path=OUTPUT):
    """The saved new books, or None if there is no file."""
    if not Path(path).exists():
        return None
    table = pd.read_csv(path, keep_default_na=False, na_values=[""], dtype={"title": str, "author": str, "genres": str, "subjects": str, "description": str})
    table["genres"] = table["genres"].fillna("")
    table["subjects"] = table["subjects"].fillna("")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=["fetch", "build"])
    parser.add_argument("--model", default="artifacts/recommender.joblib")
    args = parser.parse_args()
    if args.action == "fetch":
        fetch(top_authors(args.model))
    else:
        table = build()
        print(f"{len(table)} books; {table['description'].notna().sum()} with a description -> {OUTPUT}")
