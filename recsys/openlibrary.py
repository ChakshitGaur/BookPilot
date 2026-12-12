"""Fetch subjects, page counts and descriptions from Open Library for the books the model knows.

Run once (needs internet; about 600 batched requests, at most two a second; it can be stopped and restarted):

    python -m recsys.openlibrary fetch --model artifacts/recommender.joblib
    python -m recsys.openlibrary build --model artifacts/recommender.joblib

`fetch` keeps everything it downloads in artifacts/openlibrary/ (not committed). `build` turns that into
data/enrichment.csv.gz, a small file that is committed, so the model can be rebuilt without the internet.
Open Library's data is released into the public domain (CC0). Only a generic client name is sent.
"""
import argparse
import gzip
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from recsys.genres import clean_description, genres_for, tidy_subjects

SEARCH = "https://openlibrary.org/search.json"
USER_AGENT = "BookPilot/1.0 (a small open-source book recommender demo)"
BATCH = 40  # ISBNs per search request
WORKS_BATCH = 50  # works per request for descriptions
PAUSE = 0.5  # seconds between any two requests, so at most two a second in total
CACHE = Path("artifacts/openlibrary")
OUTPUT = Path("data/enrichment.csv.gz")


_last = [0.0]


def _wait():
    """At least `PAUSE` seconds between the start of two requests."""
    time.sleep(max(0.0, _last[0] + PAUSE - time.monotonic()))
    _last[0] = time.monotonic()


def get_json(url, tries=6):
    for attempt in range(tries):
        _wait()
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            if error.code not in (429, 500, 502, 503, 504):
                raise
            time.sleep(min(60, 5 * 2 ** attempt))
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(min(60, 5 * 2 ** attempt))
    return None


def _lines(path):
    if not Path(path).exists():
        return []
    found = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                found.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # empty, or cut off when a run was stopped: fetched again
    return found


def _end_line(path):
    """Put the next record on its own line if the file ends partway through one."""
    if path.exists() and path.stat().st_size:
        with open(path, "rb+") as handle:
            handle.seek(-1, 2)
            if handle.read(1) != b"\n":
                handle.write(b"\n")


def fetch_search(meta, cache=CACHE):
    """Subjects and page counts for every ISBN in `meta`, 40 at a time. Skips what is already saved."""
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "search.jsonl"
    done = {isbn for line in _lines(path) for isbn in line["asked"]}
    todo = [isbn for isbn in meta["isbn"] if re.fullmatch(r"\d{9}[\dX]", str(isbn)) and isbn not in done]
    print(f"search: {len(todo)} ISBNs to look up", flush=True)
    _end_line(path)
    with open(path, "a", encoding="utf-8") as out:
        for start in range(0, len(todo), BATCH):
            asked = todo[start:start + BATCH]
            query = " OR ".join("isbn:" + isbn for isbn in asked)
            answer = get_json(SEARCH + "?" + urllib.parse.urlencode({
                "q": query, "fields": "key,isbn,subject,number_of_pages_median", "limit": 100}))
            if answer is None:
                continue  # not saved, so the next run tries again
            wanted = set(asked)
            docs = [{"key": d["key"], "isbn": sorted(set(d.get("isbn", [])) & wanted), "subject": (d.get("subject") or [])[:60],
                     "pages": d.get("number_of_pages_median")} for d in answer.get("docs", []) if d.get("key")]
            out.write(json.dumps({"asked": asked, "docs": docs}) + "\n")
            out.flush()
            if (start // BATCH) % 20 == 0:
                print(f"search: {start + len(asked)}/{len(todo)}", flush=True)


def fetch_descriptions(cache=CACHE):
    """The description of every work found by `fetch_search`, 50 works per request. Skips what is already saved.

    A last line cut off by a stopped run is ignored by the next one, so the download can be interrupted at any time.
    """
    path = cache / "works.jsonl"
    done = {line["key"] for line in _lines(path)}
    found = dict.fromkeys(doc["key"] for line in _lines(cache / "search.jsonl") for doc in line["docs"])
    todo = [key for key in found if key not in done]
    print(f"descriptions: {len(todo)} works to fetch", flush=True)
    _end_line(path)
    with open(path, "a", encoding="utf-8") as out:
        for start in range(0, len(todo), WORKS_BATCH):
            asked = todo[start:start + WORKS_BATCH]
            answer = get_json(SEARCH + "?" + urllib.parse.urlencode({
                "q": " OR ".join("key:" + key for key in asked), "fields": "key,description", "limit": len(asked)}))
            if answer is None:
                continue  # not saved, so the next run tries again
            texts = {d.get("key"): d.get("description") for d in answer.get("docs", [])}
            for key in asked:
                text = texts.get(key)
                if isinstance(text, dict):
                    text = text.get("value")
                elif isinstance(text, list):
                    text = text[0] if text else None
                out.write(json.dumps({"key": key, "description": text if isinstance(text, str) else None}) + "\n")
            out.flush()
            if (start // WORKS_BATCH) % 20 == 0:
                print(f"descriptions: {start + len(asked)}/{len(todo)}", flush=True)


def build(meta, cache=CACHE, output=OUTPUT):
    """One row per title: genres, subjects, page count and description, from what `fetch` saved."""
    by_isbn, pages = {}, {}
    for line in _lines(cache / "search.jsonl"):
        for doc in line["docs"]:
            for isbn in doc["isbn"]:
                by_isbn.setdefault(isbn, doc)
    descriptions = {line["key"]: line["description"] for line in _lines(cache / "works.jsonl")}
    rows = []
    for title, isbn in zip(meta.index, meta["isbn"]):
        doc = by_isbn.get(isbn)
        if doc is None:
            continue
        subjects = doc["subject"]
        genres = genres_for(subjects)
        description = clean_description(descriptions.get(doc["key"]))
        pages_count = doc.get("pages")
        if not (genres or description or pages_count):
            continue
        rows.append({"title": title, "work": doc["key"], "genres": "|".join(genres), "subjects": "|".join(tidy_subjects(subjects)),
                     "pages": int(pages_count) if pages_count else None, "description": description})
    table = pd.DataFrame(rows, columns=["title", "work", "genres", "subjects", "pages", "description"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output, "wt", encoding="utf-8", newline="") as handle:
        table.to_csv(handle, index=False)
    return table


def load(path=OUTPUT):
    """The saved enrichment, indexed by title, or None if there is no file."""
    if not Path(path).exists():
        return None
    table = pd.read_csv(path, keep_default_na=False, na_values=[""], dtype={"genres": str, "subjects": str, "description": str})
    table["genres"] = table["genres"].fillna("")
    table["subjects"] = table["subjects"].fillna("")
    return table.drop_duplicates("title").set_index("title")


def _model_meta(model_path):
    """ISBN per ranked title, from the saved model."""
    from recsys.service import Recommender  # imported here: fetching needs nothing else from the project
    rec = Recommender.load(model_path)
    meta = rec.meta.reindex(rec.items)
    return meta[meta["isbn"].fillna("") != ""]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=["fetch", "build"])
    parser.add_argument("--model", default="artifacts/recommender.joblib")
    args = parser.parse_args()
    books = _model_meta(args.model)
    if args.action == "fetch":
        fetch_search(books)
        fetch_descriptions()
    else:
        table = build(books)
        print(f"{len(table)} of {len(books)} titles enriched; {table['description'].notna().sum()} with a description -> {OUTPUT}")
