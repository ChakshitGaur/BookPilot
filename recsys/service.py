"""Serving: one object that answers recommendation requests from a saved model."""
import difflib
import re
import threading
from collections import Counter
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from recsys.ranker import NEW_READER, Stage2

GUEST = NEW_READER  # reader id used for someone who only sends a list of titles; real ids are positive
PRECOMPUTED = 50  # recommendations kept ready for every known reader (the API allows k up to 50)
NICHE_MAX = 1.0  # the "niche" control runs from 0 to 1; 1 means lambda 1.0, the top of the range measured in docs/niche.md
COVER = "https://covers.openlibrary.org/b/isbn/{}-L.jpg?default=false"  # a cover found by ISBN; the page falls back to a tile if it is missing


def _letters(text):
    return re.sub(r"[^\w]+", "", text.lower())


def _plain(title):
    """A title with edition notes in brackets removed, lower-cased, punctuation reduced to single spaces (colons kept)."""
    title = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", title.lower())
    return re.sub(r"[^\w:]+", " ", title).strip()


def _without_article(text):
    return re.sub(r"^(the|a|an) ", "", text)


def edition_groups(info):
    """Which titles are the same book in another edition: {title: (key, author key)}.

    Titles match when they are the same once edition notes in brackets, capitals, punctuation and a leading "The" are
    ignored, for the same author. A subtitle after a colon is also ignored, but only when the title without it exists
    for that author ("The Hobbit: or There and Back Again" joins "The Hobbit"); that keeps series such as
    "Dragonlance Chronicles: Dragons of Autumn Twilight" and "...: Dragons of Winter Night" apart.
    Translations are not matched: a different title is a different title here.
    """
    full = {title: _without_article(" ".join(_plain(title).replace(":", " ").split())) for title in info}
    author = {title: _letters(record["author"] or "") for title, record in info.items()}
    known = {(full[title], author[title]) for title in info}
    groups = {}
    for title in info:
        cut = _without_article(" ".join(_plain(title).split(":")[0].split()))
        use_cut = author[title] and cut and (cut, author[title]) in known
        groups[title] = ((cut if use_cut else full[title]), author[title])
    return groups


class Recommender:
    def __init__(self, model, meta, precomputed=None, extra=None, enrich=None):
        self.model, self.meta = model, meta
        self.precomputed = precomputed  # {reader: top titles}; None means compute on request
        self.extra = extra if extra is not None else pd.DataFrame(columns=["author", "year", "isbn", "readers", "rated", "rating"])
        # genres, subjects, page count and description from Open Library (see recsys/openlibrary.py); may be missing
        self.enrich = enrich if enrich is not None else pd.DataFrame(columns=["genres", "subjects", "pages", "description"])
        inter = model.stage_one.inter
        self.items = inter.items
        self.readers = set(inter.users)
        self.popularity = np.asarray(inter.matrix.sum(axis=0)).ravel()
        self._lowered = [title.lower() for title in self.items]
        self._authors = meta["author"].reindex(self.items).fillna("").to_numpy(object)
        stats = model.store.items.reindex(self.items)
        self._mean_rating = stats["i_mean_rating"].to_numpy()  # average of the real scores (1 to 10), not the 0 "no score" entries
        self._scored = stats["i_explicit"].to_numpy()  # how many real scores each title has
        self._similarity = next(scorer for name, scorer, _ in model.stage_one.parts if name == "knn").similarity
        self._build_book_table()
        self._group = edition_groups(self._info)
        self._ranked_edition = {}  # for each book, its most-read title among the ranked ones
        for position in np.argsort(-self.popularity, kind="stable"):
            self._ranked_edition.setdefault(self._group[self.items[position]], self.items[position])
        self._genres = {title: tuple(text.split("|")) for title, text in self.enrich["genres"].items() if isinstance(text, str) and text}
        self._by_genre = {}
        for position, title in enumerate(self.items):
            for genre in self._genres.get(title, ()):
                self._by_genre.setdefault(genre, []).append(position)
        self.genre_list = [genre for genre, positions in sorted(self._by_genre.items(), key=lambda pair: -len(pair[1])) if len(positions) >= 25]
        self._lock = threading.Lock()  # one request at a time keeps the shared model objects safe
        self._history_cache = lru_cache(maxsize=2048)(self._history_titles)
        self._similar_cache = lru_cache(maxsize=2048)(self._similar_books)
        self.suggest = lru_cache(maxsize=4096)(self.suggest)

    def _build_book_table(self):
        """One record per title the service knows: the ranked catalogue plus titles the model cannot rank."""
        catalog = pd.DataFrame({
            "author": self._authors, "year": self.meta["year"].reindex(self.items).to_numpy(),
            "isbn": self.meta["isbn"].reindex(self.items).fillna("").to_numpy() if "isbn" in self.meta else "",
            "readers": self.popularity, "rated": self._scored, "rating": self._mean_rating, "in_model": True}, index=self.items)
        other = self.extra[["author", "year", "isbn", "readers", "rated", "rating"]].assign(in_model=False)
        books = pd.concat([catalog, other]) if len(other) else catalog
        self._info = books.to_dict("index")
        self._exact = {title.lower(): title for title in reversed(list(books.index))}  # catalogue titles win a tie
        written = books[books["author"] != ""].sort_values("readers", ascending=False, kind="stable")
        self._by_author = {author: list(group.index) for author, group in written.groupby("author", sort=False)}

    @classmethod
    def fit(cls, interactions, meta, extra=None, enrich=None):
        """Train on every interaction given; `meta` (author, year and ISBN per title) is cut down to the titles seen.

        `extra` describes titles the model does not rank (see data.extra_titles); they get detail pages and "more by".
        """
        catalog = sorted(interactions["item"].unique())
        meta = meta.reindex(catalog)
        meta["author"] = meta["author"].fillna("")
        model = Stage2(interactions, meta[["author", "year"]])
        return cls(model, meta, cls.precompute(model), extra, None if enrich is None else enrich.reindex(catalog).dropna(how="all"))

    @staticmethod
    def precompute(model, chunk=500):
        """Every known reader's top recommendations, so a request for one is a lookup."""
        readers = list(model.stage_one.inter.users)
        ready = {}
        for start in range(0, len(readers), chunk):
            ready.update(model.recommend(readers[start:start + chunk], PRECOMPUTED))
        return ready

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump((self.model, self.meta, self.precomputed, self.extra, self.enrich), path, compress=3)

    @classmethod
    def load(cls, path):
        """Only load files this project built itself: joblib files are pickles and can run code."""
        return cls(*joblib.load(path))

    # ---- lookups ----

    def resolve(self, query):
        """The catalogue title a search text means: exact, then starts with, then contains; most-read wins."""
        text = query.strip().lower()
        if not text:
            return None
        for matches in (lambda t: t == text, lambda t: t.startswith(text), lambda t: text in t):
            hits = [i for i, title in enumerate(self._lowered) if matches(title)]
            if hits:
                return self.items[max(hits, key=lambda i: self.popularity[i])]
        return None

    def resolve_any(self, query):
        """Like `resolve`, but an exact title also matches books outside the ranked catalogue (for detail pages).

        If that unranked title is another edition of a ranked book, the ranked one is returned: it has the data.
        """
        exact = self._exact.get(query.strip().lower())
        if exact is None:
            return self.resolve(query)
        return exact if self._info[exact]["in_model"] else self._ranked_edition.get(self._group[exact], exact)

    def describe(self, titles, similarity=None, because=None):
        books = []
        for rank, title in enumerate(titles, start=1):
            info = self._info[title]
            year, rating, isbn = info["year"], info["rating"], info["isbn"]
            book = {
                "rank": rank, "title": title, "author": info["author"] or None, "year": None if pd.isna(year) else int(year),
                "readers": int(info["readers"]), "rated": int(info["rated"]),
                "rating": None if pd.isna(rating) else round(float(rating), 1),
                "cover": COVER.format(isbn) if re.fullmatch(r"\d{9}[\dX]", str(isbn)) else None,
                "genres": list(self._genres.get(title, ())),
            }
            if similarity is not None:
                book["similarity"] = float(similarity[rank - 1])
            if because is not None:
                book["because"] = because[rank - 1]
            books.append(book)
        return books

    def _because(self, titles, owned):
        """A short reason for each recommended title, from the books already owned (catalogue positions)."""
        if len(owned) == 0:
            return [None] * len(titles)
        recommended = self.items.get_indexer(titles)
        overlap = self._similarity[owned][:, recommended].toarray()  # owned books x recommended books
        reasons = []
        for j, position in enumerate(recommended):
            author = self._authors[position]
            same = np.flatnonzero(self._authors[owned] == author) if author else []
            if len(same):
                reasons.append(f"Same author as {self.items[owned[same[0]]]}")
            elif overlap[:, j].max() > 0:
                reasons.append(f"Because you read {self.items[owned[int(overlap[:, j].argmax())]]}")
            else:
                reasons.append("Popular with other readers")
        return reasons

    def suggest(self, query, k=8):
        """Titles to offer while someone types: those starting with the text first, then those containing it; most-read first."""
        text = query.strip().lower()
        if len(text) < 2:
            return []
        starts = [i for i, title in enumerate(self._lowered) if title.startswith(text)]
        inside = [i for i, title in enumerate(self._lowered) if text in title and not title.startswith(text)]
        order = sorted(starts, key=lambda i: -self.popularity[i]) + sorted(inside, key=lambda i: -self.popularity[i])
        shown, seen = [], set()
        for i in order:  # one line per book: the most-read edition stands for the others
            group = self._group[self.items[i]]
            if group not in seen:
                seen.add(group)
                shown.append({"title": self.items[i], "author": self._authors[i] or None})
            if len(shown) == k:
                break
        return shown

    def did_you_mean(self, query, k=5):
        """Titles near a search text that matched nothing: containing it first, then ones that start almost the same."""
        text = query.strip().lower()
        if len(text) < 3:
            return []
        found = self.suggest(text, k)
        have = {self._group[book["title"]] for book in found}
        width = len(text) + 2  # compare with the start of each title, so a long title is not penalised for being long
        starts = {}
        for i, title in enumerate(self._lowered):
            start = title[:width]
            if start not in starts or self.popularity[i] > self.popularity[starts[start]]:
                starts[start] = i  # the most-read title that begins this way
        for close in difflib.get_close_matches(text, list(starts), n=k, cutoff=0.75):
            i = starts[close]
            if self._group[self.items[i]] not in have and len(found) < k:
                found.append({"title": self.items[i], "author": self._authors[i] or None})
                have.add(self._group[self.items[i]])
        return found

    # ---- answers ----

    def _within_years(self, titles, year_from, year_to):
        """Keep titles published in the range. A title with no known year is dropped once a limit is set."""
        if year_from is None and year_to is None:
            return titles
        kept = []
        for title in titles:
            year = self._info[title]["year"]
            if pd.isna(year) or (year_from is not None and year < year_from) or (year_to is not None and year > year_to):
                continue
            kept.append(title)
        return kept

    def _avoid(self, hide=(), dislike=()):
        """What to leave out for someone who marked books "not for me" or "didn't like it".

        Both kinds drop that book and its other editions; a disliked book also drops the other books by its author.
        Returns (edition groups, author keys).
        """
        groups, authors = set(), set()
        for kind, queries in (("hide", hide), ("dislike", dislike)):
            for query in list(queries)[:100]:
                title = self.resolve_any(query)
                if title is None:
                    continue
                groups.add(self._group[title])
                if kind == "dislike" and self._info[title]["author"]:
                    authors.add(_letters(self._info[title]["author"]))
        return groups, authors

    def _keep(self, titles, k, skip=(), skip_authors=(), genre=None):
        """Positions of the first `k` titles that are new books: not an edition of one in `skip`, of one already kept,
        or by a skipped author; and, if `genre` is given, only books of that genre."""
        seen, kept = set(skip), []
        for position, title in enumerate(titles):
            group = self._group[title]
            if group in seen or (group[1] and group[1] in skip_authors) or (genre and genre not in self._genres.get(title, ())):
                continue
            seen.add(group)
            kept.append(position)
            if len(kept) == k:
                break
        return kept

    def for_reader(self, reader_id, k, niche=0.0, year_from=None, year_to=None, genre=None):
        """Recommendations for a reader in the training data. Raises KeyError for anyone else.

        `niche` (0 to 1) moves well-known books down; 0 is the model as measured and is served from the precomputed answers.
        Other editions of a book the reader has, or of one already listed, are left out.
        """
        if reader_id not in self.readers:
            raise KeyError(reader_id)
        fetch = max(PRECOMPUTED, k)  # look through the top 50, so there are enough left after years and editions are applied
        if self.precomputed is not None and not niche:
            titles = self.precomputed[reader_id][:fetch]
        else:
            with self._lock:
                titles = self.model.recommend([reader_id], fetch, niche=niche * NICHE_MAX)[reader_id]
        titles = self._within_years(titles, year_from, year_to)
        owned = self.model.stage_one.inter.owned([reader_id]).indices
        titles = [titles[i] for i in self._keep(titles, k, {self._group[self.items[o]] for o in owned}, genre=genre)]  # of the 50 kept ready
        return self.describe(titles, because=self._because(titles, owned))

    def for_history(self, titles, k, niche=0.0, year_from=None, year_to=None, hide=(), dislike=(), genre=None):
        """Recommendations for someone who only names a few books (or none: they get popular books).

        `hide` and `dislike` are titles to leave out (see `_avoid`); a disliked book is not used as a starting point.
        Returns the titles that were recognised, the ones that were not, and the books.
        """
        avoid_groups, avoid_authors = self._avoid(hide, dislike)
        disliked = {self._group[t] for t in map(self.resolve_any, list(dislike)[:100]) if t}
        matched, unknown = [], []
        for query in titles:
            title = self.resolve(query)
            if title is None:
                unknown.append(query)
            elif title not in matched and self._group[title] not in disliked:
                matched.append(title)
        pool = 200 if genre else max(PRECOMPUTED, k)  # a genre leaves few of the first 50, so look through all the candidates
        found = self._within_years(self._history_cache(tuple(matched), pool, round(niche, 2)), year_from, year_to)
        skip = avoid_groups | {self._group[t] for t in matched}
        found = [found[i] for i in self._keep(found, k, skip, avoid_authors, genre)]
        owned = self.items.get_indexer(matched)
        return matched, unknown, self.describe(found, because=self._because(found, owned[owned >= 0]))

    def _history_titles(self, matched, k, niche):
        with self._lock:
            return self.model.recommend_new(list(matched), k, niche=niche * NICHE_MAX)

    def similar(self, query, k, hide=(), dislike=(), genre=None):
        """Books whose readers overlap with the readers of the best match for `query`. None if nothing matches."""
        title = self.resolve(query)
        if title is None:
            return None
        titles, similarity = self._similar_cache(title, 400 if genre else max(PRECOMPUTED, k))
        avoid_groups, avoid_authors = self._avoid(hide, dislike)
        kept = self._keep(titles, k, avoid_groups | {self._group[title]}, avoid_authors, genre)
        titles = [titles[i] for i in kept]
        return title, self.describe(titles, similarity[kept], because=[f"Readers of “{title}” also read this"] * len(titles))

    def _similar_books(self, title, k):
        row = self._similarity.getrow(self.items.get_loc(title))
        order = np.argsort(-row.data)[:k]
        return [self.items[row.indices[i]] for i in order], row.data[order]

    def more_from_authors(self, titles, k=8, per_author=3, hide=(), dislike=()):
        """Books by the authors of `titles` that the model does not rank, best-read first, at most `per_author` from each.

        This is the author rule from the failure analysis: it finds books the learned models cannot see.
        """
        avoid_groups, avoid_authors = self._avoid(hide, dislike)
        seen = avoid_groups | {self._group[t] for t in titles if t in self._group}
        weight = Counter(self._info[t]["author"] for t in titles if t in self._info and self._info[t]["author"])
        found = []
        for author, count in weight.items():
            if _letters(author) in avoid_authors:
                continue
            mine = []
            for t in self._by_author.get(author, ()):
                if not self._info[t]["in_model"] and self._group[t] not in seen | {self._group[m] for m in mine}:
                    mine.append(t)
                if len(mine) == per_author:
                    break
            found += [(-count, -self._info[t]["readers"], t, author) for t in mine]
        found.sort()
        chosen = found[:k]
        return self.describe([t for *_, t, _a in chosen], because=[f"More by {author}, whom you have read" for *_, author in chosen])

    def book_detail(self, query, k=8):
        """Everything for a book's own page, or None if nothing matches."""
        title = self.resolve_any(query)
        if title is None:
            return None
        info = self._info[title]
        similar = self.similar(title, k)[1] if info["in_model"] else []
        others = [t for t in self._by_author.get(info["author"], ()) if self._group[t] != self._group[title]] if info["author"] else []
        others = [others[i] for i in self._keep(others, k)]
        book = self.describe([title])[0]
        details = self.enrich.loc[title] if title in self.enrich.index else None
        if details is not None:
            pages, description = details["pages"], details["description"]
            book["pages"] = None if pd.isna(pages) else int(pages)
            book["description"] = description if isinstance(description, str) else None
            book["subjects"] = [x for x in str(details["subjects"]).split("|") if x and x != "nan"][:8]
        return {"book": book, "in_model": bool(info["in_model"]), "similar": similar, "more_by_author": self.describe(others)}

    def top_rated(self, k, min_scored=50):
        """Best average score among titles with at least `min_scored` real scores (0 "no score" entries do not count)."""
        mean = np.where(self._scored >= min_scored, self._mean_rating, -np.inf)
        order = [self.items[i] for i in np.argsort(-mean, kind="stable")[:k * 3] if np.isfinite(mean[i])]
        return self.describe([order[i] for i in self._keep(order, k)])

    def top_in_genre(self, genre, k=24, min_scored=20):
        """The best-scored books of a genre (at least `min_scored` real scores), then the most-read of the rest."""
        positions = self._by_genre.get(genre, [])
        order = sorted(positions, key=lambda i: (self._scored[i] < min_scored, -(self._mean_rating[i] if self._scored[i] >= min_scored else 0), -self.popularity[i]))
        titles = [self.items[i] for i in order]
        return self.describe([titles[i] for i in self._keep(titles, k)])

    def popular(self, k):
        order = [self.items[i] for i in np.argsort(-self.popularity, kind="stable")[:k * 3]]
        return self.describe([order[i] for i in self._keep(order, k)])
