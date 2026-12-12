"""The BookPilot web page.

Run:  python -m recsys.artifacts   (once: trains the model and saves it)
      python app.py

The page uses the two-stage recommender from recsys/. One book gives "books like this";
several books (separated by semicolons) go to the ranking model.
"""
import os
from urllib.parse import urlencode

from flask import Flask, jsonify, render_template, request, url_for

from recsys.service import Recommender

DEFAULT_ARTIFACT = "artifacts/recommender.joblib"
RESULTS = 8  # how many the model picks
SHOWN = 12  # the one list shown: the model's picks with newer books and more by the same authors mixed in
EXAMPLES = ["The Hobbit", "1984", "Dune", "Harry Potter and the Sorcerer's Stone"]  # one-click starting points
HOME_MIN_RATINGS = 50  # the home page lists the best-scored books that have at least this many real scores


def _year(text):
    """A year from a form field, or None if it is empty or not a sensible year."""
    try:
        year = int(text)
    except (TypeError, ValueError):
        return None
    return year if 0 <= year <= 3000 else None


def _titles(text):
    """A ";" separated list from a form field, at most 100 entries of at most 300 characters."""
    return [t.strip()[:300] for t in (text or "").split(";") if t.strip()][:100]


def create_app(recommender=None, home_min_ratings=HOME_MIN_RATINGS):
    app = Flask(__name__)
    rec = recommender or Recommender.load(os.environ.get("RECSYS_ARTIFACT", DEFAULT_ARTIFACT))

    app.jinja_env.globals["genre_list"] = rec.genre_list  # the genre menu and the browse links, on every page
    home_books = rec.blend(rec.top_rated(50, home_min_ratings), [rec.top_new(20)], 50)  # the same for every visitor, so it is worked out once
    examples = [(name, rec.resolve(name)) for name in EXAMPLES if rec.resolve(name)]  # (what to show, the model's title); only books this model knows

    @app.route("/")
    def index():
        books = home_books
        return render_template(
            "index.html",
            examples=examples,
            book_name=[b["title"] for b in books],
            author=[b["author"] or "" for b in books],
            image=[b["cover"] or "" for b in books],
            votes=[b["rated"] for b in books],
            rating=[b["rating"] for b in books],
        )

    @app.route("/genre")
    def genre_page():
        name = request.args.get("name", "")
        if name not in rec.genre_list:
            return render_template("recommend.html", error=f'No genre called "{name[:60]}".', examples=examples), 404
        return render_template("genre.html", name=name, books=rec.blend(rec.top_in_genre(name, 24), [rec.top_new(12, name)], 36))

    @app.route("/suggest")
    def suggest():
        k = min(max(request.args.get("k", 8, type=int), 1), 20)
        return jsonify(suggestions=rec.suggest(request.args.get("q", "")[:200], k))

    @app.route("/book")
    def book():
        found = rec.book_detail(request.args.get("title", "")[:300])
        if found is None:
            missing = request.args.get("title", "")[:100]
            return render_template("recommend.html", error=f'No book found for "{missing}".', examples=examples,
                                   didyoumean=rec.did_you_mean(missing)), 404
        same_author = [dict(b, because=f"More by {b['author']}") for b in found.pop("more_by_author")]
        related = rec.blend(found.pop("similar"), [found.pop("newer"), same_author], 16)
        return render_template("book.html", related=related, **found)

    @app.route("/recommend")
    def recommend_ui():
        return render_template("recommend.html", examples=examples)

    @app.route("/recommend_books", methods=["GET", "POST"])
    def recommend():
        # GET works too, so a result can be shared as a link: /recommend_books?user_input=1984
        titles = [t.strip() for t in request.values.get("user_input", "").split(";") if t.strip()]
        if not titles:
            return render_template("recommend.html", error="Please enter a book name.", examples=examples)

        niche = min(max(request.values.get("niche", 0, type=int), 0), 10)  # the slider has 11 steps
        year_from, year_to = (_year(request.values.get(name)) for name in ("year_from", "year_to"))
        genre = request.values.get("genre", "")[:60]
        genre = genre if genre in rec.genre_list else None
        hide, dislike = _titles(request.values.get("hide")), _titles(request.values.get("dislike"))  # kept in the visitor's browser
        notice, didyoumean = None, []
        if len(titles) == 1 and year_from is None and year_to is None and not rec.is_new(rec.resolve_seed(titles[0])):
            found = rec.similar(titles[0], RESULTS, hide, dislike, genre)
            if found is None:
                return render_template("recommend.html", error=f'No book found for "{titles[0]}".', examples=examples,
                                       didyoumean=rec.did_you_mean(titles[0]), niche=niche, year_from=year_from, year_to=year_to, genre=genre, prefill="; ".join(titles))
            label, books, read = f"Because you liked: {found[0]}", found[1], [found[0]]
        else:
            matched, unknown, books = rec.for_history(titles, RESULTS, niche / 10, year_from, year_to, hide, dislike, genre)
            read = matched
            if not matched:
                return render_template("recommend.html", error=f'No book found for "{"; ".join(titles)}".', examples=examples,
                                       didyoumean=rec.did_you_mean(titles[0]), niche=niche, year_from=year_from, year_to=year_to, genre=genre, prefill="; ".join(titles))
            label = "Because you read: " + "; ".join(matched)
            if unknown:
                notice = "Not found, so not used: " + "; ".join(unknown)
                didyoumean = rec.did_you_mean(unknown[0])

        extras = [rec.newer_picks(read, RESULTS, genre, hide, dislike, year_from, year_to),
                  [] if genre else rec.more_from_authors(read, RESULTS, hide=hide, dislike=dislike, year_from=year_from, year_to=year_to)]
        shown = rec.blend(books, extras, SHOWN)
        if not shown:
            return render_template("recommend.html", error="No matches" + (f" in {genre}" if genre else "") + " for these books. "
                                   "Try other books, or loosen the genre and years.", examples=examples, niche=niche, year_from=year_from,
                                   year_to=year_to, genre=genre, prefill="; ".join(titles))
        data = [[b["title"], b["author"] or "", b["cover"] or "", b.get("because") or ""] for b in shown]
        share = url_for("recommend") + "?" + urlencode({key: value for key, value in (  # fully encoded: a ";" is not safe in every server's query parser
            ("user_input", "; ".join(titles)), ("niche", niche or None), ("year_from", year_from), ("year_to", year_to), ("genre", genre)) if value not in (None, "")})
        return render_template("recommend.html", data=data, matched_title=label, notice=notice, niche=niche, year_from=year_from,
                               year_to=year_to, genre=genre, share_url=share, didyoumean=didyoumean, prefill="; ".join(titles))

    return app


if __name__ == "__main__":
    create_app().run(debug=os.environ.get("FLASK_DEBUG") == "1")  # debug mode only when asked for
