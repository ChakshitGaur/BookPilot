"""The BookPilot web page.

Run:  python -m recsys.artifacts   (once: trains the model and saves it)
      python app.py

The page uses the two-stage recommender from recsys/. One book gives "books like this";
several books (separated by semicolons) go to the ranking model.
"""
import os

from flask import Flask, jsonify, render_template, request

from recsys.service import Recommender

DEFAULT_ARTIFACT = "artifacts/recommender.joblib"
RESULTS = 8  # two rows of four cards
HOME_MIN_RATINGS = 50  # the home page lists the best-scored books that have at least this many real scores


def create_app(recommender=None, home_min_ratings=HOME_MIN_RATINGS):
    app = Flask(__name__)
    rec = recommender or Recommender.load(os.environ.get("RECSYS_ARTIFACT", DEFAULT_ARTIFACT))

    home_books = rec.top_rated(50, home_min_ratings)  # the same for every visitor, so it is worked out once

    @app.route("/")
    def index():
        books = home_books
        return render_template(
            "index.html",
            book_name=[b["title"] for b in books],
            author=[b["author"] or "" for b in books],
            image=[b["cover"] or "" for b in books],
            votes=[b["rated"] for b in books],
            rating=[b["rating"] for b in books],
        )

    @app.route("/suggest")
    def suggest():
        k = min(max(request.args.get("k", 8, type=int), 1), 20)
        return jsonify(suggestions=rec.suggest(request.args.get("q", "")[:200], k))

    @app.route("/recommend")
    def recommend_ui():
        return render_template("recommend.html")

    @app.route("/recommend_books", methods=["GET", "POST"])
    def recommend():
        # GET works too, so a result can be shared as a link: /recommend_books?user_input=1984
        titles = [t.strip() for t in request.values.get("user_input", "").split(";") if t.strip()]
        if not titles:
            return render_template("recommend.html", error="Please enter a book name.")

        niche = min(max(request.values.get("niche", 0, type=int), 0), 10)  # the slider has 11 steps
        notice = None
        if len(titles) == 1:
            found = rec.similar(titles[0], RESULTS)
            if found is None:
                return render_template("recommend.html", error=f'No book found for "{titles[0]}".')
            label, books = f"Because you liked: {found[0]}", found[1]
        else:
            matched, unknown, books = rec.for_history(titles, RESULTS, niche / 10)
            if not matched:
                return render_template("recommend.html", error=f'No book found for "{"; ".join(titles)}".')
            label = "Because you read: " + "; ".join(matched)
            if unknown:
                notice = "Not found, so not used: " + "; ".join(unknown)

        data = [[b["title"], b["author"] or "", b["cover"] or "", b.get("because") or ""] for b in books]
        return render_template("recommend.html", data=data, matched_title=label, notice=notice, niche=niche)

    return app


if __name__ == "__main__":
    create_app().run(debug=os.environ.get("FLASK_DEBUG") == "1")  # debug mode only when asked for
