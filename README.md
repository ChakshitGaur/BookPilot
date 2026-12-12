<p align="center"><img src="docs/logo.svg" width="110" alt="BookPilot logo"></p>

# 📚 BookPilot: a two-stage book recommender, measured

BookPilot recommends books from reading history. A fast first stage picks about 200 candidate books per reader; an XGBoost ranking model then orders them. Everything is **scored on books the model never saw**, and the report says where it fails.

Built with Python, scikit-learn, XGBoost, Flask and FastAPI. Data: the Book-Crossing ratings (1.15M ratings, 105k readers, 340k books), with genres, descriptions and newer books from Open Library.

**What you can do in it:** name a few books and get one list with a reason on every pick; mark books you disliked or never want to see; filter by genre or year; browse genres; open a book's page. About 3,700 books published since 2005 are mixed in (matched by author and genre, not by the model).

<p align="center"><img src="docs/screenshots/book-page.png" width="380" alt="A book's own page: cover, genre, average score, readers, description and subjects"> <img src="docs/screenshots/web-page.png" width="760" alt="Recommendations for someone who read 1984 and The Hobbit: one grid of covers, each with a reason, including a newer book"></p>

## Results

7,233 readers, a random 20% of each reader's books hidden, higher is better (full table with coverage and popularity bias: [docs/results.md](docs/results.md)).

| Model | recall@10 | ndcg@10 |
|---|---|---|
| Random | 0.0010 | 0.0011 |
| Popularity | 0.0220 | 0.0298 |
| The original BookPilot model (cosine similarity) | 0.0161 | 0.0224 |
| Item-item KNN on all the data | 0.0663 | 0.0764 |
| Stage 1 alone (tuned for candidates, not the top 10) | 0.0448 | 0.0536 |
| **Two-stage (stage 1 + ranker)** | **0.0812** | **0.0962** |

- Two-stage beats plain KNN by **+0.0149 recall@10** (95% interval +0.0122 to +0.0177, paired bootstrap over readers).
- **The gain comes from the author feature, not from the two-stage design.** With generic features only, the ranker is level with KNN (+0.0009, interval -0.0016 to +0.0033). "How many books by this author has the reader read" is what lifts it ([ablation](docs/stage2.md)).
- The scores look small because each reader has 13,628 titles to choose from and only about 11 hidden ones. What matters is the gap between rows.

## How it works

```mermaid
flowchart LR
  A[Books.csv + Ratings.csv] --> B[Clean titles, 10-core filter]
  B --> C[Hide 20% of each reader's books]
  B --> D1[Item-item KNN]
  B --> D2[SVD taste vectors]
  B --> D3[Popularity]
  D1 & D2 & D3 --> E[Rank fusion: 200 candidates]
  E --> F[Features: reader, title, author, stage 1 scores]
  F --> G[XGBoost ranker]
  G --> H[Top 10 books]
  H --> I[FastAPI service]
  H -.-> J[Evaluation: recall, NDCG, coverage]
  C -.-> J
```

| Phase | What | Report |
|---|---|---|
| 0 | Data audit, hold-out split, first baselines | [phase0-report](docs/phase0-report.md) |
| 1 | Evaluation harness, coverage and popularity-bias measures | [results](docs/results.md) |
| 2 | Stage 1: KNN + SVD + popularity, tuned on a validation split cut from the training data | [stage1](docs/stage1.md) |
| 3 | Stage 2: XGBoost ranker, feature ablation, bootstrap intervals | [stage2](docs/stage2.md) |
| 4 | Failure analysis: reader groups, new readers, new books | [failures](docs/failures.md) |
| 5 | API, saved model, latency, Docker | [latency](docs/latency.md) |
| After | Faster serving, reasons, type-ahead, shelf, variety control | [latency](docs/latency.md), [niche](docs/niche.md) |

The test books are used once, at the end of each phase; settings are chosen on a second hold-out cut from the training books. Where a first attempt gave a different answer (a wider search grid in stage 1), both results are written down.

## What went wrong

Details and examples in [docs/failures.md](docs/failures.md).

- **Niche books.** Two-stage beats KNN for popular and mid-popularity hidden books but finds fewer of the rarest 80% of titles (2.4% against 3.3% in a reader's top 20). It leans on popularity and author signals. The variety control below narrows the gap but does not close it: its best setting finds 3.0% (see [docs/niche.md](docs/niche.md)).
- **Strangers.** With no books, KNN returns nothing and two-stage falls back to popularity (0.0204 against 0.0211). With 1 book the gain over popularity cannot be told from chance (+0.0055, 95% interval -0.0001 to +0.0114); with 2 books it is clear (+0.0183).
- **New books.** Invisible to KNN, SVD and the ranker. A rule that ranks new titles by how many books of the same author the reader owns finds 20.2% of a reader's hidden new books in ten picks, against 1.6% for random (`recsys/coldstart.py`, not yet part of the ranker).
- **Heavy readers.** Scores fall for readers with 100+ books partly because recall@10 cannot exceed 10 divided by the number of hidden books.
- **What the numbers mean.** The split is random per reader (the data has no timestamps), so the scores say how well hidden books are recovered, not how well future reading would be predicted.

## Run it

### The web page and the API

```bash
pip install -r requirements.txt -r requirements-recsys.txt
python -m recsys.artifacts                       # trains on every interaction (about 45 seconds), writes artifacts/
python app.py                                    # the web page: http://127.0.0.1:5000/
uvicorn recsys.api:create_app --factory          # the API: http://127.0.0.1:8000/docs
```

**The web page** (Flask) is the original BookPilot interface, now running on the two-stage model. The home page lists the best-scored books that have at least 50 real scores, with newer books mixed in. One book gives books like it; several books (picked as chips, or typed with `;` between them) go to the ranking model, and titles it cannot find are listed back. Results can be shared as links, e.g. `/recommend_books?user_input=1984`.

- **Reasons.** Every recommendation says why: "Same author as ...", "Because you read ..." (the book that contributed most), or "Popular with other readers".
- **Type-ahead and chips.** Titles are suggested as you type, most-read first; picking one turns it into a chip, so several books need no typing of separators. The same box is on the home page, with one-click examples.
- **One line per book.** Editions of the same book (same author, same title once brackets, capitals, punctuation, a leading "The" and a subtitle are ignored) are shown once, in suggestions, lists, "more by" and the home page; other editions of a book you have read are not recommended back to you. About 72,000 titles in the data fall into 64,000 books. Translations ("El Hobbit") are different titles here and are not merged.
- **Not for me and 👎.** "Not for me" on a card hides that book. 👎 on a shelf book says you did not like it: it is not used as a starting point, and it and the author's other books are left out. Both lists live in your browser and are sent with each search (the API takes `hide` and `dislike` lists). There is no "loved it" setting: the model takes a set of books, not weights, so a 👍 would change nothing.
- **Genres and descriptions.** Open Library's subject tags, page counts and descriptions (public domain, CC0) were downloaded once for the ranked books by `python -m recsys.openlibrary` and saved as the small file `data/enrichment.csv.gz`, so the model builds without the internet. The tags are free-form, so keyword rules in `recsys/genres.py` turn them into about 25 everyday genres (up to three per book); they are rules, not a trained classifier, and some books get a loose or missing genre. Book pages show genres, pages and a description; the home page has browse-by-genre links and the options hold a genre filter (a genre looks through the model's 200 candidates, so it can come back with fewer than eight). Books outside the ranked catalogue have no genre data.
- **Newer books.** The reader data ends around 2004. Well-known books published since 2005 (the most shelved on Open Library, by genre and by the authors most read in the data) are saved in `data/new_books.csv.gz` (`python -m recsys.newbooks`). They can be searched, have their own pages and are mixed into the one list each page shows (recommendations, book pages, genre pages and the home page), each card saying why it is there. **The trained model does not rank them**: no reader in the data has seen them, so they are matched by a plain rule (same author first, then shared genres, then how many people shelved them), and none of the accuracy numbers above apply to them.
- **Did you mean.** A misspelt title ("harry poter") gets clickable close titles instead of a dead end. The advanced filters (variety, years) are folded under "More options".
- **Variety.** A slider from Familiar to Niche moves well-known books down within the ranker's 200 candidates. Measured on held-out books ([docs/niche.md](docs/niche.md)): at the setting chosen on validation data (0.2 of the range), the share of recommended slots filled by the 1% most popular books falls from 49% to 37% and catalog coverage rises from 29% to 31%, for a recall@10 cost of 0.0013 (95% interval -0.0024 to -0.0002). At the top of the range coverage reaches 42% and recall@10 falls to 0.0672. It is a control, not a free gain. It applies when you give two or more books or use your shelf.
- **Book pages.** Every title links to its own page: cover, average of the real scores, readers, and one "You might also like" list (what readers also read, newer books, more by the author). 57,177 further titles that at least three readers have, which the model has too little data to rank, get pages too and are mixed into the results as "More by" picks (the author rule from [docs/failures.md](docs/failures.md): it found 20.2% of hidden new books in ten picks against 1.6% for random). The dataset lists editions and translations as separate titles, so some of those are other editions of a book you already know.
- **Year filter.** Optional "published from / to" limits.
- **Share and export.** "Copy link" gives a link that reopens the same recommendations (titles, variety and years are in the link); "Download CSV" saves the list (cells that start with `=`, `+`, `-` or `@` are quoted so a spreadsheet never runs them).
- **Shelf.** "I've read this" on any card collects books in a shelf kept in your browser (nothing is sent anywhere); "Recommend from my shelf" asks the ranking model about all of them. Covers come from Open Library by ISBN and need an internet connection; without one, a title tile is shown.

**The API** serves the same model as JSON:

| Endpoint | What it does |
|---|---|
| `GET /recommend/user/{id}?k=10&niche=0&year_from=1990` | Books for a reader in the data (404 for anyone else); `niche` from 0 to 1 is the variety control |
| `POST /recommend/history` with `{"titles": ["1984", "The Hobbit"], "k": 10, "niche": 0, "year_from": 1990}` | Books for someone who names a few books; unmatched titles are listed back, `more_by_authors` adds books the model does not rank, an empty list gives popular books |
| `GET /similar?title=harry potter&k=10` | Books whose readers overlap with the best match for the text |
| `GET /popular?k=10` | The most-read books |
| `GET /suggest?q=harr&k=8` | Title completions while typing |
| `GET /book?title=the hobbit` | A book's page: details, readers also read, more by the author (works for books the model does not rank) |
| `GET /health` | Readers and titles loaded |
| `GET /` | Redirects to the interactive docs |

Latency on a laptop (8 logical CPUs, Python 3.14, one request at a time, in-process, 200 requests each; full table in [docs/latency.md](docs/latency.md)):

| Request | p50 before | p50 now | p95 now |
|---|---|---|---|
| recommend for a reader in the data | 94 ms | 2 ms | 3 ms |
| recommend from 5 titles | 126 ms | 19 ms | 20 ms |
| recommend from no titles | 93 ms | 2 ms | 3 ms |
| similar books | 4 ms | 2 ms | 2 ms |

Where the time went: profiling showed about 80% of a request was pandas joins rebuilding features, and only about 9% was finding candidates. Three changes fixed it: answers for every known reader are computed when the model is built (a request is a lookup); a numpy-only feature path serves people who name a few books (a test checks it gives the same answer as the pandas path, and I checked 59 real cases); and repeated requests are cached.

Docker: `docker build -t bookpilot-recsys .` trains the model inside the image (it needs `Books.csv`, `Ratings.csv` and `data/`), then `docker run -p 8000:8000 bookpilot-recsys`. CI builds the image and calls the API on every push. Nothing is deployed.

Limits: a lock lets one request run at a time (about 55 requests a second for people who name books, hundreds for known readers, by the mean times); the saved model is trained on all interactions, so the tables above describe the same code fitted on 80% of each reader's books.

### Reproduce the numbers

```bash
python -m recsys.audit       # data audit and first baselines
python -m recsys.evaluate    # the shared results table (a few minutes; trains the ranker)
python -m recsys.stage1      # stage 1 tuning and test
python -m recsys.stage2      # ranker, ablation, bootstrap intervals
python -m recsys.analysis    # failure analysis
python -m recsys.latency     # API timings (needs the artifact)
```

The original model, plain cosine similarity over 706 books, is kept as a baseline in `recsys/baseline.py` so its score stays reproducible.

## Project structure

```text
BookPilot/
├── recsys/                  the recommender
│   ├── data.py              load files, clean titles, 10-core filter, author and year per title
│   ├── split.py             per-reader hold-out
│   ├── metrics.py           recall, NDCG, coverage, popularity bias, paired bootstrap
│   ├── baseline.py          random, popularity, the original cosine model, item-item KNN
│   ├── retrieval.py         stage 1: KNN + SVD + popularity, rank fusion
│   ├── features.py          reader, title, author and stage 1 features
│   ├── ranker.py            stage 2: XGBoost ranker
│   ├── coldstart.py         author rule for books nobody has read yet
│   ├── service.py, api.py   the Recommender class and the FastAPI app
│   ├── openlibrary.py, newbooks.py, genres.py   one-time downloads from Open Library and the genre rules
│   └── audit, evaluate, stage1, stage2, analysis, latency, artifacts   command-line reports
├── tests/                   124 tests (small hand-made data, the API, the web page; no internet needed)
├── docs/                    the generated reports linked above
├── app.py, templates/, static/   the web page (Flask): results, book pages, shelf, type-ahead and export scripts
├── data/                    genres, descriptions and newer books (from Open Library)
├── Dockerfile               API image (trains the model while building)
└── Books.csv, Ratings.csv, Users.csv
```

## Tests

```bash
pip install -r requirements.txt -r requirements-recsys.txt pytest
python -m pytest -q
```

The tests cover the data cleaning, the split (no overlap, repeatable), the metrics against hand calculations, every baseline, stage 1 on a two-group toy catalogue, feature values checked by hand, a ranker that has to find a planted signal, the failure-analysis code, the API, and the web page (one title or several, unknown titles, empty input, escaped input, covers and fallbacks).

## Dataset

Genres, page counts and descriptions come from [Open Library](https://openlibrary.org) (CC0). They are matched to books by ISBN, one ISBN per title, so a title whose first ISBN Open Library does not know has none.

The Book-Crossing data (`Books.csv`, `Ratings.csv`, `Users.csv`) is included for convenience. A rating of 0 means a reader interacted with a book without scoring it (62.7% of pairs); the recommender treats it as an interaction. The files are about 100 MB; check the dataset's terms before redistributing them.

## ⚠️ Disclaimer

Created for educational and demonstration purposes. The recommendations come from a statistical model and are not professional or definitive advice.

## 👨‍💻 Author

**Chakshit Gaur**
