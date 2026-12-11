<p align="center"><img src="docs/logo.svg" width="110" alt="BookPilot logo"></p>

# 📚 BookPilot: a two-stage book recommender, measured

BookPilot recommends books from reading history. A fast first stage picks about 200 candidate books per reader; an XGBoost ranking model then orders them. Everything is **scored on books the model never saw**, and the report says where it fails.

Built with Python, scikit-learn, XGBoost, FastAPI and Flask. Data: the Book-Crossing ratings (1.15M ratings, 105k readers, 340k books).

<p align="center"><img src="docs/screenshots/web-page.png" width="760" alt="The BookPilot page: books like Harry Potter on the left, recommendations for someone who has read 1984 and The Hobbit on the right"></p>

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

The test books are used once, at the end of each phase; settings are chosen on a second hold-out cut from the training books. Where a first attempt gave a different answer (a wider search grid in stage 1), both results are written down.

## What went wrong

Details and examples in [docs/failures.md](docs/failures.md).

- **Niche books.** Two-stage beats KNN for popular and mid-popularity hidden books but finds fewer of the rarest 80% of titles (2.4% against 3.3% in a reader's top 20). It leans on popularity and author signals.
- **Strangers.** With no books, KNN returns nothing and two-stage falls back to popularity (0.0204 against 0.0211). With 1 book the gain over popularity cannot be told from chance (+0.0055, 95% interval -0.0001 to +0.0114); with 2 books it is clear (+0.0183).
- **New books.** Invisible to KNN, SVD and the ranker. A rule that ranks new titles by how many books of the same author the reader owns finds 20.2% of a reader's hidden new books in ten picks, against 1.6% for random (`recsys/coldstart.py`, not yet part of the ranker).
- **Heavy readers.** Scores fall for readers with 100+ books partly because recall@10 cannot exceed 10 divided by the number of hidden books.
- **What the numbers mean.** The split is random per reader (the data has no timestamps), so the scores say how well hidden books are recovered, not how well future reading would be predicted.

## Run it

### The API

```bash
pip install -r requirements.txt -r requirements-recsys.txt
python -m recsys.artifacts                       # trains on every interaction (about a minute), writes artifacts/
uvicorn recsys.api:create_app --factory          # open http://127.0.0.1:8000/ for the page, /docs for the API docs
```

The page at `/` has a "books like this one" search, a box for books you have read, and the most-read list; click any title to see books like it. It needs no internet. A link such as `/?similar=harry potter&read=1984|The Hobbit` opens it already filled in.

| Endpoint | What it does |
|---|---|
| `GET /recommend/user/{id}?k=10` | Books for a reader in the data (404 for anyone else) |
| `POST /recommend/history` with `{"titles": ["1984", "The Hobbit"], "k": 10}` | Books for someone who names a few books; unmatched titles are listed back, an empty list gives popular books |
| `GET /similar?title=harry potter&k=10` | Books whose readers overlap with the best match for the text |
| `GET /popular?k=10` | The most-read books |
| `GET /health` | Readers and titles loaded |
| `GET /` | The one-page interface |

Latency on a laptop (8 logical CPUs, Python 3.14, one request at a time, in-process, 200 requests each; table in [docs/latency.md](docs/latency.md)):

| Endpoint | p50 | p95 |
|---|---|---|
| recommend for a reader | 94 ms | 128 ms |
| recommend from 5 titles | 126 ms | 166 ms |
| similar books | 4 ms | 7 ms |

Docker: `docker build -t bookpilot-recsys .` trains the model inside the image (it needs `Books.csv` and `Ratings.csv`), then `docker run -p 8000:8000 bookpilot-recsys`. CI builds the image and calls the API on every push. Nothing is deployed.

Limits: a lock lets one request run at a time, so throughput is roughly 10 recommendations a second; the saved model is trained on all interactions, so the tables above describe the same code fitted on 80% of each reader's books.

### Reproduce the numbers

```bash
python -m recsys.audit       # data audit and first baselines
python -m recsys.evaluate    # the shared results table (a few minutes; trains the ranker)
python -m recsys.stage1      # stage 1 tuning and test
python -m recsys.stage2      # ranker, ablation, bootstrap intervals
python -m recsys.analysis    # failure analysis
python -m recsys.latency     # API timings (needs the artifact)
```

### The original web page (Flask)

The first version of BookPilot: type a book, get four similar ones from cosine similarity. It still works and still uses the original model.

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python build_model.py        # builds the .pkl files from the CSVs (they are not stored in git)
python app.py                # http://127.0.0.1:5000/
```

`Books.csv` stores ISBNs without their leading zeros, so `build_model.py` pads them back to 10 characters before matching ratings to books (about 90% of ratings match; without the fix only 17% did).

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
│   ├── static/index.html    the one-page interface
│   └── audit, evaluate, stage1, stage2, analysis, latency, artifacts   command-line reports
├── tests/                   58 tests (small hand-made data, API tests, the Flask page)
├── docs/                    the generated reports linked above
├── app.py, templates/       the original Flask page
├── build_model.py           builds the Flask page's .pkl files
├── Dockerfile               API image (trains the model while building)
└── Books.csv, Ratings.csv, Users.csv
```

## Tests

```bash
pip install -r requirements.txt -r requirements-recsys.txt pytest
python build_model.py
python -m pytest -q
```

The tests cover the data cleaning, the split (no overlap, repeatable), the metrics against hand calculations, every baseline, stage 1 on a two-group toy catalogue, feature values checked by hand, a ranker that has to find a planted signal, the failure-analysis code, and the API. The Flask tests check that searches pick the right book (1984 gives Animal Farm, The Fellowship of the Ring gives The Two Towers).

## Dataset

The Book-Crossing data (`Books.csv`, `Ratings.csv`, `Users.csv`) is included for convenience. A rating of 0 means a reader interacted with a book without scoring it (62.7% of pairs); the recommender treats it as an interaction. The files are about 100 MB; check the dataset's terms before redistributing them.

## ⚠️ Disclaimer

Created for educational and demonstration purposes. The recommendations come from a statistical model and are not professional or definitive advice.

## 👨‍💻 Author

**Chakshit Gaur**
