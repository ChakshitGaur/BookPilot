<p align="center"><img src="docs/logo.svg" width="110" alt="BookPilot logo"></p>

# 📚 BookPilot — Book Recommendation System

A **Machine Learning-based Book Recommendation System** built using **Python, Flask, Pandas, NumPy, and Scikit-learn**.

BookPilot recommends books similar to a book selected by the user using **collaborative filtering and cosine similarity**.

## 🚀 Features

- 📖 Browse popular books
- 🔍 Search for a book
- 🤖 Get personalized similar-book recommendations
- ⭐ Display book ratings
- 🖼️ Display book covers
- 🌐 Simple and responsive Flask web interface

## 🛠️ Technologies Used

- **Python**
- **Flask**
- **Pandas**
- **NumPy**
- **Scikit-learn**
- **HTML**
- **CSS**
- **Jupyter Notebook**

## 🧠 Machine Learning

The recommendation system uses **collaborative filtering**.

The main steps are:

1. Load the books, users, and ratings datasets.
2. Merge the book and rating information.
3. Create a user-book rating matrix.
4. Filter active users and sufficiently rated books.
5. Calculate **cosine similarity** between books.
6. Use the similarity scores to recommend books similar to the selected book.

## 📂 Project Structure

```text
Book-recommender-System/
│
├── app.py
├── book-recommender-system.ipynb
├── popular.pkl
├── pt.pkl
├── books.pkl
├── similarity_scores.pkl
├── Books.csv
├── Users.csv
├── Ratings.csv
├── requirements.txt
├── Procfile
│
├── templates/
│   ├── index.html
│   └── recommend.html
│
└── .gitignore
```

## ⚙️ Installation

Clone the repository:

```bash
git clone <your-repository-url>
```

Navigate to the project folder:

```bash
cd BookPilot
```

Create and activate a virtual environment:

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## ▶️ Run the Application

The `.pkl` files the page loads are not stored in the repository (they were about 90 MB); build them once from the CSVs (see below), then start the Flask application:

```bash
python app.py
```

Then open the local address shown in the terminal, usually:

```text
http://127.0.0.1:5000/
```

## 🔁 Rebuild the Data Files

The `.pkl` files are generated from `Books.csv` and `Ratings.csv` and ignored by git:

```bash
python build_model.py
```

`Books.csv` stores ISBNs without their leading zeros, so the script pads them back to 10 characters before matching ratings to books (about 90% of ratings match; without the fix only 17% did). Similarity uses readers with more than 200 ratings and books those readers rated at least 50 times.

## 🧭 Recommender v2 (in progress)

BookPilot is being rebuilt as a **two-stage recommender**: a fast first stage picks a few hundred candidate books, and a ranking model orders them for each reader. It is measured on hidden books, not judged by eye.

| Phase | What | Status |
|---|---|---|
| 0 | Data audit, hold-out split, baselines | done: [report](docs/phase0-report.md) |
| 1 | Evaluation harness and more baselines | done: [results](docs/results.md) |
| 2 | Stage 1: candidate retrieval | done: [stage 1](docs/stage1.md) |
| 3 | Stage 2: ranking model | done: [stage 2](docs/stage2.md) |
| 4 | Cold start and failure analysis | done: [failures](docs/failures.md) |
| 5 | API, Docker, latency numbers | done: [latency](docs/latency.md) |
| 6 | Final polish | next |

Current results (7,233 readers, 20% of each reader's books hidden; higher is better, except head share):

| Model | recall@10 | ndcg@10 | catalog coverage@10 | head share@10 |
|---|---|---|---|---|
| Random | 0.0010 | 0.0011 | 99.4% | 1.0% |
| Popularity | 0.0220 | 0.0298 | 0.3% | 100.0% |
| BookPilot today (cosine) | 0.0161 | 0.0224 | 1.0% | 79.1% |
| Item-item KNN (all data) | 0.0663 | 0.0764 | 45.3% | 39.1% |
| Stage 1 blend (its own top 10) | 0.0448 | 0.0536 | 6.8% | 88.0% |
| **Two-stage (stage 1 + ranker)** | **0.0812** | **0.0962** | 29.1% | 49.3% |

Popularity shows the same ten books to everyone; the old cosine model is barely better because it only knows 138 titles. Using all the data triples recall. Stage 1 is tuned to put hidden books *somewhere* in its 200 candidates, not at the top: it finds one for 72% of readers (recall@200 0.2658), so its own top 10 is weaker than plain KNN. Ordering them is stage 2's job.

**The two-stage model beats plain KNN by +0.0149 recall@10 (95% interval +0.0122 to +0.0177), but the gain comes from the author and year features, not from the two-stage design itself.** With stage 1 scores and generic title and reader features only, the ranker is level with KNN (+0.0009, interval -0.0016 to +0.0033). Adding "how many books by this author has the reader already read" is what lifts it. Details and the ablation are in [docs/stage2.md](docs/stage2.md).

### What went wrong (details in [docs/failures.md](docs/failures.md))

- **Niche books:** two-stage beats KNN for popular and mid-popularity hidden books, but finds fewer of the rarest 80% of titles (2.4% against 3.3% in a reader's top 20). It leans on popularity and author signals.
- **Strangers:** with no books KNN returns nothing and two-stage falls back to popularity (0.0204 against 0.0211). With 1 book the gain over popularity cannot be told from chance (+0.0055, 95% interval -0.0001 to +0.0114); with 2 books it is clear (+0.0183).
- **New books:** invisible to KNN, SVD and the ranker. A rule that ranks new titles by how many books of the same author the reader owns finds 20.2% of a reader's hidden new books in ten picks, against 1.6% for random (`recsys/coldstart.py`, not yet wired into the ranker).
- **Heavy readers:** scores fall for readers with 100+ books partly because recall@10 cannot exceed 10 divided by the number of hidden books.
- **Not independent of the data:** the split is random per reader (no timestamps), so these numbers say how well hidden books are recovered, not how well future reading would be predicted.

Run it yourself: `pip install -r requirements-recsys.txt` then `python -m recsys.evaluate` (a few minutes; it trains the ranker). The scores look small because each reader has hundreds of thousands of possible books to choose from; what matters is the gap between rows.

### Serve it

```bash
pip install -r requirements.txt -r requirements-recsys.txt
python -m recsys.artifacts                       # trains on every interaction (about a minute), writes artifacts/
uvicorn recsys.api:create_app --factory          # http://127.0.0.1:8000/docs for the interactive docs
```

| Endpoint | What it does |
|---|---|
| `GET /recommend/user/{id}?k=10` | Books for a reader in the data (404 for anyone else) |
| `POST /recommend/history` with `{"titles": ["1984", "The Hobbit"], "k": 10}` | Books for someone who names a few books; unmatched titles are listed back, and an empty list gives popular books |
| `GET /similar?title=harry potter&k=10` | Books whose readers overlap with the best match for the text |
| `GET /popular?k=10` | The most-read books |
| `GET /health` | Readers and titles loaded |

Latency on a laptop (8 logical CPUs, Python 3.14, one request at a time, in-process, 200 requests each; full table in [docs/latency.md](docs/latency.md)):

| Endpoint | p50 | p95 |
|---|---|---|
| recommend for a reader | 94 ms | 128 ms |
| recommend from 5 titles | 126 ms | 166 ms |
| similar books | 4 ms | 7 ms |

Docker: `docker build -t bookpilot-recsys .` trains the model inside the image (it needs `Books.csv` and `Ratings.csv`), then `docker run -p 8000:8000 bookpilot-recsys`. CI builds the image and calls the API on every push. Nothing is deployed.

Limits: a lock lets one request run at a time, so throughput is roughly 10 recommendations a second; the saved model is trained on all interactions, so the held-out tables above describe the same code fitted on 80% of each reader's books; and `Books.csv` and `Ratings.csv` are still committed (about 100 MB) until the dataset's terms are checked.

## 🧪 Tests

```bash
pip install pytest
python -m pytest -q
```

The tests check that searches pick the right book and return related ones (for example 1984 → Animal Farm, The Fellowship of the Ring → The Two Towers), and that unknown or empty searches show a message.

## 📊 Dataset

The project uses book, user, and rating data to build the recommendation system.

The datasets contain information such as:

- Book titles
- Authors
- Publishers
- Users
- User ratings
- Book cover image URLs

## 📌 Note

The `.pkl` files contain the processed data and similarity calculations required by the Flask application.

The Jupyter Notebook contains the data preprocessing, model-building, and recommendation-system development process.

## ⚠️ Disclaimer

This project is created **for educational and demonstration purposes only**. The recommendations are generated using a machine learning approach and should not be considered professional or definitive recommendations.

## 👨‍💻 Author

**Chakshit Gaur**