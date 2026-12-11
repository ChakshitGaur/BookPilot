"""Stage 1: pick a few hundred candidate books per reader, fast and roughly.

Three scorers each rate every title for a reader:
* KNN: titles whose readers overlap with the books the reader already has
* SVD: titles close to the reader's books in a low-rank "taste" space
* popularity: what everyone reads (this is also what a brand-new reader gets)

Their top lists are merged by reciprocal rank fusion, so a title ranked high by several
scorers floats to the top. Stage 2 (a ranking model) then orders the candidates.
"""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags
from sklearn.decomposition import TruncatedSVD

# chosen on a validation split cut from the training data (see docs/stage1.md)
CONFIG = {"neighbours": 400, "components": 32, "weights": {"knn": 1.0, "svd": 2.0, "pop": 1.0}}


class Interactions:
    """Readers x titles as a 0/1 sparse matrix. A reader the model never saw gets an empty row."""

    def __init__(self, train):
        self.users = pd.Index(train["user"].unique())
        self.items = pd.Index(sorted(train["item"].unique()))
        cells = (np.ones(len(train), dtype=np.float32), (self.users.get_indexer(train["user"]), self.items.get_indexer(train["item"])))
        # the extra last row stays empty and stands in for every unknown reader
        self.matrix = csr_matrix(cells, shape=(len(self.users) + 1, len(self.items)))

    def owned(self, users):
        rows = self.users.get_indexer(list(users))
        rows[rows < 0] = len(self.users)
        return self.matrix[rows]

    def owned_from(self, history, users):
        """Rows for `users` built from a (user, item) frame instead of the fitted data, e.g. a new reader's few books."""
        users = list(users)
        rows = pd.Index(users).get_indexer(history["user"])
        cols = self.items.get_indexer(history["item"])
        keep = (rows >= 0) & (cols >= 0)
        cells = (np.ones(int(keep.sum()), dtype=np.float32), (rows[keep], cols[keep]))
        return csr_matrix(cells, shape=(len(users), len(self.items)))


def neighbour_matrix(history, neighbours, chunk=1000):
    """Cosine similarity between titles, keeping each title's `neighbours` closest ones (sparse)."""
    n_items = history.shape[1]
    counts = np.asarray(history.sum(axis=0)).ravel()
    unit = history @ diags(1 / np.sqrt(np.maximum(counts, 1)))  # every title as a unit vector over readers
    unit_t = unit.T.tocsr()
    width = min(neighbours, n_items - 1)
    if width < 1:
        return csr_matrix((n_items, n_items), dtype=np.float32)

    rows, cols, vals = [], [], []
    for start in range(0, n_items, chunk):
        block = (unit_t[start:start + chunk] @ unit).toarray()
        block[np.arange(block.shape[0]), np.arange(start, start + block.shape[0])] = 0  # not its own neighbour
        best = np.argpartition(-block, width - 1, axis=1)[:, :width]
        score = np.take_along_axis(block, best, axis=1)
        keep = score > 0
        rows.append((np.arange(block.shape[0])[:, None] + start + np.zeros_like(best))[keep])
        cols.append(best[keep])
        vals.append(score[keep])
    return csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_items, n_items))


class KNNScorer:
    floor = 0.0  # a score at or below this means "no evidence"

    def __init__(self, inter, neighbours=100):
        self.similarity = neighbour_matrix(inter.matrix, neighbours)

    def score(self, owned):
        return (owned @ self.similarity).toarray()


class SVDScorer:
    floor = -np.inf  # scores in this space can be negative and still be meaningful

    def __init__(self, inter, components=64, seed=0):
        k = max(1, min(components, min(inter.matrix.shape) - 1))
        self.factors = TruncatedSVD(n_components=k, random_state=seed).fit(inter.matrix).components_.T.astype(np.float32)

    def score(self, owned):
        return (owned @ self.factors) @ self.factors.T


class PopularityScorer:
    floor = 0.0

    def __init__(self, inter):
        self.counts = np.asarray(inter.matrix.sum(axis=0)).ravel().astype(np.float32)

    def score(self, owned):
        return np.tile(self.counts, (owned.shape[0], 1))


class StageOne:
    def __init__(self, train, neighbours=None, components=None, weights=None, depth=500, rrf_k=60, seed=0):
        cfg = CONFIG
        neighbours = cfg["neighbours"] if neighbours is None else neighbours
        components = cfg["components"] if components is None else components
        weights = cfg["weights"] if weights is None else weights
        self.inter = Interactions(train)
        self.depth, self.rrf_k = depth, rrf_k
        build = {
            "knn": lambda: KNNScorer(self.inter, neighbours),
            "svd": lambda: SVDScorer(self.inter, components, seed),
            "pop": lambda: PopularityScorer(self.inter),
        }
        self.parts = [(name, build[name](), weight) for name, weight in weights.items() if weight > 0]

    def _batches(self, users, n, chunk, history=None):
        """Per batch of readers: the n best title indices, their fused score and each scorer's own score."""
        for start in range(0, len(users), chunk):
            batch = users[start:start + chunk]
            owned = self.inter.owned(batch) if history is None else self.inter.owned_from(history, batch)
            seen = owned.toarray() > 0
            fused = np.zeros(seen.shape, dtype=np.float32)
            rows = np.arange(len(batch))[:, None]
            raw = {}
            for name, scorer, weight in self.parts:
                scores = scorer.score(owned)
                scores[seen] = -np.inf
                raw[name] = scores
                depth = min(self.depth, scores.shape[1])
                top = np.argpartition(-scores, depth - 1, axis=1)[:, :depth]
                top_scores = np.take_along_axis(scores, top, axis=1)
                order = np.argsort(-top_scores, axis=1)
                top, top_scores = np.take_along_axis(top, order, axis=1), np.take_along_axis(top_scores, order, axis=1)
                gain = weight / (self.rrf_k + 1 + np.arange(depth))
                fused[rows, top] += np.where(top_scores > scorer.floor, gain, 0)
            fused[seen] = -np.inf
            width = min(n, fused.shape[1])
            best = np.argpartition(-fused, width - 1, axis=1)[:, :width]
            best = np.take_along_axis(best, np.argsort(-np.take_along_axis(fused, best, axis=1), axis=1), axis=1)
            yield batch, best, np.take_along_axis(fused, best, axis=1), {name: np.take_along_axis(sc, best, axis=1) for name, sc in raw.items()}

    def recommend(self, users, n, chunk=500, history=None):
        """Top-n candidate titles per reader (best first), never a title the reader already has.

        `history` (a user, item frame) replaces what the model knows about those readers.
        """
        out = {}
        for batch, best, fused, _ in self._batches(list(users), n, chunk, history):
            for i, user in enumerate(batch):
                out[user] = [self.inter.items[j] for j, f in zip(best[i], fused[i]) if f > 0]
        return out

    def candidates(self, users, n, chunk=500, history=None):
        """One row per (reader, candidate): the fused score, its position and every scorer's own score.

        Scores a scorer gave a candidate it did not rate are 0 (KNN, popularity) or its raw value (SVD).
        """
        frames = []
        for batch, best, fused, raw in self._batches(list(users), n, chunk, history):
            keep = fused > 0
            width = best.shape[1]
            frame = pd.DataFrame({
                "user": np.repeat(pd.Index(batch).to_numpy(), width)[keep.ravel()],
                "item": self.inter.items.to_numpy()[best.ravel()][keep.ravel()],
                "fused": fused.ravel()[keep.ravel()],
                "pos": np.tile(np.arange(width), len(batch))[keep.ravel()],
            })
            for name, scores in raw.items():
                frame[name] = scores.ravel()[keep.ravel()]
            frames.append(frame)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["user", "item", "fused", "pos"])
