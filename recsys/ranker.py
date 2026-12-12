"""Stage 2: re-order each reader's 200 candidates with a gradient-boosted ranking model.

Training data comes from the training books only. A second hold-out is cut from them
(the same one stage 1 was tuned on), stage 1 produces candidates from the smaller history,
and the model learns which candidates were the books that got hidden. The real test books
are scored once, at the end.
"""
import numpy as np
import pandas as pd
import xgboost as xgb

from recsys.features import GROUPS, FeatureStore, ServingFeatures, build_features, feature_names, label_candidates
from recsys.pipeline import SEED
from recsys.retrieval import StageOne
from recsys.split import holdout_split

N = 200  # candidates per reader
NEW_READER = -1  # id used for someone who only names a few books; real ids are positive
ALL_GROUPS = tuple(GROUPS)
PARAMS = {
    "objective": "rank:ndcg", "eval_metric": "ndcg@10", "tree_method": "hist",
    "n_estimators": 400, "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 5,
    "subsample": 0.8, "colsample_bytree": 0.8, "early_stopping_rounds": 30,
}


def training_frame(train, meta, n=N):
    """Candidates for readers of an inner hold-out, with features from the inner training books and labels."""
    inner = holdout_split(train, min_interactions=8, seed=SEED + 1)
    users = inner.test["user"].unique()
    frame = build_features(StageOne(inner.train).candidates(users, n), inner.train, meta)
    frame["label"] = label_candidates(frame, inner.test)
    return frame


def scoring_frame(stage_one, users, store, n=N, history=None):
    """Candidates and features for readers; `history` replaces what is known about them (new readers)."""
    return store.add(stage_one.candidates(users, n, history=history), history)


def train_ranker(frame, features, seed=SEED, val_frac=0.15, params=None):
    """Fit on readers who have at least one hidden book among their candidates; early-stop on other readers."""
    useful = frame.groupby("user")["label"].transform("max") > 0
    frame = frame[useful]
    users = frame["user"].unique()
    rng = np.random.default_rng(seed)
    holdout = set(rng.choice(users, size=max(1, int(len(users) * val_frac)), replace=False))
    is_val = frame["user"].isin(holdout).to_numpy()

    def part(mask):
        sub = frame[mask].sort_values("user", kind="stable")
        return sub[features].to_numpy(dtype=np.float32), sub["label"].to_numpy(), pd.factorize(sub["user"])[0]

    x, y, q = part(~is_val)
    xv, yv, qv = part(is_val)
    model = xgb.XGBRanker(**(params or PARAMS), random_state=seed)
    model.fit(x, y, qid=q, eval_set=[(xv, yv)], eval_qid=[qv], verbose=False)
    model.validation_users_ = sorted(holdout)  # readers the model never trained on: used to choose settings that are not part of the model
    return model


def debias(scores, pop, lam):
    """Trade some of the ranker's score for niche books, within one reader's candidate list.

    The scores and log popularity are standardised to the same scale, then `lam` times the
    popularity is subtracted. lam 0 changes nothing; larger values move well-known books down.
    """
    if not lam or len(scores) < 2:
        return scores

    def z(values):
        values = np.asarray(values, dtype=float)
        spread = values.std()
        return (values - values.mean()) / (spread if spread > 0 else 1.0)

    return z(scores) - lam * z(np.log1p(pop))


def debiased_scores(frame, scores, lam):
    """`debias` reader by reader, for a candidate frame whose rows are grouped by reader."""
    if not lam:
        return scores
    users = frame["user"].to_numpy()
    pop = frame["i_pop"].to_numpy(dtype=float)
    out = np.empty(len(scores))
    starts = np.flatnonzero(np.r_[True, users[1:] != users[:-1]])
    for a, b in zip(starts, np.r_[starts[1:], len(users)]):
        out[a:b] = debias(scores[a:b], pop[a:b], lam)
    return out


def rank_frame(frame, scores, k):
    """Top-k titles per reader by model score, best first."""
    ranked = frame.assign(score=scores).sort_values(["user", "score"], ascending=[True, False], kind="stable")
    top = ranked.groupby("user", sort=False)["item"].apply(lambda titles: titles.head(k))
    return top.groupby(level=0).apply(list).to_dict()


class Stage2:
    def __init__(self, train, meta, groups=ALL_GROUPS, n=N):
        self.meta, self.n = meta, n
        self.features = feature_names(groups)
        self.model = train_ranker(training_frame(train, meta, n), self.features)
        self.stage_one = StageOne(train)
        self.store = FeatureStore(train, meta)
        self.serving = ServingFeatures(self.store, self.stage_one.inter.items)

    def recommend(self, users, k, history=None, niche=0.0):
        users = list(users)
        frame = scoring_frame(self.stage_one, users, self.store, self.n, history)
        out = {user: [] for user in users}
        if len(frame):
            scores = self.model.predict(frame[self.features].to_numpy(dtype=np.float32))
            out.update(rank_frame(frame, debiased_scores(frame, scores, niche), k))
        return out

    def recommend_new(self, owned_titles, k, niche=0.0):
        """Top-k titles for someone who names a few books (rating 0 each) or none.

        Gives the same answer as `recommend([NEW_READER], k, history=...)`, without pandas on the way.
        `niche` (0 and up) moves well-known books down; see `debias`.
        """
        inter = self.stage_one.inter
        owned = inter.items.get_indexer(owned_titles)
        owned = owned[owned >= 0]
        history = pd.DataFrame({"user": NEW_READER, "item": inter.items[owned], "rating": 0})
        _, best, fused, raw = next(self.stage_one._batches([NEW_READER], self.n, 1, history))
        keep = fused[0] > 0
        candidates = best[0][keep]
        if not len(candidates):
            return []
        matrix = self.serving.matrix(owned, candidates, fused[0][keep], {name: scores[0][keep] for name, scores in raw.items()}, self.features)
        scores = debias(self.model.predict(matrix), self.serving.i_pop[candidates], niche)
        order = np.argsort(-scores, kind="stable")[:k]
        return list(inter.items[candidates[order]])
