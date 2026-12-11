"""The one place that defines which data every model is trained and scored on."""
from recsys.data import ROOT, build_interactions, k_core, load_books, load_ratings
from recsys.split import holdout_split

MIN_USER, MIN_ITEM = 10, 10  # the 10-core
SEED = 42


def prepare(root=ROOT, seed=SEED):
    """Load the files, keep the 10-core and hide 20% of each reader's books."""
    interactions = build_interactions(load_books(root), load_ratings(root))
    return holdout_split(k_core(interactions, MIN_USER, MIN_ITEM), seed=seed)
