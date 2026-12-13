"""Outer cross-validation folds, shared by every embedding and every classifier."""
import numpy as np
from sklearn.model_selection import StratifiedKFold

from config import LABEL_KEY, N_FOLDS, SEED
from labels import group_cell_types


def add_folds(adata, n_splits=N_FOLDS, label_key=LABEL_KEY, random_state=SEED):
    """Add adata.obs["fold"] (0..n_splits-1), stratified on label_key.

    Folds only depend on the labels, so they are identical for every embedding
    and every classifier: all methods are tested on exactly the same cells.
    If label_key is LABEL_KEY (the grouped classes) and does not exist yet,
    classes are grouped automatically (see labels.py).
    """
    if label_key not in adata.obs:
        if label_key == LABEL_KEY:
            group_cell_types(adata, new_key=label_key, verbose=False)
        else:
            raise KeyError(f"'{label_key}' not found in adata.obs")

    y = adata.obs[label_key].to_numpy()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    folds = np.full(adata.n_obs, -1, dtype=int)
    for fold, (_, test_idx) in enumerate(skf.split(np.zeros(len(y)), y)):
        folds[test_idx] = fold

    adata.obs["fold"] = folds
    return adata
