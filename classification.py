"""Supervised evaluation of an embedding: nested cross-validation of 5 classifiers.

Outer loop: N_FOLDS stratified folds (obs["fold"], split.add_folds), identical
for every embedding -> unbiased test score. Inner loop: grid search on the
training part of each outer fold only (N_INNER_FOLDS folds) -> the test fold
never influences the hyperparameters. Score: balanced accuracy (mean recall
over classes), because the classes are very unbalanced (40 to ~900 cells).

Results are cached in CSV files (results/), so that rerunning the notebook
only computes the missing (mark, embedding, classifier) combinations. Delete
the files (or use overwrite=True) after changing the data or the settings.
"""
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import LABEL_KEY, N_INNER_FOLDS, RESULTS_DIR, SEED

PER_FOLD_CSV = RESULTS_DIR / "classification_per_fold.csv"
PREDICTIONS_CSV = RESULTS_DIR / "classification_predictions.csv"
CACHE_KEYS = ["mark", "embedding", "model"]


# ===== Classifier catalogue =====
def get_models(random_state=SEED):
    """Classifier catalogue: {name: (estimator, hyperparameter grid)}.

    Scale-sensitive models (logreg, kNN, SVM, MLP) have a StandardScaler in their
    Pipeline: it is fitted on the training set of each fold only.
    To add a model, just add an entry here.
    """
    return {
        # Linear probe: what the embedding separates linearly
        "logreg": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(class_weight="balanced", max_iter=5000)),
            ]),
            {"clf__C": [0.01, 0.1, 1, 10]},
        ),

        # kNN: do a cell's neighbours share its type?
        "knn": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier()),
            ]),
            {
                "clf__n_neighbors": [5, 15, 30],
                "clf__weights": ["uniform", "distance"],
                "clf__metric": ["euclidean", "cosine"],
            },
        ),

        # SVM with RBF kernel
        "svm": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", class_weight="balanced")),
            ]),
            {
                "clf__C": [0.1, 1, 10],
                "clf__gamma": ["scale", 0.01],
            },
        ),

        # Small neural network (no class_weight available in sklearn)
        "mlp": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", MLPClassifier(early_stopping=True, max_iter=500,
                                      random_state=random_state)),
            ]),
            {
                "clf__hidden_layer_sizes": [(128,), (128, 64)],
                "clf__alpha": [1e-4, 1e-3, 1e-2],
            },
        ),

        # Random forest: n_estimators and max_features fixed (RF is not very
        # sensitive to them), 4 combinations instead of 54
        "rf": (
            RandomForestClassifier(n_estimators=300, max_features="sqrt",
                                   class_weight="balanced", random_state=random_state,
                                   n_jobs=1),
            {
                "max_depth": [None, 20],
                "min_samples_leaf": [1, 3],
            },
        ),
    }


CLASSIFIER_NAMES = list(get_models())


def tune_model(name, X_train, y_train, inner_splits=N_INNER_FOLDS, random_state=SEED, n_jobs=-1):
    """Grid search with inner CV on the training set only, then refit on the whole training set."""
    models = get_models(random_state)
    if name not in models:
        raise KeyError(f"Unknown model '{name}'. Available: {list(models)}")
    estimator, param_grid = models[name]

    inner_cv = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=random_state)
    grid_search = GridSearchCV(estimator=estimator, param_grid=param_grid, cv=inner_cv,
                               scoring="balanced_accuracy", n_jobs=n_jobs, refit=True)
    grid_search.fit(X_train, y_train)
    return grid_search


# ===== Nested cross-validation =====
def evaluate_model(adata, model_name, emb_key="X_lsi", label_key=LABEL_KEY, verbose=True):
    """Nested CV of one classifier on one embedding.

    Returns (per-fold scores as a DataFrame, predicted label of every cell, each
    cell being predicted by the model trained without its fold).
    """
    if "fold" not in adata.obs:
        raise KeyError("adata.obs['fold'] not found: call split.add_folds first")

    X = np.asarray(adata.obsm[emb_key])
    y = adata.obs[label_key].astype(str).to_numpy()
    folds = adata.obs["fold"].to_numpy()

    y_pred_all = np.empty(len(y), dtype=object)
    results = []
    for fold in np.unique(folds):
        train_idx, test_idx = folds != fold, folds == fold
        t0 = time.time()

        # Hyperparameter tuning on the training set only
        grid_search = tune_model(model_name, X[train_idx], y[train_idx])

        # Evaluation on the outer test fold
        y_pred = grid_search.best_estimator_.predict(X[test_idx])
        y_pred_all[test_idx] = y_pred
        results.append({
            "model": model_name,
            "embedding": emb_key,
            "fold": int(fold),
            "balanced_accuracy": balanced_accuracy_score(y[test_idx], y_pred),
            "macro_f1": f1_score(y[test_idx], y_pred, average="macro", zero_division=0),
            "best_params": str(grid_search.best_params_),
            "inner_cv_score": grid_search.best_score_,
            "time_s": round(time.time() - t0, 1),
        })
        if verbose:
            r = results[-1]
            print(f"[{model_name} | {emb_key}] fold {fold} : "
                  f"bal_acc={r['balanced_accuracy']:.3f}  macro_f1={r['macro_f1']:.3f}  ({r['time_s']:.0f}s)")
    return pd.DataFrame(results), y_pred_all


def _read_cache(path):
    return pd.read_csv(path) if path.exists() else None


def _append(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def evaluate_embeddings(adatas, emb_keys, model_names=None, label_key=LABEL_KEY,
                        per_fold_csv=PER_FOLD_CSV, predictions_csv=PREDICTIONS_CSV,
                        overwrite=False, verbose=True):
    """Nested CV of every classifier on every embedding of every mark, with a CSV cache.

    adatas : {mark: AnnData} with the embeddings in obsm and obs["fold"]
    emb_keys, model_names : embeddings and classifiers to evaluate
        (default classifiers: all of CLASSIFIER_NAMES)
    Combinations already in per_fold_csv are not recomputed (unless overwrite).
    Each new combination is appended to the CSVs as soon as it is done, so an
    interrupted run loses at most one combination.

    Returns the per-fold scores of the requested combinations.
    """
    model_names = model_names or CLASSIFIER_NAMES
    if overwrite:
        for path in (per_fold_csv, predictions_csv):
            path.unlink(missing_ok=True)
    cache = _read_cache(per_fold_csv)
    done = set() if cache is None else set(map(tuple, cache[CACHE_KEYS].to_numpy()))

    for mark, adata in adatas.items():
        for emb_key in emb_keys:
            for name in model_names:
                if (mark, emb_key, name) in done:
                    continue
                t0 = time.time()
                per_fold, y_pred = evaluate_model(adata, name, emb_key, label_key, verbose=False)
                per_fold.insert(0, "mark", mark)
                predictions = pd.DataFrame({
                    "mark": mark, "embedding": emb_key, "model": name,
                    "cell_id": adata.obs_names, "fold": adata.obs["fold"].to_numpy(),
                    "y_true": adata.obs[label_key].astype(str).to_numpy(), "y_pred": y_pred,
                })
                _append(per_fold, per_fold_csv)
                _append(predictions, predictions_csv)
                if verbose:
                    print(f"[{mark} | {emb_key} | {name}] balanced accuracy "
                          f"{per_fold['balanced_accuracy'].mean():.3f} "
                          f"± {per_fold['balanced_accuracy'].std():.3f}  ({time.time() - t0:.0f}s)")

    per_fold = pd.read_csv(per_fold_csv)
    keep = (per_fold["mark"].isin(list(adatas)) & per_fold["embedding"].isin(emb_keys)
            & per_fold["model"].isin(model_names))
    return per_fold[keep].reset_index(drop=True)


def summarize(per_fold):
    """Mean and standard deviation over the outer folds, per (mark, embedding, model)."""
    return (per_fold.groupby(CACHE_KEYS, sort=False)[["balanced_accuracy", "macro_f1"]]
            .agg(["mean", "std"]))


def load_predictions(predictions_csv=PREDICTIONS_CSV):
    """Cached out-of-fold predictions (one row per cell, mark, embedding and classifier)."""
    return pd.read_csv(predictions_csv)


def top_confusions(predictions, mark, embedding, model, n=5):
    """The n most frequent errors (true type -> predicted type) of one classifier.

    `share` is the fraction of the true type's cells sent to the predicted type.
    """
    p = predictions[(predictions["mark"] == mark) & (predictions["embedding"] == embedding)
                    & (predictions["model"] == model)]
    sizes = p["y_true"].value_counts()
    errors = p[p["y_true"] != p["y_pred"]]
    pairs = errors.groupby(["y_true", "y_pred"]).size().rename("n_cells").reset_index()
    pairs["share"] = pairs["n_cells"] / pairs["y_true"].map(sizes)
    pairs.insert(0, "embedding", embedding)
    pairs.insert(0, "mark", mark)
    return pairs.sort_values("n_cells", ascending=False).head(n).reset_index(drop=True)
