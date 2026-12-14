"""Supervised evaluation of an embedding: nested cross-validation of 5 classifiers.

Outer loop: N_FOLDS stratified folds (obs["fold"] obtained by calling split.add_folds), identical
for every embedding, for unbiased test score. 
Inner loop: grid search on the training part of each outer fold only (N_INNER_FOLDS folds), 
test fold never influences the hyperparameters. 
Score: balanced accuracy (mean recall over classes), because the classes are very unbalanced (40 to ~900 cells).

Results are stored in CSV files (results/), so that rerunning the notebook
only computes the missing (mark, embedding, classifier) combinations. 
A fingerprint (shape, scale, and coordinates of the FINGERPRINT_ROWS cells) of each embedding is stored
next to the cache, which makes it possible to detect whether an embedding has changed (retrained VAE, other preprocessing), 
which would result in the cached results no longer being applicable and would cause the `evaluate_embeddings` 
function to terminate with an error. Delete the files (or use overwrite=True) after changing the data or the settings.
"""
import json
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
FINGERPRINT_ROWS = 8   # cells whose coordinates identify an embedding (see _fingerprint)


### Classifier catalog

def get_models(random_state=SEED):
    """
    Classifier catalogue: {name: (estimator, hyperparameter grid)}.

    Scale-sensitive models (logreg, kNN, SVM, MLP) have a StandardScaler in their
    Pipeline: it is fitted on the training set of each fold only.
    To add a model, just add an entry here.
    
    Parameters
    ----------
    random_state : int, optional
        Random seed for reproducibility. Default is SEED.
        
    Returns
    -------
    dict
        A dictionary with classifier names as keys and tuples of (pipeline, hyperparameter grid) as values.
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


# List of classifier models
CLASSIFIER_NAMES = list(get_models())


def tune_model(name, X_train, y_train, inner_splits=N_INNER_FOLDS, random_state=SEED, n_jobs=-1):
    """
    Grid search with inner CV on the training set only, then refit on the whole training set.
    
    Parameters
    ----------
    name : string
        The name of the classifier to tune. Must be one of the keys in get_models(), else a KeyError is raised.
    X_train : array-like
        The training data (features).
    y_train : array-like
        The training labels (target).
    inner_splits : int, optional
        Number of folds for the inner cross-validation. Default is N_INNER_FOLDS.
    random_state : int, optional
        Random seed for reproducibility. Default is SEED.
    n_jobs : int, optional
        Number of jobs to run in parallel for the grid search. Default is -1 (use all available cores).
        
    Returns
    -------
    GridSearchCV object
        The fitted GridSearchCV object, which contains the best estimator and the results of the grid search.
    """
    models = get_models(random_state)
    if name not in models:
        raise KeyError(f"Unknown model '{name}'. Available: {list(models)}")
    estimator, param_grid = models[name]

    inner_cv = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=random_state)
    grid_search = GridSearchCV(estimator=estimator, param_grid=param_grid, cv=inner_cv,
                               scoring="balanced_accuracy", n_jobs=n_jobs, refit=True)
    grid_search.fit(X_train, y_train)
    return grid_search


### Nested cross-validation

def evaluate_model(adata, model_name, emb_key="X_lsi", label_key=LABEL_KEY, verbose=True):
    """Nested CV of one classifier on one embedding.

    Parameters
    ----------
    adata : AnnData
        The AnnData object containing the embedding (in adata.obsm) and the labels (in adata.obs) for classification.
    model_name : string
        The name of the classifier to evaluate. Must be one of the keys in get_models(), else a KeyError is raised.
    emb_key : string, optional
        The key of adata.obsm for the embedding to evaluate. Default is 'X_lsi'.
    label_key : string, optional
        The key of adata.obs for the labels to predict. Default is LABEL_KEY.
    verbose : bool, optional
        If True, prints the balanced accuracy and macro F1 score for each fold (+ time to tune and evaluate). Default is True.
        
    Returns
    -------
    DataFrame, numpy.ndarray
        A DataFrame containing the per-fold scores (balanced accuracy, macro F1, best hyperparameters,...) and
        a numpy array containing the predicted labels for every cell (predicted on the test fold).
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
    """Read a CSV cache if it exists.
    
    Parameters
    ----------
    path : Path
        The path to the CSV file to read.
        
    Returns
    -------
    DataFrame or None
        The DataFrame read from the CSV file, or None if the file does not exist.
    """
    return pd.read_csv(path) if path.exists() else None


def _append(df, path):
    """Append a DataFrame to a CSV file, creating the file if it does not exist.
    
    Parameters
    ----------
    df : DataFrame
        The DataFrame to append to the CSV file.
    path : Path
        The path to the CSV file to append to.
        
    Returns
    -------
    None. Appends the DataFrame to the CSV file at the given path, creating the file if it does not exist."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def _fingerprint(X, n_rows=FINGERPRINT_ROWS):
    """Identify an embedding by its shape, its scale and the coordinates of a few fixed cells.

    Parameters
    ----------
    X : array-like
        The embedding (cells x dimensions).
    n_rows : int, optional
        Number of cells (evenly spaced rows) whose coordinates are stored. Default is FINGERPRINT_ROWS.

    Returns
    -------
    dict
        {"shape": [n_cells, n_dims], "scale": standard deviation of X, "rows": coordinates of the n_rows cells}.
    """
    X = np.asarray(X, dtype=np.float64)
    rows = np.linspace(0, len(X) - 1, n_rows).astype(int)
    return {"shape": list(X.shape), "scale": float(X.std()), "rows": X[rows].round(8).tolist()}


def _same_embedding(old, new, tol=1e-3):
    """True if two fingerprints describe the same embedding, up to `tol` times its scale.

    The tolerance absorbs floating-point differences (CPU vs GPU, library versions)
    but not a retrained model or another preprocessing.
    """
    if old["shape"] != new["shape"]:
        return False
    return bool(np.allclose(old["rows"], new["rows"], rtol=0, atol=tol * max(old["scale"], 1e-12)))


def evaluate_embeddings(adatas, emb_keys, model_names=None, label_key=LABEL_KEY,
                        per_fold_csv=PER_FOLD_CSV, predictions_csv=PREDICTIONS_CSV,
                        overwrite=False, verbose=True):
    """
    Nested CV of every classifier on every embedding of every mark, with a CSV cache.

    Parameters 
    ----------
    adatas : dict of AnnData
        A dictionary with histone marks as keys and AnnData objects as values, each containing the embeddings in adata.obsm and the folds in adata.obs["fold"]
    emb_keys : list of strings
        The keys of adata.obsm for the embeddings to evaluate.
    model_names : list of strings, optional
        The names of the classifiers to evaluate. If None, all classifiers in CLASSIFIER_NAMES are evaluated. Default is None.
    label_key : string, optional
        The key of adata.obs for the labels to predict. Default is LABEL_KEY.
    per_fold_csv : Path, optional
        The path to the CSV file to store the per-fold scores. Default is PER_FOLD_CSV.
    predictions_csv : Path, optional
        The path to the CSV file to store the out-of-fold predictions. Default is PREDICTIONS_CSV.
    overwrite : bool, optional
        If True, the CSV files (per_fold_csv, predictions_csv) and the fingerprints of the embeddings are overwritten. If False, only missing combinations are computed and appended to the CSV. Default is False
    verbose : bool, optional
        If True, prints the per-fold balanced accuracy mean and standard deviation (+ time to evaluate). Default is True.

    Returns
    -------
    DataFrame
        The per-fold scores of the requested combinations (mark, embedding, and model).
    """
    model_names = model_names or CLASSIFIER_NAMES
    fingerprint_json = per_fold_csv.with_name(per_fold_csv.stem + "_fingerprints.json")
    if overwrite:
        for path in (per_fold_csv, predictions_csv, fingerprint_json):
            path.unlink(missing_ok=True)
    cache = _read_cache(per_fold_csv)
    done = set() if cache is None else set(map(tuple, cache[CACHE_KEYS].to_numpy()))
    fingerprints = json.loads(fingerprint_json.read_text()) if fingerprint_json.exists() else {}

    for mark, adata in adatas.items():
        for emb_key in emb_keys:
            # The cache is only valid for the embedding it was computed on
            fp_key = f"{mark}|{emb_key}"
            fingerprint = _fingerprint(adata.obsm[emb_key])
            cached = any((mark, emb_key, name) in done for name in model_names)
            if cached and fp_key in fingerprints and not _same_embedding(fingerprints[fp_key], fingerprint):
                raise ValueError(
                    f"[{mark} | {emb_key}] the embedding differs from the one whose results are cached in "
                    f"{per_fold_csv.name} (retrained VAE or other preprocessing?). Restore the original "
                    "embedding (python download_models.py for the VAEs), or recompute with overwrite=True.")
            if cached and fp_key not in fingerprints and verbose:
                print(f"[{mark} | {emb_key}] no fingerprint for the cached results: "
                      "assuming they were computed on the current embedding")
            if fingerprints.get(fp_key) is None or not _same_embedding(fingerprints[fp_key], fingerprint):
                fingerprints[fp_key] = fingerprint
                fingerprint_json.parent.mkdir(parents=True, exist_ok=True)
                fingerprint_json.write_text(json.dumps(fingerprints))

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
                # predictions first: a combination counts as done (per_fold) only once its
                # predictions are saved; a run interrupted in between is recomputed, and
                # load_predictions drops the duplicated predictions
                _append(predictions, predictions_csv)
                _append(per_fold, per_fold_csv)
                if verbose:
                    print(f"[{mark} | {emb_key} | {name}] balanced accuracy "
                          f"{per_fold['balanced_accuracy'].mean():.3f} "
                          f"± {per_fold['balanced_accuracy'].std():.3f}  ({time.time() - t0:.0f}s)")

    per_fold = pd.read_csv(per_fold_csv)
    keep = (per_fold["mark"].isin(list(adatas)) & per_fold["embedding"].isin(emb_keys)
            & per_fold["model"].isin(model_names))
    return per_fold[keep].reset_index(drop=True)


def summarize(per_fold):
    """
    Mean and standard deviation over the outer folds, per (mark, embedding, model).
    
    Parameters
    ----------
    per_fold : DataFrame
        The DataFrame of the per-fold scores for the different combinations (mark, embedding, model).
        
    Returns
    -------
    DataFrame
        A DataFrame containing the mean and standard deviation of the balanced accuracy and macro-F1 per combination (mark, embedding, model).
    """
    return (per_fold.groupby(CACHE_KEYS, sort=False)[["balanced_accuracy", "macro_f1"]]
            .agg(["mean", "std"]))


def load_predictions(predictions_csv=PREDICTIONS_CSV):
    """
    Cached out-of-fold predictions (one row per cell, mark, embedding and classifier).
    
    Parameters
    ----------
    predictions_csv : Path, optional
        The path to the CSV file where to read the out-of-fold predictions. Default is PREDICTIONS_CSV.
        
    Returns
    -------
    DataFrame
        A DataFrame of the read out-of-fold predictions (if a combination was saved twice, by an
        interrupted then resumed run, only its last predictions are kept).
    """
    predictions = pd.read_csv(predictions_csv)
    return predictions.drop_duplicates(CACHE_KEYS + ["cell_id"], keep="last").reset_index(drop=True)


def top_confusions(predictions, mark, embedding, model, n=5):
    """
    The n most frequent errors (true type -> predicted type) of one mark, one embedding and one classifier.

    `share` is the fraction of the true type's cells sent to the predicted type.
    
    Parameters
    ----------
    predictions : DataFrame
        The DataFrame containing the true label and the prediction label per combination (mark, embedding, model).
    mark : string
        The name of the histone mark of interest ('H3K27ac' or 'H3K27me3').
    embedding : string
        The name of the embedding of interest (e.g. 'X_lsi').
    model : string
        The name of the classifier of interest (e.g. 'logreg')
    n : int, optional
        The number of most frequent errors. Default is 5.
        
    Returns
    -------
    DataFrame
        A DataFrame of the n most frequent errors for the specific mark, embedding and classifier.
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
