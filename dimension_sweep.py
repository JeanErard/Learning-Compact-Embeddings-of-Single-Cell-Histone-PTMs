"""Effect of the embedding size: scores of an embedding cut to its first k dimensions.

The columns of X_lsi (and X_spectral) are sorted by decreasing singular value
(eigenvalue), so the first k columns are the k-dimensional version of the
embedding. For each k, the same evaluation as the main results is run:
- classification: nested cross-validation of the logistic regression on the
  same outer folds (obs["fold"]), balanced accuracy and macro-F1.
- unsupervised scores: ASW and cLISI, and NMI / ARI on KMeans and Leiden.
At k = N_LATENT and at the full size, the numbers equal those of the main
results (same folds, same seed).

Results are cached in results/dimension_sweep.csv: rows already there are not
recomputed (delete the file after changing the data or the settings).
"""
import time

import pandas as pd

from classification import evaluate_model
from clustering_scores import cluster_agreement_scores, type_separation_scores
from config import LABEL_KEY, RESULTS_DIR, SEED

SWEEP_CSV = RESULTS_DIR / "dimension_sweep.csv"
SWEEP_DIMS = (2, 3, 5, 10, 15, 20, 30, 40, 49)


def dimension_sweep(adatas, emb_key="X_lsi", dims=SWEEP_DIMS, model="logreg", label_key=LABEL_KEY,
                    seed=SEED, out_csv=SWEEP_CSV, verbose=True):
    """Scores (classification and unsupervised) of obsm[emb_key][:, :k] for every k in dims and every mark.

    Parameters
    ----------
    adatas : dict of AnnData
        A dictionary with histone marks as keys and AnnData objects as values, each containing the embeddings in adata.obsm.
    emb_key : string, optional
        Key of adata.obsm for the embeddings to test. Default is 'X_lsi'.
    dims : list of int, optional
        List of the dimension values to compare. Default is SWEEP_DIMS.
    model : int, optional
        Name of the classification model to evaluate the different dimensions. Default is 'logreg'.
    label_key : string, optional
        The key of adata.obs for the annotated labels. Default is LABEL_KEY.
    seed : int, optional
        Random seed for reproducibility. Default is SEED.
    out_csv : Path, optional
        The path to the CSV file to store the result. Default is SWEEP_CSV.
    verbose : bool, optional
        If True, prints the results (scores) per mark and per embedding dimensionality. Default is True.
                
    Returns
    -------
    DataFrame
        One row per (mark, embedding, k): mean and std over the outer folds
        of the balanced accuracy and macro-F1 of `model`, ASW, cLISI, NMI and ARI.
    """
    cache = pd.read_csv(out_csv) if out_csv is not None and out_csv.exists() else None
    done = set() if cache is None else set(zip(cache["mark"], cache["embedding"], cache["n_dims"]))
    rows = []
    for mark, adata in adatas.items():
        full = adata.obsm[emb_key]
        for k in dims:
            k = min(k, full.shape[1])
            if (mark, emb_key, k) in done:
                continue
            t0 = time.time()
            tmp_key = f"{emb_key}_sweep"
            adata.obsm[tmp_key] = full[:, :k]
            per_fold, _ = evaluate_model(adata, model, tmp_key, label_key, verbose=False)
            row = {"mark": mark, "embedding": emb_key, "n_dims": k, "model": model}
            for metric in ("balanced_accuracy", "macro_f1"):
                row[metric] = per_fold[metric].mean()
                row[metric + "_std"] = per_fold[metric].std()
            row.update(type_separation_scores(adata, tmp_key, label_key))
            row.update(cluster_agreement_scores(adata, tmp_key, label_key, seed=seed))
            # drop the temporary embedding and everything computed from it
            del adata.obsm[tmp_key]
            for key in [c for c in adata.obs if c.startswith(tmp_key)]:
                del adata.obs[key]
            for store in (adata.uns, adata.obsp):
                for key in [c for c in store if tmp_key in c]:
                    del store[key]
            row["time_s"] = round(time.time() - t0, 1)
            rows.append(row)
            if out_csv is not None:   # saved row by row: an interrupted run loses one size
                pd.DataFrame([row]).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
            if verbose:
                print(f"[{mark} | {emb_key} | {k} dim.] macro-F1={row['macro_f1']:.3f}  "
                      f"bal_acc={row['balanced_accuracy']:.3f}  ARI_leiden={row['ARI_leiden']:.3f}  "
                      f"ASW={row['ASW']:.3f}  ({row['time_s']:.0f}s)")
    sweep = pd.read_csv(out_csv) if out_csv is not None else pd.DataFrame(rows)
    keep = sweep["mark"].isin(list(adatas)) & (sweep["embedding"] == emb_key)
    return sweep[keep].sort_values(["mark", "n_dims"]).reset_index(drop=True)
